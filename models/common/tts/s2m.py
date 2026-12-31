# Derived from Plachtaa/seed-vc (51383ef) modules/diffusion_transformer.py (DiT, TimestepEmbedder, FinalLayer),
# modules/flow_matching.py (BASECFM.inference / solve_euler), modules/length_regulator.py (InterpolateRegulator),
# modules/wavenet.py (WN), modules/encodec.py (SConv1d) and modules/gpt_fast/model.py (Transformer, TransformerBlock,
# Attention, FeedForward, RMSNorm, AdaptiveLayerNorm, precompute_freqs_cis, apply_rotary_emb), as seed-vc runs them
# and index-tts/index-tts (d9e41aa) carries them in indextts/s2mel/modules/. seed-vc is GPL-3.0; within it, gpt_fast
# is Meta's (BSD-3-Clause), InterpolateRegulator FunAudioLLM/CosyVoice's (Apache-2.0), WN VITS' (MIT) and SConv1d
# facebookresearch/encodec's (MIT).
# Modified: ported onto this pack's layers.
# This file is licensed under the GNU General Public License v3.0 (models/common/tts/LICENSE-GPL-3.0), seed-vc's
# licence, not the pack's MIT; NOTICE names it and the licences of the parts above.
"""Seed-VC's S2M stage, which Seed-VC (models/seedvc/engine.py) and IndexTTS-2.5 (models/indextts2/s2m.py) run:
content features -> the 22.05 kHz 80-band mel BigVGAN voices.

- The length regulator projects the content features to 512 channels and stretches them to a number of mel frames
  (nearest): once for the speaker's reference (to its mel's length, the prompt) and once for the speech to draw.
- A conditional flow-matching model draws that speech's mel after the reference's (`solve`): the estimator is a DiT
  (13 AdaLN-RMSNorm transformer blocks with rotary positions, U-ViT skips, a WaveNet head) fed the noisy mel, the
  reference mel in its first frames, the regulated features and the CAMPPlus style; the Euler solve (core flow.euler)
  from noise, with classifier-free guidance over [prompt, style, features; zeros]. The reference's frames start at
  zero and get no velocity, as upstream holds them at zero, and are cut from the result.

The parameter names are the checkpoints' `net`: `cfm.estimator.` (here `estimator.`) and `length_regulator.`, the
weight-normalised layers folded. The weights are float32, as released, or those a float16 solve rounds in float16 (Seed-VC's file)."""
import math

import torch
import torch.nn.functional as F

from . import flow
from .bigvgan import fold_weight_norm


class _LengthRegulator(torch.nn.Module):
    """[batch, frames, in_channels] -> [batch, `frames` argument, channels]."""

    def __init__(self, ops, config):
        super().__init__()
        channels = config["channels"]
        layers = []
        for _ in config["sampling_ratios"]:
            layers += [ops.Conv1d(channels, channels, 3, 1, 1), ops.GroupNorm(1, channels), torch.nn.Mish()]
        self.model = torch.nn.Sequential(*layers, ops.Conv1d(channels, channels, 1, 1))
        self.content_in_proj = ops.Linear(config["in_channels"], channels)

    def forward(self, x, frames):
        x = F.interpolate(self.content_in_proj(x).transpose(1, 2).contiguous(), size=frames, mode="nearest")
        return self.model(x).transpose(1, 2).contiguous()


class _TimestepEmbedder(torch.nn.Module):
    freqs: torch.Tensor

    def __init__(self, ops, hidden, frequencies=256):
        super().__init__()
        self.mlp = torch.nn.Sequential(ops.Linear(frequencies, hidden), torch.nn.SiLU(), ops.Linear(hidden, hidden))
        self.register_buffer("freqs", torch.empty(frequencies // 2))

    def forward(self, t):
        angles = 1000 * t[:, None].float() * self.freqs[None]
        return self.mlp(torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1))


class _RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty(dim))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(torch.mean(y * y, dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class _AdaNorm(torch.nn.Module):
    """RMSNorm scaled and shifted by a projection of the time embedding `c`."""

    def __init__(self, ops, dim):
        super().__init__()
        self.project_layer = ops.Linear(dim, 2 * dim)
        self.norm = _RMSNorm(dim)

    def forward(self, x, c):
        weight, bias = torch.split(self.project_layer(c), x.shape[-1], dim=-1)
        return weight * self.norm(x) + bias


def _rope(frames, head_dim, dtype, device):
    """gpt_fast's rotary table for positions 0..frames-1: [frames, head_dim // 2, (cos, sin)], built in float32 on
    the CPU, then cast as upstream casts it (to the norm's dtype)."""
    inverse = 1.0 / (10000 ** (torch.arange(0, head_dim, 2)[: head_dim // 2].float() / head_dim))
    angles = torch.outer(torch.arange(frames), inverse)
    cis = torch.polar(torch.ones_like(angles), angles)
    return torch.stack([cis.real, cis.imag], dim=-1).to(device=device, dtype=dtype)


def _rotate(x, rope):
    """[batch, frames, heads, head_dim] rotated by pairs of adjacent channels."""
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    rope = rope.view(1, pairs.shape[1], 1, pairs.shape[3], 2)
    out = torch.stack([pairs[..., 0] * rope[..., 0] - pairs[..., 1] * rope[..., 1],
                       pairs[..., 1] * rope[..., 0] + pairs[..., 0] * rope[..., 1]], -1)
    return out.flatten(3).type_as(x)


class _Attention(torch.nn.Module):
    def __init__(self, ops, dim, heads):
        super().__init__()
        self.heads = heads
        self.wqkv = ops.Linear(dim, 3 * dim, bias=False)
        self.wo = ops.Linear(dim, dim, bias=False)

    def forward(self, x, rope, mask):
        batch, frames, dim = x.shape
        q, k, v = self.wqkv(x).view(batch, frames, 3, self.heads, dim // self.heads).unbind(2)
        q, k = _rotate(q, rope), _rotate(k, rope)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
        return self.wo(y.transpose(1, 2).reshape(batch, frames, dim))


class _FeedForward(torch.nn.Module):
    def __init__(self, ops, dim, hidden):
        super().__init__()
        self.w1 = ops.Linear(dim, hidden, bias=False)
        self.w3 = ops.Linear(dim, hidden, bias=False)
        self.w2 = ops.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _Block(torch.nn.Module):
    def __init__(self, ops, dim, heads, hidden):
        super().__init__()
        self.attention = _Attention(ops, dim, heads)
        self.feed_forward = _FeedForward(ops, dim, hidden)
        self.ffn_norm = _AdaNorm(ops, dim)
        self.attention_norm = _AdaNorm(ops, dim)
        # every block has one; only the blocks of the second half that take a skip use it
        self.skip_in_linear = ops.Linear(2 * dim, dim)

    def forward(self, x, c, rope, mask, skip):
        if skip is not None:
            x = self.skip_in_linear(torch.cat([x, skip], dim=-1))
        h = x + self.attention(self.attention_norm(x, c), rope, mask)
        return h + self.feed_forward(self.ffn_norm(h, c))


class _Transformer(torch.nn.Module):
    """U-ViT: the outputs of the first depth // 2 blocks feed the last ones, the latest first."""

    def __init__(self, ops, dim, heads, depth):
        super().__init__()
        hidden = -(-int(2 * 4 * dim / 3) // 256) * 256  # gpt_fast's intermediate_size: 8/3 dim up to a multiple of 256
        self.layers = torch.nn.ModuleList(_Block(ops, dim, heads, hidden) for _ in range(depth))
        self.norm = _AdaNorm(ops, dim)

    def forward(self, x, c, rope, mask):
        half, skips = len(self.layers) // 2, []
        for i, layer in enumerate(self.layers):
            x = layer(x, c, rope, mask, skips.pop() if i > half else None)
            if i < half:
                skips.append(x)
        return self.norm(x, c)


class _Conv(torch.nn.Module):
    """encodec's SConv1d as WaveNet uses it: stride 1, the input reflect-padded to keep its length (an S2M input
    always has a reference's mel frames, far more than the padding)."""

    def __init__(self, ops, channels_in, channels_out, kernel, dilation=1):
        super().__init__()
        self.conv = ops.Conv1d(channels_in, channels_out, kernel, dilation=dilation)
        total = (kernel - 1) * dilation
        self.padding = (total - total // 2, total // 2)

    def forward(self, x):
        return self.conv(F.pad(x, self.padding, mode="reflect") if self.padding[0] else x)


class _WaveNet(torch.nn.Module):
    """VITS' WN on the time embedding `g`, every frame valid."""

    def __init__(self, ops, config):
        super().__init__()
        hidden, layers = config["hidden_dim"], config["num_layers"]
        self.hidden = hidden
        self.cond_layer = _Conv(ops, hidden, 2 * hidden * layers, 1)
        self.in_layers = torch.nn.ModuleList(
            _Conv(ops, hidden, 2 * hidden, config["kernel_size"], config["dilation_rate"] ** i) for i in range(layers))
        self.res_skip_layers = torch.nn.ModuleList(
            _Conv(ops, hidden, 2 * hidden if i < layers - 1 else hidden, 1) for i in range(layers))

    def forward(self, x, g):
        output = torch.zeros_like(x)
        g = self.cond_layer(g)
        last = len(self.in_layers) - 1
        for i, (in_layer, res_skip_layer) in enumerate(zip(self.in_layers, self.res_skip_layers)):
            t_act, s_act = torch.split(in_layer(x) + g[:, 2 * i * self.hidden:2 * (i + 1) * self.hidden, :],
                                       self.hidden, dim=1)
            res_skip = res_skip_layer(torch.tanh(t_act) * torch.sigmoid(s_act))
            if i < last:
                x = x + res_skip[:, :self.hidden, :]
                output = output + res_skip[:, self.hidden:, :]
            else:
                output = output + res_skip
        return output


class _FinalLayer(torch.nn.Module):
    def __init__(self, ops, hidden):
        super().__init__()
        self.norm_final = ops.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear = ops.Linear(hidden, hidden)
        self.adaLN_modulation = torch.nn.Sequential(torch.nn.SiLU(), ops.Linear(hidden, 2 * hidden))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(self.norm_final(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))


class DiT(torch.nn.Module):
    """The CFM estimator: (x, prompt_x [batch, mels, frames], t [batch], style [batch, style], mu [batch, frames,
    content]) -> velocity [batch, mels, frames]. `config` is the checkpoint's model section."""

    def __init__(self, config, operations):
        super().__init__()
        ops, dit, wavenet = operations, config["DiT"], config["wavenet"]
        hidden, mels, head = dit["hidden_dim"], dit["in_channels"], wavenet["hidden_dim"]
        self.head_dim = hidden // dit["num_heads"]
        self.transformer = _Transformer(ops, hidden, dit["num_heads"], dit["depth"])
        self.cond_projection = ops.Linear(dit["content_dim"], hidden)
        self.t_embedder = _TimestepEmbedder(ops, hidden)
        self.t_embedder2 = _TimestepEmbedder(ops, head)
        self.conv1 = ops.Linear(hidden, head)
        self.conv2 = ops.Conv1d(head, mels, 1)
        self.wavenet = _WaveNet(ops, wavenet)
        self.final_layer = _FinalLayer(ops, head)
        self.res_projection = ops.Linear(hidden, head)
        self.skip_linear = ops.Linear(hidden + mels, hidden)
        self.cond_x_merge_linear = ops.Linear(hidden + 2 * mels + config["style_encoder"]["dim"], hidden)
        self._rope_key = self._rope_table = None

    def _rope(self, frames, device):
        """The rotary table of `frames` positions on `device`, built once per length and kept: a solve's steps read the
        same tensor, and a CUDA graph of the step (flow.euler) captures no copy from the CPU."""
        # the norm's own dtype: the Linears beside it may be stored in the solve's autocast dtype
        key = (frames, self.transformer.norm.norm.weight.dtype, device)
        if self._rope_key != key:
            self._rope_key, self._rope_table = key, _rope(frames, self.head_dim, key[1], device)
        return self._rope_table

    def forward(self, x, prompt_x, t, style, mu):
        frames = x.shape[-1]
        t1 = self.t_embedder(t)
        x = x.transpose(1, 2)
        x_in = torch.cat([x, prompt_x.transpose(1, 2), self.cond_projection(mu),
                          style[:, None, :].repeat(1, frames, 1)], dim=-1)
        # every frame valid; passed as upstream passes it, so SDPA takes the same kernel
        mask = torch.ones((1, 1, frames, frames), dtype=torch.bool, device=x.device)
        rope = self._rope(frames, x.device)
        x_res = self.transformer(self.cond_x_merge_linear(x_in), t1.unsqueeze(1), rope, mask)
        x_res = self.skip_linear(torch.cat([x_res, x], dim=-1))
        h = self.wavenet(self.conv1(x_res).transpose(1, 2), self.t_embedder2(t).unsqueeze(2))
        h = self.final_layer(h.transpose(1, 2) + self.res_projection(x_res), t1)
        return self.conv2(h.transpose(1, 2))


class S2M(torch.nn.Module):
    def __init__(self, config, operations):
        super().__init__()
        self.length_regulator = _LengthRegulator(operations, config["length_regulator"])
        self.estimator = DiT(config, operations)


def solve(model, mu, prompt_mel, style, generator, steps, cfg_rate):
    """The mel drawn after the reference's, [1, mels, frames - prompt frames] (BASECFM.inference at temperature 1 and
    solve_euler): `mu` [1, frames, channels] (the regulated reference features, then the speech's), solved in `steps`
    Euler steps over t in [0, 1] from noise drawn with `generator` after `prompt_mel` [1, mels, prompt frames]
    (bigvgan.mel of the reference), with the reference's `style` [1, 192] and guidance `cfg_rate` (0: none)."""
    held = prompt_mel.shape[-1]
    x = torch.randn((1, prompt_mel.shape[1], mu.shape[1]), generator=generator, device=mu.device, dtype=mu.dtype)
    x[..., :held] = 0
    prompt_x = torch.zeros_like(x)
    prompt_x[..., :held] = prompt_mel

    def estimator(x, t, prompt_x, style, mu):
        velocity = model.estimator(x, prompt_x, t, style, mu)
        velocity[..., :held] = 0
        return velocity

    cond = (prompt_x, style, mu)
    mel = flow.euler(estimator, x, torch.linspace(0, 1, steps + 1, device=mu.device), cond, cfg=1.0 + cfg_rate,
                     uncond=tuple(torch.zeros_like(c) for c in cond), weights=model.estimator)
    return mel[..., held:]


# the checkpoints' tensors no part of inference reads: the DiT's unused input embedders, its f0 embedder (Seed-VC's,
# for the f0-conditioned models) and position table, the length regulator's discrete-content embedding and mask token,
# IndexTTS-2's GPT-latent projection
_UNUSED = ("cfm.estimator.x_embedder.", "cfm.estimator.cond_embedder.", "cfm.estimator.content_mask_embedder.",
           "cfm.estimator.f0_embedder.", "cfm.estimator.input_pos", "length_regulator.mask_token",
           "length_regulator.embedding.", "gpt_layer.")


# the TimestepEmbedders' frequency tables: Seed-VC's checkpoint holds none (upstream loads it non-strict, so they keep
# the values its __init__ computes), IndexTTS-2's s2mel holds them
_FREQS = ("cfm.estimator.t_embedder.freqs", "cfm.estimator.t_embedder2.freqs")


def timestep_freqs(frequencies=256):
    """TimestepEmbedder.__init__'s table: exp(-ln(10000) * i / half) for i < half, float32."""
    half = frequencies // 2
    return torch.exp(-math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32) / half)


def build(state, config, operations):
    """S2M holding a checkpoint's `net` tensors `state` (keys `cfm.estimator.*`, `length_regulator.*`, weight norm
    folded), in eval mode; `config` is its config's model section (IndexTTS-2's config.yaml s2mel, Seed-VC's
    model_params)."""
    from . import weights

    state = fold_weight_norm({k: v for k, v in state.items() if not k.startswith(_UNUSED)})
    for name in _FREQS:
        state.setdefault(name, timestep_freqs())
    return weights.build(lambda: S2M(config, operations), state,
                         rename=lambda key: key.removeprefix("cfm.").replace(".conv.conv.", ".conv.")).eval()
