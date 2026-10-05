# Ported from Tencent HunyuanVideo-Foley (https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley:
# hunyuanvideo_foley/models/hifi_foley.py and hunyuanvideo_foley/models/nn/), Copyright (C) 2025 Tencent.
# All rights reserved. Tencent Hunyuan is licensed under the Tencent Hunyuan Community License Agreement
# (LICENSE in this directory). Changed by ComfyUI-BCVideoNodes: rewritten without diffusers and einops,
# layers built from ComfyUI's operations (weights kept in the file's dtype and cast per layer), the RoPE
# tables built once per forward instead of once per block, the training-only paths (gradient
# checkpointing, the attention mask, sync modulation, dropped visual features) left out, and the final
# layer's modulation, which the reference computes and discards, not computed (its weights are not loaded).
"""HunyuanVideo-Foley's diffusion transformer: audio latents (the DAC VAE's 128 channels at 50 per
second) denoised from SigLIP2 frame features (8 fps), Synchformer sync features (25 fps) and CLAP text
features, through triple-stream blocks (audio and visual tokens attending to each other with an
interleaved RoPE, then to the text) and single-stream audio blocks. The model predicts the flow
velocity (noise - data) at timestep t = 1000 * sigma.

`operations` is ComfyUI's operations namespace (comfy.ops.manual_cast at runtime: weights stay in the
file's dtype, fp8 included, and are cast to the input's dtype per layer; core's mixed-precision
operations for an int8 convrot file, loader.py); None builds plain torch.nn layers (the tests). Torch
only at module level."""
import math

import torch
import torch.nn.functional as F

# the head size of both released models (XXL: 1536 / 12, XL: 1408 / 11)
HEAD_DIM = 128
# the two released configurations, by hidden size: (triple-stream blocks, single-stream blocks)
VARIANTS = {1536: ("XXL", 18, 36), 1408: ("XL", 12, 24)}
FEATURE_DIM = 768  # SigLIP2, Synchformer and CLAP feature width
LATENT_CHANNELS = 128
MLP_RATIO = 4
ROPE_THETA = 10000.0


def config_from_state_dict(state_dict):
    """The model config of a HunyuanVideo-Foley state dict: its hidden size (audio_embedder.proj) and
    block counts, checked against the released XXL and XL models. Raises ValueError for anything else."""
    weight = state_dict.get("audio_embedder.proj.weight")
    if weight is None:
        raise ValueError("this file is not a HunyuanVideo-Foley model (no audio_embedder.proj.weight); pick "
                         "hunyuanvideo_foley.pth / hunyuanvideo_foley_xl.pth or a safetensors conversion of them.")
    hidden = int(weight.shape[0])

    def depth(prefix):
        return len({key.split(".")[1] for key in state_dict if key.startswith(prefix)})

    found = (depth("triple_blocks."), depth("single_blocks."))
    if hidden not in VARIANTS or VARIANTS[hidden][1:] != found:
        raise ValueError(f"unknown HunyuanVideo-Foley layout: hidden size {hidden}, {found[0]} triple and {found[1]} "
                         f"single blocks; the released models are XXL (1536, 18, 36) and XL (1408, 12, 24).")
    name, triple, single = VARIANTS[hidden]
    return {"name": name, "hidden_size": hidden, "num_heads": hidden // HEAD_DIM, "depth_triple": triple,
            "depth_single": single}


def _nn(operations):
    return torch.nn if operations is None else operations


# --- functional pieces --------------------------------------------------------------------------------

def rope(length, device=None, dim=HEAD_DIM, theta=ROPE_THETA):
    """(cos, sin) [length, dim] of the 1-D RoPE at positions 0..length-1, each frequency repeated for
    its pair of channels (the reference's get_1d_rotary_pos_embed, use_real=True), on `device`."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    angles = torch.outer(torch.arange(length, dtype=torch.float32), freqs).to(device)
    return angles.cos().repeat_interleave(2, dim=1), angles.sin().repeat_interleave(2, dim=1)


def _rotate_half(x):
    """Each channel pair (a, b) as (-b, a), on interleaved pairs."""
    real, imag = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    return torch.stack([-imag, real], dim=-1).flatten(-2)


def apply_rope(x, table, head_first):
    """`x` [B, S, H, D] (head_first False) or [B, H, S, D] rotated by `table` (cos, sin) [S, D], computed
    in float32 and returned in x's dtype."""
    cos, sin = table
    shape = (1, 1, *cos.shape) if head_first else (1, cos.shape[0], 1, cos.shape[1])
    cos, sin = cos.view(shape), sin.view(shape)
    return (x.float() * cos + _rotate_half(x) * sin).type_as(x)


def attention(q, k, v):
    """Scaled dot-product attention of [B, S, H, D] tensors, out [B, S, H * D]."""
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)


def modulate(x, shift, scale):
    """x * (1 + scale) + shift, with a per-sample [B, C] shift and scale."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def interleave(audio, visual):
    """audio [B, N1, H, D] and visual [B, N2, H, D] as one sequence a0 v0 a1 v1 ..., the visual tokens
    resampled to N1 (nearest-exact) first."""
    batch, length, heads, dim = audio.shape
    if visual.shape[1] != length:
        visual = F.interpolate(visual.reshape(batch, visual.shape[1], -1).transpose(1, 2), size=length,
                               mode="nearest-exact").transpose(1, 2).reshape(batch, length, heads, dim)
    return torch.stack((audio, visual), dim=2).reshape(batch, 2 * length, heads, dim)


def deinterleave(x, audio_length, visual_length):
    """The audio and the visual tokens of interleave's sequence, the visual ones resampled back to
    visual_length (nearest-exact)."""
    batch, _, heads, dim = x.shape
    pairs = x.reshape(batch, audio_length, 2, heads, dim)
    audio, visual = pairs[:, :, 0], pairs[:, :, 1]
    if visual_length != audio_length:
        visual = F.interpolate(visual.reshape(batch, audio_length, -1).transpose(1, 2), size=visual_length,
                               mode="nearest-exact").transpose(1, 2).reshape(batch, visual_length, heads, dim)
    return audio, visual


def timestep_embedding(t, dim=256, max_period=10000):
    """Sinusoidal embeddings [N, dim] of the timesteps `t` [N] (cos half, then sin half)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


# --- layers ------------------------------------------------------------------------------------------------

class QKNorm(torch.nn.Module):
    """The triple-stream blocks' q/k RMSNorm: float32 math, cast back to the input's dtype, then the weight."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x):
        out = x.float()
        out = (out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)
        return out * self.weight.to(device=x.device, dtype=x.dtype)


class Modulation(torch.nn.Module):
    """SiLU then a linear to `factor` modulation vectors (the reference's ModulateDiT)."""

    def __init__(self, hidden, factor, ops):
        super().__init__()
        self.linear = ops.Linear(hidden, factor * hidden, bias=True)

    def forward(self, x):
        return self.linear(F.silu(x))


class MLP(torch.nn.Module):
    def __init__(self, hidden, inner, ops):
        super().__init__()
        self.fc1 = ops.Linear(hidden, inner, bias=True)
        self.fc2 = ops.Linear(inner, hidden, bias=True)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def _channel_last_conv(ops):
    class ChannelLastConv1d(ops.Conv1d):
        """A Conv1d over [B, L, C] tokens."""

        def forward(self, x):
            return super().forward(x.transpose(1, 2)).transpose(1, 2)

    return ChannelLastConv1d


class ConvMLP(torch.nn.Module):
    """SwiGLU over Conv1d layers on [B, L, C] tokens; the inner width is 2/3 of `inner`, rounded up to 256."""

    def __init__(self, hidden, inner, kernel_size, padding, ops):
        super().__init__()
        inner = int(2 * inner / 3)
        inner = 256 * ((inner + 255) // 256)
        conv = _channel_last_conv(ops)
        self.w1 = conv(hidden, inner, kernel_size=kernel_size, padding=padding, bias=False)
        self.w2 = conv(inner, hidden, kernel_size=kernel_size, padding=padding, bias=False)
        self.w3 = conv(hidden, inner, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SwiGLU(torch.nn.Module):
    def __init__(self, dim, hidden, out, ops):
        super().__init__()
        self.w1 = ops.Linear(dim, hidden, bias=False)
        self.w2 = ops.Linear(hidden, out, bias=False)
        self.w3 = ops.Linear(dim, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TwoLayer(torch.nn.Module):
    """linear_1, SiLU, linear_2 (the reference's ConditionProjection)."""

    def __init__(self, dim, hidden, ops):
        super().__init__()
        self.linear_1 = ops.Linear(dim, hidden, bias=True)
        self.linear_2 = ops.Linear(hidden, hidden, bias=True)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


class TimestepEmbedder(torch.nn.Module):
    def __init__(self, hidden, ops, frequency_size=256):
        super().__init__()
        self.frequency_size = frequency_size
        self.mlp = torch.nn.Sequential(ops.Linear(frequency_size, hidden, bias=True), torch.nn.SiLU(),
                                       ops.Linear(hidden, hidden, bias=True))

    def forward(self, t, dtype):
        return self.mlp(timestep_embedding(t, self.frequency_size).to(dtype))


class PatchEmbed1D(torch.nn.Module):
    """The audio latents [B, C, L] as tokens [B, L, hidden] (a kernel-1 Conv1d)."""

    def __init__(self, channels, hidden, ops):
        super().__init__()
        self.proj = ops.Conv1d(channels, hidden, kernel_size=1, stride=1, bias=True)

    def forward(self, x):
        return self.proj(x).transpose(1, 2)


class FinalLayer(torch.nn.Module):
    """LayerNorm and the projection to the latent channels. The reference also builds an adaLN
    modulation from the per-token vector here, but its modulate() keeps a shift or scale only when it
    is [B, C], so the [B, L, C] one it gets is dropped and the layer runs unmodulated, as the model was
    trained."""

    def __init__(self, hidden, out_channels, ops):
        super().__init__()
        self.norm_final = ops.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear = ops.Linear(hidden, out_channels, bias=True)

    def forward(self, x):
        return self.linear(self.norm_final(x))


# --- blocks ----------------------------------------------------------------------------------------------

class TripleStreamBlock(torch.nn.Module):
    """Audio and visual tokens: joint self-attention (interleaved RoPE), cross-attention to the text,
    then an MLP each; both streams modulated by the timestep vector (the reference's TwoStreamCABlock)."""

    def __init__(self, hidden, heads, ops):
        super().__init__()
        self.heads = heads
        inner = hidden * MLP_RATIO

        def norm():
            return ops.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)

        self.audio_mod = Modulation(hidden, 9, ops)
        self.audio_norm1 = norm()
        self.audio_self_attn_qkv = ops.Linear(hidden, hidden * 3, bias=True)
        self.audio_self_q_norm = QKNorm(HEAD_DIM)
        self.audio_self_k_norm = QKNorm(HEAD_DIM)
        self.audio_self_proj = ops.Linear(hidden, hidden, bias=True)

        self.v_cond_mod = Modulation(hidden, 9, ops)
        self.v_cond_norm1 = norm()
        self.v_cond_attn_qkv = ops.Linear(hidden, hidden * 3, bias=True)
        self.v_cond_attn_q_norm = QKNorm(HEAD_DIM)
        self.v_cond_attn_k_norm = QKNorm(HEAD_DIM)
        self.v_cond_self_proj = ops.Linear(hidden, hidden, bias=True)

        self.audio_norm2 = norm()
        self.v_cond_norm2 = norm()
        self.audio_cross_q = ops.Linear(hidden, hidden, bias=True)
        self.v_cond_cross_q = ops.Linear(hidden, hidden, bias=True)
        self.text_cross_kv = ops.Linear(hidden, hidden * 2, bias=True)
        self.audio_cross_q_norm = QKNorm(HEAD_DIM)
        self.v_cond_cross_q_norm = QKNorm(HEAD_DIM)
        self.text_cross_k_norm = QKNorm(HEAD_DIM)
        self.audio_cross_proj = ops.Linear(hidden, hidden, bias=True)
        self.v_cond_cross_proj = ops.Linear(hidden, hidden, bias=True)

        self.audio_norm3 = norm()
        self.audio_mlp = MLP(hidden, inner, ops)
        self.v_cond_norm3 = norm()
        self.v_cond_mlp = MLP(hidden, inner, ops)

    def _split(self, x, parts):
        """[B, L, parts * H * D] as `parts` tensors [B, L, H, D] (the reference's "B L (K H D)")."""
        batch, length, _ = x.shape
        return x.view(batch, length, parts, self.heads, HEAD_DIM).unbind(2)

    def forward(self, audio, cond, v_cond, vec, ropes):
        a_shift1, a_scale1, a_gate1, a_shift2, a_scale2, a_gate2, a_shift3, a_scale3, a_gate3 = \
            self.audio_mod(vec).chunk(9, dim=-1)
        v_shift1, v_scale1, v_gate1, v_shift2, v_scale2, v_gate2, v_shift3, v_scale3, v_gate3 = \
            self.v_cond_mod(vec).chunk(9, dim=-1)
        audio_length, visual_length = audio.shape[1], v_cond.shape[1]

        # 1. joint self-attention, the RoPE over the interleaved sequence
        audio_q, audio_k, audio_v = self._split(
            self.audio_self_attn_qkv(modulate(self.audio_norm1(audio), a_shift1, a_scale1)), 3)
        audio_q = self.audio_self_q_norm(audio_q).to(audio_v)
        audio_k = self.audio_self_k_norm(audio_k).to(audio_v)
        v_q, v_k, v_v = self._split(self.v_cond_attn_qkv(modulate(self.v_cond_norm1(v_cond), v_shift1, v_scale1)), 3)
        v_q = self.v_cond_attn_q_norm(v_q).to(v_v)
        v_k = self.v_cond_attn_k_norm(v_k).to(v_v)
        q = apply_rope(interleave(audio_q, v_q), ropes["interleaved"], head_first=False)
        k = apply_rope(interleave(audio_k, v_k), ropes["interleaved"], head_first=False)
        audio_q, v_q = deinterleave(q, audio_length, visual_length)
        audio_k, v_k = deinterleave(k, audio_length, visual_length)
        out = attention(torch.cat((v_q, audio_q), dim=1), torch.cat((v_k, audio_k), dim=1),
                        torch.cat((v_v, audio_v), dim=1))
        v_out, audio_out = torch.split(out, [visual_length, audio_length], dim=1)
        audio = audio + self.audio_self_proj(audio_out) * a_gate1.unsqueeze(1)
        v_cond = v_cond + self.v_cond_self_proj(v_out) * v_gate1.unsqueeze(1)

        # 2. cross-attention of both streams to the text
        audio_q = self.audio_cross_q(modulate(self.audio_norm2(audio), a_shift2, a_scale2))
        audio_q = self.audio_cross_q_norm(audio_q.view(*audio_q.shape[:2], self.heads, HEAD_DIM))
        v_q = self.v_cond_cross_q(modulate(self.v_cond_norm2(v_cond), v_shift2, v_scale2))
        v_q = self.v_cond_cross_q_norm(v_q.view(*v_q.shape[:2], self.heads, HEAD_DIM))
        text_k, text_v = self._split(self.text_cross_kv(cond), 2)
        text_k = self.text_cross_k_norm(text_k).to(text_v)
        audio_q = apply_rope(audio_q, ropes["audio"], head_first=False)
        v_q = apply_rope(v_q, ropes["visual"], head_first=False)
        text_k = apply_rope(text_k, ropes["text"], head_first=False)
        out = attention(torch.cat([v_q, audio_q], dim=1), text_k, text_v)
        v_out, audio_out = torch.split(out, [visual_length, audio_length], dim=1)
        audio = audio + self.audio_cross_proj(audio_out) * a_gate2.unsqueeze(1)
        v_cond = v_cond + self.v_cond_cross_proj(v_out) * v_gate2.unsqueeze(1)

        # 3. the MLPs
        audio = audio + self.audio_mlp(modulate(self.audio_norm3(audio), a_shift3, a_scale3)) * a_gate3.unsqueeze(1)
        v_cond = v_cond + self.v_cond_mlp(modulate(self.v_cond_norm3(v_cond), v_shift3, v_scale3)) * v_gate3.unsqueeze(1)
        return audio, v_cond


class SingleStreamBlock(torch.nn.Module):
    """Audio tokens alone, modulated per token (timestep vector plus the sync features)."""

    def __init__(self, hidden, heads, ops):
        super().__init__()
        self.heads = heads
        self.modulation = Modulation(hidden, 6, ops)
        self.linear_qkv = ops.Linear(hidden, hidden * 3, bias=True)
        self.linear1 = _channel_last_conv(ops)(hidden, hidden, kernel_size=3, padding=1, bias=True)
        self.linear2 = ConvMLP(hidden, hidden * MLP_RATIO, kernel_size=3, padding=1, ops=ops)
        self.norm1 = ops.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.norm2 = ops.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        # torch's RMSNorm, eps None (the input dtype's epsilon), as the reference builds it
        self.q_norm = ops.RMSNorm(HEAD_DIM)
        self.k_norm = ops.RMSNorm(HEAD_DIM)

    def forward(self, x, vec, table):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.modulation(vec).chunk(6, dim=-1)
        qkv = self.linear_qkv(self.norm1(x) * (1 + scale_msa) + shift_msa)
        batch, length, _ = qkv.shape
        # the reference's "B L (H D K) -> B H L D K": q, k, v interleaved innermost
        q, k, v = qkv.view(batch, length, self.heads, HEAD_DIM, 3).permute(0, 2, 1, 3, 4).unbind(-1)
        q = apply_rope(self.q_norm(q), table, head_first=True)
        k = apply_rope(self.k_norm(k), table, head_first=True)
        out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        out = out.transpose(1, 2).reshape(batch, length, -1)
        x = x + self.linear1(out) * gate_msa
        return x + self.linear2(self.norm2(x) * (1 + scale_mlp) + shift_mlp) * gate_mlp


# --- the model ---------------------------------------------------------------------------------------------

class HunyuanVideoFoley(torch.nn.Module):
    """The diffusion transformer of `config` (config_from_state_dict). forward(x, t, clip_feat, cond,
    sync_feat): x the audio latents [B, 128, L], t [B] in [0, 1000], clip_feat the SigLIP2 features
    [B, Lv, 768], cond the CLAP text features [B, Lt, 768], sync_feat the Synchformer features
    [B, 8 * segments, 768]; returns the velocity [B, 128, L]."""

    def __init__(self, config, operations=None):
        super().__init__()
        ops = _nn(operations)
        self.config = dict(config)
        hidden, heads = config["hidden_size"], config["num_heads"]
        self.audio_embedder = PatchEmbed1D(LATENT_CHANNELS, hidden, ops)
        self.visual_proj = SwiGLU(FEATURE_DIM, hidden, hidden, ops)
        self.cond_in = TwoLayer(FEATURE_DIM, hidden, ops)
        self.time_in = TimestepEmbedder(hidden, ops)
        self.sync_in = torch.nn.Sequential(ops.Linear(FEATURE_DIM, hidden), torch.nn.SiLU(),
                                           ConvMLP(hidden, hidden * 4, kernel_size=1, padding=0, ops=ops))
        self.sync_pos_emb = torch.nn.Parameter(torch.zeros((1, 1, 8, FEATURE_DIM)))
        self.triple_blocks = torch.nn.ModuleList(TripleStreamBlock(hidden, heads, ops)
                                                 for _ in range(config["depth_triple"]))
        self.single_blocks = torch.nn.ModuleList(SingleStreamBlock(hidden, heads, ops)
                                                 for _ in range(config["depth_single"]))
        self.final_layer = FinalLayer(hidden, LATENT_CHANNELS, ops)
        # the learned "no video" features the unconditional pass gets
        self.empty_clip_feat = torch.nn.Parameter(torch.zeros(1, FEATURE_DIM))
        self.empty_sync_feat = torch.nn.Parameter(torch.zeros(1, FEATURE_DIM))

    def empty_features(self, clip_length, sync_length, dtype):
        """The unconditional visual features [1, clip_length, 768] and [1, sync_length, 768]."""
        return (self.empty_clip_feat.to(dtype).expand(clip_length, -1)[None],
                self.empty_sync_feat.to(dtype).expand(sync_length, -1)[None])

    def _sync(self, sync_feat, length):
        """The sync features with their per-segment position embedding, projected and resampled
        (nearest-exact) to the audio's `length`: [B, length, hidden]."""
        batch, tokens, dim = sync_feat.shape
        if tokens % 8:
            raise ValueError(f"the sync features hold 8 tokens per Synchformer segment, got {tokens}.")
        sync = (sync_feat.view(batch, tokens // 8, 8, dim) + self.sync_pos_emb.to(sync_feat)).view(batch, tokens, dim)
        sync = self.sync_in(sync)
        return F.interpolate(sync.transpose(1, 2), size=length, mode="nearest-exact").transpose(1, 2)

    def forward(self, x, t, clip_feat, cond, sync_feat):
        length = x.shape[2]
        vec = self.time_in(t, x.dtype)
        sync = self._sync(sync_feat, length)
        cond = self.cond_in(cond)
        audio = self.audio_embedder(x)
        v_cond = self.visual_proj(clip_feat)

        device = x.device
        audio_table = rope(length, device)
        ropes = {"interleaved": rope(2 * length, device), "audio": audio_table,
                 "visual": rope(v_cond.shape[1], device), "text": rope(cond.shape[1], device)}
        audio = audio + sync  # the sync features join the audio at the first triple-stream block
        for block in self.triple_blocks:
            audio, v_cond = block(audio, cond, v_cond, vec, ropes)

        vec = sync + vec.unsqueeze(1)  # per-token modulation of the single-stream blocks
        for block in self.single_blocks:
            audio = block(audio, vec, audio_table)
        return self.final_layer(audio).transpose(1, 2)


# keys of the released files the port does not build: the final layer's discarded modulation
UNUSED_KEYS = ("final_layer.adaLN_modulation.",)
