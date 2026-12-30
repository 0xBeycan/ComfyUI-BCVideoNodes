# Derived from OpenBMB/VoxCPM (2.0.3): src/voxcpm/modules/locenc/local_encoder.py (VoxCPMLocEnc),
# src/voxcpm/modules/locdit/local_dit_v2.py (SinusoidalPosEmb, TimestepEmbedding, VoxCPMLocDiT),
# src/voxcpm/modules/locdit/unified_cfm.py (UnifiedCFM.forward), src/voxcpm/modules/layers/scalar_quantization_layer.py
# and src/voxcpm/model/voxcpm2.py (VoxCPM2Model.__init__, _inference), Apache-2.0.
# Modified: on the TTS core's decoder blocks and flow solve, inference only.
"""VoxCPM2's modules around its two language models: the local encoder (LocEnc: a latent patch to one embedding), the
local DiT (LocDiT v2: the velocity of a patch's flow, solved by the core's Euler with CFG-Zero*), and the layers between
them and the LMs: the scalar quantiser on the base LM's output (`fsq_layer`), the projections into the LM
(`enc_to_lm_proj`), into the DiT (`lm_to_dit_proj`, `res_to_dit_proj`) and into the residual LM
(`fusion_concat_proj`), and the stop head.

`Local`'s parameter names are model.safetensors' own (no prefix): it loads from the file's tensors other than
`base_lm.*` and `residual_lm.*`. Its Linear layers come from the `operations` passed in (comfy.ops). `minicpm4` gives
the LMs the same block configuration as these modules."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from ..common.tts import flow
from ..common.tts.blocks import Decoder, LlamaConfig, Rope

# rotary positions the local stacks read: LocEnc a patch and its token, LocDiT mu (2), t, cond and x patches
LOCAL_POSITIONS = 32


def minicpm4(lm: dict, capacity: int, causal: bool = True, rope: bool = True, **override) -> LlamaConfig:
    """The blocks of a MiniCPM4 stack VoxCPM2 builds from config.json's `lm_config` with the fields of `override`
    replaced (its names: hidden_size, intermediate_size, num_attention_heads, num_hidden_layers, kv_channels), as
    VoxCPM2Model.__init__ copies it for each stack: longrope over `capacity` positions (none without `rope`), the muP
    residual scale scale_depth / sqrt(layers) when use_mup."""
    c = {**lm, **override}
    heads, layers = c["num_attention_heads"], c["num_hidden_layers"]
    head_dim = c.get("kv_channels") or c["hidden_size"] // heads
    scaling = c["rope_scaling"]
    positions = Rope("longrope", head_dim, c["rope_theta"], capacity, short_factor=scaling["short_factor"],
                     long_factor=scaling["long_factor"],
                     original_max_position_embeddings=scaling["original_max_position_embeddings"],
                     max_position_embeddings=c["max_position_embeddings"]) if rope else None
    scale = c["scale_depth"] / math.sqrt(layers) if c.get("use_mup", True) else 1.0
    return LlamaConfig(c["hidden_size"], layers, heads, c["num_key_value_heads"], head_dim, c["intermediate_size"],
                       c["rms_norm_eps"], rope=positions, causal=causal, residual_scale=scale)


def local_stack(lm: dict, local: dict) -> LlamaConfig:
    """LocEnc's or LocDiT's blocks (config.json's encoder_config or dit_config): bidirectional, longrope."""
    return minicpm4(lm, LOCAL_POSITIONS, causal=False, hidden_size=local["hidden_dim"],
                    intermediate_size=local["ffn_dim"], num_attention_heads=local["num_heads"],
                    num_hidden_layers=local["num_layers"], kv_channels=local.get("kv_channels"))


class LocEnc(nn.Module):
    """A patch [.., P, D] -> the encoder's output at a learned token put before it [.., hidden]."""

    def __init__(self, config: LlamaConfig, feat_dim, operations, dtype=None, device=None):
        super().__init__()
        self.special_token = nn.Parameter(torch.empty(1, 1, 1, config.hidden, dtype=dtype, device=device))
        self.in_proj = operations.Linear(feat_dim, config.hidden, dtype=dtype, device=device)
        self.encoder = Decoder(config, operations, dtype=dtype, device=device)

    def forward(self, x):
        """x [B, T, P, D] -> [B, T, hidden]."""
        batch, frames, patch, _ = x.shape
        x = self.in_proj(x)
        token = self.special_token.to(device=x.device, dtype=x.dtype).expand(batch, frames, 1, -1)
        x = torch.cat((token, x), dim=2).reshape(batch * frames, patch + 1, -1)
        return self.encoder(x, 0)[:, 0].reshape(batch, frames, -1)


class TimeMLP(nn.Module):
    """linear_2(silu(linear_1(t))) (TimestepEmbedding)."""

    def __init__(self, hidden, operations, dtype=None, device=None):
        super().__init__()
        self.linear_1 = operations.Linear(hidden, hidden, dtype=dtype, device=device)
        self.linear_2 = operations.Linear(hidden, hidden, dtype=dtype, device=device)

    def forward(self, t):
        return self.linear_2(F.silu(self.linear_1(t)))


def sinusoid(t: torch.Tensor, dim: int) -> torch.Tensor:
    """SinusoidalPosEmb at scale 1000: [sin(1000 t f), cos(1000 t f)], f = 10000^(-i / (dim / 2 - 1)), computed in t's
    dtype (bfloat16 in VoxCPM2's solve, its frequency index too)."""
    half = dim // 2
    frequencies = torch.exp(torch.arange(half, dtype=t.dtype, device=t.device) * -(math.log(10000) / (half - 1)))
    angles = 1000 * t.unsqueeze(1) * frequencies.unsqueeze(0)
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class LocDiT(nn.Module):
    """The velocity of a patch x [N, D, P] at flow time t [N], given mu [N, k * hidden] (k tokens) and the previous
    patch cond [N, D, Pc]: the decoder reads [mu, time, cond, x] and the x positions come out (VoxCPMLocDiT v2)."""

    def __init__(self, config: LlamaConfig, feat_dim, operations, dtype=None, device=None):
        super().__init__()
        hidden = config.hidden
        self.in_proj = operations.Linear(feat_dim, hidden, dtype=dtype, device=device)
        self.cond_proj = operations.Linear(feat_dim, hidden, dtype=dtype, device=device)
        self.out_proj = operations.Linear(hidden, feat_dim, dtype=dtype, device=device)
        self.time_mlp = TimeMLP(hidden, operations, dtype=dtype, device=device)
        self.delta_time_mlp = TimeMLP(hidden, operations, dtype=dtype, device=device)
        self.decoder = Decoder(config, operations, dtype=dtype, device=device)

    def forward(self, x, mu, t, cond, dt):
        # contiguous where upstream makes them so: a matmul's summation order can follow the layout
        x = self.in_proj(x.transpose(1, 2).contiguous())
        cond = self.cond_proj(cond.transpose(1, 2).contiguous())
        hidden = x.shape[-1]
        time = self.time_mlp(sinusoid(t, hidden).to(x.dtype)) + self.delta_time_mlp(sinusoid(dt, hidden).to(x.dtype))
        mu = mu.view(x.shape[0], -1, hidden)
        h = self.decoder(torch.cat((mu, time.unsqueeze(1), cond, x), dim=1), 0)
        return self.out_proj(h[:, mu.shape[1] + 1 + cond.shape[1]:]).transpose(1, 2).contiguous()


class CFM(nn.Module):
    """UnifiedCFM's place in the file (`feat_decoder.`): its one module, the LocDiT `estimator`."""

    def __init__(self, estimator):
        super().__init__()
        self.estimator = estimator


class ScalarQuantizer(nn.Module):
    """out_proj(round(tanh(in_proj(h)) * scale) / scale) (ScalarQuantizationLayer at inference)."""

    def __init__(self, hidden, latent, scale, operations, dtype=None, device=None):
        super().__init__()
        self.scale = scale
        self.in_proj = operations.Linear(hidden, latent, dtype=dtype, device=device)
        self.out_proj = operations.Linear(latent, hidden, dtype=dtype, device=device)

    def forward(self, h):
        return self.out_proj(torch.round(torch.tanh(self.in_proj(h)) * self.scale) / self.scale)


class Local(nn.Module):
    """VoxCPM2's modules outside its LMs, built from config.json (`config`), as `_inference` runs them."""

    def __init__(self, config: dict, operations, dtype=None, device=None):
        super().__init__()
        lm, hidden, feat_dim = config["lm_config"], config["lm_config"]["hidden_size"], config["feat_dim"]
        self.patch_size, self.feat_dim = config["patch_size"], feat_dim
        encoder, dit = config["encoder_config"], config["dit_config"]
        kw = dict(dtype=dtype, device=device)
        self.feat_encoder = LocEnc(local_stack(lm, encoder), feat_dim, operations, **kw)
        self.feat_decoder = CFM(LocDiT(local_stack(lm, dit), feat_dim, operations, **kw))
        self.fsq_layer = ScalarQuantizer(hidden, config["scalar_quantization_latent_dim"],
                                         config["scalar_quantization_scale"], operations, **kw)
        self.enc_to_lm_proj = operations.Linear(encoder["hidden_dim"], hidden, **kw)
        self.lm_to_dit_proj = operations.Linear(hidden, dit["hidden_dim"], **kw)
        self.res_to_dit_proj = operations.Linear(hidden, dit["hidden_dim"], **kw)
        self.fusion_concat_proj = operations.Linear(2 * hidden, hidden, **kw)
        self.stop_proj = operations.Linear(hidden, hidden, **kw)
        self.stop_head = operations.Linear(hidden, 2, bias=False, **kw)

    def encode_patch(self, patches: torch.Tensor) -> torch.Tensor:
        """The LM input embeddings [B, T, hidden] of latent patches [B, T, P, D]."""
        return self.enc_to_lm_proj(self.feat_encoder(patches))

    def fuse(self, lm_hidden: torch.Tensor, embeds: torch.Tensor) -> torch.Tensor:
        """The residual LM's input: the quantised base-LM output beside the patch embedding (zeros at text)."""
        return self.fusion_concat_proj(torch.cat((lm_hidden, embeds), dim=-1))

    def condition(self, lm_hidden: torch.Tensor, residual_hidden: torch.Tensor) -> torch.Tensor:
        """The DiT's mu [B, 2 * dit hidden] from the base and residual LMs' last outputs."""
        return torch.cat((self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(residual_hidden)), dim=-1)

    def stop(self, lm_hidden: torch.Tensor) -> torch.Tensor:
        """Whether the line ends here [B] (bool): the stop head's class 1, ties going to 0 (argmax)."""
        return self.stop_head(F.silu(self.stop_proj(lm_hidden))).argmax(dim=-1) == 1

    def velocity(self, x, t, mu, cond):
        """The estimator flow.euler calls: LocDiT with dt 0 (VoxCPM2 runs without mean mode)."""
        return self.feat_decoder.estimator(x, mu, t, cond, torch.zeros_like(t))

    def noise(self, batch: int, device, dtype, generator: torch.Generator | None = None) -> torch.Tensor:
        """The noise a patch's flow starts from [batch, D, P], drawn from `generator` (torch's global one when None)."""
        return torch.randn((batch, self.feat_dim, self.patch_size), generator=generator, device=device, dtype=dtype)

    def solve(self, mu: torch.Tensor, cond: torch.Tensor, x: torch.Tensor, steps: int, cfg: float) -> torch.Tensor:
        """The patch [B, P, D] the flow takes the noise `x` [B, D, P] (not written to) to, given mu [B, 2 * dit hidden]
        and the previous patch `cond` [B, P, D]: t from 1 to 0 on the sway-sampled schedule (coefficient 1) computed
        in mu's dtype, `steps` Euler steps with CFG-Zero* at `cfg` against mu = 0 (UnifiedCFM.forward). Graph-safe:
        fixed shapes, nothing read on the host."""
        t_span = torch.linspace(1, 0, steps + 1, device=mu.device, dtype=mu.dtype)
        t_span = t_span + (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)
        cond = cond.transpose(1, 2).contiguous()
        x = flow.euler(self.velocity, x, t_span, (mu, cond), cfg=cfg, uncond=(torch.zeros_like(mu), cond),
                       zero_star=True)
        return x.transpose(1, 2)

    def diffuse(self, mu: torch.Tensor, cond: torch.Tensor, steps: int, cfg: float,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """The next patch [B, P, D] given mu [B, 2 * dit hidden] and the previous patch `cond` [B, P, D]: the noise drawn
        from `generator` in mu's dtype, then solved (UnifiedCFM.forward)."""
        return self.solve(mu, cond, self.noise(mu.shape[0], mu.device, mu.dtype, generator), steps, cfg)
