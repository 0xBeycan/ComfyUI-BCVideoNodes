# Derived from OpenBMB/VoxCPM (2.0.3): src/voxcpm/modules/minicpm4/model.py (MiniCPMLongRoPE, apply_rotary_pos_emb,
# MiniCPMDecoderLayer), and QwenLM/Qwen3-TTS (0.1.1): qwen_tts/core/models/modeling_qwen3_tts.py
# (apply_multimodal_rotary_pos_emb, Qwen3TTSAttention), Apache-2.0.
# Modified: ported onto this pack's layers.
"""The Llama-family decoder the TTS engines' language models share (the Qwen3-TTS talker and code predictor,
VoxCPM2's MiniCPM4 base and residual LMs, its local encoder and DiT), on ComfyUI's layer operations.

`Decoder` is RMSNorm, grouped-query attention through torch's SDPA, SwiGLU, an optional per-head RMSNorm on queries
and keys (Qwen3), causal or bidirectional, an optional residual scale (MiniCPM4's muP scale_depth / sqrt(layers)).
Its parameter names are the released checkpoints' below their model's prefix (`talker.model.`, `base_lm.`, ...): a
checkpoint maps with a prefix rename. Its Linear layers come from the `operations` passed in (comfy.ops), so ComfyUI
casts, offloads and reads int8 ConvRot weights; its RMSNorm is its own (`RMSNorm`), to round as the upstreams do.

`Rope` holds one model's rotary tables for positions 0..capacity-1 in float32, computed once on the CPU (also when the
module is built on the meta device) and moved to the device of the positions asked for."""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .kv_cache import KVCache

ROPE_KINDS = ("default", "longrope", "interleaved_mrope")


class Rope:
    """`kind`:
    - default: theta^(-2i / head_dim), as transformers' Llama and Qwen3;
    - longrope: MiniCPM4's, as VoxCPM2 runs it (voxcpm/modules/minicpm4/model.py, MiniCPMLongRoPE._set_cos_sin_cache):
      the long factors when max_position_embeddings > original_max_position_embeddings (fixed by the config, not by
      the length of a line), else the short ones, angles = (position / factor) * theta^(-2i / head_dim), cos and sin
      scaled by sqrt(1 + ln(max / original) / ln(original)); params short_factor, long_factor,
      original_max_position_embeddings, max_position_embeddings (the names of MiniCPM4's config);
    - interleaved_mrope: the Qwen3-TTS talker's (qwen_tts/core/models/modeling_qwen3_tts.py,
      apply_multimodal_rotary_pos_emb with mrope_interleaved; transformers' Qwen3-VL recomposition_frequencies):
      default angles, and with [3, B, T] positions (temporal, height, width) frequency i takes the height stream
      when i % 3 == 1 and i < 3 * section[1], the width stream when i % 3 == 2 and i < 3 * section[2], the temporal
      one otherwise; param mrope_section. Positions whose three streams are equal (every Qwen3-TTS prompt: text and
      codec tokens only) give exactly the default tables, so 1-D positions are taken as such."""

    def __init__(self, kind: str, head_dim: int, theta: float, capacity: int, **params):
        if kind not in ROPE_KINDS:
            raise ValueError(f"RoPE kind must be one of {', '.join(ROPE_KINDS)}, not {kind!r}")
        self.kind = kind
        # on the CPU by name: a Rope made inside a meta-device build (weights.build) would else hold meta tables
        positions = torch.arange(capacity, dtype=torch.float32, device="cpu")
        inverse = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim))
        scale = 1.0
        self.streams = None
        if kind == "longrope":
            maximum, original = params["max_position_embeddings"], params["original_max_position_embeddings"]
            factors = torch.tensor(params["long_factor"] if maximum > original else params["short_factor"],
                                   dtype=torch.float32, device="cpu")
            angles = torch.outer(positions, 1.0 / factors) * inverse
            scale = math.sqrt(1 + math.log(maximum / original) / math.log(original))
        else:
            angles = torch.outer(positions, inverse)
        if kind == "interleaved_mrope":
            section = params["mrope_section"]
            if sum(section) != head_dim // 2:
                raise ValueError(f"mrope_section {section} must add up to head_dim / 2 = {head_dim // 2}")
            index = torch.arange(head_dim // 2, device="cpu")
            streams = torch.zeros(head_dim // 2, dtype=torch.long, device="cpu")
            streams[(index % 3 == 1) & (index < 3 * section[1])] = 1
            streams[(index % 3 == 2) & (index < 3 * section[2])] = 2
            self.streams = torch.cat((streams, streams))
        angles = torch.cat((angles, angles), dim=-1)
        self.cos, self.sin = angles.cos(), angles.sin()
        if scale != 1.0:
            self.cos, self.sin = self.cos * scale, self.sin * scale

    def at(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(cos, sin) [..., head_dim] float32 of the long positions `pos` (any shape; for interleaved_mrope
        [3, B, T] picks each frequency's stream)."""
        if self.cos.device != pos.device:
            self.cos, self.sin = self.cos.to(pos.device), self.sin.to(pos.device)
            if self.streams is not None:
                self.streams = self.streams.to(pos.device)
        cos, sin = self.cos[pos], self.sin[pos]
        if self.streams is not None and pos.dim() == 3:
            index = self.streams.expand(1, *cos.shape[1:])
            cos, sin = cos.gather(0, index)[0], sin.gather(0, index)[0]
        return cos, sin


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [..., T, head_dim] rotated by the (cos, sin) rows [T, head_dim] (rotate-half layout), computed in the
    tables' dtype and returned in x's."""
    h = x.to(cos.dtype)
    first, second = h.chunk(2, dim=-1)
    return (h * cos + torch.cat((-second, first), dim=-1) * sin).to(x.dtype)


class RMSNorm(torch.nn.Module):
    """x normalized in float32, rounded to x's dtype, then times the weight in that dtype: transformers'
    Qwen3RMSNorm / LlamaRMSNorm (qwen-tts' Qwen3TTSRMSNorm is the same) and MiniCPM4's rms_layernorm (VoxCPM2), which
    round alike. Not comfy.ops' RMSNorm: torch's fused rms_norm takes the weight before it rounds, one ulp off on
    about a quarter of bfloat16 values. The weight is cast to x's dtype and device, as ComfyUI casts."""

    def __init__(self, size, eps, dtype=None, device=None):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty(size, dtype=dtype, device=device))

    def forward(self, x):
        h = x.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight.to(dtype=x.dtype, device=x.device) * h.to(x.dtype)


@dataclass(frozen=True)
class LlamaConfig:
    """`head_dim` apart from hidden / heads (Qwen3, MiniCPM4's kv_channels); `rope` None: no positions (VoxCPM2's
    residual LM); `residual_scale` multiplies each block's output before its residual add."""
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    eps: float
    qk_norm: bool = False
    rope: Rope | None = None
    causal: bool = True
    residual_scale: float = 1.0


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
           is_causal: bool) -> torch.Tensor:
    """SDPA of q [B, heads, T, D] over k, v [B, kv_heads, S, D], query head h reading key/value head
    h // (heads / kv_heads)."""
    heads, kv_heads = q.shape[1], k.shape[1]
    if kv_heads != heads and q.shape[2] == 1:
        # one query: its heads become queries of their key/value head, so nothing is repeated (SDPA's GQA with a
        # mask falls back to the math kernel on CUDA, which repeats the whole cache every step)
        batch, _, _, dim = q.shape
        out = F.scaled_dot_product_attention(q.reshape(batch, kv_heads, heads // kv_heads, dim), k, v, attn_mask=mask)
        return out.reshape(batch, heads, 1, dim)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal, enable_gqa=kv_heads != heads)


class Attention(torch.nn.Module):
    def __init__(self, config: LlamaConfig, operations, dtype=None, device=None):
        super().__init__()
        self.config = config
        hidden, head_dim = config.hidden, config.head_dim
        self.q_proj = operations.Linear(hidden, config.heads * head_dim, bias=False, dtype=dtype, device=device)
        self.k_proj = operations.Linear(hidden, config.kv_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.v_proj = operations.Linear(hidden, config.kv_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.o_proj = operations.Linear(config.heads * head_dim, hidden, bias=False, dtype=dtype, device=device)
        if config.qk_norm:
            self.q_norm = RMSNorm(head_dim, config.eps, dtype=dtype, device=device)
            self.k_norm = RMSNorm(head_dim, config.eps, dtype=dtype, device=device)

    def forward(self, x, rope, mask, is_causal, cache, slot, pos):
        batch, tokens, _ = x.shape
        head_dim = self.config.head_dim
        q = self.q_proj(x).view(batch, tokens, -1, head_dim)
        k = self.k_proj(x).view(batch, tokens, -1, head_dim)
        if self.config.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        v = self.v_proj(x).view(batch, tokens, -1, head_dim).transpose(1, 2)
        if rope is not None:
            q, k = rotate(q, *rope), rotate(k, *rope)
        if cache is not None:
            k, v = cache.update(slot, k, v, pos)
        out = attend(q, k, v, mask, is_causal)
        return self.o_proj(out.transpose(1, 2).reshape(batch, tokens, -1))


class MLP(torch.nn.Module):
    def __init__(self, config: LlamaConfig, operations, dtype=None, device=None):
        super().__init__()
        self.gate_proj = operations.Linear(config.hidden, config.ffn, bias=False, dtype=dtype, device=device)
        self.up_proj = operations.Linear(config.hidden, config.ffn, bias=False, dtype=dtype, device=device)
        self.down_proj = operations.Linear(config.ffn, config.hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(torch.nn.Module):
    def __init__(self, config: LlamaConfig, operations, dtype=None, device=None):
        super().__init__()
        self.residual_scale = config.residual_scale
        self.self_attn = Attention(config, operations, dtype=dtype, device=device)
        self.mlp = MLP(config, operations, dtype=dtype, device=device)
        self.input_layernorm = RMSNorm(config.hidden, config.eps, dtype=dtype, device=device)
        self.post_attention_layernorm = RMSNorm(config.hidden, config.eps, dtype=dtype, device=device)

    def forward(self, x, rope, mask, is_causal, cache, slot, pos):
        out = self.self_attn(self.input_layernorm(x), rope, mask, is_causal, cache, slot, pos)
        x = x + (out if self.residual_scale == 1.0 else out * self.residual_scale)
        out = self.mlp(self.post_attention_layernorm(x))
        return x + (out if self.residual_scale == 1.0 else out * self.residual_scale)


class Decoder(torch.nn.Module):
    """`layers`, then the final RMSNorm `norm`; layer i uses cache slot i."""

    def __init__(self, config: LlamaConfig, operations, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.layers = torch.nn.ModuleList(Layer(config, operations, dtype=dtype, device=device)
                                          for _ in range(config.layers))
        self.norm = RMSNorm(config.hidden, config.eps, dtype=dtype, device=device)

    def forward(self, embeds: torch.Tensor, pos: int | torch.Tensor, cache: KVCache | None = None,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        """The hidden states [B, T, hidden] after the final norm of `embeds` [B, T, hidden] at positions
        pos..pos+T-1. With a `cache`, the keys and values go into it at those positions and the queries attend to
        everything it holds before them: an int `pos` attends to the valid prefix; a tensor `pos` (0-d long, as a
        CUDA-graph step holds it) attends to the whole capacity, masked, so every shape is fixed. `mask`: a boolean
        mask (True: attend) broadcastable to [B, 1, T, S], S the keys attended to (T without a cache, pos+T with an
        int pos, the capacity with a tensor pos), combined with the causal mask."""
        tokens = embeds.shape[1]
        device = embeds.device
        if isinstance(pos, torch.Tensor):
            positions = pos + torch.arange(tokens, device=device)
        else:
            positions = torch.arange(pos, pos + tokens, device=device)
        rope = None
        if self.config.rope is not None:
            cos, sin = self.config.rope.at(positions)
            rope = (cos.to(embeds.dtype), sin.to(embeds.dtype))
            if self.config.rope.kind == "longrope":
                # transformers rotates in the hidden states' dtype; MiniCPM4 in float32 (its apply_rotary_pos_emb)
                # with its cached tables, which VoxCPM2's model.to(dtype) has rounded to the model's dtype
                rope = (rope[0].float(), rope[1].float())
        attn_mask, is_causal = self.attention_mask(tokens, pos, positions, cache, mask)
        h = embeds
        for slot, layer in enumerate(self.layers):
            h = layer(h, rope, attn_mask, is_causal, cache, slot, pos)
        return self.norm(h)

    def attention_mask(self, tokens, pos, positions, cache, mask):
        """(attn_mask, is_causal) for SDPA: is_causal where the keys start with the queries and nothing else
        masks; else an explicit mask, or None when every key is visible."""
        causal = self.config.causal
        if cache is not None and isinstance(pos, torch.Tensor):
            keys = torch.arange(cache.capacity, device=positions.device)
            # [T, S]: SDPA's CPU kernel rejects a 1-D mask
            visible = keys <= positions[:, None] if causal else (keys <= positions[-1]).expand(tokens, -1)
            return (visible if mask is None else visible & mask), False
        start = pos if cache is not None else 0
        if not causal or (tokens == 1 and cache is not None):
            return mask, False
        if mask is None and start == 0:
            return None, tokens > 1
        visible = (torch.arange(start + tokens, device=positions.device)
                   <= (start + torch.arange(tokens, device=positions.device))[:, None])
        return (visible if mask is None else visible & mask), False
