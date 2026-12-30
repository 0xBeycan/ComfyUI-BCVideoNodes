"""What Zyphra's ZONOS3-Mini runtime adds to a line, on a tiny random-weight model built here, on the CPU, against
Zyphra's own code copied below (Zyphra/ZONOS3-Mini 9d9dfaa, MIT: model/src/zonos3/reference/lm.py, reference/
accents.py, tts/sampler.py, tts/delay.py, speaker_cfg.py, reference/synth.py generate_rows / sample_row / steer_fn,
tts/steering.py released_delta / schedule_delta; the module sizes made parameters so a tiny model runs):

- the language model (lm.Zonos3LM) against reference/lm.py's Zonos3LM: hidden-space steering deltas on bank sources,
  a LoRA adapter (models/zonos3/adapter.py: linear factors on the attention, Gated DeltaNet, dense, MoE latent,
  router and head projections, router bias shifts, expert factors), the grown speech-edit vocabulary (span-end rows,
  marker rows) and the appended text rows: logits equal with every layer global attention in float32 (the core's
  attention standing in as Zyphra calls SDPA) on a one-row prompt and one-row steps, the shapes the reference runs
  (a prefill of several rows runs an expert's tokens together and the head on the last row alone, where the reference
  runs them one by one and on every row: matrix products of other shapes, which the GEMM kernel may sum in another
  order); the adapter's on a prompt of several rows within float32 rounding;
- the line (lm.Line through decode.generate) against generate_rows: steering with steer then hold and spans, controls
  CFG, the cold-start delay, an edit fill (the span-end id on the grown head, min_frames), min-p: the same rows.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_runtime.py
"""
import math
from dataclasses import dataclass, field
from typing import Any

import comfy.ops
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from names import Names, refs, seams

z3 = Names("zonos3_runtime", {
    **refs("models.zonos3.lm", "LMConfig", "Zonos3LM", "Speaker", "Line", "Steering", "release_state"),
    **refs("models.zonos3.adapter", "parse", "attach", "detach", "export_tensors", "GrownVocabulary", "fit_head"),
    **refs("models.zonos3.steering", "Controls", "Resolved"),
    **refs("models.zonos3.text", "SPAN_END", "EOA", "PAD", "TEXT_PAD"),
    **refs("models.common.tts.sampling", "Sampling"),
    **refs("models.common.tts.weights", "build"),
    **refs("models.common.tts.decode", "generate", "Limits"),
    **seams("models.common.tts.blocks", "attend"),
})

OPS = comfy.ops.disable_weight_init
N = 10


def generator(seed):
    return torch.Generator().manual_seed(seed)


# --- Zyphra's reference: model/src/zonos3/reference/lm.py (the module tree and forward), reference/accents.py ---

@dataclass(frozen=True)
class RefConfig:
    n_layers: int = 4
    dim: int = 32
    head_dim: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    gdn_heads: int = 2
    gdn_head_dim: int = 16
    gdn_kernel: int = 4
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    loss_softcap: float = 15.0
    gdn_period: int = 1
    ffn_hidden: int = 48
    moe_hidden: int = 24
    moe_routed_dim: int = 16
    n_experts: int = 6
    moe_topk: int = 2
    n_codebooks: int = 10
    codebook_size: int = 4096
    audio_pad_id: int = 4097
    span_end_id: int | None = None
    text_vocab: int = 8196
    text_extra_tokens: int = 0
    speaker_embedding_dim: int = 8
    condition_bucket_counts: tuple = (10, 10, 30)

    @property
    def audio_vocab(self):
        return self.codebook_size + 2 + (0 if self.span_end_id is None else 1)

    @property
    def text_rows(self):
        return self.text_vocab + 1 + self.text_extra_tokens

    @property
    def gdn_inner(self):
        return self.gdn_heads * self.gdn_head_dim

    def uses_gdn(self, layer):
        return (layer + 1) % self.gdn_period != 0


def _param(*shape):
    return nn.Parameter(torch.empty(*shape), requires_grad=False)


class _Weight(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.weight = _param(*shape)


def _linear(n_in, n_out, bias=False):
    return nn.Linear(n_in, n_out, bias=bias).requires_grad_(False)


class _GDN(nn.Module):
    def __init__(self, c):
        super().__init__()
        inner = c.gdn_inner
        self.in_proj = _linear(c.dim, 4 * inner + 2 * c.gdn_heads)
        self.conv = _Weight(3 * inner, 1, c.gdn_kernel)
        self.out_weight = _param(c.gdn_head_dim)
        self.A_log = _param(c.gdn_heads)
        self.dt_bias = _param(c.gdn_heads)
        self.wo = _linear(inner, c.dim)


class _Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.wq = _linear(c.dim, c.n_heads * c.head_dim)
        self.wkv = _Weight(2, c.n_kv_heads * c.head_dim, c.dim)
        self.wo = _linear(c.n_heads * c.head_dim, c.dim)
        self.temp = _param(1, c.n_heads, 1)
        self.gater = _linear(c.dim, c.n_heads)


class _Dense(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w_in = _Weight(2, c.ffn_hidden, c.dim)
        self.w_out = _linear(c.ffn_hidden, c.dim)


class _Experts(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_up_proj = _param(c.n_experts, 2 * c.moe_hidden, c.moe_routed_dim)
        self.down_proj = _param(c.n_experts, c.moe_routed_dim, c.moe_hidden)


class _Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.router_linear = _linear(c.dim, c.n_experts)
        self.rmsnorm_eda = _Weight(c.dim)
        self.balancing_biases = _param(c.n_experts)


class _MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.experts = _Experts(c)
        self.latent_down = _linear(c.dim, c.moe_routed_dim)
        self.latent_up = _linear(c.moe_routed_dim, c.dim)
        self.router = _Router(c)


class _Layer(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.attention_norm = _Weight(c.dim)
        self.ffn_norm = _Weight(c.dim)
        self.attention = _GDN(c) if c.uses_gdn(layer) else _Attention(c)
        self.feed_forward = _Dense(c) if layer == 0 else _MoE(c)


class _MultiEmbedder(nn.Module):
    def __init__(self, c):
        super().__init__()
        rows = [c.audio_vocab] * c.n_codebooks + [c.text_rows]
        self.embedders = nn.ModuleList(nn.Embedding(n, c.dim).requires_grad_(False) for n in rows)


@dataclass
class LMCache:
    position: int = 0
    kv: dict = field(default_factory=dict)
    gdn_state: dict = field(default_factory=dict)
    conv_state: dict = field(default_factory=dict)


def full_attnres_route(sources, query, eps):
    bank = torch.stack(sources)
    keys = F.rms_norm(bank, (bank.shape[-1],), eps=eps)
    scores = (keys * query).sum(-1, dtype=torch.float32)
    weights = scores.softmax(0).to(bank.dtype)
    return (bank * weights.unsqueeze(-1)).sum(0)


def rope_interleaved(x, positions, theta):
    hd = x.shape[-1]
    frequencies = theta ** (-torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd)
    angles = positions.float()[:, None] * frequencies[None, :]
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
    pairs = x.float().reshape(*x.shape[:-1], hd // 2, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


class RefLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.multi_embedder = _MultiEmbedder(c)
        self.layers = nn.ModuleList(_Layer(c, layer) for layer in range(c.n_layers))
        self.out_norm = _Weight(c.dim)
        self.multi_output = _linear(c.dim, c.n_codebooks * c.audio_vocab)
        self.block_attnres_queries = _param(2 * c.n_layers + 1, c.dim)
        self.speaker_projection = _linear(c.speaker_embedding_dim, c.dim, bias=True)
        self.condition_embeddings = nn.ModuleList(
            nn.Embedding(n + 1, c.dim).requires_grad_(False) for n in c.condition_bucket_counts)
        self._accents = None

    @property
    def dtype(self):
        return self.multi_output.weight.dtype

    @property
    def device(self):
        return self.multi_output.weight.device

    def grow(self, grown):
        c = self.config
        from dataclasses import replace
        new = replace(c, span_end_id=int(grown.span_end_id), text_extra_tokens=int(grown.text_extra_tokens))
        embedders: Any = self.multi_embedder.embedders
        for i in range(c.n_codebooks + 1):
            key = f"multi_embedder.embedders.{i}.weight"
            extra = grown.rows[key].to(embedders[i].weight)
            embedders[i].weight = nn.Parameter(torch.cat((embedders[i].weight, extra)), requires_grad=False)
        head = self.multi_output.weight
        extra = grown.rows["multi_output.weight"].to(head)
        blocks = head.view(c.n_codebooks, c.audio_vocab, c.dim)
        self.multi_output.weight = nn.Parameter(torch.cat((blocks, extra[:, None]), 1).reshape(-1, c.dim),
                                                requires_grad=False)
        self.config = new
        return self

    def append_text_rows(self, rows):
        from dataclasses import replace
        c = self.config
        table = self.multi_embedder.embedders[c.n_codebooks]
        table.weight = nn.Parameter(torch.cat((table.weight, rows.to(table.weight))).contiguous(),
                                    requires_grad=False)
        self.config = replace(c, text_extra_tokens=c.text_extra_tokens + rows.shape[0])
        return self

    def _rms(self, x, weight=None, eps=None):
        return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=self.config.norm_eps if eps is None else eps)

    def _lin(self, module, x, weight, bias=None):
        y = F.linear(x, weight, bias)
        return y if self._accents is None else self._accents.linear(module, x, y)

    def _global_attention(self, x, layer, cache):
        c, a, p = self.config, self.layers[layer].attention, f"layers.{layer}.attention."
        n, nh, nkv, hd = len(x), c.n_heads, c.n_kv_heads, c.head_dim
        gate = self._lin(p + "gater", x, a.gater.weight).sigmoid()
        q = self._lin(p + "wq", x, a.wq.weight).view(n, nh, hd)
        kv = self._lin(p + "wkv", x, a.wkv.weight.reshape(2 * nkv * hd, c.dim))
        k, v = kv[:, : nkv * hd].reshape(n, nkv, hd), kv[:, nkv * hd:].reshape(n, nkv, hd)
        q = self._rms(q, eps=1e-6) * a.temp.abs().view(1, nh, 1)
        k = self._rms(k, eps=1e-6)
        positions = torch.arange(cache.position, cache.position + n, device=x.device)
        q = rope_interleaved(q, positions, c.rope_theta)
        k = rope_interleaved(k, positions, c.rope_theta)
        old_k, old_v = cache.kv.get(layer, (k[:0], v[:0]))
        k, v = torch.cat((old_k, k), 0), torch.cat((old_v, v), 0)
        cache.kv[layer] = (k, v)
        rep = nh // nkv
        key = k.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        value = v.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        mask = torch.arange(len(k), device=x.device)[None, :] <= positions[:, None]
        out = F.scaled_dot_product_attention(q.transpose(0, 1), key, value, attn_mask=mask,
                                             scale=hd ** -0.5).transpose(0, 1)
        return self._lin(p + "wo", (out * gate.unsqueeze(-1)).reshape(n, nh * hd), a.wo.weight)

    def _gdn(self, x, layer, cache):
        c, a, p = self.config, self.layers[layer].attention, f"layers.{layer}.attention."
        heads, hd, kernel = c.gdn_heads, c.gdn_head_dim, c.gdn_kernel
        inner = heads * hd
        channels = 3 * inner
        projection = self._lin(p + "in_proj", x, a.in_proj.weight)
        qkv, z, aa, b = projection.split((3 * inner, inner, heads, heads), -1)
        history = cache.conv_state.get(layer, torch.zeros(channels, kernel - 1, dtype=x.dtype, device=x.device))
        sequence = torch.cat((history, qkv.T), -1)
        conv = F.conv1d(sequence.unsqueeze(0), a.conv.weight, groups=channels)
        conv = F.silu(conv.squeeze(0).T)
        cache.conv_state[layer] = sequence[:, -(kernel - 1):].clone()
        q, k, v = [part.reshape(len(x), heads, hd).float() for part in conv.split(inner, -1)]
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        decay = torch.exp(-a.A_log.float().exp() * F.softplus(aa.float() + a.dt_bias.float()))
        beta = b.float().sigmoid()
        state = cache.gdn_state.get(layer, torch.zeros(heads, hd, hd, dtype=torch.float32, device=x.device))
        outputs = []
        for token in range(len(x)):
            state = state * decay[token, :, None, None]
            prediction = (state * k[token, :, None, :]).sum(-1)
            delta = beta[token, :, None] * (v[token] - prediction)
            state = state + delta[:, :, None] * k[token, :, None, :]
            outputs.append((state * (q[token] * hd ** -0.5)[:, None, :]).sum(-1))
        cache.gdn_state[layer] = state
        recurrent = torch.stack(outputs).to(x.dtype)
        normalized = self._rms(recurrent, a.out_weight, eps=1e-5)
        gated = (normalized.float() * F.silu(z.reshape(len(x), heads, hd).float())).to(x.dtype).reshape(len(x), inner)
        return self._lin(p + "wo", gated, a.wo.weight)

    def _feed_forward(self, x, layer):
        f, p = self.layers[layer].feed_forward, f"layers.{layer}.feed_forward."
        if layer == 0:
            hidden = self.config.ffn_hidden
            flat = self._lin(p + "w_in", x, f.w_in.weight.reshape(2 * hidden, -1))
            return self._lin(p + "w_out", flat[:, :hidden] * F.silu(flat[:, hidden:]), f.w_out.weight)
        router_input = self._rms(x, f.router.rmsnorm_eda.weight)
        logits = self._lin(p + "router.router_linear", router_input, f.router.router_linear.weight)
        bias = f.router.balancing_biases.float()
        if self._accents is not None:
            bias = self._accents.router_bias(p + "router", bias)
        choices = torch.topk(logits.float() - bias, self.config.moe_topk, -1).indices
        weights = logits.float().gather(-1, choices).softmax(-1)
        latent = self._lin(p + "latent_down", x, f.latent_down.weight)
        gate_up_proj, w2 = f.experts.gate_up_proj, f.experts.down_proj
        half = gate_up_proj.shape[1] // 2
        experts = p + "experts"
        output = torch.zeros_like(latent)
        for token in range(len(x)):
            for rank in range(self.config.moe_topk):
                expert = int(choices[token, rank])
                gate_up = F.linear(latent[token], gate_up_proj[expert])
                gate, up = gate_up[:half], gate_up[half:]
                if self._accents is not None:
                    shift = self._accents.expert_shift(experts, "w13", expert, latent[token])
                    if shift is not None:
                        gate, up = gate + shift[0::2], up + shift[1::2]
                hidden = F.silu(gate) * up
                expert_out = F.linear(hidden, w2[expert])
                if self._accents is not None:
                    shift = self._accents.expert_shift(experts, "w2", expert, hidden)
                    if shift is not None:
                        expert_out = expert_out + shift
                output[token] += (expert_out.float() * weights[token, rank]).to(x.dtype)
        return self._lin(p + "latent_up", output, f.latent_up.weight)

    def _replace_rows(self, x, lo, speaker_rows, condition_rows):
        hi = lo + len(x)
        if not speaker_rows and not condition_rows:
            return x
        x = x.clone()
        for row, vec in (speaker_rows or {}).items():
            if lo <= row < hi:
                w = self.speaker_projection
                projected = F.linear(vec.to(x.device, w.weight.dtype).reshape(-1), w.weight, w.bias)
                x[row - lo] = projected.to(x.dtype)
        for table, row in enumerate(sorted(condition_rows or {})):
            if lo <= row < hi:
                x[row - lo] = self.condition_embeddings[table].weight[int(condition_rows[row])]  # ty: ignore[not-subscriptable]
        return x

    @torch.no_grad()
    def forward(self, ids, cache, *, speaker_rows=None, condition_rows=None, hidden_deltas=None, accents=None):
        c = self.config
        ids = ids.to(self.device, torch.long)
        lo = cache.position
        self._accents = accents
        try:
            embedders: Any = self.multi_embedder.embedders
            x = sum(F.embedding(ids[:, cb], embedders[cb].weight) for cb in range(c.n_codebooks + 1))
            x = self._replace_rows(x, lo, speaker_rows, condition_rows)
            x = self._rms(x)

            def source(index, tensor):
                delta = (hidden_deltas or {}).get(index)
                return tensor if delta is None else tensor + delta.to(tensor.device, tensor.dtype)

            sources = [source(0, x)]
            queries = self.block_attnres_queries
            for layer in range(c.n_layers):
                block: Any = self.layers[layer]
                mixed = full_attnres_route(sources, queries[2 * layer], c.norm_eps)
                attn_in = self._rms(mixed, block.attention_norm.weight)
                if c.uses_gdn(layer):
                    attention = self._gdn(attn_in, layer, cache)
                else:
                    attention = self._global_attention(attn_in, layer, cache)
                sources.append(source(2 * layer + 1, attention))
                mixed = full_attnres_route(sources, queries[2 * layer + 1], c.norm_eps)
                ffn_in = self._rms(mixed, block.ffn_norm.weight)
                x = self._feed_forward(ffn_in, layer)
                sources.append(source(2 * layer + 2, x))
            mixed = full_attnres_route(sources, queries[-1], c.norm_eps)
            normalized = self._rms(mixed, self.out_norm.weight)
            logits = self._lin("multi_output", normalized, self.multi_output.weight).view(
                len(ids), c.n_codebooks, c.audio_vocab)
            logits = c.loss_softcap * torch.tanh(logits / c.loss_softcap)
            cache.position = lo + len(ids)
            return logits
        finally:
            self._accents = None


class AccentState:
    """reference/accents.py AccentState's application (for_model's checks left out; the factors as attach places
    them: down [K, in], up [K, out], the head's fitted to the grown head)."""

    def __init__(self, linear, experts, router_bias, strength):
        self.linear_factors, self.experts, self.router_bias_shift, self.strength = linear, experts, router_bias, strength

    def linear(self, module, x, y):
        factors = self.linear_factors.get(module)
        if factors is None:
            return y
        down, up = factors
        return y + ((x @ down.T) * self.strength) @ up

    def router_bias(self, module, bias):
        shift = self.router_bias_shift.get(module)
        return bias if shift is None else bias + self.strength * shift

    def expert_shift(self, module, weight, expert, row):
        factors = self.experts.get(module, {}).get(weight)
        if factors is None:
            return None
        up, down = factors
        return self.strength * (up[expert] @ (down[expert] @ row))


# --- Zyphra's sampler and generation loop: tts/sampler.py sample_tts (the debug logging left out),
# reference/synth.py sample_row / generate_rows (no probe), speaker_cfg.guided_logits, tts/delay.py ---

def apply_top_p(probs, p):
    if p <= 0.0 or p >= 1.0:
        return probs
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    mask = probs_sum - probs_sort > p
    probs_sort = probs_sort.masked_fill(mask, 0.0)
    probs = probs.scatter(-1, probs_idx, probs_sort)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def apply_min_p(probs, min_p):
    if min_p <= 0.0:
        return probs
    top_probs, _ = probs.max(dim=-1, keepdim=True)
    probs = probs.masked_fill(probs < (min_p * top_probs), 0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def apply_repetition_penalty(logits, repetition_token_ids, repetition_penalties):
    if repetition_token_ids is None or repetition_penalties is None or repetition_token_ids.numel() == 0:
        return logits
    B, C, V = logits.shape
    safe_token_ids = repetition_token_ids.clamp(min=0, max=V - 1).long()
    valid = (repetition_token_ids >= 0) & (repetition_token_ids < V)
    counts = torch.zeros((B, C, V), dtype=torch.int32, device=logits.device)
    counts.scatter_add_(-1, safe_token_ids, valid.to(torch.int32))
    penalties = repetition_penalties.view(B, 1, 1).clamp(min=1.0)
    adjusted = torch.where(logits > 0, logits / penalties, logits * penalties)
    return torch.where(counts > 0, adjusted, logits)


def sample_tts(logits, temperatures, top_ks, top_ps, min_ps, *, codebook_size, audio_pad_id, stop_token_ids,
               generators, repetition_token_ids=None, repetition_penalties=None, stop_blocked=None, stop_bias=None):
    B, C, V = logits.shape
    host_stop_ids = stop_token_ids.tolist()
    token_ids = torch.arange(V).view(1, 1, V)
    stop_ids = stop_token_ids.to(token_ids.dtype).view(B, 1, 1)
    invalid = (token_ids == audio_pad_id) | ((token_ids >= codebook_size) & (token_ids != stop_ids))
    if stop_blocked is not None:
        invalid = invalid | ((token_ids == stop_ids) & stop_blocked.view(B, C, 1))
    logits = logits.masked_fill(invalid, float("-inf"))
    if stop_bias is not None:
        logits = logits + (token_ids == stop_ids) * stop_bias.to(logits.dtype).view(B, 1, 1)
    logits = apply_repetition_penalty(logits, repetition_token_ids, repetition_penalties)
    temp = temperatures.view(B, 1, 1).clamp(min=1e-8)
    logits = logits / temp
    logits_flat = logits.view(B * C, V)
    top_k = int(top_ks.min().item())
    if 0 < top_k < V:
        values, _ = torch.topk(logits_flat, top_k, dim=-1)
        logits_flat = logits_flat.masked_fill(logits_flat < values[..., -1].unsqueeze(-1), float("-inf"))
    probs = F.softmax(logits_flat, dim=-1)
    top_p = float(top_ps.max().item())
    if 0.0 < top_p < 1.0:
        probs = apply_top_p(probs, top_p)
    min_p = float(min_ps.max().item())
    if min_p > 0.0:
        probs = apply_min_p(probs, min_p)
    invalid_rows = probs.sum(dim=-1) <= 0
    greedy = logits_flat.argmax(dim=-1)
    fallback = torch.zeros_like(probs)
    fallback.scatter_(-1, greedy.unsqueeze(-1), 1.0)
    probs = torch.where(invalid_rows.unsqueeze(-1), fallback, probs)
    widths = [max(int(stop), audio_pad_id) + 1 for stop in host_stop_ids]
    next_ids = torch.multinomial(probs[:, :widths[0]].contiguous(), num_samples=1, generator=generators[0]).view(B, C)
    return torch.cat((next_ids.to(torch.int32), torch.full((B, 1), 8196, dtype=torch.int32)), dim=1)


@dataclass
class Sampling:
    temperature: float = 0.75
    topk: int = 80
    top_p: float = 0.69
    min_p: float = 0.0
    repetition_window: int = 96
    repetition_penalty: float = 2.4
    repetition_codebooks: int = 6
    min_frames: int = 0


def sample_row(logits, sampling, history, total_generated, stop_id, generator, stop_bias=0.0):
    n_cb = N
    active = min(sampling.repetition_window, total_generated) if (
        sampling.repetition_window > 0 and sampling.repetition_penalty > 1.0) else 0
    repetition_ids = repetition_penalties = None
    if active > 0:
        recent = history[len(history) - active:, :n_cb].to(torch.int64).transpose(0, 1)
        valid = (recent >= 0) & (recent < 4096)
        valid[sampling.repetition_codebooks:] = False
        repetition_ids = torch.where(valid, recent, torch.full_like(recent, -1)).unsqueeze(0)
        repetition_penalties = torch.tensor([sampling.repetition_penalty], dtype=torch.float32)
    stop_blocked = None
    if sampling.min_frames > 0:
        stop_blocked = torch.tensor([[total_generated < sampling.min_frames + cb for cb in range(n_cb)]])
    return sample_tts(logits.float().unsqueeze(0), torch.tensor([max(sampling.temperature, 1e-6)]),
                      torch.tensor([sampling.topk], dtype=torch.int32), torch.tensor([sampling.top_p]),
                      torch.tensor([sampling.min_p]), codebook_size=4096, audio_pad_id=4097,
                      stop_token_ids=torch.tensor([stop_id]), repetition_token_ids=repetition_ids,
                      repetition_penalties=repetition_penalties, generators=[generator], stop_blocked=stop_blocked,
                      stop_bias=torch.tensor([stop_bias], dtype=torch.float32) if stop_bias else None)[0]


def guided_logits(conditional, unconditional, scale):
    if scale == 1.0:
        return conditional.float()
    return unconditional.float() + scale * (conditional.float() - unconditional.float())


def apply_cold_start_delay(row, total_generated, *, has_audio_prefix):
    if not has_audio_prefix and total_generated < N - 1:
        row[total_generated + 1:N] = 4097


@dataclass
class Branch:
    input_ids: torch.Tensor
    speaker_embedding: torch.Tensor | None = None
    speaker_row: int = -1
    condition_values: list | None = None
    condition_token_start: int = -1
    steered: bool = True


def generate_rows(lm, cond, *, sampling, seed, max_tokens, stop_id, twin=None, cfg_scale=1.0, accents=None,
                  steer=None):
    generator = torch.Generator().manual_seed(int(seed))
    prompt = cond.input_ids.to(torch.int32)
    has_audio_prefix = bool((prompt[-1, :N] != 4097).any())
    branches = [(cond, LMCache())] + ([] if twin is None else [(twin, LMCache())])

    def forward(branch, cache, ids, frame):
        hidden = None
        if frame is not None and branch.steered and steer is not None:
            hidden = steer(frame)
        speaker = None if branch.speaker_embedding is None else {branch.speaker_row: branch.speaker_embedding}
        conditions = None if branch.condition_values is None else {
            branch.condition_token_start + i: int(v) for i, v in enumerate(branch.condition_values)}
        return lm(ids, cache, speaker_rows=speaker, condition_rows=conditions, hidden_deltas=hidden, accents=accents)

    outs = [forward(b, cache, b.input_ids, None) for b, cache in branches]
    rows, history = [], prompt[:, :N].clone()
    eos_frame, countdown, remain = -1, -1, max_tokens
    while True:
        logits = outs[0][-1].float()
        if twin is not None:
            logits = guided_logits(logits, outs[1][-1].float(), cfg_scale)
        total = len(rows)
        token = sample_row(logits, sampling, history, total, stop_id, generator)
        apply_cold_start_delay(token, total, has_audio_prefix=has_audio_prefix)
        rows.append(token)
        history = torch.cat((history, token[None, :N]), dim=0)
        remain -= 1
        finished = remain <= 0
        if eos_frame < 0:
            cols = [i for i, tok in enumerate(token[:N].tolist()) if tok == stop_id]
            if cols:
                eos_frame = max(0, total - max(cols))
                countdown = N + 1
        if countdown > 0:
            countdown -= 1
            if countdown == 0:
                finished = True
        if finished:
            return rows, (eos_frame if eos_frame >= 0 else None)
        frame = len(rows)
        outs = [forward(b, cache, token[None], frame) for b, cache in branches]


# tts/steering.py
def release_weight(frame, onset, ramp, hold):
    if frame < onset:
        return 1.0
    if frame >= onset + ramp:
        return float(hold)
    return 1.0 + (float(hold) - 1.0) * (frame - onset) / ramp


def released_delta(base, release_delta, release, frame):
    if release_delta is None:
        return base
    w = release_weight(frame, *release)
    released = release_delta if w == 1.0 else w * release_delta
    return released if base is None else base + released


def schedule_delta(schedule, frame):
    if schedule is None:
        return None
    start, end, ramp = schedule[:, 0], schedule[:, 1], schedule[:, 2].clamp_min(1.0)
    f = float(frame)
    w = torch.minimum((f - (start - ramp)) / ramp, ((end + ramp) - f) / ramp).clamp(0.0, 1.0)
    if not bool((w > 0).any()):
        return None
    return (w[:, None] * schedule[:, 3:]).sum(0)


def steer_fn(sources, hidden, release_delta, release, schedule):
    def steer(frame):
        base = released_delta(hidden, release_delta, release, frame)
        span = schedule_delta(schedule, frame)
        delta = base if span is None else (span if base is None else base + span)
        if delta is None:
            return None
        per_source = delta.reshape(len(sources), -1)
        return {source: per_source[j] for j, source in enumerate(sources)}
    return steer


# --- the tiny pair ---------------------------------------------------------------------------------------------------

def reference_lm(c, seed=0, dtype=torch.float32, eoa=4.0):
    """Zyphra's reference LM at the tiny size, random (the head's EOA row of codebook 0 larger, the other codebooks'
    zero, so a line ends within a few dozen rows)."""
    model = RefLM(c).eval()
    g = generator(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1 or name.endswith("temp"):
                p.copy_((torch.randn(p.shape, generator=g) * 0.1 + (0.0 if "bias" in name or "A_log" in name
                                                                    else 1.0)).view(p.shape))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
        head = model.multi_output.weight.view(N, c.audio_vocab, -1)
        head[0, 4096] *= eoa
        head[1:, 4096] = 0
    model = model.to(dtype)
    for name, p in model.named_parameters():
        if name.endswith("balancing_biases"):
            p.data = p.data.float()
    return model


def our_config(c):
    return z3.LMConfig(dim=c.dim, layers=c.n_layers, gdn_period=c.gdn_period, heads=c.n_heads, kv_heads=c.n_kv_heads,
                       head_dim=c.head_dim, gdn_heads=c.gdn_heads, gdn_head_dim=c.gdn_head_dim,
                       gdn_kernel=c.gdn_kernel, ffn=c.ffn_hidden, experts=c.n_experts, topk=c.moe_topk,
                       moe_hidden=c.moe_hidden, moe_dim=c.moe_routed_dim, conditions=tuple(c.condition_bucket_counts),
                       speaker_dim=c.speaker_embedding_dim)


def ours_from(reference, c, extra_text=0):
    """Our Zonos3LM holding the reference's tensors (release_state), with the room extend() makes."""
    state = {f"lm.{k}": v for k, v in reference.state_dict().items()}
    config = our_config(c)
    model = z3.build(lambda: z3.Zonos3LM(config, OPS), z3.release_state(state, config)).eval()
    model.extend(3, torch.zeros(extra_text, c.dim) if extra_text else None)
    return model


def reference_attend(q, k, v, mask, is_causal):
    """The core's attend as Zyphra calls SDPA: the visible keys, each key/value head repeated, the explicit scale."""
    rep = q.shape[1] // k.shape[1]
    visible = int(mask.sum(-1).max())
    key, value = (t[0, :, :visible].repeat_interleave(rep, 0) for t in (k, v))
    out = F.scaled_dot_product_attention(q[0], key, value, attn_mask=mask[..., :visible], scale=q.shape[-1] ** -0.5)
    return out[None]


@pytest.fixture
def zyphra_attention(monkeypatch):
    monkeypatch.setattr(z3, "attend", reference_attend)


def rows_of(seed, count, text_ids=(2, 40, 900, 8000, 3)):
    """A prompt [speaker row][3 condition rows][text][silence-like audio rows]: rows [count + ..., 11] long."""
    g = generator(seed)
    head = torch.full((4, N + 1), 4097, dtype=torch.long)
    head[:, N] = 8196
    text = torch.full((len(text_ids), N + 1), 4097, dtype=torch.long)
    text[:, N] = torch.tensor(text_ids)
    audio = torch.randint(0, 4096, (count, N + 1), generator=g)
    audio[:, N] = 8196
    return torch.cat((head, text, audio))


def ours_logits(model, rows, embedding, steps, steer=None, grown=False, conditions=True):
    """Our model's logits of `rows` prefilled, then `steps` rows [k, 11] one by one (steer: (sources, deltas per step
    [k, S, dim]) on the steps)."""
    speaker = z3.Speaker(model, torch.device("cpu"), 256)
    for cache in (*speaker.kv, speaker.gdn):
        cache.reset()
    embeds = model.embed(rows, embedding, (1, (10, 10, 30)) if conditions else None)
    out = [model(embeds, [0], speaker.kv[:1], speaker.gdn, slice(0, 1), grown=grown)[0]]
    pos = len(rows)
    for i, row in enumerate(steps):
        steering = None
        if steer is not None:
            buffer = speaker.delta(steer[0])
            buffer[:1].copy_(steer[1][i][None])
            steering = (steer[0], buffer, 1)
        e = model.embed(row[None], None, None)
        out.append(model(e, [torch.tensor([pos])], speaker.kv[:1], speaker.gdn, slice(0, 1), steering, grown)[0])
        pos += 1
    return torch.stack(out)


def reference_logits(ref, rows, embedding, steps, deltas=None, accents=None, conditions=True):
    cache = LMCache()
    rows_of_conditions = {1 + i: v for i, v in enumerate((10, 10, 30))} if conditions else None
    speaker = None if embedding is None else {0: embedding}
    out = [ref(rows, cache, speaker_rows=speaker, condition_rows=rows_of_conditions, accents=accents)[-1]]
    for i, row in enumerate(steps):
        hidden = None if deltas is None else deltas(i)
        out.append(ref(row[None], cache, hidden_deltas=hidden, accents=accents)[-1])
    return torch.stack(out)


# --- the language model ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_steering_deltas_on_bank_sources_are_zyphras_hidden_deltas(zyphra_attention, dtype):
    c = RefConfig(gdn_period=1)
    ref = reference_lm(c, dtype=dtype)
    ours = ours_from(ref, c)
    rows, steps = rows_of(1, 1)[-1:], rows_of(3, 4)[-4:]  # a one-row prompt, then one-row steps (the docstring)
    sources = (0, 3, 6)  # the embedding, layer 1's attention output, layer 2's feed-forward output
    deltas = torch.randn(4, len(sources), c.dim, generator=generator(4)) * 0.3
    got = ours_logits(ours, rows, None, steps, (sources, deltas.to(dtype)), conditions=False)
    want = reference_logits(ref, rows, None, steps, lambda i: {s: deltas[i, j] for j, s in enumerate(sources)},
                            conditions=False)
    assert torch.equal(got, want)
    # the deltas move the logits
    assert not torch.equal(got, ours_logits(ours, rows, None, steps, conditions=False))


def adapter_export(c, seed=7, grown=None, rank=3):
    """A `zonos-accent-lora` export (the release .pt's dict) for the tiny reference: factors on every TARGET module
    of the model's layers (Zyphra names: a GDN layer's fused in_proj and wo), the router bias shifts, expert factors,
    and `grown` rows for a /3 adapter."""
    g = generator(seed)
    ref = reference_lm(c)
    factors, exact = {}, {}
    for name, p in ref.named_parameters():
        module = name.removesuffix(".weight")
        if not name.endswith(".weight") or "embedder" in name or "norm" in name or name.startswith(
                ("speaker", "condition")) or ".conv." in name or "rmsnorm" in name:
            continue
        if not module.endswith(("wq", "wkv", "wo", "gater", "in_proj", "w_in", "w_out", "latent_down", "latent_up",
                                "router_linear", "multi_output")):
            continue
        shape = tuple(p.shape)
        out, inn = math.prod(shape[:-1]), shape[-1]
        if module == "multi_output" and grown is not None:
            out = N * 4098  # trained before the vocabulary grew
            shape = (out, inn)
        factors[name] = {"down": torch.randn(rank, inn, generator=g) * 0.2,
                         "up": torch.randn(out, rank, generator=g) * 0.2, "shape": list(shape)}
    for layer in range(1, c.n_layers):
        exact[f"layers.{layer}.feed_forward.router.balancing_biases"] = torch.randn(c.n_experts, generator=g) * 0.3
        e, r = c.n_experts, 2
        factors[f"layers.{layer}.feed_forward.experts.w13"] = {
            "up": torch.randn(e, 2 * c.moe_hidden, r, generator=g) * 0.2,
            "down": torch.randn(e, r, c.moe_routed_dim, generator=g) * 0.2,
            "shape": [e, 2 * c.moe_hidden, c.moe_routed_dim], "experts": e}
        factors[f"layers.{layer}.feed_forward.experts.w2"] = {
            "up": torch.randn(e, c.moe_routed_dim, r, generator=g) * 0.2,
            "down": torch.randn(e, r, c.moe_hidden, generator=g) * 0.2,
            "shape": [e, c.moe_routed_dim, c.moe_hidden], "experts": e}
    export = {"format": "zonos-accent-lora/2", "factors": factors, "exact": exact}
    if grown is not None:
        export = {**export, "format": "zonos-accent-lora/3", "grown": grown}
    return export


def grown_rows(c, seed=9, markers=3):
    g = generator(seed)
    rows = {f"multi_embedder.embedders.{i}.weight": torch.randn(1, c.dim, generator=g) for i in range(N)}
    rows[f"multi_embedder.embedders.{N}.weight"] = torch.randn(markers, c.dim, generator=g)
    rows["multi_output.weight"] = torch.randn(N, c.dim, generator=g) / math.sqrt(c.dim)
    return {"span_end_id": 4098, "text_extra_tokens": markers, "rows": rows}


def reference_accents(adapter, strength, head_rows):
    """The reference's AccentState for a parsed adapter (its factors as attach places them)."""
    fitted = z3.fit_head(adapter, head_rows)
    return AccentState(dict(fitted.linear), fitted.experts, fitted.router_bias, strength)


def parsed(export, name="tiny"):
    tensors, metadata = z3.export_tensors(export)
    return z3.parse(name, tensors, metadata)


@pytest.mark.parametrize("period", [1, 2])
def test_an_adapter_runs_beside_the_layers_as_zyphras_accent_state(zyphra_attention, period):
    c = RefConfig(gdn_period=period)
    ref = reference_lm(c)
    ours = ours_from(ref, c)
    adapter = parsed(adapter_export(c))
    rows, embedding = rows_of(1, 6), torch.randn(8, generator=generator(2))
    steps = rows_of(3, 3)[-3:]
    plain = ours_logits(ours, rows, embedding, steps)
    z3.attach(ours, adapter, 0.7)
    got = ours_logits(ours, rows, embedding, steps)
    z3.detach(ours)
    want = reference_logits(ref, rows, embedding, steps, accents=reference_accents(adapter, 0.7, N * 4098))
    # float32 rounding: the prefill runs an expert's tokens together, the reference one by one; Gated DeltaNet's
    # chunked prefill solves where the reference loops (gdn.py)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    assert (got - plain).abs().max() > 1e-2
    assert torch.equal(ours_logits(ours, rows, embedding, steps), plain)  # detach restores the release model


def test_an_adapters_single_row_steps_are_zyphras_bit_for_bit(zyphra_attention):
    c = RefConfig(gdn_period=1)
    ref = reference_lm(c)
    ours = ours_from(ref, c)
    adapter = parsed(adapter_export(c))
    rows = rows_of(1, 1)[-1:]  # a one-row prompt, then one-row steps: every expert runs one token
    steps = rows_of(3, 3)[-3:]
    z3.attach(ours, adapter, 1.0)
    got = ours_logits(ours, rows, None, steps, conditions=False)
    z3.detach(ours)
    want = reference_logits(ref, rows, None, steps, accents=reference_accents(adapter, 1.0, N * 4098),
                            conditions=False)
    assert torch.equal(got, want)


def test_the_grown_vocabulary_reads_and_scores_the_span_end_and_marker_rows_as_zyphras_grown_model(
        zyphra_attention):
    c = RefConfig(gdn_period=1)
    ref = reference_lm(c)
    ours = ours_from(ref, c)
    grown = grown_rows(c)
    plain = ours_logits(ours, rows_of(1, 4), None, [])
    ours.grow(z3.GrownVocabulary(4098, 3, grown["rows"]))
    ref.grow(z3.GrownVocabulary(4098, 3, grown["rows"]))
    rows, steps = rows_of(1, 1)[-1:], rows_of(5, 3)[-3:]  # a one-row prompt, then one-row steps (the docstring)
    steps[0, :N] = 4098  # a span-end row in the audio, then a marker in the text
    steps[1, N] = 8198
    got = ours_logits(ours, rows, None, steps, grown=True, conditions=False)
    want = reference_logits(ref, rows, None, steps, conditions=False)
    assert got.shape[-1] == 4099
    assert torch.equal(got, want)
    # a line that never reads the new rows on the plain head: the release model's logits
    assert torch.equal(ours_logits(ours, rows_of(1, 4), None, []), plain)


def test_the_edit_adapter_on_the_grown_head_leaves_its_new_rows_unshifted(zyphra_attention):
    c = RefConfig(gdn_period=1)
    ref, grown = reference_lm(c), grown_rows(c)
    ours = ours_from(ref, c)
    adapter = parsed(adapter_export(c, grown=grown))
    ours.grow(adapter.grown)
    ref.grow(adapter.grown)
    rows, steps = rows_of(1, 1)[-1:], rows_of(3, 2)[-2:]
    steps[0, :N] = 4098
    z3.attach(ours, adapter, 1.0, grown=True)
    got = ours_logits(ours, rows, None, steps, grown=True, conditions=False)
    z3.detach(ours)
    want = reference_logits(ref, rows, None, steps, accents=reference_accents(adapter, 1.0, N * 4099),
                            conditions=False)
    assert torch.equal(got, want)


def test_appended_text_rows_embed_their_ids_as_zyphras_appended_table(zyphra_attention):
    c = RefConfig(gdn_period=1)
    ref = reference_lm(c)
    ours = ours_from(ref, c, extra_text=5)
    rows = torch.randn(5, c.dim, generator=generator(3))
    markers = torch.zeros(3, c.dim)
    with torch.no_grad():
        ours.text_extra[3:].copy_(rows)
    ref.append_text_rows(torch.cat((markers, rows)))  # Zyphra's ids after the edit markers
    # a one-row prompt, then the text rows one by one (the docstring)
    prompt, steps = rows_of(1, 1)[-1:], rows_of(1, 0, text_ids=(2, 8200, 40, 8204, 3))[4:]
    got = ours_logits(ours, prompt, None, steps, conditions=False)
    assert torch.equal(got, reference_logits(ref, prompt, None, steps, conditions=False))


def test_an_attached_adapter_keeps_its_factors_where_a_captured_step_reads_them():
    c = RefConfig(gdn_period=1)
    ours = ours_from(reference_lm(c), c)
    adapter = parsed(adapter_export(c))
    z3.attach(ours, adapter, 1.0)
    first = ours.layers[0].attention.wq.__dict__["lora"][0].data_ptr()
    z3.detach(ours)
    z3.attach(ours, adapter, 1.0)
    assert ours.layers[0].attention.wq.__dict__["lora"][0].data_ptr() == first
    z3.detach(ours)


def test_an_adapter_trained_on_another_shape_is_refused():
    c = RefConfig(gdn_period=1)
    ours = ours_from(reference_lm(c), c)
    export = adapter_export(c)
    export["factors"]["layers.0.attention.wq.weight"]["shape"] = [7, c.dim]
    with pytest.raises(ValueError, match="trained on"):
        z3.attach(ours, parsed(export), 1.0)


# --- the line --------------------------------------------------------------------------------------------------------

def line_rows(ours, ref_branch, embedding, settings, seed, cap, *, stop=4097 - 1, min_frames=0, cold=False,
              twin=None, scale=1.0, controls=None, cfg_rows=1, grown=False):
    speaker = z3.Speaker(ours, torch.device("cpu"), 256)
    rows = ref_branch.input_ids.long()
    prompt = ours.embed(rows, embedding, (1, (10, 10, 30)) if ref_branch.condition_values is not None else None)
    twin_embeds = None
    if twin == "controls":
        twin_embeds = prompt.clone()
    steering = None if controls is None else z3.Steering(controls.sources, cfg_rows, controls.delta)
    line = z3.Line(speaker, twin_embeds, scale, settings, torch.Generator().manual_seed(seed), cap, stop=stop,
                   min_frames=min_frames, cold=cold, steering=steering)
    made = z3.generate(line, prompt, z3.Limits(cap), None)
    return made, line


def our_sampling(s):
    return z3.Sampling(s.temperature, s.topk, s.top_p, min_p=s.min_p, repetition_penalty=s.repetition_penalty,
                       penalty_window=s.repetition_window)


def controls_of(sources, hidden, released, release, schedule):
    return z3.Controls(sources, z3.Resolved(None, hidden, schedule, None, released), release)


@pytest.mark.parametrize("cfg", ["none", "controls"])
def test_a_steered_line_draws_zyphras_rows(zyphra_attention, cfg):
    c = RefConfig(gdn_period=1)
    ref = reference_lm(c)
    ours = ours_from(ref, c)
    sources, dim = (0, 5), c.dim
    g = generator(11)
    hidden = torch.randn(len(sources) * dim, generator=g) * 0.2
    released = torch.randn(len(sources) * dim, generator=g) * 0.2
    release = (3, 2, 0.35)
    schedule = torch.cat((torch.tensor([[2.0, 6.0, 3.0], [9.0, 12.0, 3.0]]),
                          torch.randn(2, len(sources) * dim, generator=g) * 0.2), 1)
    controls = controls_of(sources, hidden, released, release, schedule)
    embedding = torch.randn(8, generator=generator(2))
    prompt = rows_of(1, 3)
    cond = Branch(prompt.to(torch.int32), embedding, 0, [10, 10, 30], 1)
    twin = None if cfg == "none" else Branch(prompt.to(torch.int32), embedding, 0, [10, 10, 30], 1, steered=False)
    sampling = Sampling()
    want, want_eos = generate_rows(ref, cond, sampling=sampling, seed=5, max_tokens=40, stop_id=4096, twin=twin,
                                   cfg_scale=1.5, steer=steer_fn(sources, hidden, released, release, schedule))
    made, line = line_rows(ours, cond, embedding, our_sampling(sampling), 5, 40,
                           twin=None if cfg == "none" else "controls", scale=1.5, controls=controls)
    assert torch.equal(made.frames, torch.stack(want)[:, :N].long())
    assert line.eos_frame == want_eos


def test_an_edit_fill_stops_on_the_span_end_id_after_min_frames_with_the_cold_start_delay(zyphra_attention):
    c = RefConfig(gdn_period=1)
    ref, grown = reference_lm(c), grown_rows(c)
    with torch.no_grad():  # the span-end rows likely: the fill ends within the cap
        grown["rows"]["multi_output.weight"][0] *= 0
        grown["rows"]["multi_output.weight"][0] += ref.multi_output.weight.view(N, 4098, -1)[0, 4096] * 1.0
    ours = ours_from(ref, c)
    ours.grow(z3.GrownVocabulary(4098, 3, grown["rows"]))
    ref.grow(z3.GrownVocabulary(4098, 3, grown["rows"]))
    prompt = rows_of(1, 2)
    prompt[-1, :N] = 4097  # the prompt ends on a marker row: no audio prefix
    prompt[-1, N] = 8199
    embedding = torch.randn(8, generator=generator(2))
    cond = Branch(prompt.to(torch.int32), embedding, 0, [10, 10, 30], 1)
    sampling = Sampling(min_frames=4)
    want, want_eos = generate_rows(ref, cond, sampling=sampling, seed=3, max_tokens=60, stop_id=4098)
    made, line = line_rows(ours, cond, embedding, our_sampling(sampling), 3, 60, stop=4098, min_frames=4, cold=True,
                           grown=True)
    assert torch.equal(made.frames, torch.stack(want)[:, :N].long())
    assert line.eos_frame == want_eos and want_eos is not None and want_eos >= 4
    assert bool((made.frames[0, 1:] == 4097).all())  # the cold-start delay's first row


def test_min_p_filters_as_zyphras_sampler(zyphra_attention):
    c = RefConfig(gdn_period=1)
    ref = reference_lm(c)
    ours = ours_from(ref, c)
    embedding = torch.randn(8, generator=generator(2))
    cond = Branch(rows_of(1, 3).to(torch.int32), embedding, 0, [10, 10, 30], 1)
    sampling = Sampling(min_p=0.2, top_p=1.0)
    want, _ = generate_rows(ref, cond, sampling=sampling, seed=8, max_tokens=30, stop_id=4096)
    made, _ = line_rows(ours, cond, embedding, our_sampling(sampling), 8, 30)
    assert torch.equal(made.frames, torch.stack(want)[:, :N].long())
