"""models/zonos3's language model and line (lm.py) and engine (engine.py) on a tiny random-weight ZONOS3-Mini built
here, on the CPU, with no download:

- parity: Zonos3LM against Zyphra's ZONOS3-Mini-hf Zonos3MiniLM (which follows reference/lm.py op for op, its
  prefill vectorised), copied below, on the same weights mapped through release_state: bit-identical in float32 and
  bfloat16 with every layer global attention, its attention computed as Zyphra calls SDPA (a CFG pair's steps, batched
  where the reference runs each line alone, within float32 rounding); the core's own attention
  (blocks.attend) a few float32 ulps apart; with Gated DeltaNet layers within gdn.py's tolerance of the reference (its
  chunked prefill solves where the reference loops). The line (lm.Line through decode.generate) against
  ZONOS3-Mini-hf's generate_rows and _sample_row (sampler.py's order and ops), with and without speaker CFG, in both
  speaker modes: the same rows, ending at the same row. The decoded frames and the output stage against its
  take_codes and output_stage.
- the sampler's edges, the stop countdown and the penalty's history; the step on meta tensors (no host read, as a
  CUDA graph replays it); a graphed step (a fake capture) across lines; release_state at the release's size.
- the engine end to end from the files it reads, written in tmp_path (the bundle in bfloat16 as released): both
  voices against the reference pipeline, the decoder of each variant, one generator per line, the caches leaving with
  the weights and coming back, the cap and the capacity, BF16 only, the language and speaker choices.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3.py
"""
import math
import re
from dataclasses import dataclass, field, replace
from typing import Optional

import comfy.ops
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import tts_fakes
from names import Names, Ref, refs, seams
from tts_fakes import tts

z3 = Names("zonos3", {
    **refs("models.zonos3.lm", "LMConfig", "Zonos3LM", "Speaker", "Line", "release_state", "sample"),
    **refs("models.zonos3.engine", "Zonos3Engine", "frames_to_decode", "output_stage", "max_frames", "language_code",
           "speaker_name", "SPEAKER_LABELS", "PER_LINE", "LANGUAGES", "BUNDLE_REPO", "BUNDLE", "MAIN_REPO",
           "TOKENIZER", "ZAC_REPO", "ENCODERS", "encode", "_encoder_model"),
    **seams("models.zonos3.engine", "LM", "DECODERS", "SPEAKER_ENCODER", "CAPACITY", "DECODER", "ENCODER_CONFIG",
            "TEACHER_CONFIG"),
    **refs("models.zonos3.text", "prompt", "condition_ids"),
    **seams("models.zonos3.text", "_normalizer"),
    **refs("models.zonos3.zac", "Decoder", "ZacConfig"),
    **refs("models.zonos3.mect", "SpeakerEncoder"),
    **refs("models.common.tts.sampling", "Sampling"),
    **refs("models.common.tts.weights", "build"),
    "decode": Ref("models.common.tts.decode"),
    **seams("models.common.tts.decode", "GraphedStep"),
    **seams("models.common.tts.blocks", "attend"),
    **seams("models.common.engine", "fetch"),
    "resample_samples": Ref("libs.audio", "resample_samples"),
})

OPS = comfy.ops.disable_weight_init
N, PAD, EOA, TEXT_PAD = 10, 4097, 4096, 8196
SETTINGS = dict(temperature=0.75, top_k=80, top_p=0.69, repetition_penalty=2.4)


def generator(seed):
    return torch.Generator().manual_seed(seed)


# --- the reference: Zyphra/ZONOS3-Mini-hf e39d30d modeling_zonos3.py, copied as it is (the language model, the
# sampler, the generation loop, take_codes and output_stage; methods of Zonos3MiniForTextToSpeech as functions) ---

def _param(*shape) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape), requires_grad=False)


class _Weight(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.weight = _param(*shape)


def _rms(x, weight=None, eps=1e-5):
    return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)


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


def torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None):
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    query = query * (1 / (query.shape[-1] ** 0.5))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_new = v_i - k_cumdecay[:, :, i] @ state
        out[:, :, i] = (q_i * g[:, :, i, :, None].exp()) @ state + attn @ v_new
        state = (
            state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :sequence_length]
    return out.transpose(1, 2).contiguous(), state


def torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None):
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    query = query * (1 / (query.shape[-1] ** 0.5))
    out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device)
    state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        state = state * g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, :, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous(), state


@dataclass
class Zonos3MiniCache:
    position: int = 0
    kv: dict = field(default_factory=dict)
    gdn_state: dict = field(default_factory=dict)
    conv_state: dict = field(default_factory=dict)


def _linear(n_in, n_out, bias=False):
    return nn.Linear(n_in, n_out, bias=bias).requires_grad_(False)


class _GDN(nn.Module):
    def __init__(self, c):
        super().__init__()
        heads, hd, kernel = c["gdn_heads"], c["gdn_head_dim"], c["gdn_kernel"]
        inner = heads * hd
        self.in_proj = _linear(c["dim"], 4 * inner + 2 * heads)
        self.conv = _Weight(3 * inner, 1, kernel)
        self.out_weight = _param(hd)
        self.A_log = _param(heads)
        self.dt_bias = _param(heads)
        self.wo = _linear(inner, c["dim"])


class _Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.wq = _linear(c["dim"], c["n_heads"] * c["head_dim"])
        self.wkv = _Weight(2, c["n_kv_heads"] * c["head_dim"], c["dim"])
        self.wo = _linear(c["n_heads"] * c["head_dim"], c["dim"])
        self.temp = _param(1, c["n_heads"], 1)
        self.gater = _linear(c["dim"], c["n_heads"])


class _Dense(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w_in = _Weight(2, c["ffn_hidden"], c["dim"])
        self.w_out = _linear(c["ffn_hidden"], c["dim"])


class _Experts(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_up_proj = _param(c["n_experts"], 2 * c["moe_hidden"], c["moe_routed_dim"])
        self.down_proj = _param(c["n_experts"], c["moe_routed_dim"], c["moe_hidden"])


class _Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.router_linear = _linear(c["dim"], c["n_experts"])
        self.rmsnorm_eda = _Weight(c["dim"])
        self.balancing_biases = _param(c["n_experts"])


class _MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.experts = _Experts(c)
        self.latent_down = _linear(c["dim"], c["moe_routed_dim"])
        self.latent_up = _linear(c["moe_routed_dim"], c["dim"])
        self.router = _Router(c)


def _uses_gdn(c, layer):
    return (layer + 1) % c["gdn_period"] != 0


class _Layer(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.attention_norm = _Weight(c["dim"])
        self.ffn_norm = _Weight(c["dim"])
        self.attention = _GDN(c) if _uses_gdn(c, layer) else _Attention(c)
        self.feed_forward = _Dense(c) if layer == 0 else _MoE(c)


class _MultiEmbedder(nn.Module):
    def __init__(self, c):
        super().__init__()
        audio_vocab = c["codebook_size"] + 2
        rows = [audio_vocab] * c["n_codebooks"] + [c["text_rows"]]
        self.embedders = nn.ModuleList(nn.Embedding(n, c["dim"]).requires_grad_(False) for n in rows)


class Zonos3MiniLM(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.audio_vocab = c["codebook_size"] + 2
        n_sources = 2 * c["n_layers"] + 1
        self.multi_embedder = _MultiEmbedder(c)
        self.layers = nn.ModuleList(_Layer(c, layer) for layer in range(c["n_layers"]))
        self.out_norm = _Weight(c["dim"])
        self.multi_output = _linear(c["dim"], c["n_codebooks"] * self.audio_vocab)
        self.block_attnres_queries = _param(n_sources, c["dim"])
        self.speaker_projection = _linear(c["speaker_embedding_dim"], c["dim"], bias=True)
        self.condition_embeddings = nn.ModuleList(
            nn.Embedding(n + 1, c["dim"]).requires_grad_(False) for n in c["condition_bucket_counts"]
        )

    def _global_attention(self, x, layer, cache):
        c, a = self.c, self.layers[layer].attention
        n, nh, nkv, hd = len(x), c["n_heads"], c["n_kv_heads"], c["head_dim"]
        gate = F.linear(x, a.gater.weight).sigmoid()
        q = F.linear(x, a.wq.weight).view(n, nh, hd)
        kv = F.linear(x, a.wkv.weight.reshape(2 * nkv * hd, c["dim"]))
        k, v = kv[:, : nkv * hd].reshape(n, nkv, hd), kv[:, nkv * hd :].reshape(n, nkv, hd)
        q = _rms(q, eps=1e-6) * a.temp.abs().view(1, nh, 1)
        k = _rms(k, eps=1e-6)
        positions = torch.arange(cache.position, cache.position + n, device=x.device)
        q = rope_interleaved(q, positions, c["rope_theta"])
        k = rope_interleaved(k, positions, c["rope_theta"])
        old_k, old_v = cache.kv.get(layer, (k[:0], v[:0]))
        k, v = torch.cat((old_k, k), 0), torch.cat((old_v, v), 0)
        cache.kv[layer] = (k, v)
        rep = nh // nkv
        key = k.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        value = v.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        mask = torch.arange(len(k), device=x.device)[None, :] <= positions[:, None]
        out = F.scaled_dot_product_attention(q.transpose(0, 1), key, value, attn_mask=mask, scale=hd**-0.5)
        out = out.transpose(0, 1)
        return F.linear((out * gate.unsqueeze(-1)).reshape(n, nh * hd), a.wo.weight)

    def _gdn(self, x, layer, cache):
        c, a = self.c, self.layers[layer].attention
        heads, hd, kernel = c["gdn_heads"], c["gdn_head_dim"], c["gdn_kernel"]
        inner = heads * hd
        channels = 3 * inner
        n = len(x)
        qkv, z, aa, b = F.linear(x, a.in_proj.weight).split((3 * inner, inner, heads, heads), -1)
        history = cache.conv_state.get(layer)
        if history is None:
            history = torch.zeros(channels, kernel - 1, dtype=x.dtype, device=x.device)
        sequence = torch.cat((history, qkv.T), -1)
        conv = F.silu(F.conv1d(sequence.unsqueeze(0), a.conv.weight, groups=channels).squeeze(0).T)
        cache.conv_state[layer] = sequence[:, -(kernel - 1) :].clone()
        q, k, v = [part.reshape(n, heads, hd).float() for part in conv.split(inner, -1)]
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        g = -a.A_log.float().exp() * F.softplus(aa.float() + a.dt_bias.float())
        beta = b.float().sigmoid()
        rule = torch_recurrent_gated_delta_rule if n == 1 else torch_chunk_gated_delta_rule
        out, state = rule(q[None], k[None], v[None], g[None], beta[None], initial_state=cache.gdn_state.get(layer))
        cache.gdn_state[layer] = state
        recurrent = out[0].to(x.dtype)
        normalized = _rms(recurrent, a.out_weight, eps=1e-5)
        gated = (normalized.float() * F.silu(z.reshape(n, heads, hd).float())).to(x.dtype).reshape(n, inner)
        return F.linear(gated, a.wo.weight)

    def _feed_forward(self, x, layer):
        c, f = self.c, self.layers[layer].feed_forward
        if layer == 0:
            hidden = c["ffn_hidden"]
            flat = F.linear(x, f.w_in.weight.reshape(2 * hidden, -1))
            return F.linear(flat[:, :hidden] * F.silu(flat[:, hidden:]), f.w_out.weight)
        logits = F.linear(_rms(x, f.router.rmsnorm_eda.weight, c["norm_eps"]), f.router.router_linear.weight)
        bias = f.router.balancing_biases.float()
        choices = torch.topk(logits.float() - bias, c["moe_topk"], -1).indices
        weights = logits.float().gather(-1, choices).softmax(-1)
        latent = F.linear(x, f.latent_down.weight)
        half = c["moe_hidden"]
        ranked = latent.new_zeros(c["moe_topk"], len(x), latent.shape[-1])
        for expert in torch.unique(choices).tolist():
            token, rank = (choices == expert).nonzero(as_tuple=True)
            gate_up = F.linear(latent[token], f.experts.gate_up_proj[expert])
            hidden = F.silu(gate_up[:, :half]) * gate_up[:, half:]
            out = F.linear(hidden, f.experts.down_proj[expert])
            ranked[rank, token] = (out.float() * weights[token, rank, None]).to(x.dtype)
        output = torch.zeros_like(latent)
        for rank in range(c["moe_topk"]):
            output = output + ranked[rank]
        return F.linear(output, f.latent_up.weight)

    def _replace_rows(self, x, lo, speaker_rows, condition_rows):
        if not speaker_rows and not condition_rows:
            return x
        hi = lo + len(x)
        x = x.clone()
        for row, vec in (speaker_rows or {}).items():
            if lo <= row < hi:
                w = self.speaker_projection
                projected = F.linear(vec.to(x.device, w.weight.dtype).reshape(-1), w.weight, w.bias)
                x[row - lo] = projected.to(x.dtype)
        for table, row in enumerate(sorted(condition_rows or {})):
            if lo <= row < hi:
                x[row - lo] = self.condition_embeddings[table].weight[int(condition_rows[row])]  # ty: ignore[not-subscriptable]  a ModuleList item is typed Module; each is the nn.Embedding __init__ builds
        return x

    @torch.no_grad()
    def forward(self, ids, cache, *, speaker_rows=None, condition_rows=None, logits_to_keep=0):
        c = self.c
        weight = self.multi_output.weight
        ids = ids.to(weight.device, torch.long)
        lo = cache.position
        if lo + len(ids) > c["max_seqlen"]:
            raise ValueError(f"{lo + len(ids)} rows exceed the model context {c['max_seqlen']}")
        embedders = self.multi_embedder.embedders
        x = sum(F.embedding(ids[:, cb], embedders[cb].weight) for cb in range(c["n_codebooks"] + 1))  # ty: ignore[invalid-argument-type]  a ModuleList item's attributes are typed Tensor | Module; each is an nn.Embedding
        x = _rms(self._replace_rows(x, lo, speaker_rows, condition_rows), eps=c["norm_eps"])
        sources = [x]
        queries = self.block_attnres_queries
        for layer in range(c["n_layers"]):
            block = self.layers[layer]
            mixed = full_attnres_route(sources, queries[2 * layer], c["norm_eps"])
            attn_in = _rms(mixed, block.attention_norm.weight, c["norm_eps"])  # ty: ignore[missing-union-attribute]  a ModuleList item's attributes are typed Tensor | Module; each is a _Layer
            if _uses_gdn(c, layer):
                sources.append(self._gdn(attn_in, layer, cache))
            else:
                sources.append(self._global_attention(attn_in, layer, cache))
            mixed = full_attnres_route(sources, queries[2 * layer + 1], c["norm_eps"])
            sources.append(self._feed_forward(_rms(mixed, block.ffn_norm.weight, c["norm_eps"]), layer))  # ty: ignore[missing-union-attribute]  a ModuleList item's attributes are typed Tensor | Module; each is a _Layer
        mixed = full_attnres_route(sources, queries[-1], c["norm_eps"])
        normalized = _rms(mixed, self.out_norm.weight, c["norm_eps"])
        if logits_to_keep > 0:
            normalized = normalized[-logits_to_keep:]
        logits = F.linear(normalized, weight).view(len(normalized), c["n_codebooks"], self.audio_vocab)
        cache.position = lo + len(ids)
        softcap = c["loss_softcap"]
        return softcap * torch.tanh(logits / softcap)


def _undelay(buffer, start, end, n, pad):
    rows = buffer[start : min(end + n - 1, len(buffer))]
    out = torch.full_like(rows, pad)
    for j in range(n):
        if len(rows) > j:
            out[: len(rows) - j, j] = rows[j:, j]
    return out[: end - start]


@dataclass
class _Sampling:
    temperature: float
    topk: int
    top_p: float
    min_p: float
    repetition_window: int
    repetition_penalty: float
    repetition_codebooks: int


def _sample_row(logits, s, history, generated, *, codebook_size, pad, stop, text_vocab, generator):
    C, V = logits.shape
    device = logits.device
    logits = logits.unsqueeze(0)
    token_ids = torch.arange(V, device=device).view(1, 1, V)
    invalid = (token_ids == pad) | ((token_ids >= codebook_size) & (token_ids != stop))
    logits = logits.masked_fill(invalid, float("-inf"))
    active = 0
    if s.repetition_window > 0 and s.repetition_penalty > 1.0 and s.repetition_codebooks > 0:
        active = min(s.repetition_window, generated)
    if active > 0:
        recent = history[len(history) - active :, :C].to(device=device, dtype=torch.int64).transpose(0, 1)
        valid = (recent >= 0) & (recent < codebook_size)
        valid[s.repetition_codebooks :] = False
        ids = torch.where(valid, recent, torch.full_like(recent, -1)).unsqueeze(0)
        counts = torch.zeros((1, C, V), dtype=torch.int32, device=device)
        safe = ids.clamp(min=0, max=V - 1).long()
        counts.scatter_add_(-1, safe, ((ids >= 0) & (ids < V)).to(torch.int32))
        penalties = torch.tensor([s.repetition_penalty], dtype=torch.float32, device=device).view(1, 1, 1)
        penalties = penalties.clamp(min=1.0)
        adjusted = torch.where(logits > 0, logits / penalties, logits * penalties)
        logits = torch.where(counts > 0, adjusted, logits)
    temperature = torch.tensor([s.temperature], dtype=torch.float32).to(device).view(1, 1, 1).clamp(min=1e-8)
    flat = (logits / temperature).view(C, V)
    top_k = int(torch.tensor([s.topk], dtype=torch.int32).min().item())
    if 0 < top_k < V:
        kth = torch.topk(flat, top_k, dim=-1)[0][..., -1].unsqueeze(-1)
        flat = flat.masked_fill(flat < kth, float("-inf"))
    probs = F.softmax(flat, dim=-1)
    top_p = float(torch.tensor([s.top_p], dtype=torch.float32).max().item())
    if 0.0 < top_p < 1.0:
        probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
        mask = torch.cumsum(probs_sort, dim=-1) - probs_sort > top_p
        probs = probs.scatter(-1, probs_idx, probs_sort.masked_fill(mask, 0.0))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    min_p = float(torch.tensor([s.min_p], dtype=torch.float32).max().item())
    if min_p > 0.0:
        top = probs.max(dim=-1, keepdim=True)[0]
        probs = probs.masked_fill(probs < (min_p * top), 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    fallback = torch.zeros_like(probs)
    fallback.scatter_(-1, flat.argmax(dim=-1).unsqueeze(-1), 1.0)
    probs = torch.where((probs.sum(dim=-1) <= 0).unsqueeze(-1), fallback, probs)
    width = max(int(stop), int(pad)) + 1
    ids = torch.multinomial(probs[:, :width].contiguous(), num_samples=1, generator=generator).view(C)
    return torch.cat((ids.to(torch.int32).cpu(), torch.tensor([text_vocab], dtype=torch.int32)))


@dataclass
class _Branch:
    rows: torch.Tensor
    speaker: Optional[torch.Tensor] = None
    condition_start: int = -1
    condition_ids: Optional[list] = None

    def speaker_rows(self):
        return None if self.speaker is None else {0: self.speaker}

    def condition_rows(self):
        if self.condition_ids is None or self.condition_start < 0:
            return None
        return {self.condition_start + i: int(v) for i, v in enumerate(self.condition_ids)}


@torch.no_grad()
def generate_rows(lm, c, cond, twin=None, *, cfg_scale=1.0, sampling, seed, max_new_frames):
    """Zonos3MiniForTextToSpeech.generate_rows (`self.lm` -> lm, `self.config.lm` -> c)."""
    n, pad, eoa = c["n_codebooks"], c["audio_pad_id"], c["eoa_id"]
    device = lm.multi_output.weight.device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    prompt = cond.rows.to(torch.int32)
    has_audio_prefix = bool((prompt[-1, :n] != pad).any())
    branches = [(cond, Zonos3MiniCache())] + ([] if twin is None else [(twin, Zonos3MiniCache())])

    def step(ids):
        return [
            lm(
                branch.rows if ids is None else ids,
                cache,
                speaker_rows=branch.speaker_rows() if ids is None else None,
                condition_rows=branch.condition_rows() if ids is None else None,
                logits_to_keep=1,
            )[-1].float()
            for branch, cache in branches
        ]

    outs = step(None)
    rows, history = [], prompt[:, :n].clone()
    eos_frame, countdown, remain = -1, -1, int(max_new_frames)
    while True:
        logits = outs[0]
        if twin is not None and cfg_scale != 1.0:
            logits = outs[1] if cfg_scale == 0.0 else outs[1] + cfg_scale * (outs[0] - outs[1])
        generated = len(rows)
        row = _sample_row(logits, sampling, history, generated, codebook_size=c["codebook_size"], pad=pad, stop=eoa,
                          text_vocab=c["text_vocab"], generator=generator)
        if not has_audio_prefix and generated < n - 1:
            row[generated + 1 : n] = pad
        rows.append(row)
        history = torch.cat((history, row[None, :n]), dim=0)
        remain -= 1
        finished = remain <= 0
        if eos_frame < 0:
            cols = [i for i, tok in enumerate(row[:n].tolist()) if tok == eoa]
            if cols:
                eos_frame, countdown = max(0, generated - max(cols)), n + 1
        if countdown > 0:
            countdown -= 1
            finished = finished or countdown == 0
        if finished:
            return rows, (eos_frame if eos_frame >= 0 else None)
        outs = step(row[None])


def take_codes(c, rows, eos_frame, prefill_rows=None, overlap_frames=4):
    """Zonos3MiniForTextToSpeech.take_codes (`self.config.generation["overlap_frames"]` -> overlap_frames)."""
    n, pad, eoa = c["n_codebooks"], c["audio_pad_id"], c["eoa_id"]
    prefill = 0 if prefill_rows is None else len(prefill_rows)
    parts = [] if prefill_rows is None else [prefill_rows[:, :n].to(torch.int64)]
    buffer = torch.cat(parts + [torch.stack([r[:n] for r in rows]).to(torch.int64)]) if rows else parts[0]
    eos = None
    for i, row in enumerate(rows):
        candidates = [] if eos_frame is None else [max(0, int(eos_frame)) + prefill]
        cols = [j for j, tok in enumerate(row[:n].tolist()) if tok == eoa]
        if cols:
            candidates.append(max(0, prefill + i - max(cols)))
        if candidates:
            eos = min(candidates) if eos is None else min(eos, *candidates)
    target = len(buffer) - (n - 1)
    if eos is not None:
        target = min(target, eos)
    start = prefill - min(int(overlap_frames), prefill)
    if target <= prefill:
        return torch.zeros((0, n), dtype=torch.int64), start
    return _undelay(buffer, start, target, n, pad), start


def output_stage(audio, headroom_db=3.0, output_limit_dbfs=-1.0):
    """Zonos3MiniForTextToSpeech.output_stage without the fade (`fade_out_ms` 0, the default)."""
    x = audio.to(torch.float32) * torch.tensor(10.0 ** (-headroom_db / 20.0), dtype=torch.float32)
    knee = torch.tensor(10.0 ** (float(output_limit_dbfs) / 20.0), dtype=torch.float32)
    width = torch.tensor(1.0, dtype=torch.float32) - knee
    over = x.abs() > knee
    if bool(over.any()):
        peak = x[over]
        x = x.clone()
        x[over] = torch.sign(peak) * (knee + width * torch.tanh((peak.abs() - knee) / width))
    return x


def reference_attend(q, k, v, mask, is_causal):
    """The core's attend as Zyphra calls SDPA (_global_attention): the keys up to the last visible one, each
    key/value head repeated for its query heads, the explicit mask and scale, on [heads, T, dim]."""
    rep = q.shape[1] // k.shape[1]
    visible = int(mask.sum(-1).max())
    key, value = (t[0, :, :visible].repeat_interleave(rep, 0) for t in (k, v))
    out = F.scaled_dot_product_attention(q[0], key, value, attn_mask=mask[..., :visible], scale=q.shape[-1] ** -0.5)
    return out[None]


# --- the tiny model -------------------------------------------------------------------------------------------------

# the reference's config dict and ours at a tiny size: 4 layers (gdn_period 2: Gated DeltaNet, attention, Gated
# DeltaNet, attention; gdn_period 1: all attention), the release's vocabularies (the codes and text ids are absolute).
# 8 heads: on arm64 a batch row's head gate is then one whole step of torch's vectorised sigmoid (2 NEON vectors), so
# it is computed alike whatever the batch; x86's steps are 16 (AVX2) or 32 (AVX-512) floats, where one row takes the
# scalar tail and two rows the vector loop, an ulp apart (the CFG pair's steps compare within float32 rounding)
TINY = dict(dim=32, n_heads=8, n_kv_heads=2, head_dim=8, gdn_heads=2, gdn_head_dim=16, gdn_kernel=4, ffn_hidden=48,
            moe_hidden=24, moe_routed_dim=16, n_experts=6, moe_topk=2, n_layers=4, n_codebooks=10, codebook_size=4096,
            text_rows=8197, text_vocab=8196, audio_pad_id=4097, eoa_id=4096, condition_bucket_counts=[10, 10, 30],
            speaker_embedding_dim=8, norm_eps=1e-5, rope_theta=10000.0, loss_softcap=15.0, max_seqlen=4096)


def tiny_config(period):
    return {**TINY, "gdn_period": period}


def our_config(c):
    return z3.LMConfig(dim=c["dim"], layers=c["n_layers"], gdn_period=c["gdn_period"], heads=c["n_heads"],
                       kv_heads=c["n_kv_heads"], head_dim=c["head_dim"], gdn_heads=c["gdn_heads"],
                       gdn_head_dim=c["gdn_head_dim"], gdn_kernel=c["gdn_kernel"], ffn=c["ffn_hidden"],
                       experts=c["n_experts"], topk=c["moe_topk"], moe_hidden=c["moe_hidden"],
                       moe_dim=c["moe_routed_dim"], conditions=tuple(c["condition_bucket_counts"]),
                       speaker_dim=c["speaker_embedding_dim"])


def reference_lm(period=1, seed=0, dtype=torch.float32):
    """The reference LM at the tiny size, random: matrices ~ 1/sqrt(fan in), norms and temperatures around 1; the
    head's EOA row of codebook 0 larger (4 times, 8 with Gated DeltaNet layers) and the other codebooks' zero (a logit
    of 0 is never in the top 80), so a line ends within a few dozen rows, on frames whose codebooks are all codes."""
    c = tiny_config(period)
    eoa = 4.0 if period == 1 else 8.0
    model = Zonos3MiniLM(c).eval()
    g = generator(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1 or name.endswith("temp"):
                p.copy_((torch.randn(p.shape, generator=g) * 0.1 + (0.0 if "bias" in name or "A_log" in name
                                                                    else 1.0)).view(p.shape))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
        head = model.multi_output.weight.view(N, 4098, -1)
        head[0, EOA] *= eoa
        head[1:, EOA] = 0
    model = model.to(dtype)
    for name, p in model.named_parameters():
        if name.endswith("balancing_biases"):  # float32 in the release whatever the model's dtype
            p.data = p.data.float()
    return model, c


def ours_from(reference, c):
    """Our Zonos3LM holding the reference's tensors, mapped from its release names through release_state."""
    state = {f"lm.{k}": v for k, v in reference.state_dict().items()}
    config = our_config(c)
    return z3.build(lambda: z3.Zonos3LM(config, OPS), z3.release_state(state, config)).eval()


def speaker(model, capacity=256):
    return z3.Speaker(model, torch.device("cpu"), capacity)


def tiny_prompt(seed=5, voice="embedding", text_ids=(2, 40, 900, 8000, 3)):
    """(prompt rows (text.prompt), the speaker embedding or None): a clone's speaker row, or a voice's codes."""
    g = generator(seed)
    if voice == "embedding":
        return z3.prompt(list(text_ids), True), torch.randn(8, generator=g)  # TINY's speaker_embedding_dim
    return z3.prompt(list(text_ids), False, torch.randint(0, 4096, (7, N), generator=g)), None


def reference_branches(laid, embedding, cfg, rate=None):
    buckets = list(z3.condition_ids(speaking_rate=rate))
    cond = _Branch(laid.rows, embedding, laid.lead, buckets)
    twin = None if cfg == 1 else _Branch(laid.rows[laid.lead:].clone(), None, 0, list(z3.condition_ids()))
    return cond, twin


def hf_sampling(penalty=2.4, window=96, temperature=0.75, topk=80, top_p=0.69):
    return _Sampling(temperature, topk, top_p, 0.0, window, penalty, 6)


def our_line(model, laid, embedding, cfg, seed, frames, rate=None):
    """Our rows for the prompt (decode.Generated): lm.Line through decode.generate, as the engine runs it."""
    rows = laid.rows.long()
    prompt = model.embed(rows, embedding, (laid.lead, z3.condition_ids(speaking_rate=rate)))
    twin = None if cfg == 1 else model.embed(rows[laid.lead:], None, (0, z3.condition_ids()))
    line = z3.Line(speaker(model), twin, cfg, z3.Sampling(**SETTINGS, penalty_window=96), generator(seed), frames)
    return z3.decode.generate(line, prompt, z3.decode.Limits(frames))


@pytest.fixture
def zyphra_attention(monkeypatch):
    monkeypatch.setattr(z3, "attend", reference_attend)


# --- the language model ---------------------------------------------------------------------------------------------

def random_rows(count, seed):
    g = generator(seed)
    rows = torch.randint(0, 4098, (count, N + 1), generator=g)
    rows[:, N] = torch.randint(0, 8197, (count,), generator=g)
    return rows


def both_logits(reference, ours, c, laid, embedding, steps, cfg=1):
    """(reference, ours): the prompt's last logits, then `steps` random rows one at a time, for each branch."""
    cond, twin = reference_branches(laid, embedding, cfg)
    s = speaker(ours)
    rows = laid.rows.long()
    prompt = ours.embed(rows, embedding, (laid.lead, z3.condition_ids()))
    branches = [(cond, prompt, slice(0, 1), s.kv[:1])]
    if twin is not None:
        branches.append((twin, ours.embed(rows[laid.lead:], None, (0, z3.condition_ids())), slice(1, 2), s.kv[1:]))
    caches = [Zonos3MiniCache() for _ in branches]
    expected = [torch.cat([reference(b.rows, cache, speaker_rows=b.speaker_rows(), condition_rows=b.condition_rows(),
                                     logits_to_keep=1) for (b, *_), cache in zip(branches, caches)])]
    got = [torch.cat([ours(embeds, [0], kv, s.gdn, rows_) for _, embeds, rows_, kv in branches])]
    s.lead.fill_(laid.lead if twin is not None else 0)
    pos = torch.tensor([len(rows)])
    for i in range(steps):
        row = random_rows(1, 100 + i)
        expected.append(torch.cat([reference(row, cache, logits_to_keep=1) for cache in caches]))
        got.append(s.step(ours.embed(row).expand(len(branches), -1, -1), pos + i))
    return torch.stack(expected), torch.stack(got)


@pytest.mark.parametrize("voice", ["embedding", "codes"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_lm_is_zyphras_lm_op_for_op(zyphra_attention, dtype, voice):
    reference, c = reference_lm(period=1, dtype=dtype)
    ours = ours_from(reference, c)
    laid, embedding = tiny_prompt(voice=voice)
    with torch.no_grad():
        expected, got = both_logits(reference, ours, c, laid, embedding, steps=6)
    assert got.dtype == dtype and got.shape == (7, 1, N, 4098)
    assert torch.equal(got, expected)


def test_the_cfg_pair_steps_as_two_lines(zyphra_attention):
    """The line and its twin, prefilled apart (their prompts differ in length) and stepped as one batch, each give
    the logits it gives alone in the reference: the prefills bit for bit; the steps within float32 rounding, as each
    step's projections and head are matrix products of two rows where the reference runs one, which the GEMM kernel
    may sum in another order (x86's MKL / oneDNN), a few ulps carried through the layers."""
    reference, c = reference_lm(period=1)
    ours = ours_from(reference, c)
    laid, embedding = tiny_prompt(voice="codes")
    with torch.no_grad():
        expected, got = both_logits(reference, ours, c, laid, embedding, steps=5, cfg=1.5)
    assert got.shape == (6, 2, N, 4098) and torch.equal(got[0], expected[0])
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


def test_the_cores_one_query_attention_rounds_within_float32_ulps_of_zyphras():
    reference, c = reference_lm(period=1)
    ours = ours_from(reference, c)
    laid, embedding = tiny_prompt()
    with torch.no_grad():
        expected, got = both_logits(reference, ours, c, laid, embedding, steps=6, cfg=1.5)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


def test_with_gated_deltanet_layers_the_lm_is_zyphras_within_its_chunked_prefill(zyphra_attention):
    """gdn.py's chunked prefill solves the delta rule's corrections where the reference loops over them: its
    tolerance (tests/unit/models/test_tts_zonos3_modules.py) carries through, steps included."""
    reference, c = reference_lm(period=2)
    ours = ours_from(reference, c)
    laid, embedding = tiny_prompt(voice="codes")
    with torch.no_grad():
        expected, got = both_logits(reference, ours, c, laid, embedding, steps=6, cfg=1.5)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


def test_the_step_runs_on_meta_tensors_so_it_reads_no_device_value_on_the_host():
    """A host read (.item(), .tolist(), bool(), an int position) fails on meta tensors: the step a CUDA graph replays
    has none, the MoE's picked experts included."""
    config = our_config(tiny_config(2))
    with torch.device("meta"), torch.no_grad():
        model = z3.Zonos3LM(config, OPS)
        s = z3.Speaker(model, torch.device("meta"), 64)
        logits = s.step(torch.empty(2, 1, config.dim), torch.tensor([9]))
    assert logits.shape == (2, N, 4098) and logits.device.type == "meta"


@pytest.mark.parametrize("layers, gdn, attention", [(11, 9, 2), (4, 2, 2)])
def test_release_state_maps_the_bundle_names_onto_the_model(layers, gdn, attention):
    """At the release's size (on meta): the 177 lm.* tensors of ZONOS3-Mini-hf's model.safetensors (Zonos3MiniLM's
    names) fill every tensor of the model, the fused ones as views."""
    c = {**TINY, "dim": 1024, "n_heads": 16, "n_kv_heads": 4, "head_dim": 32, "gdn_heads": 4, "gdn_head_dim": 128,
         "ffn_hidden": 2048, "moe_hidden": 1536, "moe_routed_dim": 256, "n_experts": 64, "speaker_embedding_dim": 192,
         "n_layers": layers, "gdn_period": 4 if layers == 11 else 2}
    with torch.device("meta"):
        state = {f"lm.{k}": v for k, v in Zonos3MiniLM(c).state_dict().items()}
        ours = z3.Zonos3LM(our_config(c), OPS)
    assert z3.LMConfig() == our_config({**c, "n_layers": 11, "gdn_period": 4})
    mapped = z3.release_state({**state, "codec.x": torch.empty(1), "speaker_encoder.y": torch.empty(1)},
                              our_config(c))
    assert len(state) == (177 if layers == 11 else 2 * 7 + 2 * 8 + 2 + 3 * 7 + 19)
    assert {k: tuple(v.shape) for k, v in mapped.items()} == {k: tuple(v.shape) for k, v in ours.state_dict().items()}
    assert sum(ours.config.uses_gdn(i) for i in range(layers)) == gdn == layers - attention
    assert mapped["layers.3.attention.wkv.weight"].shape == (256, 1024)
    assert mapped["layers.0.feed_forward.w_in.weight"].shape == (4096, 1024)


# --- the sampler and the line ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("settings", [
    dict(SETTINGS),  # the release's
    dict(SETTINGS, top_p=1.0, top_k=4098),  # top-p and top-k off
    dict(SETTINGS, top_p=0.0, repetition_penalty=1.0),  # top-p 0 is off too; no penalty
    dict(SETTINGS, temperature=1.3, top_k=1),
])
@pytest.mark.parametrize("history", [0, 5, 120])
def test_sample_draws_as_zyphras_sampler(settings, history):
    g = generator(7)
    logits = torch.randn(N, 4098, generator=g) * 3
    logits[2, 4096] = 9.0  # an EOA in reach
    logits[:, 4097] = 20.0  # padding is never drawn
    rows = torch.randint(0, 4098, (history, N + 1), generator=g, dtype=torch.int32)
    reference = hf_sampling(penalty=settings["repetition_penalty"], temperature=settings["temperature"],
                            topk=settings["top_k"], top_p=settings["top_p"])
    sampling = z3.Sampling(**settings, penalty_window=96)
    penalized = torch.arange(N) < 6
    recent = torch.where(penalized & (rows[:, :N] < 4096), rows[:, :N].long(), -1)[-96:] if history else None
    temperature = torch.tensor([sampling.temperature]).clamp(min=1e-8)
    penalty = torch.tensor([sampling.repetition_penalty]).clamp(min=1.0)
    for seed in range(5):
        ours, theirs = generator(seed), generator(seed)
        got = z3.sample(logits, sampling, temperature, penalty, recent, ours)
        expected = _sample_row(logits, reference, rows, history, codebook_size=4096, pad=PAD, stop=EOA,
                               text_vocab=TEXT_PAD, generator=theirs)
        assert torch.equal(got, expected[:N].long()) and torch.equal(ours.get_state(), theirs.get_state())
        assert not (got == PAD).any()


@pytest.mark.parametrize("voice", ["embedding", "codes"])
@pytest.mark.parametrize("cfg", [1.0, 1.5])
def test_the_line_is_zyphras_generate_rows(zyphra_attention, cfg, voice):
    reference, c = reference_lm(period=1)
    ours = ours_from(reference, c)
    laid, embedding = tiny_prompt(voice=voice)
    cond, twin = reference_branches(laid, embedding, cfg, rate=14.0)
    expected, eos = generate_rows(reference, c, cond, twin, cfg_scale=cfg, sampling=hf_sampling(), seed=11,
                                  max_new_frames=60)
    with torch.no_grad():
        made = our_line(ours, laid, embedding, cfg, 11, 60, rate=14.0)
    assert eos is not None and not made.capped  # the line ended on its own, 10 rows after its first EOA
    assert torch.equal(made.frames, torch.stack(expected)[:, :N].long())


def scripted_line(eoa_rows, frames=30):
    """A Line on a stand-in model whose embeddings are zeros, its frames drawn from scripted logits: one code per
    codebook far above the rest (drawn for sure), EOA instead at the (row, codebook) of `eoa_rows`."""
    class Model:
        config = replace(z3.LMConfig(), dim=4)

        def embed(self, rows):
            return torch.zeros(1, len(rows), 4)

    s = type("Stand", (), {"device": torch.device("cpu"), "model": Model()})()
    sampling = z3.Sampling(**SETTINGS, penalty_window=96)
    line = z3.Line(s, None, 1.0, sampling, generator(0), frames)
    logits = []
    for i in range(frames):
        x = torch.full((1, N, 4098), -10.0)
        x[0, torch.arange(N), (torch.arange(N) * 7 + i) % 4096] = 10.0
        for row, codebook in eoa_rows:
            if row == i:
                x[0, codebook] = -10.0
                x[0, codebook, EOA] = 10.0
        logits.append(x)
    return line, logits


@pytest.mark.parametrize("eoa_rows, stop", [([(4, 3)], 14), ([(0, 0), (2, 9)], 10), ([], None)])
def test_the_line_ends_ten_rows_after_its_first_eoa(eoa_rows, stop):
    line, logits = scripted_line(eoa_rows)
    stops = [line.frame(x, i).stop for i, x in enumerate(logits)]
    assert (stops.index(True) if True in stops else None) == stop


def test_the_penalty_counts_codes_of_codebooks_0_to_5_only():
    line, logits = scripted_line([(1, 2), (1, 8)])
    for i, x in enumerate(logits[:3]):
        line.frame(x, i)
    codes = (torch.arange(N) * 7) % 4096
    assert torch.equal(line.history[0], torch.where(torch.arange(N) < 6, codes, -1))
    assert line.history[1, 2] == -1 and line.history[1, 8] == -1  # EOA counts nowhere
    assert (line.history[3:] == -1).all()


class FakeGraphs:
    """A stand-in for the CUDA functions (as tests/unit/models/test_tts_core_decode.py's): warm_up runs the step;
    capture runs nothing of it and replays it on the static buffers into a fixed output."""

    def __init__(self):
        self.captures = 0

    def warm_up(self, run):
        return run()

    def capture(self, run):
        self.captures += 1
        output = torch.empty(0)

        def replay():
            result = run()
            output.resize_(result.shape).copy_(result)

        return replay, output


def test_a_graphed_step_gives_the_eager_rows_across_lines_capturing_once(zyphra_attention, monkeypatch):
    reference, c = reference_lm(period=2)
    ours = ours_from(reference, c)
    graphs = FakeGraphs()
    real = z3.GraphedStep
    monkeypatch.setattr(z3, "GraphedStep", lambda step, example, weights: real(
        step, example, weights, warm_up=graphs.warm_up, capture=graphs.capture))
    made = {}
    with torch.no_grad():
        for kind in ("eager", "graphed"):
            s = speaker(ours)
            for voice, cfg in (("embedding", 1.5), ("codes", 1.5), ("codes", 1.0)):
                laid, embedding = tiny_prompt(voice=voice)
                rows = laid.rows.long()
                prompt = ours.embed(rows, embedding, (laid.lead, z3.condition_ids()))
                twin = None if cfg == 1 else ours.embed(rows[laid.lead:], None, (0, z3.condition_ids()))
                line = z3.Line(s, twin, cfg, z3.Sampling(**SETTINGS, penalty_window=96), generator(3), 20)
                step = s.graphed(1 if twin is None else 2) if kind == "graphed" else None
                made[kind, voice, cfg] = z3.decode.generate(line, prompt, z3.decode.Limits(20), step).frames
    assert all(torch.equal(made["eager", v, cfg], made["graphed", v, cfg]) for _, v, cfg in made)
    assert graphs.captures == 2  # one per batch size, kept across lines


# --- decoding -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("eoa", [[], [(12, 0)], [(12, 4), (14, 9)], [(15, 9), (16, 0)], [(2, 9)]])
def test_the_frames_decoded_are_zyphras_take(eoa):
    """From the first silence frame to the earliest EOA (its row less its codebook), else the last complete frame;
    nothing after the silence raises where take_codes decodes nothing."""
    laid, _ = tiny_prompt()
    silence = laid.rows[-3:]
    rows = torch.randint(0, 4096, (24, N), generator=generator(3), dtype=torch.int32)
    for row, codebook in eoa:
        rows[row, codebook] = EOA
    eos = min((row - codebook for row, codebook in eoa), default=None)
    expected, start = take_codes(TINY, [torch.cat((r, torch.tensor([TEXT_PAD], dtype=torch.int32))) for r in rows],
                                 None if eos is None else max(0, eos), silence)
    if not len(expected):
        with pytest.raises(ValueError, match="before saying anything"):
            z3.frames_to_decode(silence[:, :N], rows)
        return
    assert start == 0 and torch.equal(z3.frames_to_decode(silence[:, :N], rows), expected)


def test_the_output_stage_is_zyphras():
    wave = torch.randn(5000, generator=generator(2)) * 0.8
    assert torch.equal(z3.output_stage(wave), output_stage(wave))
    assert z3.output_stage(wave).abs().max() <= 1 and (wave.abs() > 1).any()


def test_the_cap_is_the_line_at_chars_per_second_and_the_flush():
    assert z3.max_frames("x" * 60, 2.0) == 30 * 15 + 11
    assert z3.max_frames("short", 4.0) == 2 * 15 + 11  # at least 2 s


# --- the engine -----------------------------------------------------------------------------------------------------

TINY_MECT = dict(channels=4, mels=16, hidden=8, experts=2, bottleneck=6, embedding=8,
                 stages=(((2, 4, 1, 1, 2),), ((2, 8, 2, 2, 2), (1, 8, 1, 2, 2)), ((1, 16, 2, 1, 1),)))
HOP = 12  # the tiny decoder's samples a frame


def tiny_decoders():
    def config(layers):
        return z3.ZacConfig(layers=layers, widths=(16, 12, 12), heads=(2, 2, 2), ffn=(24, 20, 20), context=(5, 6, 7),
                            codebook_size=4096, codebook_dim=4, latent=24, semantic_width=12, semantic_hidden=20,
                            semantic_depth=2, head_depth=2, head_hidden=20, n_ffts=(8, 12), head_hop=4, fir_kernel=3,
                            resample_orig=4, resample_new=3, resample_width=1)
    return {"keep2_plain": config((1, 1, 1)), "full_mr": config((2, 1, 1))}


def randomized(module, seed):
    """Every tensor random: 1-d ones in [0.75, 1.25) (BatchNorm variances positive), the others ~ 0.3 N(0, 1)."""
    g = generator(seed)
    with torch.no_grad():
        for t in module.parameters():
            t.copy_(torch.rand(t.shape, generator=g) * 0.5 + 0.75 if t.ndim == 1 else torch.randn(t.shape, generator=g) * 0.3)
    return module.eval()


def zac1_names(state):
    """A ZAC-1 decoder file's names for a Decoder state (zac.release_state's inverse): the quantizer groups, the folded
    1x1 convs as (g, v) with g = |v|, so folding them back gives the same weights."""
    out = {}
    for key, value in state.items():
        name = key.replace("to_external_kernel", "to_external.kernel")
        if key.startswith("quantizers."):
            index, rest = key.removeprefix("quantizers.").split(".", 1)
            group = "semantic_quantizer.quantizers.0" if index == "0" else f"quantizer.quantizers.{int(index) - 1}"
            name = f"quantizer.{group}.{rest.replace('codebook', 'codebook.weight')}"
        if name.endswith("out_proj.weight") or key == "semantic_head.2.weight":
            v = value[..., None].clone()
            out["codec." + name.removesuffix("weight") + "weight_v"] = v
            out["codec." + name.removesuffix("weight") + "weight_g"] = torch.norm_except_dim(v, 2, 0)
        else:
            out["codec." + name] = value
    return out


def superbpe(path):
    """A word-level tokenizer of 8192 ids ("w0" .. "w8191"), saved as a tokenizer.json."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    built = Tokenizer(models.WordLevel({f"w{i}": i for i in range(8192)}, unk_token="w0"))
    built.pre_tokenizer = pre_tokenizers.Whitespace()
    path.parent.mkdir(parents=True, exist_ok=True)
    built.save(str(path))


def save(state, path):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in state.items()}, str(path))


class Files:
    """The engine's files in `root` (the bundle's LM in bfloat16 as released, the routers' biases float32) and the
    modules they hold."""

    def __init__(self, root, period):
        self.root = root
        self.lm, self.c = reference_lm(period=period, dtype=torch.bfloat16)
        decoders = tiny_decoders()
        self.decoders = {name: randomized(z3.Decoder(config, OPS), 2 + i)
                         for i, (name, config) in enumerate(decoders.items())}
        self.encoder = randomized(z3.SpeakerEncoder(TINY_MECT, OPS), 4)
        self.codes = torch.randint(0, 4096, (20, N), generator=generator(6), dtype=torch.int32)
        bundle = {**{f"lm.{k}": v for k, v in self.lm.state_dict().items()},
                  **{f"codec.{k}": v for k, v in self.decoders["keep2_plain"].state_dict().items()},
                  **{f"speaker_encoder.{k}": v for k, v in self.encoder.state_dict().items()}}
        save(bundle, root / "Zyphra--ZONOS3-Mini-hf" / z3.BUNDLE)
        full_mr = zac1_names(self.decoders["full_mr"].state_dict())
        save(full_mr, root / "Zyphra--ZAC-1" / "zac-1-decoder-full_mr_fp32.safetensors")
        # its int8 ConvRot file: the stages' layer Linears (scripts/convert_tts_models.py; ConvRot of 4: the tiny widths)
        save(tts_fakes.int8_convrot(full_mr, ZAC_LINEARS.search, group=4),
             root / "Zyphra--ZAC-1" / "zac-1-decoder-full_mr_int8_convrot.safetensors")
        superbpe(root / "Zyphra--ZONOS3-Mini" / "lm/zonos3_mini/tokenizer/superbpe8192.json")
        save({"embedding": torch.randn(192, generator=generator(7)), "codes": self.codes},
             root / "Zyphra--ZONOS3-Mini" / "voices/Cillian.safetensors")


class Normalizer:
    """zyphra_textnorm standing in (not in the test environment): the text as it is, its calls recorded."""
    calls = []

    def normalize(self, text, grammar):
        self.calls.append((text, grammar))
        return text


def engine_fake(monkeypatch, tmp_path, period):
    fake = tts_fakes.install(monkeypatch, tmp_path)
    fake.files = Files(tmp_path / "files", period)
    fake.fetches = []

    def fetch(engine, repo, files):
        fake.fetches.append((engine, repo, tuple(files)))
        return str(fake.files.root / repo.replace("/", "--"))

    monkeypatch.setattr(z3, "fetch", fetch)
    monkeypatch.setattr(z3, "LM", our_config(fake.files.c))
    monkeypatch.setattr(z3, "DECODERS", tiny_decoders())
    monkeypatch.setattr(z3, "SPEAKER_ENCODER", TINY_MECT)
    monkeypatch.setattr(z3, "CAPACITY", 256)
    Normalizer.calls = []
    monkeypatch.setattr(z3, "_normalizer", lambda: Normalizer())
    return fake


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """The engine's files in tmp_path, fetched from there, its LM with Gated DeltaNet layers; ComfyUI's load
    recorded (tests/tts_fakes.py)."""
    return engine_fake(monkeypatch, tmp_path, period=2)


VOICE_SETTINGS = dict(language="per line — each line's own language", speaking_rate=0.0, cfg_scale=1.5,
                      temperature=0.75, top_k=80, top_p=0.69, repetition_penalty=2.4, chars_per_second=2.0, seed=3,
                      precision="BF16")
CLIP_RATE = 24000
LINE = "w7 w12 w3"


def clip(seconds=1.5, seed=8):
    samples = torch.randn(int(seconds * CLIP_RATE), generator=generator(seed)) * 0.1
    return tts.audio_dict(samples[None, None], CLIP_RATE)


def clone(**changes):
    return z3.Zonos3Engine().make_voice({**VOICE_SETTINGS, **changes}, clip())


def released(**changes):
    return z3.Zonos3Engine().make_voice({**VOICE_SETTINGS, "speaker": "Cillian — English, Irish, male", **changes},
                                        None)


def speak(voice, line=LINE, lang="en", style="", seed=5):
    return z3.Zonos3Engine().speak(voice, line, lang, style, seed)


def kept(precision="BF16"):
    return tts._loaded[("zonos3", "ZONOS3-Mini", precision, z3.DECODER)]


def reference_speech(files, laid, embedding, cfg, seed, frames, rate=None):
    """The reference pipeline: generate_rows on the bundle's LM, take_codes, the decoder (the bundle's keep2_plain;
    Zyphra's codec as tests/unit/models/test_tts_zonos3_modules.py holds it), output_stage."""
    cond, twin = reference_branches(laid, embedding, cfg, rate)
    rows, eos = generate_rows(files.lm, files.c, cond, twin, cfg_scale=cfg, sampling=hf_sampling(), seed=seed,
                              max_new_frames=frames)
    take, _ = take_codes(files.c, rows, eos, laid.rows[-3:])
    with torch.no_grad():
        return output_stage(files.decoders["keep2_plain"](take))


@pytest.mark.parametrize("cfg", [1.0, 1.5])
@pytest.mark.parametrize("kind", ["clone", "voice"])
def test_the_engine_speaks_as_zyphras_pipeline(monkeypatch, tmp_path, zyphra_attention, kind, cfg):
    fake = engine_fake(monkeypatch, tmp_path, period=1)
    voice = clone(cfg_scale=cfg) if kind == "clone" else released(cfg_scale=cfg)
    samples, rate = speak(voice)
    ids = [2, 11, 16, 7, 3]  # BOS, w7 w12 w3 + 4, EOS
    if kind == "clone":
        with torch.no_grad():
            embedding = fake.files.encoder(z3.resample_samples(clip()["waveform"][0, 0], CLIP_RATE, 16000))
        assert torch.equal(voice["prompt"]["embedding"], embedding) and voice["prompt"]["codes"] is None
        laid = z3.prompt(ids, True)
    else:
        embedding = None
        assert torch.equal(voice["prompt"]["codes"], fake.files.codes) and voice["prompt"]["embedding"] is None
        laid = z3.prompt(ids, False, fake.files.codes)
    expected = reference_speech(fake.files, laid, embedding, cfg, 5, z3.max_frames(LINE, 2.0))
    assert rate == 44100 and samples.dtype == torch.float32 and samples.dim() == 1
    assert len(samples) % HOP == 0 and torch.equal(samples, expected)
    assert Normalizer.calls == [(LINE, "en")]


def test_the_files_each_voice_reads(fake):
    clone()
    assert fake.fetches == [("zonos3", z3.BUNDLE_REPO, (z3.BUNDLE,)), ("zonos3", z3.MAIN_REPO, (z3.TOKENIZER,))]
    loaded = kept()
    assert list(loaded.weights) == ["lm", "decoder", "encoder"] and fake.loads == ["ZONOS3-Mini (BF16, keep2_plain "
                                                                                    "decoder)"]
    model = loaded.weights["lm"]
    assert model.multi_output.weight.dtype == torch.bfloat16
    assert model.layers[1].feed_forward.router.balancing_biases.dtype == torch.float32
    assert all(p.dtype == torch.float32 for name in ("decoder", "encoder") for p in loaded.weights[name].parameters())
    assert loaded.weights["decoder"].config.layers == (1, 1, 1)
    fake.fetches.clear()
    v = released()
    assert fake.fetches == [("zonos3", z3.MAIN_REPO, ("voices/Cillian.safetensors",))]
    assert v["load"] == {"precision": "BF16"} and v["lang"] == "" and v["seed"] == 3
    assert v["params"] == {k: VOICE_SETTINGS[k] for k in ("speaking_rate", "cfg_scale", "temperature", "top_k",
                                                         "top_p", "repetition_penalty", "chars_per_second")}


@pytest.mark.parametrize("precision, name", [("BF16", "zac-1-decoder-full_mr_fp32.safetensors"),
                                             ("INT8 ConvRot", "zac-1-decoder-full_mr_int8_convrot.safetensors")])
def test_the_full_mr_decoder_loads_from_its_own_file(fake, monkeypatch, precision, name):
    from comfy.quant_ops import QuantizedTensor

    monkeypatch.setattr(z3, "DECODER", "full_mr")
    v = clone(precision=precision)
    assert ("zonos3", z3.ZAC_REPO, (name,)) in fake.fetches and v["load"] == {"precision": precision}
    decoder = kept(precision).weights["decoder"]
    assert decoder.config.layers == (2, 1, 1)
    # the stages' layer Linears on core's int8 layers in the int8 file, the projections and heads float32 in both
    layers = [decoder.stages[0].layers[0].qkv, decoder.stages[0].layers[1].ffn[0]]
    assert all(isinstance(layer.weight, QuantizedTensor) == (precision == "INT8 ConvRot") for layer in layers)
    assert decoder.stages[0].input_proj.weight.dtype == torch.float32
    if precision == "BF16":
        for key, tensor in fake.files.decoders["full_mr"].state_dict().items():
            torch.testing.assert_close(decoder.state_dict()[key], tensor, rtol=1e-6, atol=1e-7)  # weight norm folded
    samples, _ = speak(v)
    assert len(samples) % HOP == 0 and torch.isfinite(samples).all()


ZAC_LINEARS = re.compile(r"\.layers\.\d+\.(qkv|attention_out|ffn\.\d+|ffn[12]\.(intermediate|output)_dense"
                         r"|self_attn\.linear_(q|k|v|out))\.weight$")


@pytest.mark.parametrize("precision", ["INT8 ConvRot", "BF16"])
def test_the_zac1_encoder_of_each_precision_encodes_a_clip(fake, monkeypatch, precision):
    """The ZAC-1 encoder from the file of the voice's precision: the release's (the codec float32, its teacher bf16) or
    its int8 ConvRot file (the codec's and the teacher's layer Linears): the codec on operations computing in float32,
    the teacher in bf16, each critical layer as released; a clip's codes under bf16 autocast."""
    from comfy.quant_ops import QuantizedTensor

    import test_tts_zonos3_encoder as enc

    codec = enc.randomize(enc.EncoderModel(enc.TINY_REFERENCE).eval(), 0)
    teacher = enc.reference_teacher(1, torch.bfloat16)
    state = ({f"codec.{k}": v for k, v in codec.state_dict().items()}
             | {f"teacher.{k}": v for k, v in teacher.model.state_dict().items()})
    if precision == "INT8 ConvRot":
        state = tts_fakes.int8_convrot(state, ZAC_LINEARS.search, group=4)
    save(state, fake.files.root / "Zyphra--ZAC-1" / z3.ENCODERS[precision])
    monkeypatch.setattr(z3, "ENCODER_CONFIG", enc.tiny_config(8, 4))
    monkeypatch.setattr(z3, "TEACHER_CONFIG", enc.tiny_teacher_config())
    codes = z3.encode(clip(0.8), 0.8, precision)
    assert fake.fetches[-1] == ("zonos3", z3.ZAC_REPO, (z3.ENCODERS[precision],))
    assert codes.shape == (math.ceil(0.8 * 44100 / enc.z3e.HOP), 10) and codes.dtype == torch.int32
    _, model = z3._encoder_model(precision)
    quantized = [model.codec.encoder[4].layers[0].qkv, model.teacher.encoder.layers[0].ffn1.intermediate_dense]
    assert all(isinstance(layer.weight, QuantizedTensor) == (precision == "INT8 ConvRot") for layer in quantized)
    assert model.codec.encoder[4].input_proj.weight.dtype == torch.float32
    assert model.teacher.feature_projection.projection.weight.dtype == torch.bfloat16


def test_one_generator_per_line_and_nothing_from_the_global_one(fake):
    v = clone()
    rng = torch.random.get_rng_state()
    first, _ = speak(v, seed=5)
    assert torch.equal(torch.random.get_rng_state(), rng)
    again, _ = speak(v, seed=5)
    other, _ = speak(v, seed=6)
    assert torch.equal(first, again)
    assert first.shape != other.shape or not torch.equal(first, other)


def test_the_caches_leave_with_the_weights_and_come_back(fake):
    v = released()
    before, _ = speak(v)
    loaded = kept()
    s = loaded.runtime.speaker
    held = s.nbytes()
    assert held == 2 * (2 * 2 * 1 * 2 * 256 * 8 * 2) + 2 * 2 * 2 * 16 * 16 * 4 + 2 * 2 * 3 * 32 * 3 * 2
    resets = []
    for graph in s.graphs.values():
        graph.reset = lambda: resets.append(True)
    loaded.patcher.detach(unpatch_all=True)  # ComfyUI evicts it for another model
    assert s.nbytes() == 0 and resets == [True]
    after, _ = speak(v)  # loaded back: the caches with it
    assert s.nbytes() == held and torch.equal(before, after)
    loaded.patcher.detach(unpatch_all=False)  # only let go of: the weights stay, so do the caches
    assert s.nbytes() == held


def test_a_line_that_reaches_its_cap_or_the_caches_end_raises(fake, monkeypatch):
    v = clone()
    real = z3.decode.generate
    monkeypatch.setattr(z3.decode, "generate", lambda *a: real(*a)._replace(capped=True))
    with pytest.raises(ValueError, match=r"reached its 79-row cap \(5.3 s\).*lower chars_per_second"):
        speak(v)
    monkeypatch.setattr(z3, "CAPACITY", 30)
    tts._loaded.clear()
    v = clone()
    with pytest.raises(ValueError, match="end of its 30 positions"):
        speak(v)
    monkeypatch.setattr(z3, "CAPACITY", 10)
    tts._loaded.clear()
    v = clone()
    with pytest.raises(ValueError, match="holds 10 positions and this line's prompt takes 12"):
        speak(v)


@pytest.mark.parametrize("changes, reference, match", [
    ({"speaker": "Cillian — English, Irish, male"}, True, "one of the two"),
    ({}, False, "one of the two"),
    ({"language": "xx — Nowhere"}, True, "unknown ZONOS3-Mini language"),
    ({"speaker": "Nobody"}, False, "no voice 'Nobody'"),
])
def test_what_a_voice_refuses(fake, changes, reference, match):
    with pytest.raises(ValueError, match=match):
        z3.Zonos3Engine().make_voice({**VOICE_SETTINGS, **changes}, clip() if reference else None)


def test_the_language_and_speaker_choices():
    assert z3.language_code(z3.PER_LINE) == "" and z3.language_code("tr — Turkish") == "tr"
    assert len(z3.LANGUAGES) == 43 and "no" in z3.LANGUAGES
    assert len(z3.SPEAKER_LABELS) == 27
    assert z3.speaker_name("Cillian — English, Irish, male") == "Cillian"
    assert z3.speaker_name("Gaspard — French, male") == "Gaspard"
    engine = z3.Zonos3Engine()
    assert engine.language({}, "pt-BR") == "pt-BR"
    with pytest.raises(ValueError, match="does not speak 'xx'"):
        engine.language({}, "xx")


def test_a_style_is_logged_unused_and_an_empty_line_refused(fake, caplog):
    v = clone(language="en — English")
    assert v["lang"] == "en"
    speak(v, style="cheerful")
    assert "takes no style" in caplog.text
    with pytest.raises(ValueError, match="empty line"):
        speak(v, line="  ")
