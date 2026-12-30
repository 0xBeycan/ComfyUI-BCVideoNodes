# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/reference/lm.py (Zonos3LM: full_attnres_route,
# rope_interleaved, _global_attention, _masked_heads, _feed_forward, _replace_rows, grow, append_text_rows, forward
# with hidden_deltas and accents), model/src/zonos3/tts/sampler.py (sample_tts, apply_top_p, apply_min_p,
# apply_repetition_penalty), model/src/zonos3/tts/delay.py (apply_cold_start_delay), model/src/zonos3/reference/
# synth.py (generate_rows, sample_row), and
# Zyphra/ZONOS3-Mini-hf (e39d30d, MIT): modeling_zonos3.py (Zonos3MiniLM: its grouped MoE experts and parameter names;
# _sample_row).
# Modified: ported onto this pack's layers.
"""ZONOS3-Mini's language model and its autoregressive line.

The model (Zonos3LM): a prompt row is the sum of 11 embeddings (10 codebooks, the text column; the speaker and
condition rows replaced, text.py), normalised without a weight. Eleven layers, each an attention-like sublayer and a
feed-forward one: Gated DeltaNet (gdn.py) in every layer but every gdn_period-th, which is global attention (16 query
heads over 4 key/value heads of 32, queries and keys RMS-normalised, the queries scaled by a learned per-head
temperature, interleaved RoPE, the output gated per head by a sigmoid); a dense SwiGLU in layer 0, a latent MoE after
it (the router on an RMS-normalised input, top-2 of 64 experts picked with balancing biases and weighted by the softmax
of their plain logits, run in a 256-d latent). Full AttnRes replaces the residual stream: each sublayer reads a learned
softmax mix of the embedding and every earlier sublayer output (the bank), and so does the head: one Linear to 10 x
4098 logits, tanh-softcapped at 15.

Parameter names are those of the ZONOS3-Mini-hf bundle below `lm.` (Zyphra's model.pth), through release_state. The
model computes in its weights' dtype (bfloat16 as released; the routers' balancing biases float32), every Linear and
norm from the `operations` passed in (comfy.ops), as the reference computes them op for op: torch's rms_norm, SDPA,
sums in the reference's order. The global attention calls the core's attend (blocks.attend), which reads the key/value
heads in place where Zyphra repeats them: a few float32 ulps apart.

The line (Speaker, Line): the prompt prefilled, then one row per step; with speaker CFG the line's twin (its prompt
without the speaker, conditions unknown) runs beside it as a second batch row with its own KV cache, `lead` positions
behind, and the two rows' logits are mixed (sampling.cfg). Each row is drawn as Zyphra's sampler draws it (sample). The
line's last row is the 10th after the first row with its stop id in any codebook (synth.generate_rows' countdown):
EOA for an utterance, the span-end id for a speech-edit fill (which reads the grown head and the extra rows, extend /
grow). What Zyphra's runtime adds on top runs here too: hidden-space steering (a delta added to Full AttnRes bank
sources of each generated row, Steering), a LoRA adapter beside the layers (adapter.py), min_frames, the cold-start
delay, LACI's stop boost and probe. The one-row step reads no device value on the host and keeps every tensor it holds
at a fixed address: on CUDA it runs as a CUDA graph (decode.GraphedStep), one per kind of line."""
import functools
import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F

from ..common.tts import blocks, decode, sampling
from ..common.tts.kv_cache import KVCache
from .adapter import adapted
from .gdn import GatedDeltaNet, GDNCache, from_reference
from .probe import clip_window, probe_weight, readout
from .text import CODEBOOK_SIZE, CODEBOOKS, EOA, PAD, SPAN_END, TEXT_PAD

VOCAB = CODEBOOK_SIZE + 2  # a codebook's ids: the codes, EOA, PAD (the grown vocabulary adds SPAN_END after them)
QK_EPS = 1e-6  # the global attention's query and key RMSNorm (no weight)
PENALIZED_CODEBOOKS = 6  # the repetition penalty counts codebooks 0..5 (Zyphra's repetition_codebooks)


@dataclass(frozen=True)
class LMConfig:
    """The language model's sizes; the defaults are the release's (ZONOS3-Mini-hf config.json, "lm")."""
    dim: int = 1024
    layers: int = 11
    gdn_period: int = 4  # layer i is global attention when (i + 1) % gdn_period == 0, else Gated DeltaNet
    heads: int = 16
    kv_heads: int = 4
    head_dim: int = 32
    gdn_heads: int = 4
    gdn_head_dim: int = 128
    gdn_kernel: int = 4
    ffn: int = 2048  # layer 0's dense SwiGLU
    experts: int = 64
    topk: int = 2
    moe_hidden: int = 1536
    moe_dim: int = 256  # the latent the experts run in
    conditions: tuple = (10, 10, 30)  # the buckets of each condition table (loudness, fmax, speaking rate) + unknown
    speaker_dim: int = 192
    text_rows: int = TEXT_PAD + 1
    eps: float = 1e-5
    rope_theta: float = 10000.0
    softcap: float = 15.0

    def uses_gdn(self, layer: int) -> bool:
        return (layer + 1) % self.gdn_period != 0

    def count(self, gdn: bool) -> int:
        """How many layers are Gated DeltaNet (`gdn`) or global attention."""
        return sum(self.uses_gdn(i) == gdn for i in range(self.layers))


def rope(x, positions, theta):
    """x [T, heads, head_dim] rotated in interleaved pairs at the long `positions` [T], in float32, back in x's
    dtype."""
    dim = x.shape[-1]
    frequencies = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=x.device) / dim)
    angles = positions.float()[:, None] * frequencies[None, :]
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
    pairs = x.float().reshape(*x.shape[:-1], dim // 2, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


class Attention(torch.nn.Module):
    """A global attention layer (layer `index` of the model). Each batch row is a branch with its own KV cache and
    start position. With a probe (LACI) the line's queries are kept for its readout, and the heads its windows mask
    read only their window of the text (masked)."""

    def __init__(self, c: LMConfig, operations, index: int = 0):
        super().__init__()
        self.index = index
        self.heads, self.kv_heads, self.head_dim, self.theta = c.heads, c.kv_heads, c.head_dim, c.rope_theta
        self.wq = operations.Linear(c.dim, c.heads * c.head_dim, bias=False)
        self.wkv = operations.Linear(c.dim, 2 * c.kv_heads * c.head_dim, bias=False)
        self.wo = operations.Linear(c.heads * c.head_dim, c.dim, bias=False)
        self.temp = torch.nn.Parameter(torch.empty(1, c.heads, 1), requires_grad=False)
        self.gater = operations.Linear(c.dim, c.heads, bias=False)

    def forward(self, x, starts, kv, slot, probe=None):
        batch, tokens, _ = x.shape
        heads, dim = self.heads, self.head_dim
        gate = adapted(self.gater, x).sigmoid()
        q = adapted(self.wq, x).view(batch, tokens, heads, dim)
        k, v = adapted(self.wkv, x).view(batch, tokens, 2, self.kv_heads, dim).unbind(2)
        q = F.rms_norm(q, (dim,), eps=QK_EPS) * self.temp.abs().view(1, heads, 1)
        k = F.rms_norm(k, (dim,), eps=QK_EPS)
        out = torch.empty_like(q)
        for b, (cache, start) in enumerate(zip(kv, starts)):
            positions = start + torch.arange(tokens, device=x.device)
            keys, values = cache.update(slot, rope(k[b], positions, self.theta).transpose(0, 1)[None],
                                        v[b].transpose(0, 1)[None], start)
            mask = torch.arange(keys.shape[2], device=x.device) <= positions[:, None]
            query = rope(q[b], positions, self.theta).transpose(0, 1)[None]
            out[b] = blocks.attend(query, keys, values, mask, False)[0].transpose(0, 1)
            if probe is not None and b == 0:
                probe.queries[self.index] = query[0]
                if probe.windows:
                    out[0] = self.masked(query[0], keys[0], values[0], mask, out[0], probe)
        return adapted(self.wo, (out * gate.unsqueeze(-1)).reshape(batch, tokens, heads * dim))


    def masked(self, q, k, v, causal, out, probe):
        """Zyphra's ACI hard mask (reference lm.py _masked_heads): each masked head of this layer recomputed over the
        visible keys with the text keys outside its window (clipped to the text) at -inf, in float32. q [heads, T, D],
        k and v [kv_heads, S, D], out [T, heads, D]. A probed line runs eager, so the visible length is read here: the
        cache's capacity beyond it would change the products' summation order."""
        visible = int(causal.sum(-1).max())
        k, v, causal = k[:, :visible], v[:, :visible], causal[:, :visible]
        rep = self.heads // self.kv_heads
        index = torch.arange(visible, device=q.device) - probe.text_start
        in_text = (index >= 0) & (index < probe.text_len)
        out = out.clone()
        for (layer, head), window in probe.windows.items():
            if layer != self.index:
                continue
            lo, hi = clip_window(window, probe.text_len)
            outside = in_text & ((index < lo) | (index > hi))
            logits = (q[head].float() @ k[head // rep].float().T) * self.head_dim ** -0.5
            weights = torch.softmax(logits.masked_fill(outside[None, :] | ~causal, float("-inf")), dim=-1)
            out[:, head] = (weights @ v[head // rep].float()).to(out.dtype)
        return out


class Dense(torch.nn.Module):
    """Layer 0's feed-forward: w_in's first half times SiLU of its second."""

    def __init__(self, c: LMConfig, operations):
        super().__init__()
        self.hidden = c.ffn
        self.w_in = operations.Linear(c.dim, 2 * c.ffn, bias=False)
        self.w_out = operations.Linear(c.ffn, c.dim, bias=False)

    def forward(self, x):
        flat = adapted(self.w_in, x)
        return adapted(self.w_out, flat[..., :self.hidden] * F.silu(flat[..., self.hidden:]))


class Experts(torch.nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        # gate_up_proj's rows [0, moe_hidden) are the gate, the rest the up projection
        self.gate_up_proj = torch.nn.Parameter(torch.empty(c.experts, 2 * c.moe_hidden, c.moe_dim), requires_grad=False)
        self.down_proj = torch.nn.Parameter(torch.empty(c.experts, c.moe_dim, c.moe_hidden), requires_grad=False)


class Router(torch.nn.Module):
    def __init__(self, c: LMConfig, operations):
        super().__init__()
        self.router_linear = operations.Linear(c.dim, c.experts, bias=False)
        self.rmsnorm_eda = operations.RMSNorm(c.dim, eps=c.eps)
        self.balancing_biases = torch.nn.Parameter(torch.empty(c.experts), requires_grad=False)


class MoE(torch.nn.Module):
    """The latent MoE: top-k experts per token, each token's expert outputs weighted, rounded to the model's dtype and
    summed rank by rank (the reference's accumulation). An attached adapter (adapter.attach) shifts the router's
    balancing biases and each routed pair's gate/up pre-activation and expert output (its w13 rows interleave gate and
    up, Zyphra's SonicExperts layout)."""

    def __init__(self, c: LMConfig, operations):
        super().__init__()
        self.topk, self.hidden = c.topk, c.moe_hidden
        self.experts = Experts(c)
        self.latent_down = operations.Linear(c.dim, c.moe_dim, bias=False)
        self.latent_up = operations.Linear(c.moe_dim, c.dim, bias=False)
        self.router = Router(c, operations)

    def forward(self, x):
        router = self.router
        logits = adapted(router.router_linear, router.rmsnorm_eda(x)).float()
        bias = router.balancing_biases.float()
        shift = router.__dict__.get("shift")
        if shift is not None:
            bias = bias + shift[1] * shift[0]
        choices = torch.topk(logits - bias, self.topk, -1).indices
        weights = logits.gather(-1, choices).softmax(-1)
        latent = adapted(self.latent_down, x)
        flat = latent.reshape(-1, latent.shape[-1])
        run = self.picked if x.shape[1] == 1 else self.grouped
        ranked = run(flat, choices.reshape(-1, self.topk), weights.reshape(-1, self.topk))
        out = torch.zeros_like(flat)
        for rank in range(self.topk):
            out = out + ranked[rank]
        return adapted(self.latent_up, out.view(latent.shape))

    def expert(self, latent, gate_up, down, lora=None):
        """The expert of weights `gate_up`, `down` on `latent` [n, moe_dim]; `lora`: its factors (w13 up, w13 down,
        w2 up, w2 down) and the strength, applied row by row as Zyphra's runtime does."""
        h = F.linear(latent, gate_up)
        gate, up = h[:, :self.hidden], h[:, self.hidden:]
        if lora is not None:
            (up13, down13, up2, down2), strength = lora
            shift = strength * (self._shift(latent, up13, down13))
            gate, up = gate + shift[:, 0::2], up + shift[:, 1::2]
        hidden = F.silu(gate) * up
        out = F.linear(hidden, down)
        if lora is not None:
            out = out + strength * self._shift(hidden, up2, down2)
        return out

    @staticmethod
    def _shift(rows, up, down):
        """up @ (down @ row) for each of `rows` [n, in]: one row as Zyphra computes it (matrix-vector products),
        several as matrix products (a prompt's tokens of one expert, a float32 rounding apart)."""
        if rows.shape[0] == 1:
            return (up @ (down @ rows[0]))[None]
        return (rows @ down.T) @ up.T

    def _factors(self, index):
        """The attached expert factors of the experts `index` (a long tensor or an int), or None."""
        lora = self.__dict__.get("lora")
        if lora is None:
            return None
        factors, strength = lora
        (up13, down13), (up2, down2) = factors["w13"], factors["w2"]
        return (up13[index], down13[index], up2[index], down2[index]), strength

    def picked(self, latent, choices, weights):
        """One step's tokens, graph-safe: the picked experts' weights gathered by index, each (token, rank) one
        matmul of one row, as the reference runs it. ponytail: the gather copies the picked experts' weights every
        step; a grouped-GEMM kernel if the pod shows the MoE dominates the step."""
        ranked = latent.new_empty((self.topk, *latent.shape))
        flat = choices.flatten()
        gate_up, down = self.experts.gate_up_proj.index_select(0, flat), self.experts.down_proj.index_select(0, flat)
        factors = self._factors(flat)
        for token in range(latent.shape[0]):
            for rank in range(self.topk):
                i = token * self.topk + rank
                lora = None if factors is None else (tuple(f[i] for f in factors[0]), factors[1])
                out = self.expert(latent[token:token + 1], gate_up[i], down[i], lora)
                ranked[rank, token:token + 1] = (out.float() * weights[token, rank]).to(latent.dtype)
        return ranked

    def grouped(self, latent, choices, weights):
        """A prompt's tokens, expert by expert (ZONOS3-Mini-hf's grouping; it reads the picked experts on the host)."""
        ranked = latent.new_zeros((self.topk, *latent.shape))
        for expert in torch.unique(choices).tolist():
            token, rank = (choices == expert).nonzero(as_tuple=True)
            out = self.expert(latent[token], self.experts.gate_up_proj[expert], self.experts.down_proj[expert],
                              self._factors(expert))
            ranked[rank, token] = (out.float() * weights[token, rank, None]).to(latent.dtype)
        return ranked


class Layer(torch.nn.Module):
    def __init__(self, c: LMConfig, index: int, operations):
        super().__init__()
        self.attention_norm = operations.RMSNorm(c.dim, eps=c.eps)
        self.ffn_norm = operations.RMSNorm(c.dim, eps=c.eps)
        self.attention = (GatedDeltaNet(c.dim, c.gdn_heads, c.gdn_head_dim, c.gdn_kernel, operations)
                          if c.uses_gdn(index) else Attention(c, operations, index))
        self.feed_forward = Dense(c, operations) if index == 0 else MoE(c, operations)


class Embedders(torch.nn.Module):
    """A row's embedding tables: the 10 codebooks' (codes, EOA, PAD), then the text column's."""

    def __init__(self, c: LMConfig, operations):
        super().__init__()
        self.embedders = torch.nn.ModuleList([operations.Embedding(VOCAB, c.dim) for _ in range(CODEBOOKS)]
                                             + [operations.Embedding(c.text_rows, c.dim)])


class Zonos3LM(torch.nn.Module):
    """The language model. Besides the release's tensors it may hold extra rows (extend, grow): the text table's
    extra rows (the speech-edit markers, then Zyphra's phoneme, start and pause rows) and, for speech editing, the
    span-end id's row in each codebook's table and in each block of the head. A line that never reads or samples them
    computes exactly what the release model computes; a line that does (grown) reads the head's blocks 4099 wide."""

    def __init__(self, config: LMConfig, operations):
        super().__init__()
        c = self.config = config
        self.multi_embedder = Embedders(c, operations)
        self.layers = torch.nn.ModuleList(Layer(c, i, operations) for i in range(c.layers))
        self.out_norm = operations.RMSNorm(c.dim, eps=c.eps)
        self.multi_output = operations.Linear(c.dim, CODEBOOKS * VOCAB, bias=False)
        self.block_attnres_queries = torch.nn.Parameter(torch.empty(2 * c.layers + 1, c.dim), requires_grad=False)
        self.speaker_projection = operations.Linear(c.speaker_dim, c.dim, bias=True)
        self.condition_embeddings = torch.nn.ModuleList(operations.Embedding(n + 1, c.dim) for n in c.conditions)
        # each layer's slot in its kind's cache: the GDN cache for Gated DeltaNet layers, the KV cache for the others
        self.slots = [sum(c.uses_gdn(j) == c.uses_gdn(i) for j in range(i)) for i in range(c.layers)]
        self.text_extra = self.audio_extra = self.head_extra = None
        self.head_lora = self.adapter = None
        self._grown_head = None  # (the head weight's address, the grown head [codebooks * (VOCAB + 1), dim])

    def extend(self, markers: int, rows: torch.Tensor | None):
        """Gives the text table its extra rows (call before the model is placed): `markers` speech-edit marker rows
        (ids TEXT_PAD + 1 + j, zero until grow() fills them) then `rows` [n, dim] (Zyphra's phoneme, start and pause
        rows, ids after the markers), and the span-end rows of the codebook tables and the head (zero until grow)."""
        dim, dtype = self.config.dim, self.multi_output.weight.dtype
        text = torch.zeros(markers, dim, dtype=dtype)
        if rows is not None:
            text = torch.cat((text, rows.to(dtype)))
        self.text_extra = torch.nn.Parameter(text, requires_grad=False)
        self.audio_extra = torch.nn.Parameter(torch.zeros(CODEBOOKS, dim, dtype=dtype), requires_grad=False)
        self.head_extra = torch.nn.Parameter(torch.zeros(CODEBOOKS, dim, dtype=dtype), requires_grad=False)

    def grow(self, grown):
        """Fills the speech-edit rows with a `/3` adapter's GrownVocabulary (adapter.py) in place (no tensor moves):
        the span-end row of each codebook table and head block and the marker rows of the text table."""
        if grown.span_end_id != SPAN_END:
            raise ValueError(f"the adapter's span-end id is {grown.span_end_id}, this model's {SPAN_END}")
        markers = grown.rows[f"multi_embedder.embedders.{CODEBOOKS}.weight"]
        text, audio, head = self.text_extra, self.audio_extra, self.head_extra
        if text is None or audio is None or head is None or markers.shape[0] > text.shape[0]:
            raise ValueError("the model has no room for the adapter's edit-marker rows: extend() it first")
        with torch.no_grad():
            for i in range(CODEBOOKS):
                audio[i].copy_(grown.rows[f"multi_embedder.embedders.{i}.weight"][0])
            head.copy_(grown.rows["multi_output.weight"])
            text[:markers.shape[0]].copy_(markers)
        self._grown_head = None

    def _lookup(self, table, extra, ids):
        """table's rows of `ids`, the ids past its rows read from `extra` (rows [n, dim]); exact."""
        if extra is None:
            return table(ids)
        size = table.weight.shape[0]
        out = table(ids.clamp(max=size - 1))
        more = F.embedding((ids - size).clamp(0, extra.shape[0] - 1), extra.to(out.device, out.dtype))
        return torch.where((ids >= size)[..., None], more, out)

    def embed(self, rows, speaker=None, conditions=None):
        """The input [1, T, dim] of rows [T, 11] (long ids on the model's device): the sum of their 11 embeddings
        (an id past a table's rows read from its extra rows); `speaker` (the 192-d speaker embedding) replaces row 0
        through the speaker projection, `conditions` (the first condition row, its buckets) the condition rows with a
        row of each condition table."""
        tables = self.multi_embedder.embedders
        x = sum(self._lookup(table, None if self.audio_extra is None else self.audio_extra[i:i + 1], rows[:, i])
                for i, table in enumerate(tables[:CODEBOOKS]))
        x = x + self._lookup(tables[CODEBOOKS], self.text_extra, rows[:, CODEBOOKS])
        if speaker is not None:
            projection = self.speaker_projection
            x[0] = projection(speaker.to(x.device, projection.weight.dtype)).to(x.dtype)
        if conditions is not None:
            first, buckets = conditions
            for i, (table, bucket) in enumerate(zip(self.condition_embeddings, buckets)):
                x[first + i] = cast(torch.nn.Embedding, table).weight[bucket]
        return x[None]

    def mix(self, bank, count, query):
        """Full AttnRes: the softmax mix of the first `count` sources of `bank` [sources, B, T, dim], scored by query
        row `query` against each source RMS-normalised."""
        sources = bank[:count]
        keys = F.rms_norm(sources, (sources.shape[-1],), eps=self.config.eps)
        scores = (keys * self.block_attnres_queries[query]).sum(-1, dtype=torch.float32)
        return (sources * scores.softmax(0).to(sources.dtype).unsqueeze(-1)).sum(0)

    def grown_head(self):
        """The head with each codebook block's span-end row after its rows [codebooks * (VOCAB + 1), dim], as Zyphra's
        grown model holds it; made once per placement of the head."""
        weight, head = self.multi_output.weight, self.head_extra
        if head is None:
            raise ValueError("the model has no span-end rows: extend() and grow() it first")
        if self._grown_head is None or self._grown_head[0] != weight.data_ptr():
            extra = head.to(weight.device, weight.dtype)
            grown = torch.cat((weight.view(CODEBOOKS, VOCAB, -1), extra[:, None]), 1).reshape(-1, weight.shape[1])
            self._grown_head = (weight.data_ptr(), grown)
        return self._grown_head[1]

    def head(self, h, grown=False):
        """The softcapped logits [B, codebooks, VOCAB (+ 1 grown)] of the normalised last rows h [B, 1, dim], the
        attached adapter's head shift included."""
        c = self.config
        logits = F.linear(h, self.grown_head()) if grown else self.multi_output(h)
        if self.head_lora is not None:
            down, up, strength = self.head_lora
            logits = logits + ((h @ down.T) * strength) @ up
        logits = logits.view(h.shape[0], CODEBOOKS, -1)
        return c.softcap * torch.tanh(logits / c.softcap)

    def forward(self, embeds, starts, kv, gdn, rows, steer=None, grown=False, probe=None):
        """The softcapped logits [B, 10, 4098 (4099 grown)] of the last position of `embeds` [B, T, dim] (embed's): B
        branches, branch b at positions starts[b]..starts[b]+T-1 (an int, or a long tensor [1] in a step) with its KV
        cache kv[b], every GDN layer's state in batch rows `rows` (a slice) of `gdn` (a GDNCache); the caches are
        updated in place. `steer`: (sources, delta [n, S, dim], n) adds delta[:, j] to bank source sources[j] of the
        first n branches as it is written (Zyphra's hidden-space steering of a generated row); `probe`: LACI's (its
        queries and masked heads, Attention)."""
        c = self.config
        batch, tokens, dim = embeds.shape
        bank = embeds.new_empty((2 * c.layers + 1, batch, tokens, dim))
        steered = {} if steer is None else {source: j for j, source in enumerate(steer[0])}

        def put(source, value):
            j = steered.get(source)
            if j is None or steer is None:
                bank[source] = value
                return
            n = steer[2]
            bank[source, :n] = value[:n] + steer[1][:n, j, None, :].to(value.dtype)
            bank[source, n:] = value[n:]

        put(0, F.rms_norm(embeds, (dim,), eps=c.eps))
        for i, layer in enumerate(cast(list[Layer], self.layers)):
            h = layer.attention_norm(self.mix(bank, 2 * i + 1, 2 * i))
            slot = self.slots[i]
            if isinstance(layer.attention, GatedDeltaNet):
                put(2 * i + 1, layer.attention(h, gdn.state[slot, rows], gdn.history[slot, rows]))
            else:
                put(2 * i + 1, layer.attention(h, starts, kv, slot, probe))
            put(2 * i + 2, layer.feed_forward(layer.ffn_norm(self.mix(bank, 2 * i + 2, 2 * i + 1))))
        h = self.out_norm(self.mix(bank[:, :, -1:], len(bank), len(bank) - 1))
        return self.head(h, grown)


def release_state(state: dict, config: LMConfig) -> dict:
    """The language model's tensors of a ZONOS3-Mini-hf bundle (model_bf16_fp32.safetensors, below `lm.`) under
    Zonos3LM's names: each Gated DeltaNet layer through gdn.from_reference, the fused wkv and w_in weights [2, rows,
    dim] as one Linear's [2 * rows, dim] (views)."""
    out = {key.removeprefix("lm."): value for key, value in state.items() if key.startswith("lm.")}
    for name in [name for name in out if name.endswith((".attention.wkv.weight", ".feed_forward.w_in.weight"))]:
        out[name] = out[name].flatten(0, 1)
    for i in range(config.layers):
        if config.uses_gdn(i):
            prefix = f"layers.{i}.attention."
            mapped = from_reference(out, prefix)
            for name in [name for name in out if name.startswith(prefix)]:
                del out[name]
            out.update({prefix + name: value for name, value in mapped.items()})
    return out


def sample(logits, settings, temperature, penalty, recent, generator, stop=EOA, blocked=None, bias=None):
    """One row of codes [10] from the float32 logits [10, V] (CFG mixed), as Zyphra's sampler draws it (sampler.py
    sample_tts, the order and ops of ZONOS3-Mini-hf's _sample_row): PAD never, of the special ids only the line's
    `stop` id (EOA for an utterance, SPAN_END for a speech-edit fill), and not in the codebooks of `blocked` (a bool
    [10]: a fill's min_frames); `bias` (a float32 tensor [1], LACI's stop boost) added to the stop id's logit; the
    repetition penalty (`penalty`, a float32 tensor [1] clamped to 1 or more) on the codes of `recent` [rows, 10] (-1:
    counted nowhere); divided by `temperature` (a float32 tensor [1]); top-k; the softmax; top-p keeping each token
    whose higher-ranked mass is at most top_p (0 or 1: off) and min-p (0: off), each renormalised; a codebook left
    with nothing takes its top logit; one multinomial draw per codebook from `generator` over the ids up to the stop id
    and PAD (so an utterance on a grown head draws the random numbers of the release head). `settings` is a
    sampling.Sampling (top_k, top_p, min_p read)."""
    vocab = logits.shape[-1]
    ids = torch.arange(vocab, device=logits.device)
    invalid = (ids == PAD) | ((ids >= CODEBOOK_SIZE) & (ids != stop))
    if blocked is not None:
        invalid = invalid | ((ids == stop) & blocked[:, None])
    logits = logits.masked_fill(invalid, -math.inf)
    if bias is not None:
        logits = logits + (ids == stop) * bias
    if recent is not None and settings.repetition_penalty > 1:
        recent = recent.T
        counts = torch.zeros(logits.shape, dtype=torch.int32, device=logits.device)
        counts.scatter_add_(-1, recent.clamp(0, vocab - 1), (recent >= 0).to(torch.int32))
        logits = torch.where(counts > 0, torch.where(logits > 0, logits / penalty, logits * penalty), logits)
    logits = logits / temperature
    if 0 < settings.top_k < vocab:
        logits = logits.masked_fill(logits < logits.topk(settings.top_k).values[..., -1:], -math.inf)
    probs = logits.softmax(-1)
    if 0 < settings.top_p < 1:
        ordered, order = probs.sort(-1, descending=True)
        probs = probs.scatter(-1, order, ordered.masked_fill(ordered.cumsum(-1) - ordered > settings.top_p, 0.0))
        probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-8)
    if settings.min_p > 0:
        probs = probs.masked_fill(probs < settings.min_p * probs.max(-1, keepdim=True).values, 0.0)
        probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-8)
        empty = probs.sum(-1, keepdim=True) <= 0
        top = torch.zeros_like(probs).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        probs = torch.where(empty, top, probs)
    width = max(stop, PAD) + 1
    return torch.multinomial(probs[:, :width].contiguous(), 1, generator=generator)[:, 0]


class Steering:
    """A line's hidden-space steering (Zyphra's attnres_source controls): the bank `sources` it adds to, the first
    `rows` branches it steers (2 with speaker CFG, whose twin is steered too; 1 alone or with controls CFG, whose twin
    is not), and delta(frame) -> the float32 delta [len(sources) * dim] of generated frame `frame` or None
    (steering.Controls.delta)."""

    def __init__(self, sources: tuple, rows: int, delta):
        self.sources, self.rows, self.delta = tuple(sources), rows, delta


class Speaker:
    """A loaded Zonos3LM with its caches on `device`: a KV cache of `capacity` positions for each of the two branches
    (the line and its CFG twin), every GDN layer's state for both, the twin's lag `lead` (a tensor a graph reads), the
    steering delta of each set of steered sources (a buffer a graph reads), and the graphed step of each kind of line
    (batch size, steered sources, grown head, attached adapter). ComfyUI neither counts nor moves the caches: free()
    them when it evicts the model, restore() them when it loads it back."""

    def __init__(self, model: Zonos3LM, device, capacity: int):
        c = model.config
        self.model, self.device, self.capacity = model, device, capacity
        self.dtype = model.multi_output.weight.dtype
        self.kv = [KVCache(c.count(False), 1, c.kv_heads, c.head_dim, capacity, device, self.dtype) for _ in range(2)]
        self.gdn = GDNCache(c.count(True), 2, c.gdn_heads, c.gdn_head_dim, c.gdn_kernel, device, self.dtype)
        self.lead = torch.zeros(1, dtype=torch.long, device=device)
        self.graphs = {}
        self.deltas = {}

    def delta(self, sources: tuple):
        """The steering buffer [2, len(sources), dim] of `sources` (model dtype), made once at a fixed address."""
        if sources not in self.deltas:
            self.deltas[sources] = torch.zeros(2, len(sources), self.model.config.dim, device=self.device,
                                               dtype=self.dtype)
        return self.deltas[sources]

    def step(self, embeds, pos, steer=None, grown=False, probe=None):
        """One row of the B branches, embeds [B, 1, dim], the line at `pos` (a long tensor [1]) and its twin `lead`
        positions behind: their logits [B, 10, V]. `steer`: (sources, rows) of the line's steering, read from its
        buffer; `probe`: the line's alignment probe (probe.Probe). Graph-safe without a probe."""
        batch = embeds.shape[0]
        starts = [pos] if batch == 1 else [pos, pos - self.lead]
        steering = None if steer is None else (steer[0], self.delta(steer[0]), steer[1])
        return self.model(embeds, starts, self.kv[:batch], self.gdn, slice(0, batch), steering, grown, probe)

    def text_keys(self, layers, start: int, length: int):
        """The line's keys of prompt rows start..start + length - 1 at the attention layers `layers` [L, length,
        kv_heads, head_dim] (what the probe's readout reads)."""
        buffer = self.kv[0].buffer
        if buffer is None:
            raise RuntimeError("the KV cache was freed (ComfyUI evicted its model): restore() it before a step")
        slots = [self.model.slots[layer] for layer in layers]
        return torch.stack([buffer[0, slot, 0, :, start:start + length].transpose(0, 1) for slot in slots])

    def graphed(self, batch: int, steer=None, grown=False):
        """The step of a kind of line as decode.GraphedStep, made once per kind."""
        key = (batch, steer, grown, self.model.adapter)
        if key not in self.graphs:
            example = torch.empty(batch, 1, self.model.config.dim, device=self.device, dtype=self.dtype)
            step = functools.partial(self.step, steer=steer, grown=grown)
            self.graphs[key] = decode.GraphedStep(step, example, self.model)
        return self.graphs[key]

    def free(self):
        for cache in (*self.kv, self.gdn):
            cache.free()
        for graph in self.graphs.values():
            graph.reset()
        self.deltas.clear()  # a graph captured again after the eviction reads the buffers made then

    def restore(self):
        for cache in (*self.kv, self.gdn):
            cache.restore()

    def nbytes(self):
        return sum(cache.nbytes() for cache in (*self.kv, self.gdn)) + sum(d.nbytes for d in self.deltas.values())


class Line:
    """One line on a Speaker, as decode.generate runs it: the twin's prompt embeddings [1, T', dim] (None: no CFG),
    its CFG `scale`, the sampling `settings` (a sampling.Sampling: temperature, top_k, top_p, min_p,
    repetition_penalty over its penalty_window last rows), every draw from `generator`, at most `max_frames` rows.
    `stop`: the id that ends it (EOA, or SPAN_END for a speech-edit fill read on the grown head), not taken in
    codebook j before row min_frames + j; `cold`: the prompt ends without audio (a start marker, no silence, an edit
    fill), so codebook j is PAD in the generated rows before row j (Zyphra's cold-start delay); `steering`: a Steering
    (its delta written for each generated row the next step reads); `stop_boost()`: LACI's bias on the stop id's
    logit for the next row (0 for none); `kept`: the codes [K, 10] of rows generated before this line's prompt ends (a
    LACI continuation's kept rows), counted by the repetition penalty as rows of the line. The line ends on the 10th
    row after the first row with the stop id (its aligned frame in eos_frame).

    With a `probe` (probe.Probe: LACI, span follow) each step keeps the line's queries and runs the masked heads;
    after each row is drawn, from the second on, the readout of the step that made its logits goes to
    `observer.on_step(probe, i, pos, m)` (synth.generate_rows' order: before the row is handed on), every row to
    `on_row(row, eos_frame)` (int32 [11] on the CPU), and the line ends at the row where the observer set probe.stop.
    It runs eager (the host reads the readout every step)."""

    def __init__(self, speaker: Speaker, twin, scale: float, settings: sampling.Sampling, generator, max_frames: int,
                 *, stop: int = EOA, min_frames: int = 0, cold: bool = False, steering: Steering | None = None,
                 stop_boost=None, kept=None, probe=None, observer=None, on_row=None):
        self.speaker, self.twin, self.scale, self.settings, self.generator = speaker, twin, scale, settings, generator
        self.stop, self.min_frames, self.cold, self.steering, self.stop_boost = stop, min_frames, cold, steering, \
            stop_boost
        self.probe, self.observer, self.on_row = probe, observer, on_row
        self.grown = stop == SPAN_END
        device = speaker.device
        self.temperature = torch.tensor([max(settings.temperature, 1e-6)], dtype=torch.float32,
                                        device=device).clamp(min=1e-8)
        self.penalty = torch.tensor([settings.repetition_penalty], dtype=torch.float32, device=device).clamp(min=1.0)
        self.penalized = torch.arange(CODEBOOKS, device=device) < PENALIZED_CODEBOOKS
        # the rows drawn so far (after the kept ones) as the penalty counts them: codebooks 0..5, codes only, -1
        # elsewhere
        self.kept = 0 if kept is None else len(kept)
        self.history = torch.full((self.kept + max_frames, CODEBOOKS), -1, dtype=torch.long, device=device)
        if kept is not None:
            codes = kept.to(device, torch.long)
            self.history[:self.kept] = torch.where(self.penalized & (codes < CODEBOOK_SIZE), codes, -1)
        self.codebook = torch.arange(CODEBOOKS, device=device)
        self.row = torch.full((1, CODEBOOKS + 1), TEXT_PAD, dtype=torch.long, device=device)
        self.countdown = -1  # rows left once the stop id was drawn (-1: none yet)
        self.eos_frame = None  # the frame the first stop row ends (its row minus its highest stop codebook)
        if probe is not None:
            c = speaker.model.config
            self.layers = tuple(i for i in range(c.layers) if not c.uses_gdn(i))
            self.weights = probe_weight(probe.heads, self.layers, c.heads)

    def steer(self):
        """The steering key the graphed step is made for (None: not steered)."""
        s = self.steering
        return None if s is None else (s.sources, s.rows)

    def graphed(self):
        """The Speaker's graphed step for this kind of line (None for a probed line: it runs eager)."""
        if self.probe is not None:
            return None
        return self.speaker.graphed(1 if self.twin is None else 2, self.steer(), self.grown)

    def readout(self):
        """The probe's (argmax, centroid) of the last step (probe.readout, on the line's queries and text keys)."""
        p, c = self.probe, self.speaker.model.config
        if p is None:
            raise RuntimeError("the line has no alignment probe to read")
        q = torch.stack([p.queries[layer][:, -1] for layer in self.layers])
        keys = self.speaker.text_keys(self.layers, p.text_start, p.text_len)
        return readout(q, keys, self.layers, self.weights, p.windows, c.head_dim ** -0.5)

    def prefill(self, embeds):
        s = self.speaker
        for cache in (*s.kv, s.gdn):
            cache.reset()
        logits = s.model(embeds, [0], s.kv[:1], s.gdn, slice(0, 1), grown=self.grown)
        if self.twin is None:
            return logits
        s.lead.fill_(embeds.shape[1] - self.twin.shape[1])
        return torch.cat((logits, s.model(self.twin, [0], s.kv[1:], s.gdn, slice(1, 2), grown=self.grown)))

    def step(self, embeds, pos):
        return self.speaker.step(embeds, pos, self.steer(), self.grown, self.probe)

    def frame(self, logits, i):
        scores = logits.float()
        scores = sampling.cfg(scores[0], scores[1], self.scale) if len(scores) == 2 else scores[0]
        window, seen = self.settings.penalty_window, self.kept + i
        recent = self.history[max(0, seen - window):seen] if seen and window else None
        blocked = i < self.min_frames + self.codebook if self.min_frames > 0 else None
        boost = self.stop_boost() if self.stop_boost is not None else 0.0
        bias = torch.tensor([boost], dtype=torch.float32, device=scores.device) if boost else None
        codes = sample(scores, self.settings, self.temperature, self.penalty, recent, self.generator, self.stop,
                       blocked, bias)
        if self.cold and i < CODEBOOKS - 1:
            codes[i + 1:] = PAD
        self.history[seen] = torch.where(self.penalized & (codes < CODEBOOK_SIZE), codes, -1)
        if self.countdown < 0:
            hits = (codes == self.stop).nonzero()
            if len(hits):
                self.eos_frame = max(0, i - int(hits.max()))
                self.countdown = CODEBOOKS + 1  # this row and 10 more: the delayed codebooks of the frames before it
        if self.countdown > 0:
            self.countdown -= 1
        self.row[0, :CODEBOOKS] = codes
        stop = self.countdown == 0
        if self.probe is not None:
            stop = self.observe(self.probe, i) or stop
        embeds = self.speaker.model.embed(self.row).expand(len(logits), -1, -1)
        if self.steering is not None and not stop:
            self.write_delta(self.steering, i + 1)
        return decode.Frame(codes, embeds, stop)

    def observe(self, p, i):
        """Row i (in self.row) to the probe `p`'s observer and on_row; whether the observer stopped the line."""
        if i > 0 and self.observer is not None and not p.stop:
            pos, m = self.readout()
            self.observer.on_step(p, i, pos, m)
        if self.on_row is not None:
            self.on_row(self.row[0].to("cpu", torch.int32), self.eos_frame)
        return p.stop

    def write_delta(self, s: Steering, frame: int):
        """The steering delta of generated frame `frame` into the buffer the next step reads (zero when none)."""
        buffer = self.speaker.delta(s.sources)
        delta = s.delta(frame)
        if delta is None:
            buffer[:s.rows].zero_()
        else:
            buffer[:s.rows].copy_(delta.view(1, len(s.sources), -1).expand(s.rows, -1, -1))
