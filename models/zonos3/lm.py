# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/reference/lm.py (Zonos3LM: full_attnres_route,
# rope_interleaved, _global_attention, _feed_forward, _replace_rows, forward), model/src/zonos3/tts/sampler.py
# (sample_tts, apply_top_p, apply_repetition_penalty), model/src/zonos3/reference/synth.py (generate_rows), and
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
line's last row is the 10th after the first row with an EOA in any codebook (synth.generate_rows' countdown). The
one-row step reads no device value on the host and keeps every tensor it holds at a fixed address: on CUDA it runs as
a CUDA graph (decode.GraphedStep)."""
import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F

from ..common.tts import blocks, decode, sampling
from ..common.tts.kv_cache import KVCache
from .gdn import GatedDeltaNet, GDNCache, from_reference
from .text import CODEBOOK_SIZE, CODEBOOKS, EOA, PAD, TEXT_PAD

VOCAB = CODEBOOK_SIZE + 2  # a codebook's ids: the codes, EOA, PAD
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
    """A global attention layer. Each batch row is a branch with its own KV cache and start position."""

    def __init__(self, c: LMConfig, operations):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim, self.theta = c.heads, c.kv_heads, c.head_dim, c.rope_theta
        self.wq = operations.Linear(c.dim, c.heads * c.head_dim, bias=False)
        self.wkv = operations.Linear(c.dim, 2 * c.kv_heads * c.head_dim, bias=False)
        self.wo = operations.Linear(c.heads * c.head_dim, c.dim, bias=False)
        self.temp = torch.nn.Parameter(torch.empty(1, c.heads, 1), requires_grad=False)
        self.gater = operations.Linear(c.dim, c.heads, bias=False)

    def forward(self, x, starts, kv, slot):
        batch, tokens, _ = x.shape
        heads, dim = self.heads, self.head_dim
        gate = self.gater(x).sigmoid()
        q = self.wq(x).view(batch, tokens, heads, dim)
        k, v = self.wkv(x).view(batch, tokens, 2, self.kv_heads, dim).unbind(2)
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
        return self.wo((out * gate.unsqueeze(-1)).reshape(batch, tokens, heads * dim))


class Dense(torch.nn.Module):
    """Layer 0's feed-forward: w_in's first half times SiLU of its second."""

    def __init__(self, c: LMConfig, operations):
        super().__init__()
        self.hidden = c.ffn
        self.w_in = operations.Linear(c.dim, 2 * c.ffn, bias=False)
        self.w_out = operations.Linear(c.ffn, c.dim, bias=False)

    def forward(self, x):
        flat = self.w_in(x)
        return self.w_out(flat[..., :self.hidden] * F.silu(flat[..., self.hidden:]))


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
    summed rank by rank (the reference's accumulation)."""

    def __init__(self, c: LMConfig, operations):
        super().__init__()
        self.topk, self.hidden = c.topk, c.moe_hidden
        self.experts = Experts(c)
        self.latent_down = operations.Linear(c.dim, c.moe_dim, bias=False)
        self.latent_up = operations.Linear(c.moe_dim, c.dim, bias=False)
        self.router = Router(c, operations)

    def forward(self, x):
        logits = self.router.router_linear(self.router.rmsnorm_eda(x)).float()
        choices = torch.topk(logits - self.router.balancing_biases.float(), self.topk, -1).indices
        weights = logits.gather(-1, choices).softmax(-1)
        latent = self.latent_down(x)
        flat = latent.reshape(-1, latent.shape[-1])
        run = self.picked if x.shape[1] == 1 else self.grouped
        ranked = run(flat, choices.reshape(-1, self.topk), weights.reshape(-1, self.topk))
        out = torch.zeros_like(flat)
        for rank in range(self.topk):
            out = out + ranked[rank]
        return self.latent_up(out.view(latent.shape))

    def expert(self, latent, gate_up, down):
        h = F.linear(latent, gate_up)
        return F.linear(F.silu(h[:, :self.hidden]) * h[:, self.hidden:], down)

    def picked(self, latent, choices, weights):
        """One step's tokens, graph-safe: the picked experts' weights gathered by index, each (token, rank) one
        matmul of one row, as the reference runs it. ponytail: the gather copies the picked experts' weights every
        step; a grouped-GEMM kernel if the pod shows the MoE dominates the step."""
        ranked = latent.new_empty((self.topk, *latent.shape))
        flat = choices.flatten()
        gate_up, down = self.experts.gate_up_proj.index_select(0, flat), self.experts.down_proj.index_select(0, flat)
        for token in range(latent.shape[0]):
            for rank in range(self.topk):
                i = token * self.topk + rank
                out = self.expert(latent[token:token + 1], gate_up[i], down[i])
                ranked[rank, token:token + 1] = (out.float() * weights[token, rank]).to(latent.dtype)
        return ranked

    def grouped(self, latent, choices, weights):
        """A prompt's tokens, expert by expert (ZONOS3-Mini-hf's grouping; it reads the picked experts on the host)."""
        ranked = latent.new_zeros((self.topk, *latent.shape))
        for expert in torch.unique(choices).tolist():
            token, rank = (choices == expert).nonzero(as_tuple=True)
            out = self.expert(latent[token], self.experts.gate_up_proj[expert], self.experts.down_proj[expert])
            ranked[rank, token] = (out.float() * weights[token, rank, None]).to(latent.dtype)
        return ranked


class Layer(torch.nn.Module):
    def __init__(self, c: LMConfig, index: int, operations):
        super().__init__()
        self.attention_norm = operations.RMSNorm(c.dim, eps=c.eps)
        self.ffn_norm = operations.RMSNorm(c.dim, eps=c.eps)
        self.attention = (GatedDeltaNet(c.dim, c.gdn_heads, c.gdn_head_dim, c.gdn_kernel, operations)
                          if c.uses_gdn(index) else Attention(c, operations))
        self.feed_forward = Dense(c, operations) if index == 0 else MoE(c, operations)


class Embedders(torch.nn.Module):
    """A row's embedding tables: the 10 codebooks' (codes, EOA, PAD), then the text column's."""

    def __init__(self, c: LMConfig, operations):
        super().__init__()
        self.embedders = torch.nn.ModuleList([operations.Embedding(VOCAB, c.dim) for _ in range(CODEBOOKS)]
                                             + [operations.Embedding(c.text_rows, c.dim)])


class Zonos3LM(torch.nn.Module):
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

    def embed(self, rows, speaker=None, conditions=None):
        """The input [1, T, dim] of rows [T, 11] (long ids on the model's device): the sum of their 11 embeddings;
        `speaker` (the 192-d speaker embedding) replaces row 0 through the speaker projection, `conditions` (the
        first condition row, its buckets) the condition rows with a row of each condition table."""
        x = sum(table(rows[:, i]) for i, table in enumerate(self.multi_embedder.embedders))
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

    def forward(self, embeds, starts, kv, gdn, rows):
        """The softcapped logits [B, 10, 4098] of the last position of `embeds` [B, T, dim] (embed's): B branches,
        branch b at positions starts[b]..starts[b]+T-1 (an int, or a long tensor [1] in a step) with its KV cache
        kv[b], every GDN layer's state in batch rows `rows` (a slice) of `gdn` (a GDNCache); the caches are updated
        in place."""
        c = self.config
        batch, tokens, dim = embeds.shape
        bank = embeds.new_empty((2 * c.layers + 1, batch, tokens, dim))
        bank[0] = F.rms_norm(embeds, (dim,), eps=c.eps)
        for i, layer in enumerate(cast(list[Layer], self.layers)):
            h = layer.attention_norm(self.mix(bank, 2 * i + 1, 2 * i))
            slot = self.slots[i]
            if isinstance(layer.attention, GatedDeltaNet):
                bank[2 * i + 1] = layer.attention(h, gdn.state[slot, rows], gdn.history[slot, rows])
            else:
                bank[2 * i + 1] = layer.attention(h, starts, kv, slot)
            bank[2 * i + 2] = layer.feed_forward(layer.ffn_norm(self.mix(bank, 2 * i + 2, 2 * i + 1)))
        h = self.out_norm(self.mix(bank[:, :, -1:], len(bank), len(bank) - 1))
        logits = self.multi_output(h).view(batch, CODEBOOKS, VOCAB)
        return c.softcap * torch.tanh(logits / c.softcap)


def release_state(state: dict, config: LMConfig) -> dict:
    """The language model's tensors of a ZONOS3-Mini-hf bundle (model.safetensors, below `lm.`) under Zonos3LM's
    names: each Gated DeltaNet layer through gdn.from_reference, the fused wkv and w_in weights [2, rows, dim] as one
    Linear's [2 * rows, dim] (views)."""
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


def sample(logits, settings, temperature, penalty, recent, generator):
    """One row of codes [10] from the float32 logits [10, 4098] (CFG mixed), as Zyphra's sampler draws it (sampler.py
    sample_tts, the order and ops of ZONOS3-Mini-hf's _sample_row): PAD never, of the special ids only EOA; the
    repetition penalty (`penalty`, a float32 tensor [1] clamped to 1 or more) on the codes of `recent` [rows, 10]
    (-1: counted nowhere); divided by `temperature` (a float32 tensor [1]); top-k; the softmax; top-p keeping each
    token whose higher-ranked mass is at most top_p (0 or 1: off), renormalised; one multinomial draw per codebook
    from `generator`. `settings` is a sampling.Sampling (its top_k and top_p read; min-p is not Zyphra's default and
    not offered)."""
    vocab = logits.shape[-1]
    ids = torch.arange(vocab, device=logits.device)
    logits = logits.masked_fill((ids == PAD) | ((ids >= CODEBOOK_SIZE) & (ids != EOA)), -math.inf)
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
    return torch.multinomial(probs, 1, generator=generator)[:, 0]


class Speaker:
    """A loaded Zonos3LM with its caches on `device`: a KV cache of `capacity` positions for each of the two branches
    (the line and its speaker-CFG twin), every GDN layer's state for both, the twin's lag `lead` (a tensor a graph
    reads), and the graphed step of each batch size. ComfyUI neither counts nor moves the caches: free() them when it
    evicts the model, restore() them when it loads it back."""

    def __init__(self, model: Zonos3LM, device, capacity: int):
        c = model.config
        self.model, self.device, self.capacity = model, device, capacity
        self.dtype = model.multi_output.weight.dtype
        self.kv = [KVCache(c.count(False), 1, c.kv_heads, c.head_dim, capacity, device, self.dtype) for _ in range(2)]
        self.gdn = GDNCache(c.count(True), 2, c.gdn_heads, c.gdn_head_dim, c.gdn_kernel, device, self.dtype)
        self.lead = torch.zeros(1, dtype=torch.long, device=device)
        self.graphs = {}

    def step(self, embeds, pos):
        """One row of the B branches, embeds [B, 1, dim], the line at `pos` (a long tensor [1]) and its twin `lead`
        positions behind: their logits [B, 10, 4098]. Graph-safe."""
        batch = embeds.shape[0]
        starts = [pos] if batch == 1 else [pos, pos - self.lead]
        return self.model(embeds, starts, self.kv[:batch], self.gdn, slice(0, batch))

    def graphed(self, batch: int):
        """The step of `batch` branches as decode.GraphedStep, made once."""
        if batch not in self.graphs:
            example = torch.empty(batch, 1, self.model.config.dim, device=self.device, dtype=self.dtype)
            self.graphs[batch] = decode.GraphedStep(self.step, example, self.model)
        return self.graphs[batch]

    def free(self):
        for cache in (*self.kv, self.gdn):
            cache.free()
        for graph in self.graphs.values():
            graph.reset()

    def restore(self):
        for cache in (*self.kv, self.gdn):
            cache.restore()

    def nbytes(self):
        return sum(cache.nbytes() for cache in (*self.kv, self.gdn))


class Line:
    """One line on a Speaker, as decode.generate runs it: the twin's prompt embeddings [1, T', dim] (None: no speaker
    CFG), its CFG `scale`, the sampling `settings` (a sampling.Sampling: temperature, top_k, top_p,
    repetition_penalty over its penalty_window last rows), every draw from `generator`, at most `max_frames` rows."""

    def __init__(self, speaker: Speaker, twin, scale: float, settings: sampling.Sampling, generator, max_frames: int):
        self.speaker, self.twin, self.scale, self.settings, self.generator = speaker, twin, scale, settings, generator
        device = speaker.device
        self.temperature = torch.tensor([max(settings.temperature, 1e-6)], dtype=torch.float32,
                                        device=device).clamp(min=1e-8)
        self.penalty = torch.tensor([settings.repetition_penalty], dtype=torch.float32, device=device).clamp(min=1.0)
        # the rows drawn so far as the penalty counts them: codebooks 0..5, codes only, -1 elsewhere
        self.history = torch.full((max_frames, CODEBOOKS), -1, dtype=torch.long, device=device)
        self.penalized = torch.arange(CODEBOOKS, device=device) < PENALIZED_CODEBOOKS
        self.row = torch.full((1, CODEBOOKS + 1), TEXT_PAD, dtype=torch.long, device=device)
        self.countdown = -1  # rows left once an EOA was drawn (-1: none yet)

    def prefill(self, embeds):
        s = self.speaker
        for cache in (*s.kv, s.gdn):
            cache.reset()
        logits = s.model(embeds, [0], s.kv[:1], s.gdn, slice(0, 1))
        if self.twin is None:
            return logits
        s.lead.fill_(embeds.shape[1] - self.twin.shape[1])
        return torch.cat((logits, s.model(self.twin, [0], s.kv[1:], s.gdn, slice(1, 2))))

    def step(self, embeds, pos):
        return self.speaker.step(embeds, pos)

    def frame(self, logits, i):
        scores = logits.float()
        scores = sampling.cfg(scores[0], scores[1], self.scale) if len(scores) == 2 else scores[0]
        window = self.settings.penalty_window
        recent = self.history[max(0, i - window):i] if i and window else None
        codes = sample(scores, self.settings, self.temperature, self.penalty, recent, self.generator)
        self.history[i] = torch.where(self.penalized & (codes < CODEBOOK_SIZE), codes, -1)
        if self.countdown < 0 and bool((codes == EOA).any()):
            self.countdown = CODEBOOKS + 1  # this row and 10 more: the delayed codebooks of the frames before it
        if self.countdown > 0:
            self.countdown -= 1
        self.row[0, :CODEBOOKS] = codes
        embeds = self.speaker.model.embed(self.row).expand(len(logits), -1, -1)
        return decode.Frame(codes, embeds, self.countdown == 0)
