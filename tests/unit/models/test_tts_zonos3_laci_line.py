"""ZONOS3-Mini's alignment probe and its lines under LACI and span follow (models/zonos3/probe.py, lm.py, line.py
generate / generate_laci), on a tiny random-weight model built here, on the CPU, against Zyphra's own code copied below
(Zyphra/ZONOS3-Mini 9d9dfaa, MIT: model/src/zonos3/tts/probe.py; reference/lm.py ProbeSpec, _global_attention's
probe queries, _masked_heads, _readout; reference/synth.py ProbeState, sample_row, generate_rows, steer_fn, _laci;
the session, span follower and short-text copies of test_tts_zonos3_laci.py), every layer global attention in float32
with the core's attention standing in as Zyphra calls SDPA (test_tts_zonos3_runtime.py's pair):

- the readout of every step (argmax, centroid) and the logits, with and without ACI windows on the masked heads (the
  centroid and the logits within float32 rounding of a prefill of several rows);
- a whole line under LACI (rollbacks forced by a strict detector: each regenerated from the prompt plus the kept rows,
  under its seed, its kept rows in the repetition penalty), with steering whose spans follow the reading, and as a
  short text: the same stream, end and record;
- a line whose spans follow the reading without LACI, beside a controls-CFG twin: the same rows.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_laci_line.py
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import test_tts_zonos3_laci as zc
import test_tts_zonos3_runtime as rt
from names import Names, refs

zn = Names("zonos3_laci_line", {
    **refs("models.zonos3.lm", "Speaker", "Line"),
    **refs("models.zonos3.line", "Plan", "generate", "generate_laci", "CONTROLS_CFG"),
    **refs("models.zonos3.probe", "Probe", "locate_text_span"),
    **refs("models.zonos3.laci", "LaciSession", "LaciConfig", "LaciHeads"),
    **refs("models.zonos3.span_follow", "SpanFollower", "FollowConfig", "FollowedControls"),
    **refs("models.zonos3.steering", "Controls", "Resolved"),
    **refs("models.zonos3.short_text", "registry", "ShortCut"),
})

N = 10
zyphra_attention = rt.zyphra_attention


# --- Zyphra's code: model/src/zonos3/tts/probe.py ---------------------------------------------------------------------

def clip_window(window, text_len):
    lo = max(0, min(int(window[0]), text_len - 1))
    return lo, min(text_len - 1, max(int(window[1]), lo))


def locate_text_span(input_ids, n_codebooks, bos=2, eos=3):
    text = input_ids[:, n_codebooks]
    starts = (text == bos).nonzero()
    start = int(starts[0])
    ends = (text[start + 1:] == eos).nonzero()
    end = start + 1 + int(ends[0])
    return start, end - start + 1


def probe_weight(heads, layers, n_heads):
    w = np.zeros((len(layers), n_heads), dtype=np.float32)
    for layer, head in heads:
        if layer not in layers or not 0 <= head < n_heads:
            raise ValueError(f"align probe head {(layer, head)} is not an attention head of this model")
        w[layers.index(layer), head] = 1.0
    return w


def readout(q, text_keys, heads, weights, windows, scale):
    n_layers, n_heads, head_dim = q.shape
    text_len, kv = text_keys.shape[1], text_keys.shape[2]
    w = torch.as_tensor(np.asarray(weights, dtype=np.float32)).to(q.device)
    ar = torch.arange(text_len, device=q.device)
    lo = torch.zeros((n_layers, n_heads), dtype=torch.long, device=q.device)
    hi = torch.full((n_layers, n_heads), text_len - 1, dtype=torch.long, device=q.device)
    for (layer, head), window in (windows or {}).items():
        lo[heads.index(layer), head], hi[heads.index(layer), head] = clip_window(window, text_len)
    acc = torch.zeros(text_len, dtype=torch.float32, device=q.device)
    for s in range(n_layers):
        logits = torch.einsum(
            "kgd,lkd->kgl", q[s].float().view(kv, n_heads // kv, head_dim), text_keys[s].float()
        ).reshape(n_heads, text_len) * float(scale)
        allowed = (ar[None, :] >= lo[s, :, None]) & (ar[None, :] <= hi[s, :, None])
        p = torch.softmax(logits.masked_fill(~allowed, float("-inf")), dim=-1)
        acc = acc + (p * w[s, :, None]).sum(0)
    m = (acc * ar).sum() / acc.sum().clamp_min(1e-30)
    return int(acc.argmax()), float(m)


# --- Zyphra's code: model/src/zonos3/reference/lm.py (the probe), on test_tts_zonos3_runtime.py's RefLM ---------------

@dataclass(frozen=True)
class ProbeSpec:
    heads: tuple
    text_start: int
    text_len: int
    windows: dict | None = None


class LMOutput(NamedTuple):
    logits: torch.Tensor
    probe: list | None


class ProbedRefLM(rt.RefLM):
    """RefLM with Zyphra's probe: forward(..., probe=) returns LMOutput; _global_attention keeps the queries and runs
    _masked_heads as reference/lm.py does (its probe and queries read from the instance, set by forward)."""

    @property
    def attention_layers(self):
        return tuple(layer for layer in range(self.config.n_layers) if not self.config.uses_gdn(layer))

    def forward(self, ids, cache, *, probe=None, **kwargs):
        self._probe, self._probe_queries = probe, {}
        try:
            logits = super().forward(ids, cache, **kwargs)
            readouts = None if probe is None else self._readout(probe, self._probe_queries, cache)
        finally:
            self._probe, self._probe_queries = None, {}
        return LMOutput(logits, readouts)

    def _global_attention(self, x, layer, cache):
        probe, queries = self._probe, self._probe_queries
        c, a, p = self.config, self.layers[layer].attention, f"layers.{layer}.attention."
        n, nh, nkv, hd = len(x), c.n_heads, c.n_kv_heads, c.head_dim
        gate = self._lin(p + "gater", x, a.gater.weight).sigmoid()
        q = self._lin(p + "wq", x, a.wq.weight).view(n, nh, hd)
        kv = self._lin(p + "wkv", x, a.wkv.weight.reshape(2 * nkv * hd, c.dim))
        k, v = kv[:, : nkv * hd].reshape(n, nkv, hd), kv[:, nkv * hd:].reshape(n, nkv, hd)
        q = self._rms(q, eps=1e-6) * a.temp.abs().view(1, nh, 1)
        k = self._rms(k, eps=1e-6)
        positions = torch.arange(cache.position, cache.position + n, device=x.device)
        q = rt.rope_interleaved(q, positions, c.rope_theta)
        k = rt.rope_interleaved(k, positions, c.rope_theta)
        old_k, old_v = cache.kv.get(layer, (k[:0], v[:0]))
        k, v = torch.cat((old_k, k), 0), torch.cat((old_v, v), 0)
        cache.kv[layer] = (k, v)
        rep = nh // nkv
        key = k.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        value = v.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        mask = torch.arange(len(k), device=x.device)[None, :] <= positions[:, None]
        out = F.scaled_dot_product_attention(q.transpose(0, 1), key, value, attn_mask=mask, scale=hd ** -0.5).transpose(
            0, 1
        )
        if probe is not None:
            queries[layer] = q
            if probe.windows:
                out = self._masked_heads(layer, q, k, v, out, mask, probe)
        return self._lin(p + "wo", (out * gate.unsqueeze(-1)).reshape(n, nh * hd), a.wo.weight)

    def _masked_heads(self, layer, q, k, v, out, causal, probe):
        rep = self.config.n_heads // self.config.n_kv_heads
        tidx = torch.arange(len(k), device=q.device) - probe.text_start
        in_text = (tidx >= 0) & (tidx < probe.text_len)
        out = out.clone()
        for (head_layer, head), window in probe.windows.items():
            if head_layer != layer:
                continue
            lo, hi = clip_window(window, probe.text_len)
            outside = in_text & ((tidx < lo) | (tidx > hi))
            logits = (q[:, head].float() @ k[:, head // rep].float().T) * self.config.head_dim ** -0.5
            weights = torch.softmax(logits.masked_fill(outside[None, :] | ~causal, float("-inf")), dim=-1)
            out[:, head] = (weights @ v[:, head // rep].float()).to(out.dtype)
        return out

    def _readout(self, probe, probe_queries, cache):
        layers = self.attention_layers
        weights = probe_weight(probe.heads, layers, self.config.n_heads)
        text = slice(probe.text_start, probe.text_start + probe.text_len)
        keys = torch.stack([cache.kv[layer][0][text] for layer in layers])
        rows = len(probe_queries[layers[0]])
        return [
            readout(
                torch.stack([probe_queries[layer][r] for layer in layers]),
                keys,
                layers,
                weights,
                probe.windows,
                self.config.head_dim ** -0.5,
            )
            for r in range(rows)
        ]


# --- Zyphra's code: model/src/zonos3/reference/synth.py ---------------------------------------------------------------

class ProbeState:
    def __init__(self, heads, text_start, text_len, mask=None):
        self.heads, self.text_start, self.text_len, self.mask = heads, text_start, text_len, mask
        self.steps, self.stop = 0, False

    def spec(self):
        return ProbeSpec(tuple(self.heads), self.text_start, self.text_len, self.mask)


def sample_row(logits, sampling, history, total_generated, history_rows, stop_id, generator, stop_bias=0.0):
    """synth.sample_row on the tiny model (clamp_sampling's ranges hold for the settings used here)."""
    s = sampling
    available = min(total_generated + history_rows, len(history))
    active = min(s.repetition_window, available) if (
        s.repetition_window > 0 and s.repetition_penalty > 1.0 and s.repetition_codebooks > 0) else 0
    repetition_ids = repetition_penalties = None
    if active > 0:
        recent = history[len(history) - active:, :N].to(dtype=torch.int64).transpose(0, 1)
        valid = (recent >= 0) & (recent < 4096)
        valid[s.repetition_codebooks:] = False
        repetition_ids = torch.where(valid, recent, torch.full_like(recent, -1)).unsqueeze(0)
        repetition_penalties = torch.tensor([s.repetition_penalty], dtype=torch.float32)
    return rt.sample_tts(logits.float().unsqueeze(0), torch.tensor([max(s.temperature, 1e-6)]),
                         torch.tensor([s.topk], dtype=torch.int32), torch.tensor([s.top_p]), torch.tensor([s.min_p]),
                         codebook_size=4096, audio_pad_id=4097, stop_token_ids=torch.tensor([stop_id]),
                         repetition_token_ids=repetition_ids, repetition_penalties=repetition_penalties,
                         generators=[generator],
                         stop_bias=torch.tensor([stop_bias], dtype=torch.float32) if stop_bias else None)[0]


def generate_rows(lm, cond, *, sampling, seed, max_tokens, stop_id, twin=None, cfg_scale=1.0, history_rows=0,
                  steer=None, probe=None, observer=None, on_row=None):
    generator = torch.Generator().manual_seed(int(seed))
    prompt = cond.input_ids.to(torch.int32)
    has_audio_prefix = bool((prompt[-1, :N] != 4097).any())
    branches = [(cond, rt.LMCache())] + ([] if twin is None else [(twin, rt.LMCache())])

    def forward(branch, cache, ids, frame, with_probe):
        hidden = None
        if frame is not None and branch.steered and steer is not None:
            delta = steer(frame)
            if delta is not None:
                hidden = delta
        speaker = None if branch.speaker_embedding is None else {branch.speaker_row: branch.speaker_embedding}
        conditions = None if branch.condition_values is None else {
            branch.condition_token_start + i: int(v) for i, v in enumerate(branch.condition_values)}
        return lm(ids, cache, speaker_rows=speaker, condition_rows=conditions, hidden_deltas=hidden,
                  probe=probe.spec() if with_probe and probe is not None else None)

    outs = [forward(b, cache, b.input_ids, None, False) for b, cache in branches]
    rows = []
    history = prompt[:, :N].clone()
    eos_frame, countdown = -1, -1
    remain = max_tokens
    step = 0
    while True:
        logits = outs[0].logits[-1].float()
        if twin is not None:
            logits = rt.guided_logits(logits, outs[1].logits[-1].float(), cfg_scale)
        total_generated = len(rows)
        stop_bias = observer.stop_boost() if hasattr(observer, "stop_boost") else 0.0
        token = sample_row(logits, sampling, history, total_generated, history_rows, stop_id, generator, stop_bias)
        rt.apply_cold_start_delay(token, total_generated, has_audio_prefix=has_audio_prefix)
        if step > 0 and probe is not None and observer is not None:
            probe.steps += 1
            if not probe.stop:
                pos, m = outs[0].probe[-1]
                observer.on_step(probe, probe.steps, int(pos), float(m))
            if probe.stop:
                remain = 0
        rows.append(token)
        history = torch.cat((history, token[None, :N]), dim=0)
        remain -= 1
        finished = remain <= 0
        if eos_frame < 0:
            cols = [i for i, tok in enumerate(token[:N].tolist()) if tok == stop_id]
            if cols:
                eos_frame = max(0, total_generated - max(cols))
                countdown = N + 1
        if countdown > 0:
            countdown -= 1
            if countdown == 0:
                finished = True
        if on_row is not None:
            on_row(token, eos_frame if eos_frame >= 0 else None, finished)
        if finished:
            return rows, eos_frame if eos_frame >= 0 else None
        step += 1
        frame = len(rows) + history_rows
        ids = token[None]
        outs = [forward(b, cache, ids, frame, i == 0) for i, (b, cache) in enumerate(branches)]


def steer_fn(plan, follower, base_delta=None):
    if not plan.sources:
        return None
    delta0 = plan.hidden_delta if base_delta is None else base_delta

    def steer(frame):
        base = rt.released_delta(delta0, plan.release_delta, plan.release, frame)
        if follower is not None:
            span = follower.delta(frame)
        elif plan.schedule is not None:
            span = rt.schedule_delta(plan.schedule, frame)
        else:
            span = None
        delta = base if span is None else (span if base is None else base + span)
        if delta is None:
            return None
        per_source = delta.reshape(len(plan.sources), -1)
        return {source: per_source[j] for j, source in enumerate(plan.sources)}

    return steer


def _laci(lm, plan, heads, cfg, sampling, follower, text_start, text_len, short_registry=None):
    """synth._laci on a plan of the tiny model (`plan`: cond, prefill_rows, seed, max_tokens, short_text and the
    steering fields; a held session, as a whole decode runs it; the speaking-rate scale of the checkpoint)."""
    session = zc.LaciSession(
        heads=heads,
        cfg=cfg,
        prefill_rows=plan.prefill_rows,
        seed=plan.seed,
        max_tokens=plan.max_tokens,
        n_codebooks=N,
        hold=True,
        rates=zc.RateBuckets(2, zc.RATE_EDGES, 30),
        condition_values=list(plan.cond.condition_values),
        follower=follower,
        short_text=plan.short_text,
        short_registry=short_registry,
    )
    template = plan.cond.input_ids
    prompt = template[: len(template) - session.n_prefill]
    branch, seed, max_tokens, history_rows, delta = plan.cond, plan.seed, plan.max_tokens, 0, plan.hidden_delta
    while True:
        probe = ProbeState(session.heads.heads, text_start, text_len, mask=session.probe_mask())
        state = {}

        def on_row(row, eos, finished):
            session.append(row, eos)
            if finished:
                state["continuation"] = session.finish_attempt()
                session.drain(final=state["continuation"] is None)
            else:
                session.drain()

        generate_rows(lm, branch, sampling=sampling, seed=seed, max_tokens=max_tokens, stop_id=4096,
                      history_rows=history_rows, steer=steer_fn(plan, follower, delta), probe=probe, observer=session,
                      on_row=on_row)
        cont = state["continuation"]
        if cont is None:
            break
        branch = replace(
            branch,
            input_ids=torch.cat((prompt, cont.rows.to(prompt.dtype)), dim=0),
            condition_values=cont.condition_values if cont.condition_values is not None else branch.condition_values,
        )
        seed, max_tokens, history_rows = cont.seed, cont.max_tokens, cont.history_rows
    rows = session.stream[session.n_prefill:]
    return rows, session.eos_frame(), session.record()


# --- the tiny pair ---------------------------------------------------------------------------------------------------

HEADS = {"frames_per_token": 2.0, "heads": [{"layer": 1, "head": 3, "radius": 2}, {"layer": 2, "head": 5, "radius": 3},
                                            {"layer": 3, "head": 0, "radius": 2}]}
TEXT = (2, *range(30, 52), 3)  # BOS, 22 tokens, EOS
SILENCE = 3
CONDITIONS = (10, 10, 30)
def strict(config):
    """A detector strict enough that a random model's reading fails within a few dozen rows (`config`: Zyphra's
    LaciConfig or ours)."""
    return config(bin_tokens=4, min_stall_frames=8, stall_factor=1.0, tail_frames=4, rollback_margin_frames=2,
                  max_retries=3, warmup_bins=1, stop_boost_delay=2)


def models(eoa=4.0):
    """Zyphra's reference LM with its probe and ours, the same random weights (every layer global attention)."""
    c = rt.RefConfig(gdn_period=1)
    plain = rt.reference_lm(c, eoa=eoa)
    ref = ProbedRefLM(c).eval()
    ref.load_state_dict(plain.state_dict())
    return c, ref, rt.ours_from(plain, c)


def prompt(seed=1):
    """[speaker row][3 condition rows][BOS text EOS][3 audio rows that open the stream] [33, 11] long."""
    return rt.rows_of(seed, SILENCE, TEXT)


def embedding():
    return torch.randn(8, generator=rt.generator(2))


def speaker_of(ours):
    return zn.Speaker(ours, torch.device("cpu"), 256)


def steering_parts(c, follow_ranges=None):
    """Steering on bank sources 0 and 5: a constant delta, a released one (steer then hold) and two spans."""
    g = rt.generator(11)
    sources = (0, 5)
    hidden = torch.randn(len(sources) * c.dim, generator=g) * 0.2
    released = torch.randn(len(sources) * c.dim, generator=g) * 0.2
    schedule = torch.cat((torch.tensor([[2.0, 6.0, 3.0], [9.0, 12.0, 3.0]]),
                          torch.randn(2, len(sources) * c.dim, generator=g) * 0.4), 1)
    return SimpleNamespace(sources=sources, hidden_delta=hidden, release_delta=released, release=(3, 2, 0.35),
                           schedule=schedule, ranges=follow_ranges)


@pytest.mark.parametrize("masked", [False, True])
def test_the_readout_of_every_step_is_zyphras(zyphra_attention, masked):
    c, ref, ours = models()
    rows, vector = prompt(), embedding()
    start, length = locate_text_span(rows, N)
    assert zn.locate_text_span(rows) == (start, length) == (4, len(TEXT))
    heads = zn.LaciHeads.parse(HEADS)
    windows = {(1, 3): (4, 8), (2, 5): (-3, 2), (3, 0): (20, 40)} if masked else None  # two clipped to the text
    steps = rt.rows_of(3, 6)[-6:]
    probe = zn.Probe(heads.heads, start, length, windows)
    line = zn.Line(speaker_of(ours), None, 1.0, rt.our_sampling(rt.Sampling()), torch.Generator(), 16, probe=probe)
    with torch.inference_mode():  # as the engine runs a line
        got_logits, got = [line.prefill(ours.embed(rows, vector, (1, CONDITIONS)))[0]], []
        for i, row in enumerate(steps):
            got_logits.append(line.step(ours.embed(row[None]), torch.tensor([len(rows) + i]))[0])
            got.append(line.readout())
    cache = rt.LMCache()
    spec = ProbeSpec(heads.heads, start, length, windows)
    want_logits = [ref(rows, cache, speaker_rows={0: vector}, condition_rows={1: 10, 2: 10, 3: 30}).logits[-1]]
    want = []
    for row in steps:
        out = ref(row[None], cache, probe=spec)
        want_logits.append(out.logits[-1])
        want.append(out.probe[-1])
    # the centroids and logits within float32 rounding: the prompt's prefill runs an expert's tokens together and the
    # head on its last row alone, where the reference runs them one by one and on every row
    # (test_tts_zonos3_runtime.py's docstring), and every step reads the keys it leaves
    assert [argmax for argmax, _ in got] == [argmax for argmax, _ in want]
    torch.testing.assert_close(torch.tensor([m for _, m in got]), torch.tensor([m for _, m in want]),
                               rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.stack(got_logits), torch.stack(want_logits), rtol=1e-5, atol=1e-5)
    if masked:  # the windows mask the heads' attention itself, not only the readout
        cache = rt.LMCache()
        ref(rows, cache, speaker_rows={0: vector}, condition_rows={1: 10, 2: 10, 3: 30})
        unmasked = ref(steps[0][None], cache, probe=replace(spec, windows=None))
        assert not torch.equal(unmasked.logits[-1], want_logits[1]) and unmasked.probe[-1] != want[0]


def zyphra_take(ref, rows, vector, seed, max_tokens, parts=None, follower=None, short_text=None, registry=None):
    plan = SimpleNamespace(
        cond=rt.Branch(rows.to(torch.int32), vector, 0, list(CONDITIONS), 1),
        prefill_rows=rows[-SILENCE:].to(torch.int32), seed=seed, max_tokens=max_tokens, short_text=short_text,
        sources=() if parts is None else parts.sources, hidden_delta=None if parts is None else parts.hidden_delta,
        release_delta=None if parts is None else parts.release_delta, release=None if parts is None else parts.release,
        schedule=None if parts is None else parts.schedule)
    start, length = locate_text_span(rows, N)
    return _laci(ref, plan, zc.LaciHeads.load(HEADS), strict(zc.LaciConfig), rt.Sampling(), follower, start, length,
                 short_registry=None if registry is None else zc.short_registry(registry))


def our_take(ours, rows, vector, seed, max_tokens, parts=None, follower=None, short_text=None, registry=None):
    controls = None
    if parts is not None:
        resolved = zn.Resolved(None, parts.hidden_delta, parts.schedule, None, parts.release_delta)
        controls = (zn.Controls(parts.sources, resolved, parts.release) if follower is None
                    else zn.FollowedControls(parts.sources, resolved, parts.release, follower))
    plan = zn.Plan(rows.to(torch.int32), vector, 1, CONDITIONS, None, 1.0, controls)
    cut = None if short_text is None else zn.ShortCut(short_text, N, zn.registry(registry))
    session = zn.LaciSession(zn.LaciHeads.parse(HEADS), strict(zn.LaciConfig), rows[-SILENCE:].to(torch.int32),
                             seed, max_tokens, N, rate_bucket=CONDITIONS[2], follower=follower, short=cut)
    with torch.inference_mode():  # as the engine runs a line
        made, eos_frame = zn.generate_laci(speaker_of(ours), plan, rt.our_sampling(rt.Sampling()), session)
    return made, eos_frame, session.record()


@pytest.mark.parametrize("seed", [1, 4, 9])
def test_a_laci_take_rolls_back_and_regenerates_as_zyphras(zyphra_attention, seed):
    c, ref, ours = models()
    rows, vector = prompt(seed), embedding()
    want_rows, want_eos, want_record = zyphra_take(ref, rows, vector, seed, 80)
    made, eos_frame, record = our_take(ours, rows, vector, seed, 80)
    assert torch.equal(made, torch.stack(want_rows))
    assert eos_frame == want_eos and record == want_record
    assert record["attempts"] >= 1 and record["generated_total"] > len(made)  # rows were rolled back


@pytest.mark.parametrize("seed", [2, 5])
def test_a_laci_take_whose_spans_follow_the_reading_is_zyphras(zyphra_attention, seed):
    c, ref, ours = models()
    rows, vector = prompt(seed), embedding()
    parts = steering_parts(c)
    ranges = [(3, 8), (12, 18)]
    want_rows, want_eos, want_record = zyphra_take(
        ref, rows, vector, seed, 80, parts,
        zc.SpanFollower(ranges, parts.schedule[:, 3:], zc.FollowConfig(lead=1.0, lag=0.5)))
    made, eos_frame, record = our_take(
        ours, rows, vector, seed, 80, parts,
        zn.SpanFollower(ranges, parts.schedule[:, 3:], zn.FollowConfig(lead=1.0, lag=0.5)))
    assert torch.equal(made, torch.stack(want_rows))
    assert eos_frame == want_eos and record == want_record
    assert record["attempts"] >= 1


@pytest.mark.parametrize("seed", [3, 6])
def test_a_short_text_take_is_cut_as_zyphras(zyphra_attention, seed):
    c, ref, ours = models(eoa=1.0)  # EOA unlikely: the reading reaches the filler
    rows, vector = prompt(seed), embedding()
    registry = zc.tiny_registry(seed)
    want_rows, want_eos, want_record = zyphra_take(ref, rows, vector, seed, 80, short_text=3, registry=registry)
    made, eos_frame, record = our_take(ours, rows, vector, seed, 80, short_text=3, registry=registry)
    assert torch.equal(made, torch.stack(want_rows))
    assert eos_frame == want_eos and record == want_record
    assert record["end"].startswith("short_text"), record


def test_spans_follow_the_reading_without_laci_beside_a_controls_twin_as_zyphras(zyphra_attention):
    c, ref, ours = models()
    rows, vector = prompt(7), embedding()
    parts = steering_parts(c)
    ranges = [(3, 8), (12, 18)]
    heads = zn.LaciHeads.parse(HEADS)
    start, length = locate_text_span(rows, N)
    cond = rt.Branch(rows.to(torch.int32), vector, 0, list(CONDITIONS), 1)
    follower = zc.SpanFollower(ranges, parts.schedule[:, 3:])
    want, want_eos = generate_rows(ref, cond, sampling=rt.Sampling(), seed=7, max_tokens=60, stop_id=4096,
                                   twin=replace(cond, steered=False), cfg_scale=1.5, steer=steer_fn(parts, follower),
                                   probe=ProbeState(heads.heads, start, length), observer=follower)
    ours_follower = zn.SpanFollower(ranges, parts.schedule[:, 3:])
    resolved = zn.Resolved(None, parts.hidden_delta, parts.schedule, None, parts.release_delta)
    plan = zn.Plan(rows.to(torch.int32), vector, 1, CONDITIONS, zn.CONTROLS_CFG, 1.5,
                   zn.FollowedControls(parts.sources, resolved, parts.release, ours_follower))
    with torch.inference_mode():  # as the engine runs a line
        line, made = zn.generate(speaker_of(ours), plan, rt.our_sampling(rt.Sampling()), 7, 60,
                                 probe=zn.Probe(heads.heads, start, length), observer=ours_follower)
    assert torch.equal(made.frames, torch.stack(want)[:, :N].long())
    assert line.eos_frame == want_eos
    assert ours_follower._weights == follower._weights and any(any(w) for w in follower._weights.values())
