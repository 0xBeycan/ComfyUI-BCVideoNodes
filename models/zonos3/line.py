# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tts/plan.py (request_rules: R6 the silence prefill,
# R8 the decode context, R10 the controls, R12 CFG; build_prompt), model/src/zonos3/speaker_cfg.py (speaker_cfg_twin),
# model/src/zonos3/reference/synth.py (slerp, generate_rows, steer_fn, decode_rows, fade_out, _laci) and
# model/src/zonos3/tts/stream.py (StreamDecoder: the whole decode with its decode context).
# Modified: ported onto this pack's layers.
"""One ZONOS3-Mini generation, from a planned prompt to its rows: what the engine runs for a line of speech and for
each region of a speech edit.

A Plan holds the prompt rows, the speaker row's embedding (raw-space controls already applied), where the condition
rows sit and their buckets, the CFG twin (speaker CFG: the prompt without its speaker prompt, conditions unknown, the
hidden steering on both rows; controls CFG: the same prompt with its generated rows unsteered) and the line's hidden
steering (steering.Controls). `generate` runs it on a Speaker through the core's loop, the stop id EOA (a line) or the
span-end id on the grown head (an edit fill); `generate_laci` runs a line under LACI (laci.py), attempt by attempt."""
import copy
from dataclasses import dataclass

import torch

from ..common.tts import decode, sampling
from . import lm, text
from .laci import LaciSession
from .probe import Probe, locate_text_span
from .steering import Controls

SPEAKER_CFG, CONTROLS_CFG = "speaker", "controls"


@dataclass
class Plan:
    rows: torch.Tensor  # [R, 11] int32
    embedding: torch.Tensor | None  # the speaker row's 192-d vector (row 0), or None
    lead: int  # the rows before the condition rows (the speaker row or the reference prefix)
    buckets: tuple  # the condition rows' buckets
    cfg: str | None = None  # SPEAKER_CFG, CONTROLS_CFG or None
    scale: float = 1.0
    controls: Controls | None = None
    cold: bool = False  # the prompt ends without audio rows (Zyphra's cold-start delay)


def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    """Spherical interpolation of two speaker embeddings, in float32 on the CPU (synth.slerp)."""
    v0 = v0.detach().to(torch.float32, copy=True).cpu().contiguous().view(-1)
    v1 = v1.detach().to(torch.float32, copy=True).cpu().contiguous().view(-1)
    if v0.shape != v1.shape:
        raise ValueError(f"Cannot blend speaker embeddings of shapes {tuple(v0.shape)} and {tuple(v1.shape)}.")
    blend = float(t)
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be between 0 and 1.")
    n0 = v0 / (torch.linalg.vector_norm(v0) + 1e-8)
    n1 = v1 / (torch.linalg.vector_norm(v1) + 1e-8)
    omega = torch.acos(torch.clamp(torch.dot(n0, n1), -1.0, 1.0))
    if float(omega) < 1e-6:
        return ((1.0 - blend) * v0 + blend * v1).contiguous()
    sin = torch.sin(omega)
    return ((torch.sin((1.0 - blend) * omega) / sin) * v0 + (torch.sin(blend * omega) / sin) * v1).contiguous()


def cfg_kind(speaker_scale: float, controls_scale: float, has_speaker_prompt: bool, steered: bool,
             has_embedding: bool) -> tuple[str | None, float]:
    """R12: one twin per line: speaker CFG (it needs a speaker prompt) or controls CFG (a hidden delta and a speaker
    row); not both."""
    if speaker_scale != 1.0:
        if not has_speaker_prompt:
            raise ValueError("Speaker CFG needs a speaker prompt: a clone's reference or embedding, or a voice.")
        if controls_scale != 1.0:
            raise ValueError("Speaker and controls CFG cannot be combined: set one of the two scales to 1.")
        return SPEAKER_CFG, float(speaker_scale)
    if steered and has_embedding and controls_scale != 1.0:
        return CONTROLS_CFG, float(controls_scale)
    return None, 1.0


def generate(speaker: lm.Speaker, plan: Plan, settings: sampling.Sampling, seed: int, max_frames: int, *,
             stop: int = text.EOA, min_frames: int = 0, stop_boost=None, probe=None,
             observer=None) -> tuple[lm.Line, decode.Generated]:
    """The rows of `plan` on `speaker` (at most max_frames), every draw from one generator seeded with `seed`: (the
    Line, which holds the aligned stop frame, and the core's Generated). `probe` and `observer`: the line's alignment
    probe and who reads it (a span_follow.SpanFollower; lm.Line)."""
    model = speaker.model
    rows = plan.rows.to(speaker.device, torch.long)
    prompt = model.embed(rows, plan.embedding, (plan.lead, plan.buckets))
    twin = None
    if plan.cfg == SPEAKER_CFG:
        twin = model.embed(rows[plan.lead:], None, (0, text.condition_ids()))
    elif plan.cfg == CONTROLS_CFG:
        twin = prompt.clone()
    steering = None
    if plan.controls is not None and plan.controls.active:
        steering = lm.Steering(plan.controls.sources, 2 if plan.cfg == SPEAKER_CFG else 1, plan.controls.delta)
    generator = torch.Generator(speaker.device).manual_seed(seed)
    line = lm.Line(speaker, twin, plan.scale, settings, generator, max_frames, stop=stop, min_frames=min_frames,
                   cold=plan.cold, steering=steering, stop_boost=stop_boost, probe=probe, observer=observer)
    return line, decode.generate(line, prompt, decode.Limits(max_frames), line.graphed())


def generate_laci(speaker: lm.Speaker, plan: Plan, settings: sampling.Sampling,
                  session: LaciSession) -> tuple[torch.Tensor, int | None]:
    """The take of `plan` under LACI (synth._laci): attempts until `session` makes it final, the first from the whole
    prompt (its last session.n_prefill rows the silence rows that open the session's stream) under session.seed, each
    rollback's from the prompt without its silence rows plus the continuation's rows, prefilled again, under its seed
    and budget, its kept rows counted by the repetition penalty and its steering frames after them. Returns the take's
    generated rows [N, 11] int32 (the stream after the silence rows) and its end, session.eos_frame()."""
    if plan.cfg is not None:
        raise ValueError("LACI runs without a CFG twin: set cfg_scale and controls_cfg_scale to 1.")
    model = speaker.model
    rows = plan.rows.to(torch.int32)
    head = rows[:len(rows) - session.n_prefill]
    start, length = locate_text_span(rows)
    seed, max_tokens, kept = session.seed, session.max_tokens, 0
    while True:
        probe = Probe(session.heads.heads, start, length, session.probe_mask())
        steering = None
        if plan.controls is not None and plan.controls.active:
            controls = copy.copy(plan.controls)
            controls.offset = kept  # the continuation's frames come after its kept rows
            steering = lm.Steering(controls.sources, 1, controls.delta)
        generator = torch.Generator(speaker.device).manual_seed(seed)
        cold = not bool((rows[-1, :text.CODEBOOKS] != text.PAD).any())  # synth.generate_rows' has_audio_prefix
        history = rows[len(rows) - kept:, :text.CODEBOOKS] if kept else None
        line = lm.Line(speaker, None, 1.0, settings, generator, max_tokens, cold=cold, steering=steering,
                       stop_boost=session.stop_boost, kept=history, probe=probe, observer=session,
                       on_row=session.append)
        prompt = model.embed(rows.to(speaker.device, torch.long), plan.embedding, (plan.lead, plan.buckets))
        decode.generate(line, prompt, decode.Limits(max_tokens), None)
        continuation = session.finish_attempt()
        if continuation is None:
            break
        rows = torch.cat((head, continuation.rows))
        seed, max_tokens, kept = continuation.seed, continuation.max_tokens, continuation.history_rows
    return torch.stack(session.stream[session.n_prefill:]), session.eos_frame()


def decode_frames(decoder, frames: torch.Tensor, window: int, context: torch.Tensor | None = None) -> torch.Tensor:
    """The wave of codec `frames` [n, 10] (the core's windowed decode, the decoder's receptive field as left context):
    with `context` (a reference's tail codes) decoded before them and its samples dropped (the decode context)."""
    from ..common.tts import codec
    from . import zac

    config = decoder.config
    lead = 0
    if context is not None and len(context):
        lead = len(context)
        frames = torch.cat((context.to(frames.dtype), frames))
    wave = codec.decode_windowed(decoder, frames, window, zac.receptive_field(config), config.hop, right_context=1)
    return wave[lead * config.hop:]


def fade_out(samples: torch.Tensor, rate: int, fade_out_ms: float) -> torch.Tensor:
    """The last fade_out_ms of `samples` under a raised-cosine fade (synth.fade_out)."""
    if fade_out_ms <= 0 or not len(samples):
        return samples
    n = min(len(samples), int(rate * fade_out_ms / 1000.0))
    if n <= 0:
        return samples
    samples = samples.clone()
    samples[-n:] *= 0.5 * (1.0 + torch.cos(torch.linspace(0.0, torch.pi, n, dtype=torch.float32)))
    return samples
