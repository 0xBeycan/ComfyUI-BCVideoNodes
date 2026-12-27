"""ZONOS3-Mini's reading-position runtime (models/zonos3/laci.py, short_text.py, span_follow.py, and their use in
engine.py) against Zyphra's own code copied below (Zyphra/ZONOS3-Mini 9d9dfaa, MIT: model/src/zonos3/tts/laci.py
Detector, AciCenter, LaciHeads, RateBuckets, LaciSession; tts/short_text.py is_short, prompt, ShortCut; tts/
span_follow.py; tts/superbpe.py payload_ids; the observation traces of servers/ggml/tests/parity/
test_ggml_laci_replay.py and model/tests/test_laci.py). The session copy keeps Zyphra's `hold` (the whole decode,
this pack's) and leaves out the duration target's branches (a server plugin's; no request sets one):

- the Detector and AciCenter on synthetic readings (clean, skips, stalls, early EOA, rollbacks, random): the same
  failures, frontier, text-done row and pace after every observation;
- a LaciSession driven through Zyphra's replay traces (skips, stalls with a span follower, early EOA, a spent budget,
  two slow bins, short texts that are cut, run on or skip; random readings): the same probe windows, stops, stop boost,
  continuations, final stream, end and record;
- the SpanFollower's decisions and the span token ranges (normalisation, SuperBPE offsets, the phoneme, start and pause
  markers), a short text's prompt and filler token, ShortCut's cut;
- the engine: its new options (laci, short_text, control_span_follow and its lead / lag) planned as Zyphra's rules
  R11, R14 and R17 plan them, the head files fetched per language, a LACI take decoded up to its end.

The alignment readout and whole lines on the tiny model: test_tts_zonos3_laci_line.py.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_laci.py
"""
import base64
import bisect
import difflib
import json
import math
import random
import re
import statistics
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from names import Names, refs, seams

zl = Names("zonos3_laci", {
    **refs("models.zonos3.laci", "Detector", "AciCenter", "LaciConfig", "LaciHeads", "LaciSession", "heads_file"),
    **refs("models.zonos3.short_text", "registry", "prompt", "is_short", "ShortCut", "REGISTRY"),
    **refs("models.zonos3.span_follow", "SpanFollower", "FollowConfig", "FollowedControls", "map_offsets",
           "token_char_ranges", "span_token_ranges"),
    **refs("models.zonos3.text", "TextRows", "GRAMMARS"),
    **refs("models.zonos3.engine", "frames_to_decode", "Zonos3Engine", "MAIN_REPO"),
    **seams("models.zonos3.line", "generate", "generate_laci"),
})

C = 10
TEXT_LEN = 100
FPT = 4


# --- Zyphra's code: model/src/zonos3/tts/laci.py ---------------------------------------------------------------------

@dataclass(frozen=True)
class LaciConfig:
    bin_tokens: int = 8
    cover_frac: float = 0.5
    skip_frac: float = 0.15
    stall_factor: float = 3.0
    min_stall_frames: int = 45
    tail_frames: int = 15
    rollback_margin_frames: int = 8
    max_retries: int = 8
    pace_window_bins: int = 16
    warmup_bins: int = 2
    stop_boost: float = 3.0
    stop_boost_delay: int = 6


@dataclass(frozen=True)
class Failure:
    kind: str
    detect_row: int
    onset_row: int
    rollback_row: int
    bin: int
    frontier: int


class Detector:
    def __init__(self, text_len, frames_per_token_prior, cfg, min_rollback_row):
        if text_len < 1:
            raise ValueError(f"text_len must be >= 1, got {text_len}")
        self.text_len = int(text_len)
        self.prior = float(frames_per_token_prior)
        self.cfg = cfg
        self.min_rollback_row = int(min_rollback_row)
        self.nb = -(-self.text_len // cfg.bin_tokens)
        self._obs_rows = []
        self._obs_pos = []
        self._bumps = []
        self._reset()

    def _reset(self):
        self._counts = [0] * self.nb
        self._first_row = [None] * self.nb
        self._frontier = 0
        self._last_advance_row = None
        self._done_row = None
        self._read_row = None

    def _tokens(self, b):
        return min(self.cfg.bin_tokens, self.text_len - b * self.cfg.bin_tokens)

    @property
    def frontier(self):
        return self._frontier

    @property
    def done_row(self):
        return self._done_row

    def pace_tok(self):
        lo = max(0, self._frontier - self.cfg.pace_window_bins)
        rates = [self._counts[x] / self._tokens(x) for x in range(lo, self._frontier)]
        if len(rates) < self.cfg.warmup_bins:
            return self.prior
        return statistics.median(rates)

    def _share(self, b):
        return self.pace_tok() * self._tokens(b)

    def last_pos_before(self, row):
        i = bisect.bisect_left(self._obs_rows, row)
        return self._obs_pos[i - 1] if i else 0

    def stop_row(self):
        if self._done_row is None:
            return None
        return self._done_row + self.cfg.tail_frames

    def commit_row(self, next_row):
        if self._done_row is not None:
            return math.inf
        onsets = [next_row if self._last_advance_row is None else self._last_advance_row, next_row]
        onsets += [r for r in self._first_row[self._frontier + 2:] if r is not None]
        return self._rollback(min(onsets))

    def _rollback(self, onset):
        return max(onset - self.cfg.rollback_margin_frames, self.min_rollback_row)

    def observe(self, row, pos):
        if not 0 <= pos < self.text_len:
            raise ValueError(f"pos {pos} outside text span [0, {self.text_len})")
        if self._obs_rows and row <= self._obs_rows[-1]:
            raise ValueError(f"rows must increase: got {row} after {self._obs_rows[-1]}")
        self._obs_rows.append(row)
        self._obs_pos.append(pos)
        return self._step(row, pos)

    def _step(self, row, pos):
        cfg = self.cfg
        b = pos // cfg.bin_tokens
        self._counts[b] += 1
        if self._first_row[b] is None:
            self._first_row[b] = row
        if self._last_advance_row is None:
            self._last_advance_row = row
        if b > self._frontier and self._counts[b] >= cfg.cover_frac * self._share(b):
            for x in range(self._frontier + 1, b):
                if self._counts[x] < cfg.skip_frac * self._share(x):
                    onset = min(self._first_row[y] for y in range(x + 1, self.nb) if self._first_row[y] is not None)
                    return Failure(
                        "skip", detect_row=row, onset_row=onset, rollback_row=self._rollback(onset), bin=x, frontier=b
                    )
            self._frontier = b
            self._last_advance_row = row
        if self._done_row is None:
            limit = max(cfg.stall_factor * self.pace_tok() * cfg.bin_tokens, cfg.min_stall_frames)
            if row - self._last_advance_row > limit:
                onset = self._last_advance_row
                return Failure(
                    "hallucination",
                    detect_row=row,
                    onset_row=onset,
                    rollback_row=self._rollback(onset),
                    bin=self._frontier + 1,
                    frontier=self._frontier,
                )
        if self._read_row is None and pos >= self.text_len - 1:
            self._read_row = row
        if (
            self._done_row is None
            and self._read_row is not None
            and self._frontier >= self.nb - 2
            and self._counts[self.nb - 1] >= self._share(self.nb - 1)
        ):
            self._done_row = row
        return None

    def on_eos(self, row):
        if self._frontier < self.nb - 2:
            return Failure(
                "truncation",
                detect_row=row,
                onset_row=row,
                rollback_row=self._rollback(row),
                bin=self._frontier + 1,
                frontier=self._frontier,
            )
        return None

    def truncate(self, row):
        keep = bisect.bisect_left(self._obs_rows, row)
        rows, poss = self._obs_rows[:keep], self._obs_pos[:keep]
        bumps = [r for r in self._bumps if r < row]
        self._obs_rows, self._obs_pos = [], []
        self._reset()
        pending = list(bumps)
        for r, p in zip(rows, poss):
            while pending and r > pending[0]:
                if self._last_advance_row is not None:
                    self._last_advance_row = max(self._last_advance_row, pending[0])
                pending.pop(0)
            self._obs_rows.append(r)
            self._obs_pos.append(p)
            failure = self._step(r, p)
            assert failure is None, f"replay raised {failure}"
        if self._last_advance_row is not None:
            self._last_advance_row = max(self._last_advance_row, row)
        self._bumps = bumps + [row]


class AciCenter:
    def __init__(self, c0, text_len):
        self.text_len = int(text_len)
        self.c0 = min(max(int(c0), 0), self.text_len - 1)
        self._d = [0.0]
        self.center = self.c0

    def update(self, m):
        d = self._d
        if self.c0 + len(d) < self.text_len:
            d.append(math.inf)
        for i in range(len(d) - 1, 0, -1):
            d[i] = min(d[i], d[i - 1]) + (m - (self.c0 + i)) ** 2
        d[0] += (m - self.c0) ** 2
        best = 0
        for i in range(1, len(d)):
            if d[i] < d[best]:
                best = i
        self.center = min(max(self.c0 + best, self.center), self.center + 1)
        return self.center


@dataclass(frozen=True)
class LaciHeads:
    heads: tuple
    radius: dict
    frames_per_token: float

    @classmethod
    def load(cls, spec):  # Zyphra reads the JSON from a path; the parsed JSON here
        if not spec.get("heads"):
            raise ValueError("no alignment heads")
        heads = tuple((int(h["layer"]), int(h["head"])) for h in spec["heads"])
        radius = {(int(h["layer"]), int(h["head"])): int(h["radius"]) for h in spec["heads"]}
        return cls(heads, radius, float(spec["frames_per_token"]))


@dataclass(frozen=True)
class RateBuckets:
    index: int
    edges: tuple
    n_buckets: int
    first: int = 0

    @property
    def last(self):
        return self.first + len(self.edges)

    def row(self, bucket):
        return bucket if 0 <= bucket < self.n_buckets else self.n_buckets

    def rate(self, bucket):
        e, i = self.edges, bucket - self.first
        if i <= 0:
            return e[0] - (e[1] - e[0]) / 2
        if i >= len(e):
            return e[-1] + (e[-1] - e[-2]) / 2
        return (e[i - 1] + e[i]) / 2

    def retry_bucket(self, bucket, ratio):
        want = self.first + bisect.bisect_right(self.edges, self.rate(bucket) * ratio)
        want = max(want, bucket + 1) if ratio > 1 else min(want, bucket - 1)
        return want if self.first <= want <= self.last else None


@dataclass(frozen=True)
class Continuation:
    rows: torch.Tensor
    history_rows: int
    seed: int | None
    max_tokens: int
    condition_values: list | None = None
    steering_delta: torch.Tensor | None = None
    swap_delta: bool = False


def _failure_record(f, retry_seed, ignored, resume_row=None, retry_bucket=None):
    rollback = f.rollback_row if resume_row is None else int(resume_row)
    return {
        "kind": f.kind,
        "detect_row": f.detect_row,
        "onset_row": f.onset_row,
        "rollback_row": rollback,
        "clamped": rollback != f.rollback_row,
        "bin": f.bin,
        "frontier": f.frontier,
        "retry_seed": retry_seed,
        "ignored": ignored,
        "retry_bucket": retry_bucket,
    }


@dataclass(eq=False)
class LaciSession:
    # the state Zyphra annotates as optional typed Any here: ty does not follow the invariants that make it set
    heads: LaciHeads
    cfg: LaciConfig
    prefill_rows: torch.Tensor
    seed: int | None
    max_tokens: int
    n_codebooks: int
    hold: bool = False
    stream: list = field(default_factory=list)
    attempt_start: Any = 0
    emitted: int = 0
    detector: Any = None
    text_len: int = 0
    attempts: int = 0
    failures: list = field(default_factory=list)
    probation: tuple | None = None
    pending_failure: Failure | None = None
    text_done: bool = False
    eos_row: int | None = None
    generated_total: int = 0
    end: Any = None
    _ignored: set = field(default_factory=set)
    rates: RateBuckets | None = None
    condition_values: list | None = None
    bucket: int | None = None
    pace_retries: int = 0
    follower: Any = None
    short_text: int | None = None
    short_registry: Any = None  # Zyphra's ShortCut reads the module's registry; given here
    short: Any = None
    short_retries: int = 0

    def __post_init__(self):
        self.stream = list(self.prefill_rows.to(torch.int32))
        self.attempt_start = self.n_prefill
        if self.bucket is None and self.rates is not None and self.condition_values is not None:
            self.bucket = int(self.condition_values[self.rates.index])
        if self.short_text is not None:
            self.short = ShortCut(int(self.short_text), self.n_codebooks, self.short_registry)

    @property
    def rate_bucket(self):
        if self.rates is None or self.condition_values is None:
            return None
        return self.bucket

    @property
    def n_prefill(self):
        return int(self.prefill_rows.shape[0])

    def window(self, center):
        return {h: (center - r + 1, center + r - 1) for h, r in self.heads.radius.items()}

    def probe_mask(self):
        return self.window(self.probation[1].center) if self.probation is not None else None

    def stop_boost(self):
        det = self.detector
        if det is None or det.done_row is None or len(self.stream) < det.done_row + self.cfg.stop_boost_delay:
            return 0.0
        return float(self.cfg.stop_boost)

    def on_step(self, probe, step, pos, m):
        row = self.attempt_start + step
        if self.follower is not None:
            self.follower.observe(row - self.n_prefill, pos)
        if self.detector is None:
            self.text_len = probe.text_len
            self.detector = Detector(probe.text_len, self.heads.frames_per_token, self.cfg, self.n_prefill)
        det = self.detector
        if self.probation is not None:
            failure, aci = self.probation
            probe.mask = self.window(aci.update(m))
            if det.frontier > failure.frontier:
                self.probation, probe.mask = None, None
        f = det.observe(row, pos)
        if f is not None:
            if self.attempts < self.cfg.max_retries:
                self.pending_failure, probe.stop = f, True
                return
            self._ignore(f)
        if self.short is not None:
            self.short.observe_reading(row - self.n_prefill, pos)
            if self.short.decided is not None:
                probe.stop = True
                return
        stop_row = det.stop_row()
        if stop_row is not None and row >= stop_row + self.n_codebooks + 2:
            self.text_done, probe.stop = True, True

    def _ignore(self, f):
        key = (f.kind, f.bin, f.onset_row)
        if key not in self._ignored:
            self._ignored.add(key)
            self.failures.append(_failure_record(f, None, True))

    def append(self, row, eos_frame):
        self.stream.append(row.to(torch.int32))
        self.generated_total += 1
        if eos_frame is not None:
            self.eos_row = self.attempt_start + int(eos_frame)
        if self.short is not None:
            self.short.observe_row(row)

    def commit_row(self):
        n = len(self.stream)
        if self.end is not None:
            return n
        if self.hold or self.short is not None:
            return self.n_prefill
        if self.attempts >= self.cfg.max_retries:
            row = n
        else:
            eos = self.eos_row if self.eos_row is not None else n - (self.n_codebooks - 1)
            row = max(eos - self.cfg.rollback_margin_frames, self.n_prefill)
            if self.detector is not None:
                row = min(row, self.detector.commit_row(n))
            else:
                row = self.n_prefill
        return max(self.n_prefill, min(row, n - 1))

    def drain(self, final=False):
        upto = len(self.stream) if final else self.commit_row()
        start = self.n_prefill + self.emitted
        out = self.stream[start:upto]
        self.emitted += len(out)
        return out

    def finish_attempt(self):
        f = self.pending_failure
        if f is None and self.eos_row is not None and self.detector is not None and self.short is None:
            f = self.detector.on_eos(self.eos_row)
            if f is not None and self.attempts >= self.cfg.max_retries:
                self._ignore(f)
                f = None
        if f is None and self.short is not None:
            f = self._short_run_on()
        resume = None if f is None else max(f.rollback_row, self.n_prefill + self.emitted)
        if f is not None and self.max_tokens - (resume - self.n_prefill) <= 0:
            self._ignore(f)
            f = None
        if f is None:
            if self.short is not None and self.short.enter is not None:
                self.end = self._short_end()
            elif self.text_done:
                self.end = ("text_done", self.detector.stop_row())
            elif self.eos_row is not None:
                self.end = ("eos", self.eos_row)
            else:
                self.end = ("max_tokens", None)
            return None
        bucket = None
        self.attempts += 1
        seed = None if self.seed is None else self.seed + 1000 * self.attempts
        self.failures.append(_failure_record(f, seed, False, resume, bucket))
        del self.stream[resume:]
        self.detector.truncate(resume)
        if self.follower is not None:
            self.follower.truncate(resume - self.n_prefill)
        if self.short is not None:
            self.short.truncate(resume - self.n_prefill)
        if f.kind == "short_run_on":
            self.short_retries += 1
            self.probation = None
        else:
            self.probation = (f, AciCenter(self.detector.last_pos_before(resume), self.text_len))
        self.pending_failure, self.text_done, self.eos_row = None, False, None
        self.attempt_start = resume
        return Continuation(
            torch.stack(self.stream),
            resume - self.n_prefill,
            seed,
            self.max_tokens - (resume - self.n_prefill),
            None if self.condition_values is None else list(self.condition_values),
        )

    def _short_run_on(self):
        decided = self.short.decided
        if decided is None or decided[0] != "run_on":
            return None
        det = self.detector
        f = Failure(
            "short_run_on",
            detect_row=len(self.stream) - 1,
            onset_row=self.n_prefill + decided[1],
            rollback_row=self.n_prefill,
            bin=det.frontier,
            frontier=det.frontier,
        )
        if self.short_retries < self.short.cfg.max_retries and self.attempts < self.cfg.max_retries:
            return f
        self._ignore(f)
        return None

    def _short_end(self):
        decided = self.short.decided
        if decided is not None and decided[0] == "cut":
            return ("short_text", self.n_prefill + decided[1])
        frames = min(self.short.enter, len(self.stream) - self.n_prefill - (self.n_codebooks - 1))
        if self.eos_row is not None:
            frames = min(frames, self.eos_row - self.n_prefill)
        return ("short_text_forced", self.n_prefill + max(frames, 0))

    def eos_frame(self):
        eos = self.end[1]
        return None if eos is None else int(eos) - self.n_prefill

    def record(self):
        det = self.detector
        kind, eos = self.end
        final_rows = (len(self.stream) if eos is None else int(eos)) - self.n_prefill
        return {
            "attempts": self.attempts,
            "capped": self.attempts >= self.cfg.max_retries,
            "end": kind,
            "text_len": self.text_len,
            "n_bins": det.nb if det else 0,
            "final_rows": final_rows,
            "final_eos_row": None if eos is None else int(eos),
            "generated_total": self.generated_total,
            "pace_tok": det.pace_tok() if det else None,
            "heads": [list(h) for h in self.heads.heads],
            "failures": list(self.failures),
            "pace_retries": self.pace_retries,
            "rate_bucket": self.rate_bucket,
        }


# --- Zyphra's code: model/src/zonos3/tts/short_text.py (the registry parsed from its JSON here) -----------------------

@dataclass(frozen=True)
class ShortTextConfig:
    pause_marker: str
    max_words: int
    max_ratio: tuple
    lookback: int
    min_voiced: int
    max_frames: int
    max_retries: int
    codebook_size: int
    threshold: int
    weights: object
    fillers: dict


def short_registry(d):
    import numpy as np
    s, cut = d["silence"], d["cut"]
    n, size = int(s["n_codebooks"]), int(s["codebook_size"])
    weights = np.frombuffer(base64.b64decode(s["weights"]), dtype=np.int8).reshape(n, size).astype(np.int32)
    return ShortTextConfig(
        pause_marker=d["pause_marker"],
        max_words=int(d["max_words"]),
        max_ratio=(int(d["max_ratio"][0]), int(d["max_ratio"][1])),
        lookback=int(cut["lookback"]),
        min_voiced=int(cut["min_voiced"]),
        max_frames=int(cut["max_frames"]),
        max_retries=int(cut["max_retries"]),
        codebook_size=size,
        threshold=int(s["threshold"]),
        weights=weights,
        fillers=dict(d["fillers"]),
    )


def is_short(text, language, spec, cfg):
    if len(text.split()) > cfg.max_words:
        return False
    n = len(payload_ids(text, spec))
    return 0 < n and n * cfg.max_ratio[1] <= len(payload_ids(cfg.fillers[language], spec)) * cfg.max_ratio[0]


def short_prompt(text, language, spec, cfg):
    if spec is None or spec.get("pauses") is None or cfg.pause_marker not in spec["pauses"]["markers"]:
        return None
    if language not in cfg.fillers or PAUSE_MARKER_RE.search(text):
        return None
    if any(m in text for m in (START_MARKER, PHONEME_OPEN, PHONEME_CLOSE)) or not is_short(text, language, spec, cfg):
        return None
    full = text + cfg.pause_marker + cfg.fillers[language]
    for i, (a, b) in enumerate(token_char_ranges(full, spec)):
        if a > len(text) and not full[a:b].isspace():
            return full, i
    raise ValueError("short text: the filler has no token")


class ShortCut:
    def __init__(self, filler_token, n_codebooks, cfg):
        self.filler_token, self.n_codebooks = filler_token, n_codebooks
        self.cfg = cfg
        self.enter = None
        self.decided = None
        self._rows = []
        self._silent = []

    def truncate(self, n):
        del self._rows[n:]
        del self._silent[max(0, n - self.n_codebooks + 1):]
        if self.enter is not None and self.enter >= n:
            self.enter = None
        self.decided = None
        self._decide()

    def observe_reading(self, frame, pos):
        if self.enter is None and pos >= self.filler_token:
            self.enter = frame
            self._decide()

    def observe_row(self, row):
        self._rows.append([int(x) for x in row[: self.n_codebooks]])
        f = len(self._rows) - self.n_codebooks
        if f >= 0:
            self._silent.append(self._is_silent(f))
            self._decide()

    def _is_silent(self, f):
        cfg = self.cfg
        codes = [self._rows[f + k][k] for k in range(self.n_codebooks)]
        if any(not 0 <= c < cfg.codebook_size for c in codes):
            return False
        return sum(int(cfg.weights[k, c]) for k, c in enumerate(codes)) > cfg.threshold

    def _decide(self):
        if self.decided is not None or self.enter is None:
            return
        cfg = self.cfg
        voiced = 0
        for f, silent in enumerate(self._silent):
            voiced += not silent
            if f < self.enter - cfg.lookback:
                continue
            if f + 1 - self.enter > cfg.max_frames:
                self.decided = ("run_on", self.enter)
                return
            if silent and voiced >= cfg.min_voiced:
                self.decided = ("cut", f + 1)
                return


# --- Zyphra's code: model/src/zonos3/tts/superbpe.py (markers, payload_ids; the spec's tokenizer object as "bpe") -----

PHONEME_OPEN, PHONEME_CLOSE = "\ue000", "\ue001"
START_MARKER = "\ue002"
PAUSE_MARKER_RE = re.compile("[\ue003-\ue00a]")


def _bpe(text, spec):
    return [i + 4 for i in spec["bpe"].encode(text, add_special_tokens=False).ids]


def payload_ids(text, spec):
    if START_MARKER in text:
        return [spec["start"]["id"]] + payload_ids(text[1:], spec)
    if PAUSE_MARKER_RE.search(text):
        ids_of = dict(zip(spec["pauses"]["markers"], spec["pauses"]["ids"]))
        ids, pos = [], 0
        for match in PAUSE_MARKER_RE.finditer(text):
            if match.start() > pos:
                ids.extend(payload_ids(text[pos: match.start()], spec))
            ids.append(ids_of[match.group()])
            pos = match.end()
        if pos < len(text):
            ids.extend(payload_ids(text[pos:], spec))
        return ids
    phonemes = spec.get("phonemes")
    if phonemes is None or (phonemes["open_marker"] not in text and phonemes["close_marker"] not in text):
        return _bpe(text, spec)
    raise AssertionError("the tests' short texts carry no pronunciation group")


# --- Zyphra's code: model/src/zonos3/tts/span_follow.py ---------------------------------------------------------------

RAMP_FRAMES = 3


@dataclass(frozen=True)
class FollowConfig:
    lead: float = 1.0
    lag: float = 0.0
    smooth: int = 3
    ramp: int = RAMP_FRAMES


def map_offsets(original, final, offsets, *, end=False):
    if original == final:
        return [int(o) for o in offsets]
    blocks = [
        op for op in difflib.SequenceMatcher(None, original, final, autojunk=False).get_opcodes() if op[2] > op[1]
    ]
    starts = [op[1] for op in blocks]
    out = []
    for o in offsets:
        o = int(o)
        if o >= len(original):
            out.append(len(final))
            continue
        tag, i1, i2, j1, j2 = blocks[bisect.bisect_right(starts, o) - 1]
        if tag == "equal":
            out.append(j1 + o - i1)
        else:
            x = j1 + (o - i1) * (j2 - j1) / (i2 - i1)
            out.append(int(-(-x // 1)) if end else int(x))
    return out


def token_char_ranges(text, spec):
    if spec is None:
        ranges = [(i, i + 1) for i, ch in enumerate(text) for _ in ch.encode("utf-8")]
    else:
        bpe = spec["bpe"]

        def stretch(s, base):
            return [(base + a, base + b) for a, b in bpe.encode(s, add_special_tokens=False).offsets] if s else []

        def payload(s, base):
            if spec.get("start") is not None and START_MARKER in s:
                return [(base, base + 1), *payload(s[1:], base + 1)]
            if spec.get("pauses") is not None and PAUSE_MARKER_RE.search(s):
                out, pos = [], 0
                for match in PAUSE_MARKER_RE.finditer(s):
                    if match.start() > pos:
                        out += payload(s[pos: match.start()], base + pos)
                    out.append((base + match.start(), base + match.end()))
                    pos = match.end()
                if pos < len(s):
                    out += payload(s[pos:], base + pos)
                return out
            phonemes = spec.get("phonemes")
            if phonemes is None or (phonemes["open_marker"] not in s and phonemes["close_marker"] not in s):
                return stretch(s, base)
            open_, close = phonemes["open_marker"], phonemes["close_marker"]
            out, pos = [], 0
            while pos < len(s):
                start = s.find(open_, pos)
                out += stretch(s[pos:] if start < 0 else s[pos:start], base + pos)
                if start < 0:
                    break
                end = s.find(close, start + 1)
                out += [(base + i, base + i + 1) for i in range(start, end + 1)]
                pos = end + 1
            return out

        ranges = payload(text, 0)
    return [(0, 0), *ranges, (len(text), len(text))]


def span_token_ranges(text, final, spans, spec):
    ranges = token_char_ranges(final, spec)
    trimmed = []
    for a, b in ranges:
        while a < b and final[a].isspace():
            a += 1
        while b > a and final[b - 1].isspace():
            b -= 1
        trimmed.append((a, b))
    out = []
    for start, end in spans:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        s, e = map_offsets(text, final, [start])[0], map_offsets(text, final, [end], end=True)[0]
        hit = [i for i, (a, b) in enumerate(trimmed) if a < b and a < e and s < b]
        if hit:
            out.append((hit[0], hit[-1] + 1))
        else:
            first = next((i for i, (a, b) in enumerate(trimmed) if a < b and b > s), len(ranges) - 1)
            out.append((first, first))
    return out


class SpanFollower:
    def __init__(self, ranges, deltas, cfg=FollowConfig(), origin=0):
        if deltas.dim() != 2 or deltas.shape[0] != len(ranges):
            raise ValueError(f"span follower: {len(ranges)} token ranges for deltas of shape {tuple(deltas.shape)}")
        if cfg.smooth < 1 or cfg.ramp < 1:
            raise ValueError("span follower: smooth and ramp must be >= 1")
        self.ranges = [(int(a), int(b)) for a, b in ranges]
        self.deltas = deltas.to(torch.float32)
        self.cfg = cfg
        self.origin = int(origin)
        self._frames = []
        self._pos = []
        self._best = 0.0
        k = len(self.ranges)
        self._enter: list = [None] * k
        self._exit: list = [None] * k
        self._weights = {}

    def on_step(self, probe, step, pos, m):
        self.observe(self.origin + step, pos)

    def observe(self, frame, pos):
        if self._frames and frame <= self._frames[-1]:
            raise ValueError(f"span follower: frames must increase, got {frame} after {self._frames[-1]}")
        self._frames.append(int(frame))
        self._pos.append(int(pos))
        self._advance(len(self._pos))

    def _advance(self, n):
        med = statistics.median(self._pos[max(0, n - self.cfg.smooth): n])
        self._best = min(max(self._best, med), self._best + 1.0)

    @property
    def position(self):
        return self._best

    def weights(self, frame):
        frame = int(frame)
        w = self._weights.get(frame)
        if w is not None:
            return w
        cfg, s = self.cfg, self._best
        for k, (a, b) in enumerate(self.ranges):
            if a >= b:
                continue
            if self._enter[k] is None and s >= a - cfg.lead:
                self._enter[k] = (frame, frame - cfg.ramp + 1 if not self._frames else frame)
            if self._enter[k] is not None and self._exit[k] is None and s >= b + cfg.lag:
                self._exit[k] = (frame, frame)
        w = []
        for k in range(len(self.ranges)):
            if self._enter[k] is None:
                w.append(0.0)
                continue
            up = (frame - self._enter[k][1] + 1) / cfg.ramp
            down = 1.0 if self._exit[k] is None else (self._exit[k][1] + cfg.ramp - 1 - frame) / cfg.ramp
            w.append(min(1.0, max(0.0, min(up, down))))
        self._weights[frame] = w
        return w

    def delta(self, frame):
        w = self.weights(frame)
        if not any(x > 0 for x in w):
            return None
        return (torch.tensor(w, dtype=torch.float32)[:, None] * self.deltas).sum(0)

    def truncate(self, frame):
        frame = int(frame)
        keep = bisect.bisect_left(self._frames, frame)
        del self._frames[keep:], self._pos[keep:]
        self._best = 0.0
        for n in range(1, keep + 1):
            self._advance(n)
        for events in (self._enter, self._exit):
            for k, e in enumerate(events):
                if e is not None and e[0] >= frame:
                    events[k] = None
        self._weights = {f: w for f, w in self._weights.items() if f < frame}


# --- the observations: servers/ggml/tests/parity/test_ggml_laci_replay.py's traces (the duration-target ones left out) -

HEADS = {"frames_per_token": float(FPT),
         "heads": [{"layer": 7, "head": 4, "radius": 3}, {"layer": 3, "head": 2, "radius": 5}]}
RATE_EDGES = (6.546, 8.182, 9.273, 10.31, 11.054, 11.667, 12.193, 12.656, 13.083, 13.476, 13.846, 14.196, 14.53,
              14.887, 15.193, 15.517, 15.865, 16.208, 16.579, 16.972, 17.411, 17.898, 18.434, 19.069, 19.818, 20.816,
              22.286, 24.722, 29.25)


def reading(lo=0, hi=TEXT_LEN, fpt=FPT, jitter=0.0):
    """[pos, m] per step: each pos in [lo, hi) held for `fpt` steps; m = pos + a deterministic wobble."""
    out = []
    for pos in range(lo, hi):
        for _ in range(fpt):
            out.append([pos, pos + jitter * math.sin(len(out))])
    return out


def tail(n=60, jitter=0.0):
    return [[TEXT_LEN - 1, TEXT_LEN - 1 + jitter * math.sin(k)] for k in range(n)]


def base(**kw):
    t = {"text_len": TEXT_LEN, "heads_json": HEADS, "n_prefill": 3, "max_tokens": 4000, "seed": 0}
    t.update(kw)
    return t


def laci_traces():
    stall_follow = {"ranges": [[2, 9], [30, 45], [60, 60]], "deltas": [[1, 0, 0.5], [0, 2, -1], [3, 3, 3]],
                    "cfg": {"lead": 1.0, "lag": 0.0, "smooth": 3, "ramp": 3}}
    return {
        "clean": base(steps=reading(jitter=0.4) + tail(jitter=0.2)),
        "skip": base(seed=7, attempts=[
            {"steps": reading(0, 40, jitter=0.3) + reading(56, 100, jitter=0.3) + tail()},
            {"steps": reading(38, 100, jitter=0.3) + tail()}]),
        "stall": base(seed=5, follower=stall_follow, attempts=[
            {"steps": reading(0, 40) + [[39, 39.2]] * 200},
            {"steps": reading(36, 100, jitter=0.5) + tail()}]),
        "early_eos": base(attempts=[
            {"steps": reading(0, 30), "eos_at": 120 - 12, "eos_lag": 4},
            {"steps": reading(18, 100) + tail()}]),
        "release_like_heads": base(heads_json={"frames_per_token": 3.4875, "heads": [
            {"layer": 7, "head": 14, "radius": 6}, {"layer": 7, "head": 4, "radius": 4},
            {"layer": 7, "head": 11, "radius": 8}, {"layer": 7, "head": 12, "radius": 8}]}, seed=11, attempts=[
            {"steps": reading(0, 50, fpt=3, jitter=0.8) + reading(70, 100, fpt=3) + tail()},
            {"steps": reading(45, 100, fpt=3, jitter=0.8) + tail()}]),
        "capped_budget": base(cfg={"max_retries": 1}, max_tokens=300, attempts=[
            {"steps": reading(0, 40) + [[39, 39.0]] * 200},
            {"steps": reading(30, 50) + [[49, 49.0]] * 200}]),
        "slow_two_bins": base(text_len=14, heads_json={**HEADS, "frames_per_token": 3.5},
                              steps=reading(0, 13, fpt=6, jitter=0.3) + [[13, 13.0]] * 30),
    }


def tiny_registry(seed=0, fillers=None):
    """A registry shaped as Zyphra's registries/short_text.json, its silence weights random."""
    g = torch.Generator().manual_seed(seed)
    weights = torch.randint(-128, 128, (C, 4096), generator=g, dtype=torch.int32).to(torch.int8)
    return {"pause_marker": "\ue004", "max_words": 2, "max_ratio": [2, 5],
            "cut": {"lookback": 2, "min_voiced": 3, "max_frames": 15, "max_retries": 2},
            "silence": {"n_codebooks": C, "codebook_size": 4096, "threshold": 102,
                        "weights": base64.b64encode(weights.numpy().tobytes()).decode()},
            "fillers": fillers or {"en_us": " w9 w8 w7 w6 w5 w4 w3.", "fr_fr": " w40 w41 w42 w43 w44 w45."}}


def short_text_traces(reg):
    """A short text whose filler starts at text token 5: rows whose frames (frame f = codebook k of row f + k) are
    voiced in [lo, hi), silent elsewhere, by the registry's silence weights."""
    w = short_registry(reg).weights
    silent, voiced = [int(c) for c in w.argmax(axis=1)], [int(c) for c in w.argmin(axis=1)]

    def codes(lo, hi, n):
        return [[(voiced if lo <= r - k < hi else silent)[k] for k in range(C)] for r in range(n + 1)]

    steps = reading()
    n = len(steps)
    return {
        "short_text_cut": base(short_text=5, attempts=[{"steps": steps, "codes": codes(10, 30, n)}]),
        "short_text_run_on": base(short_text=5, seed=9, attempts=[{"steps": steps, "codes": codes(0, 10 ** 6, n)}] * 3),
        "short_text_skip": base(short_text=40, seed=3, attempts=[
            {"steps": reading(0, 12) + reading(30, 100), "codes": codes(0, 10 ** 6, n)},
            {"steps": reading(8, 100), "codes": codes(0, 140, n)}]),
        "short_text_eos": base(short_text=5, attempts=[{"steps": steps, "codes": codes(0, 24, n), "eos_at": 8}]),
    }


def random_trace(rng):
    """Random readings with skips, stalls and early EOA (test_laci.random_sessions), as a fixed trace."""
    attempts, p0 = [], 0
    for _ in range(6):
        pos, p = [], p0
        while p < TEXT_LEN and len(pos) < 700:
            r = rng.random()
            if r < 0.01:
                p = min(TEXT_LEN - 1, p + rng.randint(17, 30))
            elif r < 0.02:
                pos += [p] * rng.randint(50, 120)
            pos += [min(p, TEXT_LEN - 1)] * rng.randint(2, 6)
            p += 1
        pos += [TEXT_LEN - 1] * 40
        steps = [[q, q + rng.uniform(-1.5, 1.5)] for q in pos]
        eos_at = rng.randint(20, len(steps) - 1) if rng.random() < 0.3 else None
        attempts.append({"steps": steps, "eos_at": eos_at, "eos_lag": rng.randint(0, 9)})
        p0 = max(0, p0 + rng.randint(-5, 25))
    return base(seed=rng.randint(0, 2 ** 31 - 1), cfg={"max_retries": rng.choice([1, 3, 8])}, attempts=attempts)


def follower_of(j, impl):
    return impl[0]([tuple(r) for r in j["ranges"]], torch.tensor(j["deltas"], dtype=torch.float32),
                   impl[1](**j.get("cfg", {})), j.get("origin", 0))


def run_laci(t, ours, reg=None):
    """test_ggml_laci_replay.run_laci for Zyphra's session (held, as a whole decode holds it) or ours: one session
    across attempts, the prefill-sampled row of each attempt first (unobserved), then per decode step the observer,
    the row, the EOA countdown, a stop."""
    width = len(t["attempts"][0]["codes"][0]) if "codes" in t.get("attempts", [{}])[0] else 1
    prefill = torch.full((t["n_prefill"], width), -1, dtype=torch.int32)
    cfg_args = t.get("cfg", {})
    fj = t.get("follower")
    if ours:
        follower = None if fj is None else follower_of(fj, (zl.SpanFollower, zl.FollowConfig))
        short = None if t.get("short_text") is None else zl.ShortCut(t["short_text"], C, zl.registry(reg))
        s = zl.LaciSession(zl.LaciHeads.parse(t["heads_json"]), zl.LaciConfig(**cfg_args), prefill, t["seed"],
                           t["max_tokens"], C, rate_bucket=4, follower=follower, short=short)
    else:
        follower = None if fj is None else follower_of(fj, (SpanFollower, FollowConfig))
        s = LaciSession(LaciHeads.load(t["heads_json"]), LaciConfig(**cfg_args), prefill, t["seed"], t["max_tokens"],
                        C, hold=True, rates=RateBuckets(2, RATE_EDGES, 30), condition_values=[10, 10, 4],
                        follower=follower, short_text=t.get("short_text"),
                        short_registry=None if reg is None else short_registry(reg))
    window = "windows" if ours else "mask"
    attempts = t.get("attempts") or [{"steps": t["steps"]}]
    out = []
    for k in range(65):
        assert k < 64, "more than 64 attempts"
        a = attempts[min(k, len(attempts) - 1)]
        tag, codes = k + 1, a.get("codes")
        eos_at, eos_lag = a.get("eos_at"), a.get("eos_lag", 0)
        probe = SimpleNamespace(text_len=t["text_len"], stop=False, **{window: s.probe_mask()})
        rec = {"mask": getattr(probe, window), "changes": [], "weights": []}
        s.append(torch.tensor([tag] if codes is None else codes[0], dtype=torch.int32), None)
        countdown, rec["steps_run"], rec["stop_step"], rec["boost_step"] = None, 0, None, None
        for step, (pos, m) in enumerate(a["steps"], start=1):
            if follower is not None:
                rec["weights"].append(list(follower.weights(s.attempt_start + step - s.n_prefill)))
            before = getattr(probe, window)
            s.on_step(probe, step, pos, float(m))
            rec["steps_run"] = step
            if getattr(probe, window) != before:
                rec["changes"].append([step, getattr(probe, window)])
            eos = None
            if eos_at is not None and step >= eos_at:
                eos = eos_at - eos_lag
                countdown = C + 1 if countdown is None else countdown
            s.append(torch.tensor([tag * 100000 + step] if codes is None else codes[step], dtype=torch.int32), eos)
            if rec["boost_step"] is None and s.stop_boost() > 0:
                rec["boost_step"] = step
            if countdown is not None:
                countdown -= 1
            if probe.stop or countdown == 0:
                rec["stop_step"] = step if probe.stop else None
                break
            if not ours:
                assert s.drain() == []  # a held take hands nothing on before it is final
        cont = s.finish_attempt()
        rec["continuation"] = None if cont is None else {
            "rows": cont.rows.tolist(), "history_rows": cont.history_rows, "seed": cont.seed,
            "max_tokens": cont.max_tokens, "probe_mask": s.probe_mask()}
        out.append(rec)
        if cont is None:
            break
    stream = s.stream[s.n_prefill:]
    return {"attempts": out, "stream": [r.tolist() for r in stream], "eos_frame": s.eos_frame(), "end": s.end,
            "record": s.record()}


def as_tuple(f):
    return None if f is None else (f.kind, f.detect_row, f.onset_row, f.rollback_row, f.bin, f.frontier)


def detector_readings():
    """Reading positions of model/tests/test_laci.py's detector tests (a clean reading, a skip, a short dip, a stall)
    and random readings with jumps and stalls."""
    yield "clean", [p for p, _ in reading()] + [TEXT_LEN - 1] * 40
    yield "skip", [p for p, _ in reading(0, 40)] + [p for p, _ in reading(56, 100)]
    yield "dip", [p for p, _ in reading(0, 40)] + [41] * 2 + [p for p, _ in reading(40, 100)]
    yield "stall", [p for p, _ in reading(0, 40)] + [39] * 200 + [p for p, _ in reading(40, 100)]
    rng = random.Random(7)
    for k in range(6):
        positions, p = [], 0
        while p < TEXT_LEN and len(positions) < 900:
            r = rng.random()
            if r < 0.02:
                p = min(TEXT_LEN - 1, p + rng.randint(10, 30))
            elif r < 0.04:
                positions += [p] * rng.randint(30, 120)
            positions += [min(p, TEXT_LEN - 1)] * rng.randint(1, 7)
            p += 1
        yield f"random_{k}", positions + [TEXT_LEN - 1] * 30


@pytest.mark.parametrize("name,positions", list(detector_readings()))
def test_the_detector_decides_as_zyphras(name, positions):
    """Rows from 3 (after 3 silence rows); a failure truncates at its rollback row and the reading goes on from
    there."""
    cfg = dict(min_stall_frames=30)
    ref, ours = Detector(TEXT_LEN, FPT, LaciConfig(**cfg), 3), zl.Detector(TEXT_LEN, FPT, zl.LaciConfig(**cfg), 3)
    failures, row = 0, 3
    for pos in positions:
        want, got = ref.observe(row, pos), ours.observe(row, pos)
        assert as_tuple(got) == as_tuple(want), (name, row)
        assert (ours.frontier, ours.done_row, ours.stop_row(), ours.pace_tok(), ours.last_pos_before(row + 1)) == (
            ref.frontier, ref.done_row, ref.stop_row(), ref.pace_tok(), ref.last_pos_before(row + 1))
        row += 1
        if want is not None:
            failures += 1
            ref.truncate(want.rollback_row)
            ours.truncate(want.rollback_row)
            assert (ours.frontier, ours._last_advance_row, ours._bumps) == (
                ref.frontier, ref._last_advance_row, ref._bumps)
            row = want.rollback_row
    assert as_tuple(ours.on_eos(row)) == as_tuple(ref.on_eos(row))
    if name in ("skip", "stall"):
        assert failures >= 1


def test_aci_center_follows_as_zyphras():
    rng = random.Random(3)
    for trial in range(40):
        text_len, c0 = rng.randint(1, 60), rng.randint(-3, 70)
        ref, ours = AciCenter(c0, text_len), zl.AciCenter(c0, text_len)
        assert ours.center == ref.center
        m = rng.uniform(-2, text_len + 2)
        for _ in range(120):
            m += rng.uniform(-1.5, 2.5)
            assert ours.update(m) == ref.update(m)


def session_traces():
    reg = tiny_registry()
    traces = {name: (t, None) for name, t in laci_traces().items()}
    traces.update({name: (t, reg) for name, t in short_text_traces(reg).items()})
    rng = random.Random(1234)
    traces.update({f"random_{k}": (random_trace(rng), None) for k in range(8)})
    return traces


@pytest.mark.parametrize("name", list(session_traces()))
def test_a_session_rolls_back_regenerates_and_ends_as_zyphras(name):
    trace, reg = session_traces()[name]
    want = run_laci(trace, ours=False, reg=reg)
    got = run_laci(trace, ours=True, reg=reg)
    assert got == want
    if name in ("skip", "stall", "early_eos", "short_text_run_on", "short_text_skip"):
        assert got["record"]["attempts"] >= 1
    if name == "stall":
        assert any(w for a in got["attempts"] for w in a["weights"] if any(w))  # the follower's spans turned on


def test_a_rollback_to_the_first_row_without_silence_rows_keeps_going():
    # Zyphra stacks an empty stream there (torch.stack fails); the continuation is the prompt alone
    trace = base(n_prefill=0, seed=2, attempts=[{"steps": reading(0, 2) + [[1, 1.0]] * 120},
                                                {"steps": reading(0, 100) + tail()}])
    with pytest.raises(RuntimeError):
        run_laci(trace, ours=False)
    got = run_laci(trace, ours=True)
    first = got["attempts"][0]["continuation"]
    assert first["rows"] == [] and first["history_rows"] == 0 and first["seed"] == 1002
    assert got["end"][0] == "text_done" and got["record"]["attempts"] == 1


def span_follow_ops():
    # scheduler-like: decide frame f, then the readout of frame f - 2 arrives; a rollback midway (the replay test's)
    reading_ = [min(39, f // 3) for f in range(120)]
    ops = []
    for f in range(60):
        ops.append(["delta", f])
        if f >= 2:
            ops.append(["observe", f - 2, reading_[f - 2]])
    ops += [["truncate", 41], ["position"]]
    for f in range(41, 120):
        ops.append(["weights", f])
        ops.append(["observe", f, reading_[f] + (3 if f in (50, 51) else 0)])
    scheduler = {"ranges": [[1, 5], [10, 20], [30, 30], [25, 38]],
                 "deltas": [[0.1, -0.2, 0.3], [1.0, 0.5, -0.25], [9, 9, 9], [-0.7, 0.05, 2.0]], "ops": ops}
    ops2 = [["weights", 0], ["weights", 1]]
    pos = [0, 0, 1, 1, 3, 2, 2, 5, 6, 6, 9, 7, 8, 10, 12, 14, 14, 15, 15, 15, 16, 18, 19, 19, 20]
    for s, p in enumerate(pos, start=1):
        ops2 += [["on_step", s, p], ["delta", 7 + s], ["weights", 7 + s]]
    ops2 += [["truncate", 15], ["delta", 15], ["on_step", 30, 12], ["weights", 40], ["position"]]
    origin = {"ranges": [[0, 3], [6, 9], [12, 18]], "deltas": [[1.0, 2.0], [0.5, -0.5], [0.25, 4.0]],
              "cfg": {"lead": 2.5, "lag": 1.0, "smooth": 5, "ramp": 4}, "origin": 7, "ops": ops2}
    return {"scheduler": scheduler, "origin": origin}


def run_follower(j, impl):
    f = follower_of(j, impl)
    out = []
    for op in j["ops"]:
        if op[0] == "observe":
            f.observe(op[1], op[2])
            out.append(f.position)
        elif op[0] == "on_step":
            f.on_step(None, op[1], op[2], float(op[2]))
            out.append(f.position)
        elif op[0] == "weights":
            out.append(list(f.weights(op[1])))
        elif op[0] == "delta":
            d = f.delta(op[1])
            out.append(None if d is None else d.tolist())
        elif op[0] == "truncate":
            f.truncate(op[1])
            out.append(f.position)
        else:
            out.append(f.position)
    return out


@pytest.mark.parametrize("name", ["scheduler", "origin"])
def test_the_span_follower_decides_as_zyphras(name):
    j = span_follow_ops()[name]
    got, want = run_follower(j, (zl.SpanFollower, zl.FollowConfig)), run_follower(j, (SpanFollower, FollowConfig))
    assert got == want
    assert any(isinstance(x, list) and any(v > 0 for v in x) for x in got if x is not None)


class WordBpe:
    """The replay test's tokenizer for the SuperBPE path: tokens are the matches of \\s*\\S+|\\s+ (ids: their
    lengths)."""

    def encode(self, s, add_special_tokens=False):
        matches = list(re.finditer(r"\s*\S+|\s+", s))
        return SimpleNamespace(offsets=[m.span() for m in matches], ids=[len(m.group()) for m in matches])


PAUSES = {"ids": [8200, 8201, 8202, 8203], "markers": ["\ue003", "\ue004", "\ue005", "\ue006"],
          "seconds": [0.25, 0.5, 1.0, 2.0]}
PHONEMES = {"open_marker": "\ue000", "close_marker": "\ue001", "open_id": 8199, "close_id": 8200, "symbols": ["t", "ə"]}


def span_range_cases():
    """The replay test's span-range traces: (text, final, spans, offsets, markers)."""
    words = ("Dr. Smith paid $5   <laugh/> today, honestly.", "Doctor Smith paid five dollars <laugh/> today, honestly.",
             [[0, 9], [10, 17], [15, 28], [20, 28], [29, 45], [17, 20], [44, 44]], [0, 3, 4, 15, 16, 17, 18, 20, 45, 50],
             set())
    plain = ("Size: 3 km — naive cafe", "Size: three kilometres, naive cafe", [[0, 4], [6, 10], [13, 23], [4, 6]],
             [0, 5, 6, 7, 9, 10, 12, 23], set())
    phon = ("say \ue000tə\ue001 now", "say \ue000tə\ue001 now", [[4, 8], [0, 3], [9, 12]], [0, 4, 8, 12],
            {"phonemes"})
    markers = ("Say\ue004 \ue000tə\ue001 now", "\ue002Say\ue004 \ue000tə\ue001 now", [[0, 3], [5, 9], [10, 13]],
               [0, 3, 4, 9, 13], {"phonemes", "start", "pauses"})
    literal = ("<shouting>hi</shouting> ok", "<shouting>hi</shouting> ok", [[0, 23]], [0, 23], set())
    return {"words": words, "plain": plain, "phonemes": phon, "markers": markers, "literal": literal}


@pytest.mark.parametrize("name", list(span_range_cases()))
def test_span_token_ranges_map_characters_to_tokens_as_zyphras(name):
    text, final, spans, offsets, markers = span_range_cases()[name]
    bpe = WordBpe()
    spec = {"bpe": bpe}
    if "phonemes" in markers:
        spec["phonemes"] = PHONEMES
    if "start" in markers:
        spec["start"] = {"id": 8198, "marker": "\ue002"}
    if "pauses" in markers:
        spec["pauses"] = PAUSES
    rows = zl.TextRows(None, spec.get("phonemes"), spec.get("start"), spec.get("pauses"))
    assert zl.map_offsets(text, final, offsets) == map_offsets(text, final, offsets)
    assert zl.map_offsets(text, final, offsets, end=True) == map_offsets(text, final, offsets, end=True)
    assert zl.token_char_ranges(final, bpe, rows) == token_char_ranges(final, spec)
    assert zl.span_token_ranges(text, final, spans, bpe, rows) == span_token_ranges(text, final, spans, spec)


@pytest.mark.parametrize("text,lang", [("w7", "en"), ("w7 w12", "en"), ("w7 w12 w3", "en"), ("w300", "fr"),
                                       ("w1 w2", "fr"), ("w7\ue004", "en"), ("\ue002w7", "en"), ("w7", "de"),
                                       ("", "en"), ("ab-cd ef", "en")])
def test_a_short_texts_prompt_and_filler_token_are_zyphras(text, lang):
    reg = tiny_registry(fillers={"en_us": " Seven birds flew over the quiet river.", "fr_fr": " w1 w2 w3 w4 w5."})
    bpe = WordBpe()
    spec = {"bpe": bpe, "pauses": PAUSES, "start": {"id": 8198, "marker": "\ue002"}}
    rows = zl.TextRows(None, None, spec["start"], PAUSES)
    server = {"en": "en_us", "fr": "fr_fr", "de": "de"}[lang]
    want = short_prompt(text, server, spec, short_registry(reg))
    assert zl.prompt(text, lang, bpe, rows, zl.registry(reg)) == want
    if text in ("w7", "w7 w12", "w300") and lang != "de":  # the tiny registry has no German filler
        assert want is not None and want[0].startswith(text + "\ue004")
    assert zl.prompt(text, lang, bpe, zl.TextRows(None, None, None, None), zl.registry(reg)) is None  # no pause rows


def test_the_short_cut_decides_on_the_registrys_silence_classifier_as_zyphras():
    reg = tiny_registry(seed=5)
    want_reg, got_reg = short_registry(reg), zl.registry(reg)
    rng = random.Random(11)
    for trial in range(30):
        filler = rng.randint(1, 12)
        ref, ours = ShortCut(filler, C, want_reg), zl.ShortCut(filler, C, got_reg)
        silent = [int(c) for c in want_reg.weights.argmax(axis=1)]
        frame = 0
        for _ in range(rng.randint(20, 80)):
            row = [silent[k] if rng.random() < 0.6 else rng.randint(0, 4097) for k in range(C)]
            ref.observe_row(row)
            ours.observe_row(row)
            ref.observe_reading(frame, frame // 3)
            ours.observe_reading(frame, frame // 3)
            frame += 1
            if rng.random() < 0.05:
                n = rng.randint(0, frame)
                ref.truncate(n)
                ours.truncate(n)
            assert (ours.enter, ours.decided, ours._silent) == (ref.enter, ref.decided, ref._silent)


def test_the_short_text_registry_must_be_the_codecs():
    reg = tiny_registry()
    reg["silence"]["codebook_size"] = 1024
    with pytest.raises(ValueError, match="1024"):
        zl.registry(reg)


@pytest.mark.parametrize("lang,name", [("en", "zonos3_mini_heads.json"), ("en-GB", "zonos3_mini_heads.json"),
                                       ("tr", "zonos3_mini_heads_tr.json"), ("pt-BR", "zonos3_mini_heads_pt.json"),
                                       ("zh", "zonos3_mini_heads_zh.json"), ("no", "zonos3_mini_heads_no.json")])
def test_every_language_reads_its_head_file(lang, name):
    assert zl.heads_file(lang) == f"assets/laci_heads/{name}"
    files = {zl.heads_file(code) for code in zl.GRAMMARS}
    assert len(files) == len(zl.GRAMMARS) == 43  # one file each, English's the default
    with pytest.raises(ValueError, match="no LACI alignment heads"):
        zl.heads_file("km")


def test_a_take_is_decoded_up_to_its_end():
    silence = torch.full((3, C), 5)
    rows = torch.randint(0, 4096, (30, C), generator=torch.Generator().manual_seed(0))
    whole = zl.frames_to_decode(silence, rows)
    assert len(whole) == 3 + 30 - (C - 1)
    assert torch.equal(zl.frames_to_decode(silence, rows, eos_frame=12), whole[:3 + 12])
    assert torch.equal(zl.frames_to_decode(silence, rows, eos_frame=29), whole)  # past the complete frames
    rows[8, 2] = 4096  # an EOA earlier than the take's end: the earliest wins
    assert len(zl.frames_to_decode(silence, rows, eos_frame=12)) == 3 + 6


# --- the engine ------------------------------------------------------------------------------------------------------

TINY_HEADS = {"frames_per_token": 2.0, "heads": [{"layer": 1, "head": 3, "radius": 2},
                                                 {"layer": 3, "head": 5, "radius": 3}]}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """The tiny engine of test_tts_zonos3.py (every layer global attention), with English's and French's head files
    and the short-text registry among its files; the lines it generates recorded."""
    import test_tts_zonos3 as base
    import test_tts_zonos3_options as options

    fake = base.engine_fake(monkeypatch, tmp_path, period=1)
    fake.base, fake.options = base, options
    root = fake.files.root / "Zyphra--ZONOS3-Mini"
    for name in ("assets/laci_heads/zonos3_mini_heads.json", "assets/laci_heads/zonos3_mini_heads_fr.json"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(TINY_HEADS))
    (root / zl.REGISTRY).parent.mkdir(parents=True, exist_ok=True)
    (root / zl.REGISTRY).write_text(json.dumps(tiny_registry()))
    fake.lines, fake.takes = [], []
    real_line, real_take = zl.generate, zl.generate_laci

    def generate(speaker, plan, settings, seed, max_frames, **kwargs):
        fake.lines.append((plan, seed, max_frames, kwargs))
        return real_line(speaker, plan, settings, seed, max_frames, **kwargs)

    def generate_laci(speaker, plan, settings, session):
        made = real_take(speaker, plan, settings, session)
        fake.takes.append((plan, session, made))
        return made

    monkeypatch.setattr(zl, "generate", generate)
    monkeypatch.setattr(zl, "generate_laci", generate_laci)
    return fake


def fetched(fake):
    return [name for _, _, names in fake.fetches for name in names if name.startswith(("assets/laci", "model/"))]


def test_laci_runs_without_cfg_and_its_options_take_their_values(fake):
    with pytest.raises(ValueError, match="LACI runs without CFG"):
        fake.base.clone(laci=True)  # cfg_scale 1.5
    with pytest.raises(ValueError, match="LACI runs without CFG"):
        fake.base.clone(laci=True, cfg_scale=1.0, controls_cfg_scale=2.0)
    with pytest.raises(ValueError, match="short_text"):
        fake.base.clone(short_text="sometimes")
    with pytest.raises(ValueError, match="control_span_follow"):
        fake.base.clone(control_span_follow="chars")


@pytest.mark.parametrize("lang,heads", [("en", "zonos3_mini_heads.json"), ("fr", "zonos3_mini_heads_fr.json")])
def test_a_laci_line_runs_on_its_languages_heads_and_is_decoded_up_to_the_takes_end(fake, monkeypatch, lang, heads):
    decoded = []
    real_decode = fake.options.eo.decode_frames
    monkeypatch.setattr(fake.options.eo, "decode_frames",
                        lambda decoder, frames, window, context=None: decoded.append(frames) or real_decode(
                            decoder, frames, window, context))
    samples, _ = fake.base.speak(fake.base.clone(laci=True, cfg_scale=1.0), lang=lang)
    assert fetched(fake) == [f"assets/laci_heads/{heads}"] and not fake.lines
    plan, session, (made, eos_frame) = fake.takes[0]
    assert plan.cfg is None and session.short is None and session.follower is None
    assert session.heads == zl.LaciHeads.parse(TINY_HEADS) and session.cfg == zl.LaciConfig()
    assert torch.equal(session.prefill_rows, plan.rows[-3:]) and session.seed == 5 and session.rate_bucket == 30
    assert session.max_tokens == fake.base.z3.max_frames(fake.base.LINE, 2.0)
    assert session.end is not None and eos_frame == session.eos_frame()
    assert torch.equal(decoded[0], zl.frames_to_decode(plan.rows[-3:, :C], made[:, :C], eos_frame))
    assert bool(torch.isfinite(samples).all())


def test_a_line_of_one_word_runs_as_a_short_text_with_its_filler_and_cut(fake):
    fake.options.write_text_rows(fake)
    voice = fake.base.clone(cfg_scale=1.0)
    fake.base.speak(voice, "w7")
    plan, session, _ = fake.takes[0]
    pause = 8197 + 3 + 139 + 1  # the 0.5 s pause row of the release text rows (after the edit markers)
    # BOS, w7, the pause marker, the filler " w9 w8 w7 w6 w5 w4 w3." (its "." unknown to the tiny tokenizer: w0), EOS
    assert plan.rows[4:-3, C].tolist() == [2, 11, pause, 13, 12, 11, 10, 9, 8, 7, 4, 3]
    assert session.short.filler_token == 3 and session.short is not None and plan.cfg is None
    assert sorted(fetched(fake)) == ["assets/laci_heads/zonos3_mini_heads.json", zl.REGISTRY]
    assert session.end[0] in ("short_text", "short_text_forced", "eos")


@pytest.mark.parametrize("change", [dict(short_text="off"), dict(cfg_scale=1.5), dict(controls_cfg_scale=2.0)])
def test_a_short_text_needs_auto_and_no_cfg(fake, change):
    fake.options.write_text_rows(fake)
    fake.options.write_bundle(fake)
    fake.base.speak(fake.base.clone(**{"cfg_scale": 1.0, **change}), "w7")
    plan = fake.lines[0][0]
    assert not fake.takes and plan.rows[4:-3, C].tolist() == [2, 11, 3]


def test_a_line_of_three_words_is_not_short_and_reads_no_registry(fake):
    fake.base.speak(fake.base.clone(cfg_scale=1.0))
    assert not fake.takes and fetched(fake) == []


def test_control_spans_follow_the_reading_on_the_languages_heads(fake):
    fake.options.write_bundle(fake)
    spans = [{"start": 3, "end": 6, "controls": {"mood.valence": 2.0}}]  # "w12" of "w7 w12 w3": text token 2
    voice = fake.base.clone(cfg_scale=1.0, control_spans=spans, control_span_follow="reading", control_span_lead=0.5)
    fake.base.speak(voice)
    plan, _, _, kwargs = fake.lines[0]
    follower, probe = kwargs["observer"], kwargs["probe"]
    assert isinstance(plan.controls, zl.FollowedControls) and plan.controls.follower is follower
    assert follower.ranges == [(2, 3)] and follower.cfg == zl.FollowConfig(lead=0.5, lag=0.0)
    assert probe.heads == zl.LaciHeads.parse(TINY_HEADS).heads and (probe.text_start, probe.text_len) == (4, 5)
    assert fetched(fake) == ["assets/laci_heads/zonos3_mini_heads.json"]
    assert follower._frames  # it read the line


def test_control_spans_placed_by_rate_read_no_heads(fake):
    fake.options.write_bundle(fake)
    spans = [{"start": 3, "end": 6, "controls": {"mood.valence": 2.0}}]
    fake.base.speak(fake.base.clone(cfg_scale=1.0, control_spans=spans))
    plan, _, _, kwargs = fake.lines[0]
    assert kwargs == {} and not isinstance(plan.controls, zl.FollowedControls)
    assert fetched(fake) == []


def test_a_laci_line_whose_spans_follow_the_reading_rolls_the_follower_back_with_it(fake):
    fake.options.write_bundle(fake)
    spans = [{"start": 3, "end": 6, "controls": {"mood.valence": 2.0}}]
    fake.base.speak(fake.base.clone(laci=True, cfg_scale=1.0, control_spans=spans, control_span_follow="reading"))
    plan, session, _ = fake.takes[0]
    assert session.follower is plan.controls.follower and session.follower.ranges == [(2, 3)]
