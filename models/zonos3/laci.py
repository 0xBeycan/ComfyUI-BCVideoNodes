# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tts/laci.py (LaciConfig, Failure, Detector,
# AciCenter, LaciHeads, Continuation, _failure_record, LaciSession) and assets/laci_heads/ (the head files).
# Modified: ported onto this pack's layers; a session holds every row until its take is final (Zyphra's `hold`, its
# whole decode: this pack decodes a line whole) and takes no duration target (a server plugin's, not a request's).
"""LACI, Localized Attention-Constrained Inference (arXiv 2609.16989): a line read back while it is generated, and the
part that went wrong generated again.

Each decode step the alignment probe (probe.py) gives the reading position, a text-span index (0 is BOS, text_len - 1
EOS). The Detector reduces it to bins of bin_tokens tokens: a skip (the reading jumps past a bin that got far fewer
steps than the bins before it), a hallucination (the reading stops advancing) or a truncation (EOA with two or more
bins unread) rolls the line back to the failure's onset (less rollback_margin_frames); it is generated again from
there with seed + 1000 x attempt under an ACI hard attention mask (arXiv 2404.19723: the alignment heads read only a
window around AciCenter's path) until the reading passes the detection point, at most max_retries times. The text is
done once the last bin was read for its share and the reading reached the last text token; the take ends tail_frames
later, and stop_boost_delay rows after the text is done the stop id's logit is raised by stop_boost
(LaciSession.stop_boost) so a take that would run on past the text ends at its next likely stop.

A LaciSession is one line's: its stream (the prompt's silence rows, then the generated rows), detector, retries and ACI
probation. Per attempt the line runs with probe windows probe_mask(), calls on_step(probe, step, pos, m) after every
decode step (before the row it sampled is appended) and append(row, eos_frame) for every row; when the attempt ends
finish_attempt() returns a Continuation (the prompt plus its `rows` prefilled again, `history_rows` of them generated)
or None when the take is final: then the generated rows are stream[n_prefill:] and their end eos_frame(). A short text
(short_text.py) runs as a session with its ShortCut: held until the cut, a take that ran into the filler generated
again fresh ("short_run_on"), then cut where the reading reached the filler ("short_text_forced").

Zyphra's head files (one per language: the alignment heads of ZONOS3-Mini, each head's ACI radius and the language's
pace prior in frames per token) are beycanai/tts-models' copies of the GitHub repo's assets/laci_heads; English's is
the default file, every other language of the 43 has its own (heads_file)."""
import bisect
import json
import math
import statistics
from dataclasses import dataclass, field

import torch

from ...libs.script import primary_language
from .short_text import ShortCut
from .span_follow import SpanFollower
from .text import GRAMMARS

HEADS_DIR = "assets/laci_heads"


def heads_file(lang: str) -> str:
    """The head file of the language code `lang` (every language ZONOS3-Mini speaks has one): Zyphra's default file
    for English, zonos3_mini_heads_<code>.json for the others (the pack's codes are Zyphra's speech codes)."""
    code = primary_language(lang)
    if code not in GRAMMARS:
        raise ValueError(f"ZONOS3-Mini has no LACI alignment heads for {lang!r}; it speaks {', '.join(sorted(GRAMMARS))}.")
    return f"{HEADS_DIR}/zonos3_mini_heads.json" if code == "en" else f"{HEADS_DIR}/zonos3_mini_heads_{code}.json"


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
    # once the text is done and stop_boost_delay more rows were sampled, the stop id's logit is raised by stop_boost in
    # every codebook (before the sampling filters); 0 turns it off
    stop_boost: float = 3.0
    stop_boost_delay: int = 6


@dataclass(frozen=True)
class Failure:
    kind: str  # "skip" | "hallucination" | "truncation" | "short_run_on"
    detect_row: int
    onset_row: int
    rollback_row: int
    bin: int  # skip: the first skipped bin; hallucination / truncation: the first unread bin
    frontier: int  # skip: the bin the reading jumped to; otherwise the frontier


class Detector:
    """Streaming skip / hallucination / truncation detector over (row, pos) observations with increasing rows.

    After a failure the caller rolls back with truncate(rollback_row) and observes again from that row. A returned
    failure leaves the state unchanged but for the recorded observation: a caller that ignores it (its retries spent)
    sees the same failure again on later rows.

    bin b(pos) = pos // bin_tokens of nb = ceil(text_len / bin_tokens); share(b), the frames bin b is expected to take,
    is pace_tok() x its tokens; the frontier is the highest bin read for at least cover_frac x its share."""

    def __init__(self, text_len: int, frames_per_token_prior: float, cfg: LaciConfig, min_rollback_row: int):
        if text_len < 1:
            raise ValueError(f"text_len must be >= 1, got {text_len}")
        self.text_len = int(text_len)
        self.prior = float(frames_per_token_prior)
        self.cfg = cfg
        self.min_rollback_row = int(min_rollback_row)
        self.nb = -(-self.text_len // cfg.bin_tokens)
        self._obs_rows = []
        self._obs_pos = []
        self._bumps = []  # rows of the truncate() calls that still lie inside the kept observations
        self._reset()

    def _reset(self):
        self._counts = [0] * self.nb
        self._first_row: list = [None] * self.nb  # the first row seen in each bin
        self._frontier = 0
        self._last_advance_row = None
        self._done_row = None
        self._read_row = None  # the first row the reading was on the last text token (EOS)

    def _tokens(self, b):
        return min(self.cfg.bin_tokens, self.text_len - b * self.cfg.bin_tokens)

    @property
    def frontier(self):
        return self._frontier

    @property
    def done_row(self):
        return self._done_row

    def pace_tok(self):
        """The median frames per token over the last pace_window_bins bins below the frontier (the prior until
        warmup_bins of them)."""
        lo = max(0, self._frontier - self.cfg.pace_window_bins)
        rates = [self._counts[x] / self._tokens(x) for x in range(lo, self._frontier)]
        if len(rates) < self.cfg.warmup_bins:
            return self.prior
        return statistics.median(rates)

    def _share(self, b):
        return self.pace_tok() * self._tokens(b)

    def last_pos_before(self, row):
        """The last observed pos at a row < `row`; 0 if there is none."""
        i = bisect.bisect_left(self._obs_rows, row)
        return self._obs_pos[i - 1] if i else 0

    def stop_row(self):
        if self._done_row is None:
            return None
        return self._done_row + self.cfg.tail_frames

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
        # the frontier, or a skip
        if b > self._frontier and self._counts[b] >= cfg.cover_frac * self._share(b):
            for x in range(self._frontier + 1, b):
                if self._counts[x] < cfg.skip_frac * self._share(x):
                    onset = min(self._first_row[y] for y in range(x + 1, self.nb) if self._first_row[y] is not None)
                    return Failure("skip", detect_row=row, onset_row=onset, rollback_row=self._rollback(onset), bin=x,
                                   frontier=b)
            self._frontier = b
            self._last_advance_row = row
        # a stall
        if self._done_row is None:
            limit = max(cfg.stall_factor * self.pace_tok() * cfg.bin_tokens, cfg.min_stall_frames)
            if row - self._last_advance_row > limit:
                onset = self._last_advance_row
                return Failure("hallucination", detect_row=row, onset_row=onset, rollback_row=self._rollback(onset),
                               bin=self._frontier + 1, frontier=self._frontier)
        # the text done: the last bin read for its share and the reading on the last text token (with two bins the
        # share alone, a pace prior, can call the text read a second before its end is spoken)
        if self._read_row is None and pos >= self.text_len - 1:
            self._read_row = row
        if (self._done_row is None and self._read_row is not None and self._frontier >= self.nb - 2
                and self._counts[self.nb - 1] >= self._share(self.nb - 1)):
            self._done_row = row
        return None

    def on_eos(self, row):
        """The model emitted EOA at `row`: a truncation when two or more bins are unread."""
        if self._frontier < self.nb - 2:
            return Failure("truncation", detect_row=row, onset_row=row, rollback_row=self._rollback(row),
                           bin=self._frontier + 1, frontier=self._frontier)
        return None

    def truncate(self, row):
        """Drops the observations at rows >= row and rebuilds the state from the rest. The stall clock of what
        survives moves up to `row` (the regeneration gets a full stall budget); each earlier truncate() whose row is
        still inside the kept observations is applied again at the same point of the replay."""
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
            if failure is not None:
                raise RuntimeError(f"LACI's detector replay raised {failure}")
        if self._last_advance_row is not None:
            self._last_advance_row = max(self._last_advance_row, row)
        self._bumps = bumps + [row]


class AciCenter:
    """ACI's dynamic-programming attention centre (2404.19723, Eq. 2/5): d_t[l] = min(d_{t-1}[l], d_{t-1}[l-1]) +
    (m_t - l)^2 over the monotone paths that advance 0 or 1 text index per step from c0 at cost 0; the support grows by
    one index per step, capped at text_len - 1. The centre is argmin d_t (ties to the smaller index), held monotone and
    at most +1 per update, so the mask window never retreats or jumps."""

    def __init__(self, c0, text_len):
        self.text_len = int(text_len)
        self.c0 = min(max(int(c0), 0), self.text_len - 1)
        self._d = [0.0]  # d[i] is the cost of index c0 + i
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
    """The alignment heads of one language (a head file): (layer, head) pairs, each head's ACI mask half-width, and
    the pace prior in frames per token until the reading has covered warmup_bins bins."""
    heads: tuple
    radius: dict
    frames_per_token: float

    @classmethod
    def parse(cls, spec: dict, name: str = "the head file") -> "LaciHeads":
        if not spec.get("heads"):
            raise ValueError(f"{name}: no alignment heads")
        heads = tuple((int(h["layer"]), int(h["head"])) for h in spec["heads"])
        radius = {(int(h["layer"]), int(h["head"])): int(h["radius"]) for h in spec["heads"]}
        return cls(heads, radius, float(spec["frames_per_token"]))

    @classmethod
    def load(cls, path: str) -> "LaciHeads":
        with open(path, encoding="utf-8") as f:
            return cls.parse(json.load(f), path)


@dataclass(frozen=True)
class Continuation:
    """A rolled-back take's regeneration: the prompt without its silence rows, then `rows` (the stream up to the
    resume row: the silence rows and the kept generated rows, `history_rows` of them), under `seed`, at most
    max_tokens more rows."""
    rows: torch.Tensor
    history_rows: int
    seed: int
    max_tokens: int


def failure_record(f: Failure, retry_seed: int | None, ignored: bool) -> dict:
    """Zyphra's record of a failure (the regeneration resumes at its rollback row: a held take never clamps)."""
    return {"kind": f.kind, "detect_row": f.detect_row, "onset_row": f.onset_row, "rollback_row": f.rollback_row,
            "clamped": False, "bin": f.bin, "frontier": f.frontier, "retry_seed": retry_seed, "ignored": ignored,
            "retry_bucket": None}


@dataclass(eq=False)
class LaciSession:
    """One line under LACI (the module docstring). `prefill_rows` [P, 11] int32: the prompt's silence rows that open
    the stream (may be empty); `rate_bucket`: the line's speaking-rate condition bucket (its record's); `follower`: a
    span_follow.SpanFollower that sees every readout and rolls back with the stream; `short`: a short text's
    short_text.ShortCut."""
    heads: LaciHeads
    cfg: LaciConfig
    prefill_rows: torch.Tensor
    seed: int
    max_tokens: int
    n_codebooks: int
    rate_bucket: int | None = None
    follower: SpanFollower | None = None
    short: ShortCut | None = None
    stream: list = field(default_factory=list)  # int32 rows [11]: the silence rows, then the generated rows
    attempt_start: int = 0  # the stream row of the current attempt's first generated row
    detector: Detector | None = None
    text_len: int = 0
    attempts: int = 0
    failures: list = field(default_factory=list)
    probation: tuple | None = None  # (Failure, AciCenter) while the ACI mask is on
    pending_failure: Failure | None = None
    text_done: bool = False
    eos_row: int | None = None  # the current attempt's stream EOS row, once the model emitted EOA
    generated_total: int = 0
    end: tuple | None = None  # (kind, stream EOS row or None) once final
    short_retries: int = 0
    _ignored: set = field(default_factory=set)

    def __post_init__(self):
        self.stream = list(self.prefill_rows.to(torch.int32))
        self.attempt_start = self.n_prefill

    @property
    def n_prefill(self) -> int:
        return int(self.prefill_rows.shape[0])

    def window(self, center: int) -> dict:
        return {h: (center - r + 1, center + r - 1) for h, r in self.heads.radius.items()}

    def probe_mask(self) -> dict | None:
        """The windows of the next attempt's probe: the ACI window around the probation centre, else None."""
        return self.window(self.probation[1].center) if self.probation is not None else None

    def stop_boost(self) -> float:
        """The logit added to the stop id (every codebook) for the next row (stream row len(stream)): cfg.stop_boost
        once the text is done and cfg.stop_boost_delay rows followed, else 0."""
        det = self.detector
        if det is None or det.done_row is None or len(self.stream) < det.done_row + self.cfg.stop_boost_delay:
            return 0.0
        return float(self.cfg.stop_boost)

    def on_step(self, probe, step: int, pos: int, m: float) -> None:
        """One decode step of the current attempt: the reading position `pos` and centroid `m`."""
        row = self.attempt_start + step
        if self.follower is not None:
            self.follower.observe(row - self.n_prefill, pos)
        if self.detector is None:
            self.text_len = probe.text_len
            self.detector = Detector(probe.text_len, self.heads.frames_per_token, self.cfg, self.n_prefill)
        det = self.detector
        if self.probation is not None:
            failure, aci = self.probation
            probe.windows = self.window(aci.update(m))
            if det.frontier > failure.frontier:
                self.probation, probe.windows = None, None
        f = det.observe(row, pos)
        if f is not None:
            if self.attempts < self.cfg.max_retries:
                self.pending_failure, probe.stop = f, True
                return
            self._ignore(f)
        if self.short is not None:
            # the cut, decided over the rows so far and this reading (one row late when a row decided it)
            self.short.observe_reading(row - self.n_prefill, pos)
            if self.short.decided is not None:
                probe.stop = True
                return
        stop_row = det.stop_row()
        # keep the rows the delayed codebooks of the last kept frame need (stop_row + n_codebooks - 1), with a margin
        if stop_row is not None and row >= stop_row + self.n_codebooks + 2:
            self.text_done, probe.stop = True, True

    def _ignore(self, f: Failure) -> None:
        key = (f.kind, f.bin, f.onset_row)
        if key not in self._ignored:
            self._ignored.add(key)
            self.failures.append(failure_record(f, None, True))

    def append(self, row: torch.Tensor, eos_frame: int | None) -> None:
        """One row the current attempt emitted (int32 [11] on the CPU); `eos_frame`: its aligned EOS frame (counted in
        the attempt's generated rows) once the model emitted EOA."""
        self.stream.append(row.to(torch.int32))
        self.generated_total += 1
        if eos_frame is not None:
            self.eos_row = self.attempt_start + int(eos_frame)
        if self.short is not None:
            self.short.observe_row(row)

    def finish_attempt(self) -> Continuation | None:
        """The current attempt ended: roll back (a Continuation) or make the take final (None)."""
        f, short = self.pending_failure, self.short
        # a short text's filler is there to be cut: one that ends before it keeps that end (no truncation to retry)
        if f is None and self.eos_row is not None and self.detector is not None and short is None:
            f = self.detector.on_eos(self.eos_row)
            if f is not None and self.attempts >= self.cfg.max_retries:
                self._ignore(f)
                f = None
        if f is None and short is not None:
            f = self._short_run_on(short)
        if f is not None and self.max_tokens - (f.rollback_row - self.n_prefill) <= 0:
            self._ignore(f)  # no budget left to regenerate from the rollback row: keep what was generated
            f = None
        if f is None:
            if short is not None and short.enter is not None:
                self.end = self._short_end(short, short.enter)
            elif self.text_done:
                self.end = ("text_done", self._detector().stop_row())
            elif self.eos_row is not None:
                self.end = ("eos", self.eos_row)
            else:
                self.end = ("max_tokens", None)
            return None
        resume = f.rollback_row
        self.attempts += 1
        seed = self.seed + 1000 * self.attempts
        self.failures.append(failure_record(f, seed, False))
        del self.stream[resume:]
        det = self._detector()
        det.truncate(resume)
        if self.follower is not None:
            self.follower.truncate(resume - self.n_prefill)
        if short is not None:
            short.truncate(resume - self.n_prefill)
        if f.kind == "short_run_on":  # a fresh take of a short text that ran into its filler
            self.short_retries += 1
            self.probation = None
        else:
            self.probation = (f, AciCenter(det.last_pos_before(resume), self.text_len))
        self.pending_failure, self.text_done, self.eos_row = None, False, None
        self.attempt_start = resume
        # Zyphra stacks the kept stream, which fails when nothing is kept (no silence rows, a rollback to row 0)
        rows = torch.stack(self.stream) if self.stream else self.prefill_rows.to(torch.int32)
        return Continuation(rows, resume - self.n_prefill, seed, self.max_tokens - (resume - self.n_prefill))

    def _detector(self) -> Detector:
        if self.detector is None:
            raise RuntimeError("the LACI session has observed no decode step yet")
        return self.detector

    def _short_run_on(self, short: ShortCut) -> Failure | None:
        """A run-on to take again fresh (retries left), else None (an exhausted one is recorded as ignored)."""
        decided = short.decided
        if decided is None or decided[0] != "run_on":
            return None
        det = self._detector()
        f = Failure("short_run_on", detect_row=len(self.stream) - 1, onset_row=self.n_prefill + decided[1],
                    rollback_row=self.n_prefill, bin=det.frontier, frontier=det.frontier)
        if self.short_retries < short.max_retries and self.attempts < self.cfg.max_retries:
            return f
        self._ignore(f)
        return None

    def _short_end(self, short: ShortCut, enter: int) -> tuple[str, int]:
        """The end of a short-text take whose reading reached the filler (at frame `enter`): the cut, else (a run-on,
        or a take that ended first) the frame where the reading reached the filler, within the complete frames and
        before any EOS."""
        decided = short.decided
        if decided is not None and decided[0] == "cut":
            return ("short_text", self.n_prefill + decided[1])
        frames = min(enter, len(self.stream) - self.n_prefill - (self.n_codebooks - 1))
        if self.eos_row is not None:
            frames = min(frames, self.eos_row - self.n_prefill)
        return ("short_text_forced", self.n_prefill + max(frames, 0))

    def _final(self) -> tuple:
        if self.end is None:
            raise RuntimeError("the LACI take is not final yet")
        return self.end

    def eos_frame(self) -> int | None:
        """The final take's end as an aligned frame counted in generated rows (None: no end, the budget ran out)."""
        eos = self._final()[1]
        return None if eos is None else int(eos) - self.n_prefill

    def record(self) -> dict:
        det = self.detector
        kind, eos = self._final()
        final_rows = (len(self.stream) if eos is None else int(eos)) - self.n_prefill
        return {"attempts": self.attempts, "capped": self.attempts >= self.cfg.max_retries, "end": kind,
                "text_len": self.text_len, "n_bins": det.nb if det else 0, "final_rows": final_rows,
                "final_eos_row": None if eos is None else int(eos), "generated_total": self.generated_total,
                "pace_tok": det.pace_tok() if det else None, "heads": [list(h) for h in self.heads.heads],
                "failures": list(self.failures), "pace_retries": 0, "rate_bucket": self.rate_bucket}
