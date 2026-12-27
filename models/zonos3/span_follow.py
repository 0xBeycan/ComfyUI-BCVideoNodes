# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tts/span_follow.py (FollowConfig, map_offsets,
# token_char_ranges, span_token_ranges, SpanFollower) and model/src/zonos3/reference/synth.py (steer_fn with a
# follower).
# Modified: ported onto this pack's layers (the release text rows' markers, the SuperBPE tokenizer object).
"""Control spans that follow the model's reading position (`control_span_follow` "reading").

A line's control spans (steering.py) are normally placed by character position at a frames-per-character rate. Here
they follow the alignment probe (probe.py, on the line's language's LACI heads) instead:

- each span's characters (of the line) are mapped to the text tokens that spell them: through text normalisation
  (map_offsets) to the normalised text, then to the SuperBPE tokens (or phoneme, start and pause ids) covering them
  (span_token_ranges), as text-span positions [a, b) (0 is BOS, text_len - 1 EOS);
- while the line decodes, the probe reads the alignment heads' argmax text position once per step; the SpanFollower
  smooths it (the median of the last `smooth` readouts, held monotone, at most +1 token per readout). Span k ramps in
  (`ramp` frames, linear) on the first frame decided with the smoothed position at or past a - lead and ramps out on
  the first frame decided at or past b + lag. Every decision is kept per generated frame, so a CFG twin and a LACI
  rollback (truncate) see the same weights for the frames they share."""
import bisect
import difflib
import statistics
from dataclasses import dataclass

import torch

from .steering import RAMP_FRAMES, Controls, released_delta
from .text import PAUSE_MARKERS, START_MARKER


@dataclass(frozen=True)
class FollowConfig:
    lead: float = 1.0  # tokens: ramp in once the reading reaches a span's first token - lead
    lag: float = 0.0  # tokens: ramp out once the reading reaches the token after the span + lag
    smooth: int = 3  # readouts in the running median
    ramp: int = RAMP_FRAMES


def map_offsets(original: str, final: str, offsets, *, end: bool = False) -> list[int]:
    """Character offsets of `original` mapped into `final` (`original` normalised): exact inside unchanged stretches,
    proportional inside rewritten ones (rounded outward: down for starts, up when `end`)."""
    if original == final:
        return [int(o) for o in offsets]
    # the blocks holding original characters partition [0, len(original)); insertions hold none
    blocks = [op for op in difflib.SequenceMatcher(None, original, final, autojunk=False).get_opcodes()
              if op[2] > op[1]]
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


def token_char_ranges(text: str, superbpe, rows=None) -> list[tuple[int, int]]:
    """The character range of `text` behind each id of its text span (text.text_ids): BOS and EOS the empty ranges at
    0 and len(text); SuperBPE tokens their offsets, a pronunciation group's open id its open marker, each symbol id its
    character, the close id the close marker, the start and pause ids their marker. `rows`: the release text rows
    (text.TextRows) the text's markers read, None without markers."""
    start, pauses, phonemes = (None, None, None) if rows is None else (rows.start, rows.pauses, rows.phonemes)

    def stretch(s: str, base: int) -> list[tuple[int, int]]:
        return [(base + a, base + b) for a, b in superbpe.encode(s, add_special_tokens=False).offsets] if s else []

    def payload(s: str, base: int) -> list[tuple[int, int]]:  # text.payload_ids validated the text
        if start is not None and START_MARKER in s:
            return [(base, base + 1), *payload(s[1:], base + 1)]
        if pauses is not None and PAUSE_MARKERS.search(s):
            out, pos = [], 0
            for match in PAUSE_MARKERS.finditer(s):
                if match.start() > pos:
                    out += payload(s[pos:match.start()], base + pos)
                out.append((base + match.start(), base + match.end()))
                pos = match.end()
            if pos < len(s):
                out += payload(s[pos:], base + pos)
            return out
        if phonemes is None or (phonemes["open_marker"] not in s and phonemes["close_marker"] not in s):
            return stretch(s, base)
        open_, close = phonemes["open_marker"], phonemes["close_marker"]
        out, pos = [], 0
        while pos < len(s):
            first = s.find(open_, pos)
            out += stretch(s[pos:] if first < 0 else s[pos:first], base + pos)
            if first < 0:
                break
            end = s.find(close, first + 1)
            out += [(base + i, base + i + 1) for i in range(first, end + 1)]
            pos = end + 1
        return out

    return [(0, 0), *payload(text, 0), (len(text), len(text))]


def span_token_ranges(text: str, final: str, spans, superbpe, rows=None) -> list[tuple[int, int]]:
    """The text-span positions [a, b) of the tokens spelling each character span [start, end) of `text`, once the text
    is `final` (normalised): the tokens whose characters, outer whitespace trimmed, overlap the span's trimmed
    characters. A span that maps onto no token keeps the token at its start (a zero-width span never steers)."""
    ranges = token_char_ranges(final, superbpe, rows)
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
    """The span gate of one line. observe(frame, pos) takes the readout of the step that generated `frame` (frames
    count the stream's generated rows: a LACI continuation's start at its history_rows); delta(frame) decides and
    returns the summed span delta for the frame generated now (None when no span is on); truncate(frame) forgets the
    readouts and decisions of frames >= `frame` (a rollback). As a probe observer (on_step) it maps step s to frame
    origin + s."""

    def __init__(self, ranges, deltas: torch.Tensor, cfg: FollowConfig = FollowConfig(), origin: int = 0):
        if deltas.dim() != 2 or deltas.shape[0] != len(ranges):
            raise ValueError(f"span follower: {len(ranges)} token ranges for deltas of shape {tuple(deltas.shape)}")
        if cfg.smooth < 1 or cfg.ramp < 1:
            raise ValueError("span follower: smooth and ramp must be >= 1")
        self.ranges = [(int(a), int(b)) for a, b in ranges]
        self.deltas = deltas.to(torch.float32)
        self.cfg = cfg
        self.origin = int(origin)
        self._frames: list[int] = []  # observed frames (increasing) and their readouts
        self._pos: list[int] = []
        self._best = 0.0  # the smoothed, monotone reading position (0 = BOS before any readout)
        k = len(self.ranges)
        self._enter: list = [None] * k  # (decision frame, ramp anchor) per span
        self._exit: list = [None] * k
        self._weights: dict[int, list[float]] = {}  # frame -> the per-span weights decided for it

    def on_step(self, probe, step: int, pos: int, m: float) -> None:
        self.observe(self.origin + step, pos)

    def observe(self, frame: int, pos: int) -> None:
        if self._frames and frame <= self._frames[-1]:
            raise ValueError(f"span follower: frames must increase, got {frame} after {self._frames[-1]}")
        self._frames.append(int(frame))
        self._pos.append(int(pos))
        self._advance(len(self._pos))

    def _advance(self, n: int) -> None:
        med = statistics.median(self._pos[max(0, n - self.cfg.smooth):n])
        self._best = min(max(self._best, med), self._best + 1.0)

    @property
    def position(self) -> float:
        return self._best

    def weights(self, frame: int) -> list[float]:
        frame = int(frame)
        w = self._weights.get(frame)
        if w is not None:
            return w
        cfg, s = self.cfg, self._best
        for k, (a, b) in enumerate(self.ranges):
            if a >= b:
                continue
            if self._enter[k] is None and s >= a - cfg.lead:
                # on before any readout (a span at the start of the text): full weight at once, like the schedule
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

    def delta(self, frame: int) -> torch.Tensor | None:
        w = self.weights(frame)
        if not any(x > 0 for x in w):
            return None
        return (torch.tensor(w, dtype=torch.float32)[:, None] * self.deltas).sum(0)

    def truncate(self, frame: int) -> None:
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


class FollowedControls(Controls):
    """A line's hidden steering with its spans placed by a SpanFollower instead of the character rate (steer_fn with
    a follower): the constant delta, the released one at its weight, the follower's span delta."""

    def __init__(self, sources, resolved, release, follower: SpanFollower, offset: int = 0):
        super().__init__(sources, resolved, release, offset)
        self.follower = follower

    def delta(self, frame: int):
        r, frame = self.resolved, frame + self.offset
        base = released_delta(r.hidden, r.released if self.release is not None else None, self.release, frame)
        span = self.follower.delta(frame)
        return base if span is None else (span if base is None else base + span)
