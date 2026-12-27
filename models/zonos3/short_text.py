# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tts/short_text.py (registry, is_short, prompt,
# ShortCut) and model/src/zonos3/registries/short_text.json (its pause marker, limits and cut settings).
# Modified: ported onto this pack's layers; the fillers and the silence classifier read from the registry's copy.
"""Short texts: a line of one or two words generated with a filler sentence after it, cut where the filler starts.

Alone, one or two words often come out wrong or run on into words the line does not have: the model was trained on
sentences. A short line runs under LACI (laci.py) as `<text><pause marker><filler>` (the 0.5 s pause token of the
release text rows, then the language's filler sentence) and is cut once the reading position reaches the filler
(ShortCut): at the first frame a codes-only silence classifier calls silent, searched from LOOKBACK frames before the
reading reached the filler, with MIN_VOICED non-silent frames up to it. A take that reaches no such frame within
MAX_FRAMES frames of the reading reaching the filler ran into it (a run-on): it is taken again fresh at most
MAX_RETRIES times, then cut where the reading reached the filler.

A line qualifies (prompt) when its normalised text has no start, pause or phoneme marker, at most MAX_WORDS words and
few tokens next to its language's filler (is_short); the engine asks only for a line Zyphra's rules allow (R17: no
CFG twin, no control spans, a language with alignment heads). The fillers (one sentence per language) and the silence
classifier (int8 weights per codebook and code, a threshold) are Zyphra's registry, beycanai/tts-models' copy of
REGISTRY."""
import base64
from typing import NamedTuple

import torch

from ...libs.script import primary_language
from .span_follow import token_char_ranges
from .text import CODEBOOK_SIZE, CODEBOOKS, PAUSE_MARKERS, PHONEME_CLOSE, PHONEME_OPEN, START_MARKER, payload_ids

REGISTRY = "model/src/zonos3/registries/short_text.json"
PAUSE_MARKER = "\ue004"  # the 0.5 s pause bucket
MAX_WORDS = 2
MAX_RATIO = (2, 5)  # short: text tokens * MAX_RATIO[1] <= filler tokens * MAX_RATIO[0]
LOOKBACK, MIN_VOICED, MAX_FRAMES, MAX_RETRIES = 2, 3, 15, 2
# the pack's language codes whose filler Zyphra keys by another code (its server codes; en_gb's is en_us's)
SERVER_CODES = {"en": "en_us", "fr": "fr_fr", "pt": "pt_br", "zh": "cmn"}


class Registry(NamedTuple):
    fillers: dict  # Zyphra server language -> its filler, with the space that joins it to the pause marker
    weights: list  # [codebook][code] int: the silence classifier's weights
    threshold: int  # a frame is silent when the sum of its codes' weights exceeds this


def registry(data: dict) -> Registry:
    """The fillers and silence classifier of Zyphra's registry (its JSON, parsed); raises for one made for another
    codec."""
    s = data["silence"]
    n, size = int(s["n_codebooks"]), int(s["codebook_size"])
    if (n, size) != (CODEBOOKS, CODEBOOK_SIZE):
        raise ValueError(f"the short-text registry's silence classifier is for {n} codebooks of {size}, not ZONOS3-Mini's")
    raw = base64.b64decode(s["weights"])
    if len(raw) != n * size:
        raise ValueError(f"the short-text registry's silence weights hold {len(raw)} bytes, not {n * size}")
    weights = torch.frombuffer(bytearray(raw), dtype=torch.int8).view(n, size).to(torch.int32).tolist()
    return Registry(dict(data["fillers"]), weights, int(s["threshold"]))


def may_be_short(text: str) -> bool:
    """What a short line needs that its text alone tells: no start, pause or phoneme marker, at most MAX_WORDS words."""
    return (not PAUSE_MARKERS.search(text) and not any(m in text for m in (START_MARKER, PHONEME_OPEN, PHONEME_CLOSE))
            and len(text.split()) <= MAX_WORDS)


def filler(lang: str, reg: Registry) -> str | None:
    code = primary_language(lang)
    return reg.fillers.get(SERVER_CODES.get(code, code))


def is_short(text: str, filler_text: str, superbpe) -> bool:
    """Whether a normalised text is short: at most MAX_WORDS words and few tokens next to its language's filler."""
    if len(text.split()) > MAX_WORDS:
        return False
    n = len(payload_ids(superbpe, text))
    return 0 < n and n * MAX_RATIO[1] <= len(payload_ids(superbpe, filler_text)) * MAX_RATIO[0]


def prompt(text: str, lang: str, superbpe, rows, reg: Registry) -> tuple[str, int] | None:
    """A short line's text (the text, the pause marker, the language's filler) and the text-span index (0 = BOS) of
    the filler's first token, the first past the marker that is not all whitespace; None when the normalised `text`
    does not qualify. `rows`: the release text rows (text.TextRows), which hold the pause marker's token."""
    if rows is None or rows.pauses is None or PAUSE_MARKER not in rows.pauses["markers"]:
        return None
    sentence = filler(lang, reg)
    if sentence is None or not may_be_short(text) or not is_short(text, sentence, superbpe):
        return None
    full = text + PAUSE_MARKER + sentence
    for i, (a, b) in enumerate(token_char_ranges(full, superbpe, rows)):
        if a > len(text) and not full[a:b].isspace():
            return full, i
    raise ValueError("short text: the filler has no token")


class ShortCut:
    """The cut of a short-text take over its generated frames (frame f = codebook k of generated row f + k).

    observe_reading(frame, pos) once per decode step (`frame`: the generated row of the step's readout), observe_row
    (row) per generated row; `decided` turns to ("cut", frames) (keep generated frames [0, frames)) or ("run_on",
    enter) (`enter`: the frame where the reading reached the filler) once it can be told. truncate(n) keeps generated
    rows [0, n) (a LACI rollback)."""

    max_retries = MAX_RETRIES

    def __init__(self, filler_token: int, n_codebooks: int, reg: Registry):
        self.filler_token, self.n_codebooks, self.reg = filler_token, n_codebooks, reg
        self.enter: int | None = None
        self.decided: tuple[str, int] | None = None
        self._rows: list[list[int]] = []
        self._silent: list[bool] = []  # per complete frame

    def truncate(self, n: int) -> None:
        del self._rows[n:]
        del self._silent[max(0, n - self.n_codebooks + 1):]
        if self.enter is not None and self.enter >= n:
            self.enter = None
        self.decided = None
        self._decide()

    def observe_reading(self, frame: int, pos: int) -> None:
        if self.enter is None and pos >= self.filler_token:
            self.enter = frame
            self._decide()

    def observe_row(self, row) -> None:
        self._rows.append([int(x) for x in row[:self.n_codebooks]])
        f = len(self._rows) - self.n_codebooks  # the frame this row completes
        if f >= 0:
            self._silent.append(self._is_silent(f))
            self._decide()

    def _is_silent(self, f: int) -> bool:
        codes = [self._rows[f + k][k] for k in range(self.n_codebooks)]
        if any(not 0 <= c < CODEBOOK_SIZE for c in codes):
            return False
        return sum(self.reg.weights[k][c] for k, c in enumerate(codes)) > self.reg.threshold

    def _decide(self) -> None:
        if self.decided is not None or self.enter is None:
            return
        voiced = 0
        for f, silent in enumerate(self._silent):
            voiced += not silent
            if f < self.enter - LOOKBACK:
                continue
            if f + 1 - self.enter > MAX_FRAMES:
                self.decided = ("run_on", self.enter)
                return
            if silent and voiced >= MIN_VOICED:
                self.decided = ("cut", f + 1)
                return
