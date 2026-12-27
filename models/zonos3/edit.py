# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tts/edit.py (sheared_block, edit_prompt_tokens,
# extract_fill, splice_edit, validate_edit_spans), model/src/zonos3/tts/edit_align.py (seconds_to_spans, diff_spans,
# edit_words, WordDiff, plan_edit_windows, whole_clip_window, expected_fill_seconds, target_tokens, token_chars,
# aligned_words), model/src/zonos3/tts/edit_runtime.py (EditRuntime.edit: the order of the steps),
# model/src/zonos3/tts/textmatch.py (normalize, tokens; normalize after z-speech-alignment, MIT, Copyright (c) 2026
# Sofian Mejjoute) and model/src/zonos3/tts/align_text.py (split_cjk, text_units, align_tokens).
# Modified: ported onto this pack's layers.
"""ZONOS3-Mini's speech editing: regions of recorded speech regenerated so the speech says a new text, every other
codec frame kept exactly (Zyphra's edit runtime, served by the speech-edit LoRA on the release model).

The clip is encoded to codec frames (the ZAC-1 encoder). A region is a frame span [start, start + length): given in
seconds (Region spans), or found by a word diff of the original transcript against the target text over the
original's word timings (Word: the words with their times, e.g. an ASR's forced alignment). Each region is one
generation (a fill) over the training layout [speaker row][condition rows][target text][the clip's frames with each
region replaced by a marker row, ended by EOA][the fills made so far, each ended by the span-end id][the next
marker], run on the edit LoRA until the span-end id (masked until min_frames rows: min_fill_ratio of the region's
expected length, its seconds scaled by the target / original text length of its words). A clip longer than
max_context_seconds is edited on word-snapped windows: each region and context_seconds of words around it, its edges
moved out of changed blocks of the diff, overlapping windows merged, each window's prompt holding its frames and its
stretch of the target text. The fills are spliced into the clip's frames, which are decoded once.

Text tokens (tokens): upper-cased, every letter or digit of any script and ' kept, everything else a word break; a run
of Han or kana cut into words by ICU's word break (pyicu, an optional dependency read only for such text). A
pronunciation group of the target is one token.

The original's words, when they are timed by FuseAlign (as Zyphra's runtime times them): the words of its text the
aligner places (align_tokens: whitespace words; in Chinese and Japanese ICU's words of each Han / kana run and each run
of other letters, punctuation attached), and FuseAlign's words as the edit reads them (aligned_words)."""
import difflib
import math
import re
import unicodedata
from dataclasses import dataclass

import torch

from ...libs.optional import missing_package
from ...libs.script import primary_language
from .text import CODEBOOK_SIZE, CODEBOOKS, EDIT_MARKERS, EOA, PAD, PHONEME_CLOSE, PHONEME_OPEN, SPAN_END, TEXT_PAD, \
    delay, undelay

MAX_SPAN_SECONDS = 30.0
MAX_CONTEXT_SECONDS = 16.0  # longer clips are edited on windows (edit training saw 2-20 s clips)
CONTEXT_SECONDS = 4.0
MARGIN_SECONDS = 0.08  # a diffed region's margin on both sides
MIN_FILL_RATIO = 0.7
MIN_GAP_FRAMES = 5  # diffed regions closer than this merge
GROUP_LETTERS_PER_SYMBOL = 1.4
ICU_INSTALL = "pip install pyicu-wheels==2.15.2"
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201b": "'", "\u02bc": "'"})
_KEEP = re.compile(r"[^\w']+")
_CJK_RUN = re.compile("[\u3005\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f]+")
_GROUP = re.compile("(\ue000[^\ue000\ue001]*\ue001)")
_ICU_WORD = 100  # ICU rule statuses at or above UBRK_WORD_NUMBER are words


def normalize(text: str) -> str:
    """Upper-cased; word characters and ' kept, everything else one space (curly quotes folded first, _ dropped)."""
    return _KEEP.sub(" ", text.translate(_QUOTES).replace("_", " ").upper()).strip()


def _cjk_words(run: str) -> list[tuple[int, int]]:
    try:
        import icu
    except ImportError as error:
        raise missing_package("pyicu-wheels (ZONOS3-Mini's speech editing: Chinese and Japanese words)", ICU_INSTALL,
                              error) from error
    breaks = icu.BreakIterator.createWordInstance(icu.Locale.getRoot())
    breaks.setText(run)
    words, start = [], breaks.first()
    for end in breaks:
        if breaks.getRuleStatus() >= _ICU_WORD:
            words.append((start, end))
        start = end
    return words


def split_cjk(word: str) -> list[str]:
    """A whitespace-free string cut into the words of its Han / kana runs and the text between them."""
    out, pos = [], 0
    for match in _CJK_RUN.finditer(word):
        if match.start() > pos:
            out.append(word[pos:match.start()])
        out += [match.group()[a:b] for a, b in _cjk_words(match.group())]
        pos = match.end()
    if pos < len(word):
        out.append(word[pos:])
    return out


def tokens(text: str) -> list[str]:
    """The edit tokens of a text."""
    return [token for word in normalize(text).split() for token in split_cjk(word)]


UNSPACED = ("ja", "zh", "yue")  # Zyphra's language registry: written without spaces between words
_TOKEN = re.compile(r"\S+")


def _wordy(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LN" or ch == "'"


def text_units(text: str, unspaced: bool) -> list[dict]:
    """The word units {text, start, end} (character offsets) of `text`, punctuation attached to the unit before it (or,
    before any, to the first): of an `unspaced` text one per ICU word of each Han / kana run and per run of other
    letters or digits, of any other text its whitespace words that hold a letter or a digit."""
    spans: list[list[int]] = []
    lead: int | None = None  # where the characters before the first unit start

    def attach(start: int, end: int) -> None:
        nonlocal lead
        if spans:
            spans[-1][1] = end
        elif lead is None:
            lead = start

    if unspaced:
        in_run, starts, inside = set(), set(), set()  # offsets in a run, first and every character of its ICU words
        for match in _CJK_RUN.finditer(text):
            in_run.update(range(match.start(), match.end()))
            for a, b in _cjk_words(match.group()):
                starts.add(match.start() + a)
                inside.update(range(match.start() + a, match.start() + b))
        run_end = -1  # the end of the open run of other letters or digits
        for i, ch in enumerate(text):
            if ch.isspace():
                continue
            if i in in_run:
                run_end = -1
                if i in starts:
                    spans.append([i, i + 1])
                elif i in inside:
                    spans[-1][1] = i + 1
                else:
                    attach(i, i + 1)
            elif _wordy(ch):
                if run_end == i:
                    spans[-1][1] = i + 1
                else:
                    spans.append([i, i + 1])
                run_end = i + 1
            else:
                attach(i, i + 1)
    else:
        for match in _TOKEN.finditer(text):
            if any(_wordy(c) for c in match.group()):
                spans.append([match.start(), match.end()])
            else:
                attach(match.start(), match.end())
    if spans and lead is not None:
        spans[0][0] = lead
    return [{"text": text[a:b], "start": a, "end": b} for a, b in spans]


def align_tokens(text: str, lang: str) -> list[str]:
    """The words of `text` (in the language code `lang`) FuseAlign places: in Chinese, Japanese and Cantonese the
    units of text_units with the whitespace inside a unit removed (FuseAlign learnt their text cut into words), in
    every other language the whitespace words."""
    if primary_language(lang) in UNSPACED:
        return [token for token in ("".join(u["text"].split()) for u in text_units(text, True)) if token]
    return text.split()


def aligned_words(words: list[dict]) -> list[dict]:
    """FuseAlign's words ({word, start, end, ...}, one per align_tokens token) as the edit reads them, {word, start,
    end}: a word without edit tokens (punctuation alone) dropped, an unplaced word kept at FuseAlign's fallback times,
    an overlap with the word before (FuseAlign repairs no order) split at its midpoint."""
    out = [{"word": w["word"], "start": float(w["start"]), "end": float(w["end"])} for w in words if tokens(w["word"])]
    for previous, word in zip(out, out[1:]):
        if word["start"] < previous["end"]:
            previous["end"] = word["start"] = (previous["end"] + word["start"]) / 2
    return out


def is_group(token: str) -> bool:
    return token.startswith(PHONEME_OPEN) and token.endswith(PHONEME_CLOSE)


def token_chars(token: str) -> float:
    """A target token's text length: its characters, or a group's IPA symbols in letter-equivalents."""
    return GROUP_LETTERS_PER_SYMBOL * (len(token) - 2) if is_group(token) else len(token)


def target_tokens(target_text: str) -> list[list[str]]:
    """[target tokens, tokens of target word 0, of word 1, ...] over the whitespace words; groups stay whole."""
    words = target_text.split()
    if PHONEME_OPEN not in target_text:
        return [tokens(target_text)] + [tokens(word) for word in words]
    pieces = [[piece for piece in _GROUP.split(word) if piece] for word in words]
    word_tokens = [[t for piece in word for t in ([piece] if is_group(piece) else tokens(piece))] for word in pieces]
    return [[t for ts in word_tokens for t in ts]] + word_tokens


@dataclass
class Word:
    """A word of the original with its times (seconds) and its edit tokens."""
    word: str
    start: float
    end: float
    tokens: list


def edit_words(words: list[dict], original_text: str, duration: float) -> list[Word]:
    """The original's words ({word, start, end, tokens?} in order, e.g. an ASR's forced alignment) as Words; raises
    unless the times are finite, each word starts before it ends, the words ascend without overlapping inside the clip
    and their tokens spell `original_text`'s."""
    if not words:
        raise ValueError("The original's words are empty.")
    word_tokens = [list(w["tokens"]) if w.get("tokens") is not None else tokens(w["word"]) for w in words]
    previous_end = 0.0
    if float(words[0]["start"]) < 0:
        raise ValueError(f"The first word ({words[0]['word']!r}) starts before the clip.")
    for k, w in enumerate(words):
        start, end = float(w["start"]), float(w["end"])
        label = f"word {k} ({w['word']!r})"
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"{label} has a non-finite time.")
        if not start < end:
            raise ValueError(f"{label} must start before it ends ({start:.3f} >= {end:.3f}).")
        if start < previous_end - 1e-6:
            raise ValueError(f"{label} starts at {start:.3f} s, before the previous word ends ({previous_end:.3f} s).")
        if end > duration + 1e-3:
            raise ValueError(f"{label} ends at {end:.3f} s, after the clip ({duration:.3f} s).")
        previous_end = end
    spelled, original = [t for ts in word_tokens for t in ts], tokens(original_text)
    if spelled != original:
        k = next((i for i, (a, b) in enumerate(zip(spelled, original)) if a != b), min(len(spelled), len(original)))
        raise ValueError("The words do not spell the original text: they read "
                         f"{' '.join(spelled[max(0, k - 2):k + 3]) or '(nothing)'!r} where the text reads "
                         f"{' '.join(original[max(0, k - 2):k + 3]) or '(nothing)'!r} (normalized).")
    return [Word(w["word"], float(w["start"]), float(w["end"]), ts) for w, ts in zip(words, word_tokens)]


def replace_words(words: list[dict], picks, replacements) -> str:
    """The target text of an edit picked on the transcript: the original's words ({word, ...} in order) with each
    picked range [first, last] of word indices (ascending, apart) replaced by its replacement text."""
    if len(picks) != len(replacements):
        raise ValueError("One replacement text is needed per picked range of words.")
    out, cursor = [], 0
    for (first, last), replacement in zip(picks, replacements):
        if not cursor <= first <= last < len(words):
            raise ValueError(f"The picked words [{first}, {last}] must ascend, apart, inside the {len(words)} words.")
        out += [str(w["word"]) for w in words[cursor:first]] + ([replacement.strip()] if replacement.strip() else [])
        cursor = last + 1
    return " ".join(out + [str(w["word"]) for w in words[cursor:]])


def seconds_to_spans(pairs, total_frames: int, frame_rate: float) -> list[tuple[int, int]]:
    """[start, end] seconds -> (start frame, length), rounded outwards and clipped to the clip."""
    spans = []
    for start, end in pairs:
        first = max(0, math.floor(start * frame_rate + 1e-6))
        spans.append((first, min(total_frames, math.ceil(end * frame_rate - 1e-6)) - first))
    return spans


def diff_spans(words: list[Word], target: list[str], *, total_frames: int, frame_rate: float,
               margin_seconds: float = MARGIN_SECONDS, max_spans: int = EDIT_MARKERS) -> list[tuple[int, int]]:
    """The regions a word diff of the original's tokens against the target's finds, each widened by the margin,
    regions closer than MIN_GAP_FRAMES merged; raises when nothing changes or more than max_spans regions do."""
    expanded = [(token, w) for w in words for token in w.tokens]
    original = [token for token, _ in expanded]
    spans = []
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, original, target, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if i1 != i2:
            t0, t1 = expanded[i1][1].start, expanded[i2 - 1][1].end
        else:
            t0 = expanded[i1 - 1][1].end if i1 else 0.0
            t1 = expanded[i1][1].start if i1 < len(expanded) else total_frames / frame_rate
        start = min(total_frames - 1, max(0, math.floor((t0 - margin_seconds) * frame_rate)))
        end = max(start + 1, min(total_frames, math.ceil((t1 + margin_seconds) * frame_rate)))
        if spans and start - (spans[-1][0] + spans[-1][1]) < MIN_GAP_FRAMES:
            previous_start, previous_length = spans[-1]
            spans[-1] = (previous_start, max(end, previous_start + previous_length) - previous_start)
        else:
            spans.append((start, end - start))
    if not spans:
        raise ValueError("The target text says what the original says: nothing to edit.")
    if len(spans) > max_spans:
        raise ValueError(f"The edit touches {len(spans)} regions; ZONOS3-Mini edits at most {max_spans} at once.")
    return spans


def validate_spans(spans, total_frames: int, max_spans: int = EDIT_MARKERS):
    if not spans or len(spans) > max_spans:
        raise ValueError(f"An edit has one to {max_spans} regions, got {len(spans)}.")
    previous_end = -1
    for start, length in spans:
        if start < 0 or length < 1 or start + length > total_frames or start <= previous_end:
            raise ValueError("The edit's regions must ascend, apart from each other, inside the clip; got "
                             f"{list(spans)} on a clip of {total_frames} frames.")
        previous_end = start + length


@dataclass
class Window:
    """The clip's frames [start, end) a set of regions (indices of the edit's spans) is generated over, and the
    target text of that stretch."""
    start: int
    end: int
    regions: list
    text: str

    def spans(self, spans):
        return [(spans[k][0] - self.start, spans[k][1]) for k in self.regions]


class WordDiff:
    """The original's words (with tokens) against the target's whitespace words and their tokens, diffed over the
    tokens: maps original word ranges to target word ranges."""

    def __init__(self, words, target_words, target_word_tokens):
        if len(target_word_tokens) != len(target_words):
            raise ValueError("One token list is needed per target word.")
        self.words = words
        self.orig_start, self.tgt_start = [0], [0]
        for w in words:
            self.orig_start.append(self.orig_start[-1] + len(w.tokens))
        for ts in target_word_tokens:
            self.tgt_start.append(self.tgt_start[-1] + len(ts))
        self.opcodes = difflib.SequenceMatcher(None, [t for w in words for t in w.tokens],
                                               [t for ts in target_word_tokens for t in ts],
                                               autojunk=False).get_opcodes()

    def _target_cut(self, i, left):
        for tag, i1, i2, j1, j2 in self.opcodes if left else reversed(self.opcodes):
            if i1 < i < i2:
                return j1 + i - i1 if tag == "equal" else None
            if (i1 if left else i2) == i:
                return j1 if left else j2
        return 0 if i == 0 else self.tgt_start[-1]

    def target_word(self, k, left):
        j = self._target_cut(self.orig_start[k], left)
        at = [t for t, start in enumerate(self.tgt_start) if start == j] if j is not None else []
        return (at[0] if left else at[-1]) if at else None

    def clean(self, a, b):
        while a > 0 and self.target_word(a, True) is None:
            a -= 1
        while b < len(self.words) and self.target_word(b, False) is None:
            b += 1
        return a, b

    def target_range(self, a, b):
        return self.target_word(a, True), self.target_word(b, False)


def plan_windows(spans, words, target_text: str, *, total_frames: int, frame_rate: float,
                 context_seconds: float = CONTEXT_SECONDS) -> list[Window]:
    """Word-snapped context windows around the regions of a long clip (plan_edit_windows)."""
    n = len(words)
    if not n:
        raise ValueError("The original has no words, so a long clip cannot be edited on windows.")
    target_words = target_text.split()
    diff = WordDiff(words, target_words, target_tokens(target_text)[1:])

    def boundary(k):
        if k == 0:
            return 0
        if k == n:
            return total_frames
        return min(total_frames, round((words[k - 1].end + words[k].start) / 2 * frame_rate))

    windows = []
    for index, (start, length) in enumerate(spans):
        t0, t1 = start / frame_rate - context_seconds, (start + length) / frame_rate + context_seconds
        a = next((k for k in range(n) if words[k].end > t0), n)
        b = max(a, next((k + 1 for k in reversed(range(n)) if words[k].start < t1), 0))
        windows.append([*diff.clean(a, b), [index]])

    def frames(window):
        a, b, regions = window
        first = min(spans[k][0] for k in regions)
        last = max(spans[k][0] + spans[k][1] for k in regions)
        return min(boundary(a), first), max(boundary(b), last)

    windows.sort(key=lambda w: (w[0], w[1]))
    merged = [windows[0]]
    for window in windows[1:]:
        current = merged[-1]
        if window[0] < current[1] or frames(window)[0] < frames(current)[1]:
            current[0], current[1] = min(current[0], window[0]), max(current[1], window[1])
            current[2] = sorted(current[2] + window[2])
        else:
            merged.append(window)
    out = []
    for a, b, regions in merged:
        start, end = frames([a, b, regions])
        if a == 0 and b == n:
            text = target_text
        else:
            ja, jb = diff.target_range(a, b)
            text = " ".join(target_words[ja:jb])
        out.append(Window(start, end, regions, text))
    return out


def expected_seconds(spans, words, target_text: str, frame_rate: float) -> list[float]:
    """How long each region's fill should take: its seconds scaled by the target over the original text length of the
    words in it; a region holding no original word takes the clip's characters per second."""
    target_words = target_text.split()
    word_tokens = target_tokens(target_text)[1:]
    diff = WordDiff(words, target_words, word_tokens)

    def chars(token_lists):
        return sum(token_chars(t) for ts in token_lists for t in ts)

    spoken = sum(w.end - w.start for w in words)
    rate = chars(w.tokens for w in words) / spoken if spoken > 0 else 0.0
    mids = [(w.start + w.end) / 2 for w in words]
    out = []
    for start, length in spans:
        r0, r1 = start / frame_rate, (start + length) / frame_rate
        inside = [k for k, mid in enumerate(mids) if r0 <= mid < r1]
        a = inside[0] if inside else next((k for k, mid in enumerate(mids) if mid >= r0), len(words))
        a, b = diff.clean(a, inside[-1] + 1 if inside else a)
        ja, jb = diff.target_range(a, b)
        original, target = chars(w.tokens for w in words[a:b]), chars(word_tokens[ja:jb])
        if original:
            out.append((r1 - r0) * target / original)
        else:
            out.append(target / rate if rate > 0 else r1 - r0)
    return out


def sheared_block(frames: torch.Tensor, end_id: int | None) -> torch.Tensor:
    """Codec frames [n, 10] delayed (with one all-`end_id` frame after them when given), followed by their nine flush
    rows, the text column TEXT_PAD: rows [n + (end) + 9, 11] int32."""
    if frames.dim() != 2 or frames.shape[1] != CODEBOOKS:
        raise ValueError(f"codec frames are [frames, {CODEBOOKS}], got {tuple(frames.shape)}")
    audio = frames.to(torch.int32)
    if end_id is not None:
        audio = torch.cat((audio, torch.full((1, CODEBOOKS), end_id, dtype=torch.int32)))
    rows = torch.full((len(audio) + CODEBOOKS - 1, CODEBOOKS + 1), TEXT_PAD, dtype=torch.int32)
    rows[:, :CODEBOOKS] = delay(audio, rows.shape[0])
    return rows


def marker(j: int) -> torch.Tensor:
    """Edit marker row j: audio PAD, text id TEXT_PAD + 1 + j."""
    row = torch.full((1, CODEBOOKS + 1), PAD, dtype=torch.int32)
    row[0, CODEBOOKS] = TEXT_PAD + 1 + j
    return row


def fill_prompt(text_rows: torch.Tensor, codes: torch.Tensor, spans, fills) -> torch.Tensor:
    """The training edit layout up to the next marker (edit_prompt_tokens): the target's text rows, the clip's frames
    with each region a marker row (ended by EOA), each fill made so far behind its marker (ended by SPAN_END), then
    marker len(fills)."""
    validate_spans(spans, len(codes), len(spans))
    if len(fills) >= len(spans):
        raise ValueError("an edit prompt needs a region not filled yet")
    parts, cursor = [text_rows.to(torch.int32)], 0
    for j, (start, length) in enumerate(spans):
        if start > cursor:
            parts.append(sheared_block(codes[cursor:start], None))
        parts.append(marker(j))
        cursor = start + length
    parts.append(sheared_block(codes[cursor:], EOA))
    for j, fill in enumerate(fills):
        parts.extend((marker(j), sheared_block(fill, SPAN_END)))
    parts.append(marker(len(fills)))
    return torch.cat(parts)


def extract_fill(rows: torch.Tensor, eos_frame: int | None) -> tuple[torch.Tensor, bool]:
    """(the codec frames of one fill, whether it ended on SPAN_END) from its generated rows [n, 10] (without the
    finishing row): undelayed up to the aligned end frame (without one, the incomplete delay tail dropped), cut
    before the first frame holding a non-code."""
    frames = undelay(rows.reshape(-1, CODEBOOKS), 0, len(rows))
    fill = frames[:max(0, eos_frame if eos_frame is not None else len(frames) - (CODEBOOKS - 1))]
    invalid = ((fill < 0) | (fill >= CODEBOOK_SIZE)).any(dim=1)
    truncated = bool(invalid.any())
    if truncated:
        fill = fill[:int(invalid.nonzero()[0, 0])]
    return fill, eos_frame is not None and not truncated


def splice(codes: torch.Tensor, spans, fills) -> torch.Tensor:
    """The clip's frames with each region replaced by its fill [frames', 10] int64."""
    codes = codes.to(torch.int64)
    validate_spans(spans, len(codes), len(spans))
    if len(fills) != len(spans):
        raise ValueError("One fill is needed per region")
    parts, cursor = [], 0
    for (start, length), fill in zip(spans, fills):
        parts.extend((codes[cursor:start], fill.to(torch.int64)))
        cursor = start + length
    parts.append(codes[cursor:])
    return torch.cat(parts)


def edited_regions(spans, fills, frame_rate: float) -> list[tuple[float, float]]:
    """Each region's [start, end] seconds in the edited clip (later regions moved by the earlier fills' change)."""
    out, shift = [], 0
    for (start, length), fill in zip(spans, fills):
        out.append(((start + shift) / frame_rate, (start + shift + len(fill)) / frame_rate))
        shift += len(fill) - length
    return out
