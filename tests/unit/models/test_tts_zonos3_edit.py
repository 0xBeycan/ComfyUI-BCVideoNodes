"""ZONOS3-Mini's speech editing helpers (models/zonos3/edit.py) against Zyphra's own code copied below
(Zyphra/ZONOS3-Mini 9d9dfaa, MIT: model/src/zonos3/tts/edit.py edit_prompt_tokens / sheared_block / extract_fill /
splice_edit, tts/prompt.py shear, tts/delay.py shear_up, tts/edit_align.py seconds_to_spans / diff_spans / WordDiff /
plan_edit_windows / expected_fill_seconds / target_tokens, tts/textmatch.py normalize / tokens): the same prompt rows,
fills, splices, regions, windows and expected lengths on made-up clips and transcripts.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_edit.py
"""
import difflib
import math
import re
from dataclasses import dataclass

import pytest
import torch

from names import Names, refs

ed = Names("zonos3_edit", {
    **refs("models.zonos3.edit", "fill_prompt", "sheared_block", "extract_fill", "splice", "seconds_to_spans",
           "diff_spans", "edit_words", "plan_windows", "expected_seconds", "target_tokens", "tokens", "Word",
           "validate_spans", "edited_regions", "replace_words"),
    **refs("models.zonos3.text", "text_block"),
})
N, PAD, EOA, SPAN_END, TEXT_PAD = 10, 4097, 4096, 4098, 8196


def generator(seed):
    return torch.Generator().manual_seed(seed)


# --- Zyphra's code: tts/prompt.py shear, tts/delay.py shear_up, tts/edit.py ---

def shear(x, pad):
    T, C = x.shape
    padded = x.new_full((C - 1 + T, C), pad)
    padded[C - 1:] = x
    row_idx = (C - 1) + torch.arange(T).unsqueeze(1) - torch.arange(C)
    return padded.gather(0, row_idx)


def shear_up(x, pad_id):
    H, W = x.shape[-2:]
    out = x.new_full(x.shape, pad_id)
    for j in range(W):
        if H > j:
            out[..., : H - j, j] = x[..., j:, j]
    return out


def sheared_block(frames, *, end_id):
    frames = torch.as_tensor(frames, dtype=torch.int32)
    k = N
    has_end = end_id is not None
    audio = torch.full((len(frames) + int(has_end) + k - 1, k), PAD, dtype=torch.int32)
    audio[: len(frames)] = frames
    if has_end:
        audio[len(frames)] = end_id
    return torch.cat((shear(audio, PAD), torch.full((len(audio), 1), TEXT_PAD, dtype=torch.int32)), dim=1)


def edit_prompt_tokens(text_rows, codes, spans, fills):
    def marker(j):
        row = torch.full((1, N + 1), PAD, dtype=torch.int32)
        row[0, -1] = TEXT_PAD + 1 + j
        return row

    parts = [torch.as_tensor(text_rows, dtype=torch.int32)]
    cursor = 0
    for j, (start, length) in enumerate(spans):
        if start > cursor:
            parts.append(sheared_block(codes[cursor:start], end_id=None))
        parts.append(marker(j))
        cursor = start + length
    parts.append(sheared_block(codes[cursor:], end_id=PAD - 1))
    for j, fill in enumerate(fills):
        parts.extend((marker(j), sheared_block(fill, end_id=SPAN_END)))
    parts.append(marker(len(fills)))
    return torch.cat(parts)


def extract_fill(delayed_rows, eos_frame):
    limits = torch.tensor((4096,) * N, dtype=torch.int64)
    frames = shear_up(torch.as_tensor(delayed_rows, dtype=torch.int64).reshape(-1, len(limits)), PAD)
    fill = frames[: max(0, eos_frame if eos_frame is not None else len(frames) - (len(limits) - 1))]
    invalid = ((fill < 0) | (fill >= limits)).any(dim=1)
    truncated = bool(invalid.any())
    if truncated:
        fill = fill[: int(invalid.nonzero()[0, 0])]
    return fill, eos_frame is not None and not truncated


def splice_edit(codes, spans, fills):
    codes = torch.as_tensor(codes, dtype=torch.int64)
    parts, cursor = [], 0
    for (start, length), fill in zip(spans, fills):
        parts.extend((codes[cursor:start], torch.as_tensor(fill, dtype=torch.int64)))
        cursor = start + length
    parts.append(codes[cursor:])
    return torch.cat(parts)


# --- tts/textmatch.py, tts/edit_align.py ---

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201b": "'", "\u02bc": "'"})
_KEEP = re.compile(r"[^\w']+")


def tm_tokens(text):  # textmatch.tokens on text without Han / kana
    return _KEEP.sub(" ", text.translate(_QUOTES).replace("_", " ").upper()).strip().split()


@dataclass
class AlignedWord:
    word: str
    start: float
    end: float
    confidence: float | None
    tokens: list


def seconds_to_spans(pairs, total_frames, frame_rate=15.0):
    spans = []
    for start, end in pairs:
        first = max(0, math.floor(start * frame_rate + 1e-6))
        spans.append((first, min(total_frames, math.ceil(end * frame_rate - 1e-6)) - first))
    return spans


def diff_spans(words, target_tokens, *, total_frames, frame_rate=15.0, margin_seconds=0.08, min_gap_frames=5,
               max_spans=3):
    expanded = [(token, w) for w in words for token in w.tokens]
    original = [token for token, _ in expanded]
    spans = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, original, target_tokens, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if i1 != i2:
            t0, t1 = expanded[i1][1].start, expanded[i2 - 1][1].end
        else:
            t0 = expanded[i1 - 1][1].end if i1 else 0.0
            t1 = expanded[i1][1].start if i1 < len(expanded) else total_frames / frame_rate
        start = min(total_frames - 1, max(0, math.floor((t0 - margin_seconds) * frame_rate)))
        end = max(start + 1, min(total_frames, math.ceil((t1 + margin_seconds) * frame_rate)))
        if spans and start - (spans[-1][0] + spans[-1][1]) < min_gap_frames:
            ps, pl = spans[-1]
            spans[-1] = (ps, max(end, ps + pl) - ps)
        else:
            spans.append((start, end - start))
    return spans


class WordDiff:
    def __init__(self, words, target_words, target_word_tokens):
        self.words, self.target_words, self.target_word_tokens = words, target_words, target_word_tokens
        self.orig_start, self.tgt_start = [0], [0]
        for w in words:
            self.orig_start.append(self.orig_start[-1] + len(w.tokens))
        for tokens in target_word_tokens:
            self.tgt_start.append(self.tgt_start[-1] + len(tokens))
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


def plan_edit_windows(spans, words, target_words, target_word_tokens, *, total_frames, frame_rate=15.0,
                      context_seconds=4.0, target_text=None):
    n = len(words)
    diff = WordDiff(words, target_words, target_word_tokens)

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
        if a == 0 and b == n and target_text is not None:
            text = target_text
        else:
            ja, jb = diff.target_range(a, b)
            text = " ".join(target_words[ja:jb])
        out.append((start, end, regions, text))
    return out


def expected_fill_seconds(spans, words, target_words, target_word_tokens, *, frame_rate=15.0):
    diff = WordDiff(words, target_words, target_word_tokens)

    def chars(token_lists):
        return sum(len(t) for tokens in token_lists for t in tokens)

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
        original, target = chars(w.tokens for w in words[a:b]), chars(target_word_tokens[ja:jb])
        if original:
            out.append((r1 - r0) * target / original)
        else:
            out.append(target / rate if rate > 0 else r1 - r0)
    return out


# --- made-up clips ---

def codes(frames, seed=1):
    return torch.randint(0, 4096, (frames, N), generator=generator(seed))


def timed(text, start=0.3, word=0.42, gap=0.12):
    """The words of `text` at an even pace: [{word, start, end}]."""
    out, t = [], start
    for w in text.split():
        out.append({"word": w, "start": round(t, 3), "end": round(t + word, 3)})
        t += word + gap
    return out


@pytest.mark.parametrize("spans,fills", [([(3, 4)], []), ([(0, 2), (9, 3)], []), ([(0, 2), (9, 3)], [7]),
                                         ([(2, 2), (6, 1), (12, 4)], [3, 5])])
def test_a_fill_prompt_is_zyphras_edit_layout(spans, fills):
    clip = codes(18)
    text_rows = ed.text_block([2, 40, 900, 3])
    made = [codes(n, seed=5 + i).to(torch.int32) for i, n in enumerate(fills)]
    assert torch.equal(ed.fill_prompt(text_rows, clip, spans, made), edit_prompt_tokens(text_rows, clip, spans, made))


@pytest.mark.parametrize("end", [None, EOA, SPAN_END])
def test_a_sheared_block_is_zyphras(end):
    frames = codes(5)
    assert torch.equal(ed.sheared_block(frames, end), sheared_block(frames, end_id=end))


@pytest.mark.parametrize("eos,poison", [(None, None), (7, None), (7, 4), (0, None)])
def test_a_fill_is_extracted_as_zyphras_extract_fill(eos, poison):
    rows = codes(20, seed=3)
    if poison is not None:
        rows[poison + 2, 2] = SPAN_END  # a non-code inside the fill: cut there
    got, ended = ed.extract_fill(rows, eos)
    want, want_ended = extract_fill(rows, eos)
    assert torch.equal(got, want) and ended == want_ended


def test_the_fills_splice_into_the_untouched_frames_as_zyphras_splice_edit():
    clip, spans = codes(30), [(2, 3), (10, 6), (25, 2)]
    fills = [codes(n, seed=9 + n) for n in (5, 1, 7)]
    assert torch.equal(ed.splice(clip, spans, fills), splice_edit(clip, spans, fills))
    assert ed.edited_regions(spans, fills, 15.0) == [(2 / 15, 7 / 15), (12 / 15, 13 / 15), (22 / 15, 29 / 15)]


def test_seconds_become_frame_spans_as_zyphras_seconds_to_spans():
    pairs = [(0.0, 0.5), (1.03, 1.97), (2.9999999, 4.0)]
    assert ed.seconds_to_spans(pairs, 50, 15.0) == seconds_to_spans(pairs, 50)


@pytest.mark.parametrize("original,target", [
    ("the quick brown fox jumps over the lazy dog", "the quick red fox jumps over the lazy dog"),
    ("the quick brown fox jumps over the lazy dog", "the quick brown fox leaps over a lazy cat"),
    ("I really don't know what you mean", "I don't know what you mean at all"),
    ("hello world", "well hello world"),
])
def test_a_word_diff_finds_zyphras_regions(original, target):
    words = timed(original)
    duration = words[-1]["end"] + 0.4
    total = math.ceil(duration * 15)
    ours = ed.edit_words(words, original, duration)
    theirs = [AlignedWord(w["word"], w["start"], w["end"], None, tm_tokens(w["word"])) for w in words]
    assert [w.tokens for w in ours] == [w.tokens for w in theirs]
    assert ed.target_tokens(target)[0] == tm_tokens(target)
    assert ed.diff_spans(ours, ed.target_tokens(target)[0], total_frames=total, frame_rate=15.0) == diff_spans(
        theirs, tm_tokens(target), total_frames=total)


def test_a_diff_with_nothing_to_change_or_too_many_regions_is_refused():
    original = "one two three four five six seven eight nine ten eleven twelve"
    words = ed.edit_words(timed(original), original, 20.0)
    with pytest.raises(ValueError, match="nothing to edit"):
        ed.diff_spans(words, ed.tokens(original), total_frames=300, frame_rate=15.0)
    with pytest.raises(ValueError, match="at most 3"):
        ed.diff_spans(words, ed.tokens("one TWO three four FIVE six seven EIGHT nine ten ELEVEN twelve".replace(
            "TWO", "deux").replace("FIVE", "cinq").replace("EIGHT", "huit").replace("ELEVEN", "onze")),
            total_frames=300, frame_rate=15.0)


def test_words_that_do_not_spell_the_original_or_overlap_are_refused():
    words = timed("hello there world")
    with pytest.raises(ValueError, match="do not spell"):
        ed.edit_words(words, "hello their world", 5.0)
    words[1]["start"] = words[0]["end"] - 0.1
    with pytest.raises(ValueError, match="before the previous word ends"):
        ed.edit_words(words, "hello there world", 5.0)


def test_a_long_clips_windows_are_zyphras_word_snapped_windows():
    original = " ".join(f"word{i}" for i in range(60))
    target = original.replace("word10 word11", "changed text here").replace("word50", "another")
    words = timed(original)
    duration = words[-1]["end"] + 0.3
    total = math.ceil(duration * 15)
    ours = ed.edit_words(words, original, duration)
    theirs = [AlignedWord(w["word"], w["start"], w["end"], None, tm_tokens(w["word"])) for w in words]
    spans = diff_spans(theirs, tm_tokens(target), total_frames=total)
    got = ed.plan_windows(spans, ours, target, total_frames=total, frame_rate=15.0, context_seconds=4.0)
    want = plan_edit_windows(spans, theirs, target.split(), [tm_tokens(w) for w in target.split()],
                             total_frames=total, context_seconds=4.0, target_text=target)
    assert [(w.start, w.end, w.regions, w.text) for w in got] == want
    assert len(got) == 2  # the two regions are far apart: two windows


def test_each_fills_expected_length_is_zyphras_expected_fill_seconds():
    original = "please call stella and ask her to bring these things"
    target = "please phone stella and ask her to bring those six things from the store"
    words = timed(original)
    duration = words[-1]["end"] + 0.5
    total = math.ceil(duration * 15)
    ours = ed.edit_words(words, original, duration)
    theirs = [AlignedWord(w["word"], w["start"], w["end"], None, tm_tokens(w["word"])) for w in words]
    spans = diff_spans(theirs, tm_tokens(target), total_frames=total)
    assert ed.expected_seconds(spans, ours, target, 15.0) == expected_fill_seconds(
        spans, theirs, target.split(), [tm_tokens(w) for w in target.split()])


def test_a_pronunciation_group_is_one_target_token():
    assert ed.target_tokens("say \ue000ʃiːz\ue001 now") == [["SAY", "\ue000ʃiːz\ue001", "NOW"], ["SAY"],
                                                            ["\ue000ʃiːz\ue001"], ["NOW"]]


def test_picked_words_and_their_replacements_make_the_target_text():
    words = [{"word": w} for w in "the quick brown fox jumps".split()]
    assert ed.replace_words(words, [(1, 2), (4, 4)], ["slow red", "sleeps"]) == "the slow red fox sleeps"
    assert ed.replace_words(words, [(0, 0)], [""]) == "quick brown fox jumps"  # an empty replacement deletes
    with pytest.raises(ValueError, match="ascend"):
        ed.replace_words(words, [(2, 3), (3, 4)], ["a", "b"])


def test_regions_must_ascend_inside_the_clip():
    with pytest.raises(ValueError, match="ascend"):
        ed.validate_spans([(5, 3), (6, 2)], 20)
    with pytest.raises(ValueError, match="one to 3"):
        ed.validate_spans([(0, 1), (2, 1), (4, 1), (6, 1)], 20)
