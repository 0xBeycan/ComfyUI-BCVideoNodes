"""The words of an edit's original that FuseAlign times (models/zonos3/edit.py text_units, align_tokens,
aligned_words) against Zyphra's own code copied below (Zyphra/ZONOS3-Mini 9d9dfaa, MIT: model/src/zonos3/tts/
align_text.py text_units / align_tokens / split_cjk, tts/textmatch.py normalize / tokens, tts/edit_align.py
aligned_words): the same tokens for spaced and unspaced texts, punctuation attached, and the same words as the edit
reads them. ICU's word break (pyicu, an optional install the tests do without) is stood in for by one fixed cut of a
Han / kana run, given to both.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_align.py
"""
import re
import sys
import unicodedata
from dataclasses import dataclass

import pytest

from names import Names, refs, seams

ed = Names("zonos3_align", {
    **refs("models.zonos3.edit", "text_units", "align_tokens", "aligned_words", "tokens", "ICU_INSTALL"),
    **seams("models.zonos3.edit", "_cjk_words"),
})


def cjk_words(run):
    """The stand-in for ICU's word break: a run cut into words of two characters, a lone "・" no word."""
    words, start = [], 0
    for end in range(1, len(run) + 1):
        if run[end - 1] == "・":
            start = end
        elif end - start == 2 or end == len(run):
            words.append((start, end))
            start = end
    return words


# --- Zyphra's model/src/zonos3/tts/align_text.py (cjk_words stood in for), textmatch.py, edit_align.py ---

UNSPACED = {"ja", "zh", "yue"}
_CJK_RUN = re.compile("[\u3005\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f]+")
_TOKEN = re.compile(r"\S+")


def _wordy(ch):
    return unicodedata.category(ch)[0] in "LN" or ch == "'"


def split_cjk(word):
    out, pos = [], 0
    for m in _CJK_RUN.finditer(word):
        if m.start() > pos:
            out.append(word[pos: m.start()])
        out += [m.group()[a:b] for a, b in cjk_words(m.group())]
        pos = m.end()
    if pos < len(word):
        out.append(word[pos:])
    return out


def text_units(text, lang):
    spans = []
    lead = None

    def attach(start, end):
        nonlocal lead
        if spans:
            spans[-1][1] = end
        elif lead is None:
            lead = start

    if lang in UNSPACED:
        in_run = set()
        starts = set()
        inside = set()
        for m in _CJK_RUN.finditer(text):
            in_run.update(range(m.start(), m.end()))
            for a, b in cjk_words(m.group()):
                starts.add(m.start() + a)
                inside.update(range(m.start() + a, m.start() + b))
        run_end = -1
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
        for m in _TOKEN.finditer(text):
            if any(_wordy(c) for c in m.group()):
                spans.append([m.start(), m.end()])
            else:
                attach(m.start(), m.end())
    if spans and lead is not None:
        spans[0][0] = lead
    return [{"text": text[a:b], "start": a, "end": b} for a, b in spans]


def align_tokens(text, lang):
    if lang in UNSPACED:
        return [token for token in ("".join(u["text"].split()) for u in text_units(text, lang)) if token]
    return text.split()


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201b": "'", "\u02bc": "'"})
_KEEP = re.compile(r"[^\w']+")


def normalize(text):
    return _KEEP.sub(" ", text.translate(_QUOTES).replace("_", " ").upper()).strip()


def tokens(text):
    return [token for word in normalize(text).split() for token in split_cjk(word)]


@dataclass
class AlignedWord:
    word: str
    start: float
    end: float
    confidence: float | None
    tokens: list


def aligned_words(words, word_tokens):
    if len(words) != len(word_tokens):
        raise ValueError("One token list is needed per aligned word.")
    out = [AlignedWord(w["word"], float(w["start"]), float(w["end"]), float(w["presence"]), list(tokens))
           for w, tokens in zip(words, word_tokens) if tokens]
    for previous, word in zip(out, out[1:]):
        if word.start < previous.end:
            previous.end = word.start = (previous.end + word.start) / 2
    return out


# --- the tests ---

TEXTS = [("en", "  Hello, world! It's -- a test…  "), ("tr", "Merhaba, güzel dünya; nasılsın?"),
         ("de", "„Guten Tag“ — sagte er."), ("ja", "東京タワーは高い。Tokyo 2026年、行こう！"),
         ("zh", "「我们今天去公园」，好吗？ ok"), ("zh-TW", "我們・今天"), ("ja", "、先頭の句読点")]


@pytest.fixture
def icu(monkeypatch):
    monkeypatch.setattr(ed, "_cjk_words", cjk_words)


@pytest.mark.parametrize("lang, text", TEXTS)
def test_the_aligned_tokens_are_zyphras(icu, lang, text):
    code = lang.split("-")[0]
    assert ed.text_units(text, code in UNSPACED) == text_units(text, code)
    assert ed.align_tokens(text, lang) == align_tokens(text, code)


def test_tokens_keep_their_punctuation_and_cut_unspaced_runs(icu):
    assert ed.align_tokens("Hello, world! -- yes", "en") == ["Hello,", "world!", "--", "yes"]
    assert ed.align_tokens("東京タワーは高い。Tokyo 2026", "ja") == ["東京", "タワ", "ーは", "高い。", "Tokyo", "2026"]
    assert ed.align_tokens("我們・今天", "zh-TW") == ["我們・", "今天"]


def test_unspaced_text_needs_icu(monkeypatch):
    monkeypatch.setitem(sys.modules, "icu", None)  # pyicu not installed
    with pytest.raises(ImportError, match=re.escape(ed.ICU_INSTALL)):
        ed.align_tokens("東京タワー", "ja")
    assert ed.align_tokens("plain words", "ja") == ["plain", "words"]


def test_fusealigns_words_as_the_edit_reads_them(icu):
    words = [{"word": "Hello,", "start": 0.10, "end": 0.42, "presence": 0.9, "placed": True},
             {"word": "—", "start": 0.42, "end": 0.42, "presence": 0.0, "placed": False},
             {"word": "world", "start": 0.40, "end": 0.80, "presence": 0.05, "placed": False},
             {"word": "東京タワー", "start": 0.85, "end": 1.20, "presence": 0.7, "placed": True},
             {"word": "it's", "start": 1.10, "end": 1.30, "presence": 0.8, "placed": True}]
    want = aligned_words(words, [tokens(w["word"]) for w in words])
    got = ed.aligned_words(words)
    assert got == [{"word": w.word, "start": w.start, "end": w.end} for w in want]
    # the dash has no edit token; each overlap split at its midpoint
    assert got == [{"word": "Hello,", "start": 0.10, "end": pytest.approx(0.41)},
                   {"word": "world", "start": pytest.approx(0.41), "end": 0.80},
                   {"word": "東京タワー", "start": 0.85, "end": pytest.approx(1.15)},
                   {"word": "it's", "start": pytest.approx(1.15), "end": 1.30}]
