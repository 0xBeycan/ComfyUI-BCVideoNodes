"""libs/error_rate.py: the Levenshtein distance, the normalisation both texts get, CER and WER counts,
against values worked out by hand."""
import pytest

from audio_fakes import audio


@pytest.mark.parametrize("reference, hypothesis, distance", [
    ("kitten", "sitting", 3),  # k->s, e->i, +g
    ("flaw", "lawn", 2),  # -f, +n
    ("", "abc", 3),
    ("abc", "", 3),
    ("abc", "abc", 0),
    ("abc", "acb", 2),  # no transposition: two substitutions
    ("gumbo", "gambol", 2),  # u->a, +l
])
def test_edit_distance_by_hand(reference, hypothesis, distance):
    assert audio.edit_distance(list(reference), list(hypothesis)) == distance
    assert audio.edit_distance(list(hypothesis), list(reference)) == distance


def test_edit_distance_over_words():
    # the cat sat -> the bat sat down: one substitution, one insertion
    assert audio.edit_distance(["the", "cat", "sat"], ["the", "bat", "sat", "down"]) == 2


@pytest.mark.parametrize("text, normalized", [
    ("Hello, World!", "hello world"),
    ("  many   spaces\tand\nlines ", "many spaces and lines"),
    ("ＡＢＣ　１２３", "abc 123"),  # full-width forms (NFKC)
    ("İstanbul'a GİDİYORUM", "istanbul a gidiyorum"),  # the Turkish capital İ reads i
    ("Olá, tudo bem?", "olá tudo bem"),
    ("你好，世界。", "你好 世界"),
    ("50% off — $3", "50 off 3"),  # symbols and dashes are spaces
    ("two 2", "two 2"),  # numbers are not spelled out
])
def test_normalize(text, normalized):
    assert audio.normalize(text) == normalized


def test_units():
    assert audio.characters("你好，世界。") == ["你", "好", "世", "界"]
    assert audio.characters("The cat.") == list("thecat")
    assert audio.words("The cat, sat.") == ["the", "cat", "sat"]


def test_counts_of_a_spaced_language():
    # chars: thecatsat (9) -> thebatsatdown: c->b, +d +o +w +n = 5; words: cat->bat, +down = 2 of 3
    assert audio.counts("The cat sat.", "the bat sat down", "en") == {"char_edits": 5, "chars": 9, "word_edits": 2, "words": 3}


def test_counts_of_chinese_have_no_words():
    # 你好世界 -> 你好世間: one substitution of 4; no WER for a language written without spaces
    assert audio.counts("你好，世界。", "你好世間", "zh-TW") == {"char_edits": 1, "chars": 4, "word_edits": None, "words": None}


def test_punctuation_and_case_are_not_errors():
    assert audio.counts("Olá, tudo bem?", "olá tudo bem", "pt-BR") == {"char_edits": 0, "chars": 10, "word_edits": 0, "words": 3}


@pytest.mark.parametrize("lang, spaced", [
    ("zh-TW", False), ("zh", False), ("yue", False), ("ja", False), ("th", False),
    ("pt-BR", True), ("tr", True), ("en", True), ("ko", True), ("", True),
])
def test_uses_word_spaces(lang, spaced):
    assert audio.uses_word_spaces(lang) is spaced


def test_rate():
    assert audio.rate(5, 9) == 5 / 9
    assert audio.rate(12, 4) == 3.0  # insertions can pass 100%
    assert audio.rate(0, 4) == 0.0
    assert audio.rate(None, 3) is None and audio.rate(1, 0) is None and audio.rate(1, None) is None
