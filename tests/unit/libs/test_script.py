"""libs/script.py: the script format (tags, defaults, pauses, the errors that keep a line whole), the
routing table and the rule a line is routed by, the language codes' primary subtag, and the
TypedDicts the parse output is annotated with. Standard library only."""
import typing

import pytest

from tts_fakes import tts


def parse(text, **kwargs):
    return tts.parse_script(text, **kwargs)["lines"]


def test_a_tagged_script():
    lines = parse("[A|zh-TW|calm] 你好。\n[B|pt-BR] Olá, tudo bem?\n\n[A] Hello again.", default_lang="en")
    assert lines == [
        {"line_id": 0, "speaker": "A", "lang": "zh-TW", "style": "calm", "text": "你好。", "pause_after_s": 0.4},
        {"line_id": 1, "speaker": "B", "lang": "pt-BR", "style": "", "text": "Olá, tudo bem?", "pause_after_s": 0.4},
        {"line_id": 2, "speaker": "A", "lang": "en", "style": "", "text": "Hello again.", "pause_after_s": 0.0},
    ]


def test_empty_fields_and_untagged_lines_take_the_defaults():
    lines = parse("[|zh-TW|] one\ntwo\n[B||happy] three", default_speaker="S", default_lang="tr",
                  default_style="soft", pause_s=0.25)
    assert [(l["speaker"], l["lang"], l["style"], l["text"]) for l in lines] == [
        ("S", "zh-TW", "soft", "one"), ("S", "tr", "soft", "two"), ("B", "tr", "happy", "three")]
    assert [l["pause_after_s"] for l in lines] == [0.25, 0.25, 0.0]


def test_pause_markers_set_the_silence_after_the_line_before_them():
    lines = parse("[A] one [pause:1.5]\n[A] two\n[pause:0.3]\n[pause:0.2]\n[A] three\n[A] four\n[pause:2]")
    assert [l["pause_after_s"] for l in lines] == [1.5, 0.5, 0.4, 2.0]
    assert lines[0]["text"] == "one"
    # a zero pause joins two lines with no silence; markers on one line add up
    assert [l["pause_after_s"] for l in parse("a [pause:0]\nb [pause:0.1][pause:0.2]\nc")] == [0.0, pytest.approx(0.3), 0.0]


def test_bracketed_readings_inside_the_text_are_text():
    assert parse("[A|zh-TW] 今天天氣真好[:ㄏㄠ3]")[0]["text"] == "今天天氣真好[:ㄏㄠ3]"


@pytest.mark.parametrize("text, match", [
    ("[A] one [pause:0.5] two", "split it"),
    ("[pause:0.5]\n[A] one", "before the first line"),
    # a leading marker is not a speaker tag: the pause and the line's own tag would both be lost
    ("[A|en] Hi.\n[pause:0.5] Then this.", "starts a spoken line"),
    ("[A|en] Hi.\n[pause:0.5][B|pt-BR] Ola.", "starts a spoken line"),
    ("[A] one\n[pause:-1]", "seconds 0 or more"),
    ("[A] one [pause:x]", "seconds 0 or more"),
    ("[A|en|calm|extra] one", r"\[speaker\|lang\|style\]"),
    ("[A|en]   ", "no text"),
    ("\n  \n", "no line"),
])
def test_what_raises(text, match):
    with pytest.raises(ValueError, match=match):
        parse(text)


def test_a_line_needs_a_speaker_and_a_language():
    with pytest.raises(ValueError, match="no speaker or language"):
        parse("one", default_lang="")


def test_the_parse_output_has_the_contract_keys():
    line = parse("[A] one")[0]
    assert list(line) == list(typing.get_type_hints(tts.ScriptLine))
    assert list(tts.parse_script("[A] one")) == list(typing.get_type_hints(tts.Script))


# --- the routing table ---------------------------------------------------------------------------------

def test_routes_parse():
    assert tts.parse_routes(" A|zh-TW = 1 \n\nA|* = 2\n*|tr=3\n*|* = 4") == [
        tts.Route("A", "zh-TW", 1), tts.Route("A", "*", 2), tts.Route("*", "tr", 3), tts.Route("*", "*", 4)]


@pytest.mark.parametrize("text, match", [
    ("A = 1", "speaker|lang = slot"),
    ("A|en 1", "speaker|lang = slot"),
    ("|en = 1", "speaker|lang = slot"),
    ("A|en = 5", "1 to 4"),
    ("A|en = one", "1 to 4"),
    ("A|en = 1\nA|en = 2", "twice"),
    ("  ", "empty"),
])
def test_bad_routes_raise(text, match):
    with pytest.raises(ValueError, match=match):
        tts.parse_routes(text)


def test_the_most_specific_rule_wins():
    rules = tts.parse_routes("*|* = 4\n*|tr = 3\nA|* = 2\nA|zh-TW = 1")
    line = lambda speaker, lang: {"line_id": 0, "speaker": speaker, "lang": lang}
    assert tts.route(line("A", "zh-TW"), rules) == 1
    assert tts.route(line("A", "tr"), rules) == 2  # speaker beats language
    assert tts.route(line("B", "tr"), rules) == 3
    assert tts.route(line("B", "en"), rules) == 4


def test_an_unrouted_line_raises():
    with pytest.raises(ValueError, match=r"line 0 \(B\|en\)"):
        tts.route({"line_id": 0, "speaker": "B", "lang": "en"}, tts.parse_routes("A|* = 1"))


@pytest.mark.parametrize("code, primary", [("zh-TW", "zh"), ("pt-BR", "pt"), ("pt_br", "pt"), ("TR", "tr"),
                                           ("en", "en")])
def test_primary_language(code, primary):
    assert tts.primary_language(code) == primary


def test_the_voice_type():
    assert tts.VOICE_TYPE == "BCV_TTS_VOICE"
    assert list(typing.get_type_hints(tts.TtsVoice)) == ["engine", "model", "load", "lang", "params", "seed", "prompt",
                                                          "source", "loras"]
    assert tts.TtsVoice.__optional_keys__ == {"source", "loras"}


def test_join_style():
    assert tts.join_style(" a warm voice ", "", None, "excited") == "a warm voice, excited"
    assert tts.join_style("", "  ") == ""
