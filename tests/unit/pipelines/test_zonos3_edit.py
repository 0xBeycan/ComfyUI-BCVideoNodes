"""pipelines/zonos3_edit.py: ZONOS3-Mini Speech Edit around its engine (a scripted stand-in, tests/zonos3_edit_fakes.py):
the view's edits and target_text's rows read and checked; the words from Speech QA's metrics, FuseAlign (a line's text
in a language ZONOS3-Mini speaks, in its edit language) or the ASR (the other lines), once per speech; what the engine
is asked for each line (its clip, words from the line's start, target text, language, seed, Zyphra's settings); the
takes kept, so another take or another line runs the engine only for what changed; the
timeline rebuilt with each line at its chosen take and its new text; the view's payload."""
import json

import pytest
import torch

import zonos3_edit_fakes as fakes
from zonos3_edit_fakes import edit


def edits(*entries):
    return json.dumps({"version": 1, "lines": list(entries)})


def words_entry(line_id=0, picks=((1, 1, "blue"),), take=1):
    heard = " ".join(w for w, _, _ in fakes.WORDS[line_id])
    return {"line_id": line_id, "words": [list(p) for p in picks], "heard": heard, "take": take}


@pytest.fixture
def calls(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    return fakes.install(monkeypatch)


def test_the_view_requests():
    lines = fakes.speech()["lines"]
    requests = edit.view_requests(edits(words_entry(0, ((1, 1, "blue"), (4, 4, ""))),
                                        {"line_id": 2, "spans": [[0.1, 0.5]], "text": " merhaba güzel dünya ",
                                         "take": 2}), lines)
    assert requests == {0: {"picks": [[1, 1], [4, 4]], "replacements": ["blue", ""], "heard": "the red car is fast",
                            "take": 1},
                        2: {"spans": [[0.1, 0.5]], "text": "merhaba güzel dünya", "take": 2}}
    assert edit.view_requests("", lines) == {} and edit.view_requests("  ", lines) == {}


@pytest.mark.parametrize("text, message", [
    ("{not json", "not the speech view's"),
    (json.dumps({"version": 2, "lines": []}), "not the speech view's"),
    (edits({"line_id": 7, "spans": [[0, 1]], "text": "x"}), "line 7, which the speech does not have"),
    (edits(words_entry(0), words_entry(0)), "names line 0 twice"),
    (edits({**words_entry(0), "spans": [[0, 1]]}), "by its words or by time spans, one of the two"),
    (edits({"line_id": 1, "take": "2"}), "take must be 1 or more"),
    (edits({**words_entry(0), "take": 0}), "take must be 1 or more"),
    (edits(words_entry(0, ((0, 0, "a"), (1, 1, "b"), (2, 2, "c"), (3, 3, "d")))), "one to 3 ranges"),
    (edits({"line_id": 1, "spans": [[0.1, 0.3]], "text": " "}), "the line's whole new text")])
def test_a_wrong_edit_raises(text, message):
    with pytest.raises(ValueError, match=message):
        edit.view_requests(text, fakes.speech()["lines"])


def test_target_text_rows():
    lines = fakes.speech()["lines"]
    assert edit.text_requests("1: it snows today\n\n", lines) == {1: {"text": "it snows today", "take": 1}}
    with pytest.raises(ValueError, match="target_text names line 5"):
        edit.text_requests("5: nothing", lines)
    with pytest.raises(ValueError, match="`line_id: the line's whole new text`"):
        edit.text_requests("it snows", lines)


def test_words_from_the_lines_start_inside_it():
    words = [{"word": "a", "start_s": 1.0, "end_s": 1.2}, {"word": "b", "start_s": 1.15, "end_s": 1.15},
             {"word": "c", "start_s": 1.9, "end_s": 2.6}]
    assert edit.clip_words(words, 0.9, 1.5) == [
        {"word": "a", "start": pytest.approx(0.1), "end": pytest.approx(0.3)},
        # overlapping the word before it and zero-long: moved to its end, a millisecond long
        {"word": "b", "start": pytest.approx(0.3), "end": pytest.approx(0.301)},
        {"word": "c", "start": pytest.approx(1.0), "end": pytest.approx(1.5)}]


def test_without_edits_the_speech_passes_with_its_words(calls):
    speech = fakes.speech()
    kept = edit.LastResult()
    out, payload = edit.edit(speech, fakes.config(), kept=kept)
    # every line has a text in a language ZONOS3-Mini speaks: FuseAlign times them, each in its own language
    assert out is speech and calls.edits == [] and calls.aligned == [([0, 1, 2], ["en", "en", "tr"])]
    # without a voice, FuseAlign runs in the Options' default precision
    assert calls.asr == [] and calls.precisions == ["INT8 ConvRot"]
    assert payload["output"] is payload["original"] and payload["takes"] == [] and payload["lines"] == []
    assert payload["original"]["lines"] == speech["lines"] and payload["original"]["sample_rate"] == fakes.RATE
    assert payload["words"] == {str(i): w for i, w in fakes.heard().items()}
    # the words are timed once per speech
    edit.edit(speech, fakes.config(), kept=kept)
    assert len(calls.aligned) == 1
    edit.edit(fakes.speech(), fakes.config(), kept=kept)
    assert len(calls.aligned) == 2


def test_lines_without_a_text_or_outside_zonos3s_languages_are_heard_by_the_asr(calls):
    speech = fakes.speech()
    speech["lines"][1] = {**speech["lines"][1], "text": " "}  # Speech Segments' lines carry no text
    speech["lines"][2] = {**speech["lines"][2], "lang": "fa"}  # Persian: ZONOS3-Mini does not speak it
    _, payload = edit.edit(speech, fakes.config())
    assert calls.aligned == [([0], ["en"])] and calls.asr == [[1, 2]]
    assert payload["words"] == {str(i): w for i, w in fakes.heard().items()}


def test_the_voices_language_decides_and_its_change_times_the_words_again(calls):
    voice = edit.registry.get("tts_engine", "zonos3").implementation().edit_voice({
        "temperature": 0.5, "top_k": 10, "top_p": 0.9, "repetition_penalty": 1.5, "precision": "BF16"})
    speech, kept = fakes.speech(), edit.LastResult()
    voice["lang"] = "de"
    edit.edit(speech, fakes.config(), voice=voice, kept=kept)
    voice = {**voice, "lang": "fa"}  # no line in a language ZONOS3-Mini speaks: all heard
    edit.edit(speech, fakes.config(), voice=voice, kept=kept)
    assert calls.aligned == [([0, 1, 2], ["de", "de", "de"])] and calls.asr == [[0, 1, 2]]


def test_speech_qas_metrics_are_the_words(calls):
    _, payload = edit.edit(fakes.speech(), fakes.config(), words=fakes.metrics((1,)))
    assert calls.asr == [] and calls.aligned == [] and payload["words"] == {"1": fakes.heard((1,))[1]}
    with pytest.raises(ValueError, match="run Speech QA with word_timestamps on"):
        edit.metrics_words(json.dumps({"lines": [{"line_id": 0, "word_times": None}]}))
    with pytest.raises(ValueError, match="words takes Speech QA's metrics output"):
        edit.metrics_words("report text")


def test_picked_words_are_edited_and_the_timeline_rebuilt(calls):
    speech = fakes.speech()
    out, payload = edit.edit(speech, fakes.config(edits=edits(words_entry(0)), takes=2, seed=10))
    (call,) = calls.edits
    assert call.target == "the blue car is fast" and call.lang == "en" and call.seed == 10
    assert call.request["picks"] == [[1, 1]] and call.request["takes"] == 2
    assert [w["word"] for w in call.request["words"]] == ["the", "red", "car", "is", "fast"]
    assert call.request["words"][1]["start"] == pytest.approx(0.2) and call.request["words"][1]["end"] == pytest.approx(0.4)
    assert {k: call.request[k] for k in ("margin_seconds", "max_span_seconds", "context_seconds", "min_fill_ratio",
                                         "speaker_row")} == {"margin_seconds": 0.08, "max_span_seconds": 30.0,
                                                             "context_seconds": 4.0, "min_fill_ratio": 0.7,
                                                             "speaker_row": True}
    # the line as one clip: its span, the channels averaged, at the speech's rate
    assert call.audio["sample_rate"] == fakes.RATE and call.audio["waveform"].shape == (1, 1, fakes.RATE)
    assert torch.allclose(call.audio["waveform"], torch.full((1, 1, fakes.RATE), 0.1))
    # no voice: Zyphra's defaults
    assert call.voice["engine"] == "zonos3" and call.voice["params"]["temperature"] == 0.75
    # take 1 (1.2 s) replaces line 0, every later line moves 0.2 s, its text is the target
    rate = fakes.RATE
    assert out["audio"]["waveform"].shape == (1, 2, round(4.7 * rate))
    assert [(l["start_s"], l["end_s"]) for l in out["lines"]] == [
        (0.25, pytest.approx(1.45)), (pytest.approx(1.7), pytest.approx(2.7)), (pytest.approx(3.2), pytest.approx(4.2))]
    assert [l["text"] for l in out["lines"]] == ["the blue car is fast", "it rains today", "merhaba dünya"]
    wave = out["audio"]["waveform"]
    # take 1's samples (seed 10: 0.10), resampled from 44.1 kHz by core's resampler (a filter: within 1e-3)
    assert torch.allclose(wave[0, :, round(0.3 * rate):round(1.4 * rate)], torch.tensor(0.10), atol=1e-3)
    assert torch.equal(wave[0, :, round(1.75 * rate):round(2.65 * rate)], torch.full((2, round(0.9 * rate)), 0.2))
    # the payload: both takes, the regions in the original's, each take's and the output's seconds, the flags
    (line,) = payload["lines"]
    assert len(payload["takes"]) == 2 and line["line_id"] == 0 and line["take"] == 1
    assert line["output_regions"] == [[pytest.approx(0.35), pytest.approx(0.85)]]
    first, second = line["results"]
    assert first["regions"] == second["regions"] == [[pytest.approx(0.35), pytest.approx(0.65)]]
    assert first["edited"] == [[pytest.approx(0.35), pytest.approx(0.85)]]
    assert second["edited"] == [[pytest.approx(0.35), pytest.approx(1.05)]]
    assert (first["fill_seconds"], first["expected_seconds"], first["capped"]) == ([0.5], [0.3], [False])
    assert first["off"] == [True] and payload["output"]["lines"] == out["lines"]
    assert payload["takes"][1]["lines"][1]["start_s"] == pytest.approx(1.9)


def test_another_take_or_line_runs_only_what_changed(calls):
    speech, kept = fakes.speech(), edit.LastResult()
    edit.edit(speech, fakes.config(edits=edits(words_entry(0)), takes=3), kept=kept)
    out, payload = edit.edit(speech, fakes.config(edits=edits(words_entry(0, take=3)), takes=3), kept=kept)
    assert len(calls.edits) == 1
    assert out["lines"][0]["end_s"] == pytest.approx(0.25 + 1.6) and payload["lines"][0]["take"] == 3
    assert payload["lines"][0]["results"][2]["capped"] == [True]
    edit.edit(speech, fakes.config(edits=edits(words_entry(0, take=3), words_entry(1, ((2, 2, "tomorrow"),))),
                                   takes=3), kept=kept)
    assert [c.target for c in calls.edits] == ["the blue car is fast", "it rains tomorrow"]
    # a setting that decides the takes runs them again
    edit.edit(speech, fakes.config(edits=edits(words_entry(0)), takes=3, seed=1), kept=kept)
    assert len(calls.edits) == 3 and calls.edits[-1].seed == 1


def test_time_spans_and_target_text(calls):
    speech = fakes.speech()
    out, _ = edit.edit(speech, fakes.config(edits=edits({"line_id": 2, "spans": [[0.2, 0.6]],
                                                        "text": "merhaba güzel dünya"})))
    (call,) = calls.edits
    # line 2's language (Turkish) and no words heard on it
    assert (call.target, call.lang, call.seed, call.request["spans"], call.request["words"]) == (
        "merhaba güzel dünya", "tr", 2, [[0.2, 0.6]], None)
    assert out["lines"][2]["text"] == "merhaba güzel dünya"
    out, payload = edit.edit(speech, fakes.config(target_text="1: it snows today", takes=2,
                                                  edits=edits({"line_id": 1, "take": 2})))
    assert calls.edits[-1].target == "it snows today" and "picks" not in calls.edits[-1].request
    # the view's take alone picks the take of a line target_text edits
    assert payload["lines"][0]["take"] == 2 and out["lines"][1]["end_s"] == pytest.approx(1.5 + 1.4)
    assert calls.edits[-1].request["words"][0] == {"word": "it", "start": pytest.approx(0.05),
                                                   "end": pytest.approx(0.2)}


@pytest.mark.parametrize("changes, message", [
    ({"edits": edits(words_entry(1)), "target_text": "1: again"}, "edited on the view and in target_text"),
    ({"edits": edits(words_entry(0, take=2))}, "picks take 2, but the node makes 1"),
    ({"edits": edits({"line_id": 1, "take": 1})}, "pick a take but have no edit"),
    ({"target_text": "2: merhaba"}, "placed by a word diff, and no word of it was heard"),
    ({"edits": edits({**words_entry(0), "heard": "the red bus is fast"})}, "words changed since the edit was picked")])
def test_an_edit_that_cannot_run_raises(calls, changes, message):
    with pytest.raises(ValueError, match=message):
        edit.edit(fakes.speech(), fakes.config(**changes))
    assert calls.edits == []


def test_the_voice_is_a_zonos3_voice(calls):
    voice = edit.registry.get("tts_engine", "zonos3").implementation().edit_voice(
        {"temperature": 0.5, "top_k": 10, "top_p": 0.9, "repetition_penalty": 1.5, "min_p": 0.1, "precision": "BF16"})
    voice["lang"] = "de"
    edit.edit(fakes.speech(), fakes.config(edits=edits(words_entry(0))), voice=voice)
    assert calls.edits[0].voice is voice and calls.edits[0].lang == "de"
    with pytest.raises(ValueError, match="must be a ZONOS3-Mini voice .*not a qwen3_tts voice"):
        edit.edit(fakes.speech(), fakes.config(edits=edits(words_entry(0))), voice={"engine": "qwen3_tts"})


def test_the_timing_engine_times_the_lines_language():
    assert edit.timing_engine("en") == edit.DEFAULT_ENGINE == "qwen3-asr"  # the Qwen3 aligner times English
    assert edit.timing_engine("tr") == edit.timing_engine("ka") == "whisper-large-v3"
    assert edit.timing_engine("zh-TW") == "breeze-asr-25" and edit.timing_engine("") == "qwen3-asr"
