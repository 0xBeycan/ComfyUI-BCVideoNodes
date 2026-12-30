"""pipelines/speech_router.py: every line spoken once, whole, by the voice its rule names, with the
voice's seed plus its line_id and the voice's language when it has one; resampled to the master rate
by core's resampler (libs/audio.resample) and laid end to end with the script's pauses as zeros; each
line's start_s and end_s sample-exact at the master rate. A recording engine stands in for the TTS
engines, and two real engines run on tiny random-weight models (tests/qwen3_tts_fakes.py, tests/voxcpm2_fakes.py)."""
import typing

import pytest
import torch

import qwen3_tts_fakes
import tts_fakes
import voxcpm2_fakes
from tts_fakes import tts


class Recorder:
    """A TTS engine that speaks a ramp of `len(text) * 100` samples at its voice's rate, in any
    language but "xx"."""
    calls = []

    def language(self, voice, lang):
        if lang == "xx":
            raise ValueError("cannot speak 'xx'")
        return lang

    def speak(self, voice, text, lang, style, seed):
        Recorder.calls.append((voice["model"], text, lang, style, seed))
        n = len(text) * 100
        return torch.linspace(0.1, 0.9, n), voice["params"]["rate"]


@pytest.fixture
def recorder(monkeypatch):
    Recorder.calls = []
    monkeypatch.setitem(tts.registry._entries["tts_engine"], "recorder", tts.registry.Entry(Recorder))
    return Recorder


def voice(name, rate, seed=100, lang=""):
    return {"engine": "recorder", "model": name, "load": {}, "lang": lang, "params": {"rate": rate}, "seed": seed,
            "prompt": None}


SCRIPT = "[A|zh-TW|calm] 你好嗎 [pause:0.5]\n[B|pt-BR] Olá amigo\n[A|en] Hi\n[pause:0.25]"


def test_lines_are_spoken_by_their_voice_and_laid_end_to_end(recorder):
    script = tts.parse_script(SCRIPT, pause_s=0.3)
    voices = {1: voice("one", 24000), 2: voice("two", 48000, seed=7, lang="pt")}
    speech = tts.speak(script, voices, "A|* = 1\nB|* = 2", 48000)
    assert recorder.calls == [("one", "你好嗎", "zh-TW", "calm", 100), ("two", "Olá amigo", "pt", "", 8),
                              ("one", "Hi", "en", "", 102)]
    rate = 48000
    expected, at, lines = [], 0, []
    for (model, text, *_), line in zip(recorder.calls, script["lines"]):
        source = voices[1 if model == "one" else 2]["params"]["rate"]
        piece = tts.resample(tts.audio_dict(torch.linspace(0.1, 0.9, len(text) * 100)[None, None], source),
                             rate)["waveform"][0, 0]
        expected.append((at, piece))
        lines.append((at / rate, (at + piece.numel()) / rate))
        at += piece.numel() + round(line["pause_after_s"] * rate)
    waveform = speech["audio"]["waveform"]
    assert speech["audio"]["sample_rate"] == rate and waveform.shape == (1, 1, at) and waveform.dtype == torch.float32
    filled = torch.zeros(at, dtype=torch.bool)
    for start, piece in expected:
        assert torch.equal(waveform[0, 0, start:start + piece.numel()], piece)
        filled[start:start + piece.numel()] = True
    assert torch.count_nonzero(waveform[0, 0][~filled]) == 0  # the pauses are digital silence
    assert [(l["start_s"], l["end_s"]) for l in speech["lines"]] == lines
    assert [l["lang"] for l in speech["lines"]] == ["zh-TW", "pt", "en"]  # the language each line was spoken in
    # the pauses: 0.5 s after line 0, the default 0.3 s after line 1, the trailing marker's 0.25 s
    assert speech["lines"][1]["start_s"] - speech["lines"][0]["end_s"] == pytest.approx(0.5)
    assert speech["lines"][2]["start_s"] - speech["lines"][1]["end_s"] == pytest.approx(0.3)
    assert at / rate - speech["lines"][2]["end_s"] == pytest.approx(0.25)


def test_the_speech_has_the_contract_keys(recorder):
    speech = tts.speak(tts.parse_script("[A] one"), {1: voice("one", 16000)}, "*|* = 1", 16000)
    assert list(speech) == list(typing.get_type_hints(tts.Speech))
    assert list(speech["lines"][0]) == list(typing.get_type_hints(tts.SpeechLine))
    # no resampling at the master rate: the line itself
    assert torch.equal(speech["audio"]["waveform"][0, 0], torch.linspace(0.1, 0.9, 300))


def test_a_line_routed_to_an_empty_slot_raises_before_anything_is_spoken(recorder):
    with pytest.raises(ValueError, match=r"Line 1 \(B\|pt-BR\) goes to voice_2"):
        tts.speak(tts.parse_script(SCRIPT), {1: voice("one", 24000)}, "A|* = 1\nB|* = 2", 48000)
    assert recorder.calls == []


def test_a_language_a_voice_cannot_speak_raises_before_anything_is_spoken(recorder):
    script = tts.parse_script("[A|en] one\n[A|xx] two")
    with pytest.raises(ValueError, match=r"Line 1 \(A\|xx\), voice_1: cannot speak 'xx'"):
        tts.speak(script, {1: voice("one", 24000)}, "*|* = 1", 48000)
    assert recorder.calls == []
    # the voice's own language is the one checked
    tts.speak(script, {1: voice("one", 24000, lang="en")}, "*|* = 1", 48000)
    assert [call[2] for call in recorder.calls] == ["en", "en"]


def test_a_bad_routing_table_raises(recorder):
    with pytest.raises(ValueError, match="1 to 4"):
        tts.plan(tts.parse_script(SCRIPT), {1: voice("one", 24000)}, "*|* = 5")
    assert tts.SLOTS == 4


@pytest.fixture
def inference():
    """ComfyUI runs a node under inference mode (execution.py), the engines within it."""
    with torch.inference_mode():
        yield


def test_two_real_engines_on_tiny_models(monkeypatch, tmp_path, inference):
    tts_fakes.install(monkeypatch, tmp_path)
    qwen3_tts_fakes.place("1.7B-Base")
    voxcpm2_fakes.place()
    spoken = tts_fakes.record_speech(monkeypatch, tts.qwen3.Qwen3TTSEngine, tts.voxcpm2.VoxCPM2Engine)
    qwen = tts_fakes.voice("qwen3_tts_clone", tts_fakes.reference(seconds=1.0), x_vector_only=True, seed=5)
    vox = tts_fakes.voice("voxcpm2_clone", tts_fakes.reference(seconds=0.05), control="a calm voice", seed=9)
    script = tts.parse_script("[B|pt-BR] Olá.\n[A|zh-TW] 你好。", pause_s=0.2)
    speech = tts.speak(script, {1: qwen, 2: vox}, "B|* = 1\n*|* = 2", 48000)
    assert [(c.engine, c.text, c.lang, c.seed, c.rate) for c in spoken] == [
        ("qwen3_tts", "Olá.", "pt-BR", 5, 24000), ("voxcpm2", "你好。", "zh-TW", 10, 48000)]
    first = tts.resample(tts.audio_dict(spoken[0].samples[None, None], 24000), 48000)["waveform"][0, 0]
    assert speech["lines"][0]["end_s"] == len(first) / 48000
    assert speech["lines"][1]["start_s"] == (len(first) + round(0.2 * 48000)) / 48000
    # VoxCPM2 speaks at 48 kHz: its line is not resampled
    waveform = speech["audio"]["waveform"][0, 0]
    assert torch.equal(waveform[:len(first)], first) and torch.equal(waveform[-len(spoken[1].samples):], spoken[1].samples)
    assert len(waveform) == len(first) + 9600 + len(spoken[1].samples)


def test_a_real_engine_refuses_a_language_before_anything_is_spoken(monkeypatch, tmp_path, inference):
    tts_fakes.install(monkeypatch, tmp_path)
    qwen3_tts_fakes.place("1.7B-CustomVoice")
    spoken = tts_fakes.record_speech(monkeypatch, tts.qwen3.Qwen3TTSEngine)
    qwen = tts_fakes.voice("qwen3_tts_custom_voice", speaker=tts_fakes.speaker("Serena"))
    script = tts.parse_script("[A|zh-TW] 你好。\n[B|tr] Merhaba.")
    with pytest.raises(ValueError, match=r"Line 1 \(B\|tr\), voice_1: Qwen3-TTS does not speak 'tr'"):
        tts.speak(script, {1: qwen}, "*|* = 1", 48000)
    assert spoken == []
