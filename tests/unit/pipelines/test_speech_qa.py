"""pipelines/speech_qa.py: Speech Segments on a fake Silero VAD (the lines on the audio's own sample grid, torch's
thread count kept, PyTorch's default float32 precision whatever another node left set), and Speech QA on fake ASR
engines (the engine per line language, each line's clip, the reference texts, CER and WER per line and overall, the
word times in the speech).
"""
import json
import math
import sys

import pytest

from audio_fakes import audio, fake_module, missing

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.audio")


def tone(seconds, rate, channels=1):
    t = torch.arange(round(seconds * rate), dtype=torch.float64) / rate
    wave = torch.stack([0.3 * torch.sin(2 * math.pi * (220 + 110 * c) * t) for c in range(channels)])
    return {"waveform": wave[None].float(), "sample_rate": rate}


def mono_16k(sound):
    return audio.resample(audio.mono(sound), 16000)["waveform"][0, 0]


# --- Speech Segments ---------------------------------------------------------------------------------------

class FakeSilero:
    """silero_vad: load_silero_vad sets torch to one thread as the real import does; get_speech_timestamps
    records its arguments and returns SEGMENTS (16 kHz sample indices)."""
    SEGMENTS = [{"start": 1600, "end": 8000}, {"start": 12345, "end": 16000}]

    def __init__(self):
        self.calls = []
        self.loads = 0

    def module(self):
        return fake_module("silero_vad", load_silero_vad=self.load_silero_vad, get_speech_timestamps=self.get_speech_timestamps)

    def load_silero_vad(self):
        self.loads += 1
        torch.set_num_threads(1)
        return torch.nn.Linear(4, 1, bias=False)

    def get_speech_timestamps(self, waveform, model, **kwargs):
        self.calls.append((waveform, model, kwargs))
        return [dict(segment) for segment in self.SEGMENTS]


@pytest.fixture
def silero(monkeypatch):
    fake = FakeSilero()
    monkeypatch.setitem(sys.modules, "silero_vad", fake.module())
    monkeypatch.setattr(audio.engines, "_loaded", {})
    threads = torch.get_num_threads()
    torch.set_num_threads(3)
    yield fake
    torch.set_num_threads(threads)


def segments_config(**values):
    return audio.SegmentsConfig(**values)


def test_the_lines_are_the_vad_segments_on_the_audios_sample_grid(silero):
    sound = tone(1.0, 44100, channels=2)
    speech = audio.speech_segments(sound, segments_config(speaker="A", lang="zh-TW — Chinese (Taiwan)"))
    assert speech["audio"] is sound
    # 1600 -> 4410, 8000 -> 22050, 12345 -> round(34025.906) = 34026, 16000 -> 44100 at 44.1 kHz
    assert speech["lines"] == [
        {"line_id": 0, "speaker": "A", "lang": "zh-TW", "text": "", "start_s": 4410 / 44100, "end_s": 22050 / 44100},
        {"line_id": 1, "speaker": "A", "lang": "zh-TW", "text": "", "start_s": 34026 / 44100, "end_s": 1.0},
    ]


def test_the_lang_choices_are_the_codes_the_engines_take():
    # Qwen3-ASR's languages as transformers' processor names them, plus auto's Taiwan Mandarin; detect carries none
    from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME

    assert audio.QWEN3_ASR_LANGUAGES == LANGUAGE_CODE_TO_NAME
    codes = list(audio.SEGMENT_LANGUAGES.values())
    assert codes == ["", "zh-TW", *LANGUAGE_CODE_TO_NAME]
    assert audio.SEGMENT_LANGUAGES[audio.DETECT] == ""
    assert [audio.engine_for(code, audio.AUTO) for code in ("zh-TW", "tr", "pt", "")] == [
        "breeze-asr-25", "whisper-large-v3", "qwen3-asr", "qwen3-asr"]


def test_an_unknown_lang_raises(silero):
    with pytest.raises(ValueError, match="unknown lang 'pt-BR'"):
        audio.speech_segments(tone(0.5, 16000), segments_config(lang="pt-BR"))


def test_silero_gets_the_16k_mono_copy_and_the_widgets(silero):
    sound = tone(1.0, 44100, channels=2)
    audio.speech_segments(sound, segments_config(threshold=0.6, min_silence_ms=400, min_speech_ms=120, speech_pad_ms=10))
    waveform, model, kwargs = silero.calls[0]
    assert waveform.dim() == 1 and torch.equal(waveform, mono_16k(sound))
    assert kwargs == {"threshold": 0.6, "sampling_rate": 16000, "min_speech_duration_ms": 120,
                      "min_silence_duration_ms": 400, "speech_pad_ms": 10}
    assert [kept.model for kept in audio.engines._loaded.values()] == [model]


def test_silero_runs_at_pytorchs_default_precision(silero, float32_precision, monkeypatch):
    """Another node's job left float32 math lowered (on a CPU with bfloat16 it moves Silero's speech probabilities):
    get_speech_timestamps runs at PyTorch's defaults; the node's setting is back after it."""
    seen = float32_precision.watch(monkeypatch, (silero, "get_speech_timestamps"))
    monkeypatch.setitem(sys.modules, "silero_vad", silero.module())
    theirs = float32_precision.lower()
    audio.speech_segments(tone(1.0, 16000), segments_config())
    assert len(seen) == 1 and float32_precision.at_defaults(seen[0][1])
    assert float32_precision.read() == theirs


def test_the_model_is_built_once_and_dropped_by_unload(silero):
    for _ in range(2):
        audio.speech_segments(tone(0.5, 16000), segments_config())
    assert silero.loads == 1
    assert audio.engines.unload() == {audio.VAD_MODEL_NAME: 16} and audio.engines.unload() == {}


def test_torchs_thread_count_is_kept(silero):
    audio.speech_segments(tone(0.5, 16000), segments_config())
    assert torch.get_num_threads() == 3


def test_the_real_import_side_effect_is_undone(monkeypatch, tmp_path):
    """silero_vad/model.py runs torch.set_num_threads(1) when silero_vad is imported."""
    package = tmp_path / "silero_vad"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import torch\ntorch.set_num_threads(1)\n"
        "def load_silero_vad():\n    return torch.nn.Linear(2, 1)\n"
        "def get_speech_timestamps(waveform, model, **kwargs):\n    return [{'start': 0, 'end': 16000}]\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "silero_vad", None)
    del sys.modules["silero_vad"]
    monkeypatch.setattr(audio.engines, "_loaded", {})
    threads = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        speech = audio.speech_segments(tone(1.0, 16000), segments_config())
        assert torch.get_num_threads() == 3 and speech["lines"][0]["end_s"] == 1.0
    finally:
        torch.set_num_threads(threads)


def test_without_silero_the_error_names_the_install(monkeypatch):
    missing(monkeypatch, "silero_vad")
    monkeypatch.setattr(audio.engines, "_loaded", {})
    with pytest.raises(ImportError, match="pip install --no-deps silero-vad"):
        audio.speech_segments(tone(0.5, 16000), segments_config())


def test_one_clip(silero):
    with pytest.raises(ValueError, match="one clip"):
        audio.speech_segments({"waveform": torch.zeros(2, 1, 1600), "sample_rate": 16000}, segments_config())


# --- Speech QA ---------------------------------------------------------------------------------------------

class FakeEngine:
    """An ASR engine that records what it got and answers from `heard` (clip length -> (text, words))."""

    def __init__(self, name, heard):
        self.name = name
        self.heard = heard
        self.calls = []

    def transcribe(self, clips, languages, word_timestamps):
        self.calls.append((clips, languages, word_timestamps))
        out = []
        for clip, lang in zip(clips, languages):
            text, words = self.heard[len(clip)]
            out.append({"text": text, "language": lang, "words": words if word_timestamps else None})
        return out


RATE = 48000
# line 0 pt-BR 0-1 s (16000 samples at 16 kHz), line 1 zh-TW 1.2-2 s (12800), line 2 tr 2.5-3 s (8000)
LINES = [("B", "pt-BR", 0.0, 1.0), ("A", "zh-TW", 1.2, 2.0), ("C", "tr", 2.5, 3.0)]
SCRIPT = ["Olá, tudo bem?", "你好，世界。", "Merhaba dünyalı"]
HEARD = {16000: ("olá tudo bem", [{"word": "olá", "start_s": 0.1, "end_s": 0.4}]),
         12800: ("你好世間", [{"word": "你", "start_s": 0.0, "end_s": 0.2}]),
         8000: ("merhaba dünya", [{"word": "merhaba", "start_s": 0.05, "end_s": 0.3}])}


def make_speech(texts=("", "", "")):
    return {"audio": tone(3.2, RATE, channels=2),
            "lines": [{"line_id": i, "speaker": speaker, "lang": lang, "text": text, "start_s": start, "end_s": end}
                      for i, ((speaker, lang, start, end), text) in enumerate(zip(LINES, texts))]}


def make_script():
    return {"lines": [{"line_id": i, "speaker": s, "lang": l, "style": "", "text": t, "pause_after_s": 0.0}
                      for i, ((s, l, _, _), t) in enumerate(zip(LINES, SCRIPT))]}


@pytest.fixture
def engines(monkeypatch):
    fakes: dict[str, FakeEngine | list[str]] = {name: FakeEngine(name, HEARD) for name in audio.ENGINES}
    loads, precisions = [], []

    def load_engine(name, precision):
        loads.append(name)
        precisions.append(precision)
        return fakes[name]

    monkeypatch.setattr(audio, "load_engine", load_engine)
    fakes["loads"] = loads
    fakes["precisions"] = precisions
    return fakes


def test_auto_picks_the_engine_by_language(engines):
    speech = make_speech()
    audio.speech_qa(speech, make_script(), "auto", False)
    assert engines["loads"] == ["qwen3-asr", "breeze-asr-25", "whisper-large-v3"]
    copy = mono_16k(speech["audio"])
    for name, start, end, lang in (("qwen3-asr", 0, 16000, "pt-BR"), ("breeze-asr-25", 19200, 32000, "zh-TW"),
                                   ("whisper-large-v3", 40000, 48000, "tr")):
        clips, languages, word_timestamps = engines[name].calls[0]
        assert len(clips) == 1 and (clips[0] == copy[start:end].numpy()).all() and clips[0].dtype.name == "float32"
        assert languages == [lang] and word_timestamps is False


def test_the_rates_per_line_and_overall(engines):
    report, metrics = audio.speech_qa(make_speech(), make_script(), "auto", False)
    record = json.loads(metrics)
    rows = record["lines"]
    # pt: no error; zh: 界 -> 間, 1 of 4 characters, no WER; tr: merhabadünyalı (14) -> merhabadünya, 2; dünyalı -> dünya, 1 of 2 words
    assert [(r["char_edits"], r["chars"], r["word_edits"], r["words"]) for r in rows] == [(0, 10, 0, 3), (1, 4, None, None), (2, 14, 1, 2)]
    assert [r["cer"] for r in rows] == [0.0, 0.25, 2 / 14] and [r["wer"] for r in rows] == [0.0, None, 0.5]
    assert record["overall"] == {"cer": 3 / 28, "wer": 1 / 5, "char_edits": 3, "chars": 28, "word_edits": 1, "words": 5,
                                 "scored_lines": 3}
    assert [r["engine"] for r in rows] == ["qwen3-asr", "breeze-asr-25", "whisper-large-v3"]
    assert rows[1]["reference"] == "你好，世界。" and rows[1]["transcript"] == "你好世間"
    assert "overall: CER 10.71% (3 / 28 characters), WER 20.00% (1 / 5 words)" in report
    assert "line 1 [A|zh-TW|breeze-asr-25] 1.200-2.000 s: CER 25.00%, WER -" in report
    assert "  script: 你好，世界。" in report and "  heard:  你好世間" in report


def test_the_word_times_are_in_the_speech(engines):
    report, metrics = audio.speech_qa(make_speech(), make_script(), "auto", True)
    rows = json.loads(metrics)["lines"]
    assert rows[1]["word_times"] == [{"word": "你", "start_s": 1.2, "end_s": 1.4}]
    assert rows[2]["word_times"] == [{"word": "merhaba", "start_s": 2.55, "end_s": 2.8}]
    assert "  words:  olá@0.10-0.40" in report
    assert all(engine.calls[0][2] is True for name, engine in engines.items() if name not in ("loads", "precisions"))


def test_every_engine_loads_at_the_precision(engines):
    _, metrics = audio.speech_qa(make_speech(), make_script(), "auto", False)
    assert engines["precisions"] == ["INT8 ConvRot"] * 3 and json.loads(metrics)["precision"] == "INT8 ConvRot"
    _, metrics = audio.speech_qa(make_speech(), make_script(), "auto", False, "BF16")
    assert engines["precisions"][3:] == ["BF16"] * 3 and json.loads(metrics)["precision"] == "BF16"
    with pytest.raises(ValueError, match="precision must be one of INT8 ConvRot, BF16, got 'fp8'"):
        audio.speech_qa(make_speech(), make_script(), "auto", False, "fp8")


def test_a_forced_engine_runs_every_line(engines):
    audio.speech_qa(make_speech(), make_script(), "whisper-large-v3", False)
    assert engines["loads"] == ["whisper-large-v3"]
    clips, languages, _ = engines["whisper-large-v3"].calls[0]
    assert len(clips) == 3 and languages == ["pt-BR", "zh-TW", "tr"]


def test_without_a_script_the_lines_own_texts_are_the_reference(engines):
    _, metrics = audio.speech_qa(make_speech(texts=SCRIPT), None, "auto", False)
    assert json.loads(metrics)["overall"]["chars"] == 28


def test_a_line_without_text_is_transcribed_not_scored(engines):
    report, metrics = audio.speech_qa(make_speech(texts=(SCRIPT[0], "", SCRIPT[2])), None, "auto", False)
    record = json.loads(metrics)
    assert record["lines"][1]["cer"] is None and record["lines"][1]["transcript"] == "你好世間"
    assert record["overall"]["scored_lines"] == 2 and record["overall"]["chars"] == 24
    assert "  script: (none)" in report


def test_the_script_must_hold_every_line(engines):
    script = make_script()
    del script["lines"][2]
    with pytest.raises(ValueError, match="no line_id 2"):
        audio.speech_qa(make_speech(), script, "auto", False)


def test_a_line_outside_the_audio_raises(engines):
    speech = make_speech()
    speech["lines"][2]["start_s"], speech["lines"][2]["end_s"] = 3.5, 4.0
    with pytest.raises(ValueError, match="Line 2 spans 3.500-4.000 s"):
        audio.speech_qa(speech, None, "auto", False)


def test_a_wrong_speech_or_engine_raises(engines):
    with pytest.raises(ValueError, match="BCV_SPEECH"):
        audio.speech_qa(tone(1.0, RATE), None, "auto", False)
    with pytest.raises(ValueError, match="no lines"):
        audio.speech_qa({"audio": tone(1.0, RATE), "lines": []}, None, "auto", False)
    with pytest.raises(ValueError, match="engine must be one of"):
        audio.speech_qa(make_speech(), None, "whisperx", False)


@pytest.mark.parametrize("lang, engine", [
    ("zh-TW", "breeze-asr-25"), ("zh-tw", "breeze-asr-25"), ("zh-Hant-TW", "breeze-asr-25"), ("zh-Hant", "breeze-asr-25"),
    ("zh", "qwen3-asr"), ("zh-CN", "qwen3-asr"), ("tr", "whisper-large-v3"), ("tr-TR", "whisper-large-v3"),
    ("pt-BR", "qwen3-asr"), ("en", "qwen3-asr"), ("", "qwen3-asr"),
])
def test_engine_for_auto(lang, engine):
    assert audio.engine_for(lang, "auto") == engine
    assert audio.engine_for(lang, "whisper-large-v3") == "whisper-large-v3"


def test_the_engine_choices():
    assert audio.ENGINE_CHOICES == ("auto", "qwen3-asr", "whisper-large-v3", "breeze-asr-25")
    assert set(audio.AUTO_ENGINES.values()) | {audio.DEFAULT_ENGINE} <= set(audio.ENGINES)
