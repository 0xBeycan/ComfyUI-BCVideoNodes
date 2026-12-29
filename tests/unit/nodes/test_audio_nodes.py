"""nodes/audio.py: Audio Mix, Speech Segments and Speech QA as ComfyUI sees them (inputs, widgets and
their defaults, outputs, the category) and their wiring to the pipelines."""
import json

import pytest

from audio_fakes import audio
from names import spec

torch = pytest.importorskip("torch")

MIX_WIDGETS = ["sample_rate", "length_s", "duck_threshold_db", "duck_attack_ms", "duck_release_ms",
               "normalize_loudness", "target_lufs", "ceiling_db", "ceiling"]
STEM_WIDGETS = ["gain_db", "duck_db", "fade_in_s", "fade_out_s"]


def defaults(inputs):
    return {name: options[1].get("default") for name, options in inputs.items()}


# --- Audio Mix -------------------------------------------------------------------------------------------

def test_the_mix_inputs():
    inputs = spec("BCVAudioMix")
    required, optional = inputs["required"], inputs["optional"]
    stems = [f"stem_{i}_{name}" for i in range(1, 5) for name in STEM_WIDGETS]
    assert list(required) == ["speech"] + MIX_WIDGETS + stems
    assert required["speech"][0] == "BCV_SPEECH" and "Speech Segments" in required["speech"][1]["tooltip"]
    assert list(optional) == ["stem_1", "stem_2", "stem_3", "stem_4"] and all(v[0] == "AUDIO" for v in optional.values())
    values = defaults(required)
    assert {name: values[name] for name in MIX_WIDGETS} == {
        "sample_rate": 48000, "length_s": -1.0, "duck_threshold_db": -40.0, "duck_attack_ms": 20.0, "duck_release_ms": 300.0,
        "normalize_loudness": False, "target_lufs": -14.0, "ceiling_db": -1.0, "ceiling": "true_peak"}
    assert all(values[name] == 0.0 for name in stems)
    assert required["ceiling"][0] == ["true_peak", "sample_peak"]
    assert required["stem_3_duck_db"][1]["max"] == 0.0  # ducking only lowers
    assert all(options[1].get("tooltip") for options in list(required.values()) + list(optional.values()))


def test_the_speech_input_takes_a_speech_only():
    from comfy_execution.validation import validate_node_input

    speech_input = spec("BCVAudioMix")["required"]["speech"][0]
    assert validate_node_input(audio.SPEECH_TYPE, speech_input)
    assert not validate_node_input("AUDIO", speech_input) and not validate_node_input("IMAGE", speech_input)


def mix_widgets(**changed):
    values = defaults(spec("BCVAudioMix")["required"])
    del values["speech"]
    return {**values, **changed}


def test_the_mix_node_takes_the_speech_and_each_stems_widgets():
    rate = 48000
    speech = {"audio": {"waveform": torch.zeros(1, 1, 1000), "sample_rate": rate}, "lines": []}
    music = {"waveform": torch.full((1, 1, 1000), 0.5), "sample_rate": rate}
    mixed, = audio.BCVAudioMix().mix(speech, stem_3=music, **mix_widgets(stem_3_gain_db=-20.0, stem_1_gain_db=12.0))
    assert torch.allclose(mixed["waveform"], torch.full((1, 1, 1000), 0.05)) and mixed["sample_rate"] == rate


def test_the_mix_node():
    cls = audio.BCVAudioMix
    assert cls.RETURN_TYPES == ("AUDIO",) and cls.RETURN_NAMES == ("audio",) and cls.FUNCTION == "mix"
    assert cls.CATEGORY == audio.AUDIO == "BCVideoNodes/Audio" and "Audio Merge" in cls.DESCRIPTION


# --- Speech Segments -------------------------------------------------------------------------------------

def test_the_segments_inputs():
    required = spec("BCVSpeechSegments")["required"]
    assert list(required) == ["audio", "threshold", "min_silence_ms", "min_speech_ms", "speech_pad_ms", "speaker", "lang"]
    assert required["audio"][0] == "AUDIO"
    assert defaults(required) == {"audio": None, "threshold": 0.5, "min_silence_ms": 100, "min_speech_ms": 250,
                                  "speech_pad_ms": 30, "speaker": "", "lang": "detect — the engine detects it"}
    assert [required[name][0] for name in ("threshold", "min_silence_ms", "speaker")] == ["FLOAT", "INT", "STRING"]
    # lang: a select of the languages the ASR engines take; each choice is the code the lines carry
    assert required["lang"][0][:3] == ["detect — the engine detects it", "zh-TW — Chinese (Taiwan)", "ar — Arabic"]
    assert len(required["lang"][0]) == 32 and "tr — Turkish" in required["lang"][0]


def test_the_segments_node(monkeypatch):
    calls = []
    monkeypatch.setattr(audio.vad, "speech_timestamps",
                        lambda waveform, **settings: calls.append(settings) or [{"start": 0, "end": 8000}])
    sound = {"waveform": torch.zeros(1, 1, 16000), "sample_rate": 16000}
    widgets = {**defaults(spec("BCVSpeechSegments")["required"]), "threshold": 0.7, "lang": "pt — Portuguese"}
    del widgets["audio"]
    speech, = audio.BCVSpeechSegments().segments(sound, **widgets)
    assert calls[0] == {"threshold": 0.7, "min_silence_duration_ms": 100, "min_speech_duration_ms": 250, "speech_pad_ms": 30}
    assert speech["lines"] == [{"line_id": 0, "speaker": "", "lang": "pt", "text": "", "start_s": 0.0, "end_s": 0.5}]
    cls = audio.BCVSpeechSegments
    assert cls.RETURN_TYPES == (audio.SPEECH_TYPE,) and cls.RETURN_NAMES == ("speech",) and cls.CATEGORY == audio.AUDIO


# --- Speech QA -----------------------------------------------------------------------------------------------

def test_the_qa_inputs():
    inputs = spec("BCVSpeechQA")
    required, optional = inputs["required"], inputs["optional"]
    assert list(required) == ["speech", "engine", "word_timestamps", "precision"] and list(optional) == ["script"]
    assert required["precision"][0] == ["INT8 ConvRot", "BF16"] and required["precision"][1]["default"] == "INT8 ConvRot"
    assert required["speech"][0] == audio.SPEECH_TYPE and optional["script"][0] == audio.SCRIPT_TYPE
    assert required["engine"][0] == ["auto", "qwen3-asr", "whisper-large-v3", "breeze-asr-25"]
    assert required["engine"][1]["default"] == "auto" and required["word_timestamps"][1]["default"] is False


def test_the_qa_node(monkeypatch):
    class Engine:
        def transcribe(self, clips, languages, word_timestamps):
            return [{"text": "olá", "language": lang, "words": None} for lang in languages]

    monkeypatch.setattr(audio, "load_engine", lambda name, precision: Engine())
    speech = {"audio": {"waveform": torch.zeros(1, 1, 16000), "sample_rate": 16000},
              "lines": [{"line_id": 0, "speaker": "B", "lang": "pt-BR", "text": "Olá!", "start_s": 0.0, "end_s": 1.0}]}
    report, metrics = audio.BCVSpeechQA().check(speech, "auto", False, "INT8 ConvRot")
    assert json.loads(metrics)["overall"]["cer"] == 0.0 and report.startswith("Speech QA: 1 line(s), engine auto (qwen3-asr 1)")
    script = {"lines": [{"line_id": 0, "speaker": "B", "lang": "pt-BR", "style": "", "text": "Oi", "pause_after_s": 0.0}]}
    _, metrics = audio.BCVSpeechQA().check(speech, "auto", False, "INT8 ConvRot", script=script)
    assert json.loads(metrics)["lines"][0]["reference"] == "Oi"
    cls = audio.BCVSpeechQA
    assert cls.RETURN_TYPES == ("STRING", "STRING") and cls.RETURN_NAMES == ("report", "metrics") and cls.CATEGORY == audio.AUDIO


def test_the_nodes_are_registered_in_order():
    from names import nodes

    keys = list(nodes.NODE_CLASS_MAPPINGS)
    audio = ["BCVAudioMix", "BCVSpeechSegments", "BCVSpeechQA"]
    start = keys.index(audio[0])
    assert keys[start:start + 3] == audio
    assert all(nodes.NODE_CLASS_MAPPINGS[key].__name__ == key for key in audio)
