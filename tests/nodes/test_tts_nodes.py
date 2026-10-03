"""nodes/tts.py: Script Parse, the four voice nodes and the Speech Router: their widgets (each voice
node's are its engine's config, plus the optional reference_audio), their defaults where an
official source sets them, the types they pass, and one run of each through the fake engine
libraries of tests/tts_fakes.py."""
import dataclasses

import pytest
import torch

import tts_fakes
from names import spec
from tts_fakes import tts

VOICE_NODES = {
    "BCVChatterboxVoice": "chatterbox",
    "BCVQwen3TTSVoice": "qwen3_tts",
    "BCVVoxCPM2Voice": "voxcpm2",
    "BCVBreezyVoiceVoice": "breezyvoice",
}


def defaults(node_id, part="required"):
    return {name: options[1]["default"] for name, options in spec(node_id)[part].items() if "default" in options[1]}


def test_script_parse():
    required = spec("BCVScriptParse")["required"]
    assert list(required) == ["text", "default_speaker", "default_lang", "default_style", "pause_s"]
    assert defaults("BCVScriptParse") == {"text": "", "default_speaker": "A", "default_lang": "en", "default_style": "",
                                          "pause_s": 0.4}
    assert required["text"][1]["multiline"] is True
    assert all(options[1].get("tooltip") for options in required.values())
    (script,) = tts.BCVScriptParse().parse("[A|zh-TW] 你好\nhello", " B ", " tr ", "", 0.2)
    assert script == tts.parse_script("[A|zh-TW] 你好\nhello", "B", "tr", "", 0.2)
    cls = tts.BCVScriptParse
    assert cls.RETURN_TYPES == (tts.SCRIPT_TYPE,) == ("BCV_SCRIPT",) and cls.CATEGORY == tts.AUDIO_CATEGORY


@pytest.mark.parametrize("node_id, engine", sorted(VOICE_NODES.items()))
def test_a_voice_nodes_widgets_are_its_engine_config(node_id, engine):
    inputs = spec(node_id)
    config = tts.CONFIGS[engine]
    assert list(inputs["required"]) == [f.name for f in dataclasses.fields(config)]
    assert defaults(node_id) == dataclasses.asdict(config())
    assert list(inputs["optional"]) == ["reference_audio"] and inputs["optional"]["reference_audio"][0] == "AUDIO"
    for name, options in inputs["required"].items():
        assert options[1].get("tooltip"), name
        assert options[1].get("multiline", False) == (name in ("reference_text", "instruct", "control"))
    cls = getattr(tts, node_id)
    assert cls.ENGINE == engine and cls.RETURN_TYPES == (tts.VOICE_TYPE,) and cls.RETURN_NAMES == ("voice",)
    assert cls.CATEGORY == tts.AUDIO_CATEGORY == "BCVideoNodes/Audio"


def test_the_official_defaults():
    chatterbox = defaults("BCVChatterboxVoice")
    assert chatterbox["model"] == "multilingual_v3" and chatterbox["top_p"] == 0.95 and chatterbox["watermark"] is True
    assert (chatterbox["min_p"], chatterbox["repetition_penalty"], chatterbox["temperature"]) == (0.05, 1.2, 0.8)
    assert chatterbox["reference_vad"] is True and chatterbox["reference_seconds"] == 6.0
    assert spec("BCVChatterboxVoice")["required"]["model"][0] == ["multilingual_v3", "pt_br"]
    qwen = defaults("BCVQwen3TTSVoice")
    assert (qwen["model"], qwen["runtime"], qwen["dtype"], qwen["attention"]) == ("1.7B-Base", "transformers",
                                                                                  "bfloat16", "sdpa")
    assert (qwen["temperature"], qwen["top_k"], qwen["top_p"], qwen["repetition_penalty"]) == (0.9, 50, 1.0, 1.05)
    vox = defaults("BCVVoxCPM2Voice")
    assert (vox["mode"], vox["cfg_value"], vox["inference_timesteps"], vox["max_len"]) == ("controlled_clone", 2.0,
                                                                                        10, 4096)
    assert defaults("BCVBreezyVoiceVoice") == {"reference_text": "", "bopomofo": "rare", "seed": 0}


def test_a_voice_node_makes_its_voice(monkeypatch, tmp_path):
    fake = tts_fakes.install(monkeypatch, tmp_path)
    values = {**defaults("BCVQwen3TTSVoice"), "reference_text": "words"}
    reference = tts_fakes.reference()
    (voice,) = tts.BCVQwen3TTSVoice().voice(reference_audio=reference, **values)
    assert voice["engine"] == "qwen3_tts" and voice["model"] == "1.7B-Base"
    assert fake.named("create_voice_clone_prompt")[0]["ref_text"] == "words"
    (design,) = tts.BCVVoxCPM2Voice().voice(**{**defaults("BCVVoxCPM2Voice"), "mode": "design", "control": "calm"})
    assert design["engine"] == "voxcpm2" and design["prompt"] is None


def test_the_speech_router_node(monkeypatch, tmp_path):
    inputs = spec("BCVSpeechRouter")
    assert list(inputs["required"]) == ["script", "voice_1", "routes", "sample_rate"]
    assert list(inputs["optional"]) == ["voice_2", "voice_3", "voice_4"]
    assert inputs["required"]["script"][0] == "BCV_SCRIPT" and inputs["required"]["voice_1"][0] == "BCV_TTS_VOICE"
    assert defaults("BCVSpeechRouter") == {"routes": "*|* = 1", "sample_rate": 48000}
    assert inputs["required"]["routes"][1]["multiline"] is True
    cls = tts.BCVSpeechRouter
    assert cls.RETURN_TYPES == ("BCV_SPEECH", "AUDIO") and cls.RETURN_NAMES == ("speech", "audio")

    fake = tts_fakes.install(monkeypatch, tmp_path)
    (one,) = tts.BCVChatterboxVoice().voice(**defaults("BCVChatterboxVoice"))
    (three,) = tts.BCVVoxCPM2Voice().voice(**{**defaults("BCVVoxCPM2Voice"), "mode": "design", "control": "calm"})
    script = tts.parse_script("[A|en] Hello.\n[B|tr] Merhaba.")
    speech, audio = cls().route(script, one, "A|* = 1\nB|* = 3", 44100, voice_3=three)
    assert audio is speech["audio"] and audio["sample_rate"] == 44100 and audio["waveform"].dtype == torch.float32
    assert [l["text"] for l in speech["lines"]] == ["Hello.", "Merhaba."]
    assert len(fake.named("chatterbox.generate")) == 1 and len(fake.named("generate_with_prompt_cache")) == 1
    with pytest.raises(ValueError, match="voice_2, which is not connected"):
        cls().route(script, one, "A|* = 1\nB|* = 2", 44100, voice_3=three)
