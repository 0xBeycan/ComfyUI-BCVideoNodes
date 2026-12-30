"""nodes/tts.py's Options nodes and ZONOS3-Mini Voice Design: each Options node's widgets are its engine's Options
fields with their defaults, it outputs that dataclass under its own type, and a voice or design node hands what it
gets to its engine; the Voice Design's widgets are the studio's and its output is the engine Options keys it sets."""
import dataclasses

import pytest

import tts_fakes
from names import spec
from tts_fakes import tts

# node -> (its Options dataclass name, its output type, the nodes whose `options` it plugs into)
OPTIONS_NODES = {
    "BCVQwen3TTSOptions": ("Qwen3Options", "BCV_QWEN3_TTS_OPTIONS",
                           ("BCVQwen3TTSVoiceDesign", "BCVQwen3TTSClone", "BCVQwen3TTSCustomVoice")),
    "BCVVoxCPM2Options": ("VoxCPM2Options", "BCV_VOXCPM2_OPTIONS", ("BCVVoxCPM2VoiceDesign", "BCVVoxCPM2Clone")),
    "BCVZonos3Options": ("Zonos3Options", "BCV_ZONOS3_OPTIONS", ("BCVZonos3Clone", "BCVZonos3Voice")),
    "BCVIndexTTSOptions": ("IndexTTS2Options", "BCV_INDEXTTS_OPTIONS", ("BCVIndexTTSClone",)),
}


@pytest.mark.parametrize("node_id", sorted(OPTIONS_NODES))
def test_an_options_node_is_its_engines_options(node_id):
    name, output, users = OPTIONS_NODES[node_id]
    config = getattr(tts, name)
    inputs = spec(node_id)
    assert list(inputs) == ["required"]
    assert list(inputs["required"]) == [f.name for f in dataclasses.fields(config)]
    assert {k: v[1]["default"] for k, v in inputs["required"].items()} == dataclasses.asdict(config())
    assert all(v[1].get("tooltip") for v in inputs["required"].values())
    assert all(v[1].get("multiline", False) == (k == "glossary") for k, v in inputs["required"].items())
    cls = getattr(tts, node_id)
    assert cls.RETURN_TYPES == (output,) and cls.RETURN_NAMES == ("options",) and cls.CATEGORY == tts.AUDIO_CATEGORY
    (built,) = cls().build(**{k: v[1]["default"] for k, v in inputs["required"].items()})
    assert built == config()
    for user in users:
        assert spec(user)["optional"]["options"][0] == output


def test_the_voice_design_node():
    inputs = spec("BCVZonos3VoiceDesign")
    fields = dataclasses.fields(tts.Zonos3DesignConfig)
    assert list(inputs) == ["required"] and list(inputs["required"]) == [f.name for f in fields]
    assert all(v[1].get("tooltip") for v in inputs["required"].values())
    assert [k for k, v in inputs["required"].items() if v[1].get("multiline")] == ["controls", "control_spans"]
    assert inputs["required"]["accent"][0] == list(tts.ZONOS3_ACCENTS) and len(tts.ZONOS3_ACCENTS) == 1 + 15 + 1
    assert inputs["required"]["persona"][0] == ["none", *tts.steering.PERSONAS] and len(tts.steering.PERSONAS) == 6
    assert inputs["required"]["emotion"][0] == ["none", "angry", "sad", "happy", "fearful", "disgusted", "surprised"]
    cls = tts.BCVZonos3VoiceDesign
    assert cls.RETURN_TYPES == ("BCV_ZONOS3_DESIGN",) == (tts.ZONOS3_DESIGN,) and cls.RETURN_NAMES == ("design",)
    values = {k: v[1]["default"] for k, v in inputs["required"].items()}
    (design,) = cls().build(**{**values, "age": 2.0, "persona": "young Australian"})
    assert design["design"] == {"age": 2.0} and design["controls"]["speaker_traits.australian"] == 1.5
    assert spec("BCVZonos3Clone")["optional"]["design"][0] == "BCV_ZONOS3_DESIGN"


class Recorder:
    made = []

    def make_voice(self, settings, reference):
        Recorder.made.append(settings)
        return {"engine": "recorder", "lang": "", "seed": settings["seed"]}


def test_a_voice_node_hands_its_options_and_design_to_its_engine(monkeypatch):
    Recorder.made = []
    monkeypatch.setitem(tts.registry._entries["tts_engine"], "zonos3", tts.registry.Entry(Recorder))
    values = {k: v[1]["default"] for k, v in spec("BCVZonos3Voice")["required"].items()}
    (design,) = tts.BCVZonos3VoiceDesign().build(
        **{k: v[1]["default"] for k, v in spec("BCVZonos3VoiceDesign")["required"].items()} | {"angry": 3.0})
    blend = tts_fakes.reference(seconds=0.25)
    tts.BCVZonos3Voice().voice(options=tts.Zonos3Options(temperature=0.5), design=design, blend_audio=blend,
                               **{**values, "speaker_mode": "embedding", "blend": 0.25})
    (settings,) = Recorder.made
    assert settings["temperature"] == 0.5 and settings["design"] == {"angry": 3.0}
    assert settings["blend"] == {"reference": blend, "t": 0.25} and settings["speaker_mode"] == "embedding"
