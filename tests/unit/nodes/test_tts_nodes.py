"""nodes/tts.py: Script Parse, the voice nodes, the design nodes and the Speech Router: their widgets (each
node's are its configs' fields; a clone node's reference_audio required and first, its reference_text, or
IndexTTS-2.5's emotion_audio, optional), their defaults where an official source sets them, the types they pass,
and one run of each: the Qwen3-TTS and VoxCPM2 nodes through their engines on tiny random-weight models
(tests/qwen3_tts_fakes.py, tests/voxcpm2_fakes.py), the ZONOS3-Mini and IndexTTS-2.5 nodes into a recording engine
registered under their engine's name (their engines run end to end in tests/unit/models/test_tts_zonos3.py and
test_tts_indextts2.py)."""
import dataclasses

import pytest
import torch

import qwen3_tts_fakes
import tts_fakes
import voxcpm2_fakes
from names import spec
from tts_fakes import tts

# node -> (kind, where its reference_audio is: "required" or None, its optional inputs)
VOICE_NODES = {
    "BCVQwen3TTSClone": ("qwen3_tts_clone", "required", ["reference_text"]),
    "BCVQwen3TTSCustomVoice": ("qwen3_tts_custom_voice", None, []),
    "BCVVoxCPM2Clone": ("voxcpm2_clone", "required", ["reference_text"]),
    "BCVZonos3Clone": ("zonos3_clone", "required", []),
    "BCVZonos3Voice": ("zonos3_voice", None, []),
    "BCVIndexTTSClone": ("indextts2_clone", "required", ["emotion_audio"]),
}
DESIGN_NODES = {"BCVQwen3TTSVoiceDesign": "qwen3_tts_design", "BCVVoxCPM2VoiceDesign": "voxcpm2_design"}
MULTILINE = ("reference_text", "instruct", "control", "sample_text")


@pytest.fixture(autouse=True)
def inference():
    """ComfyUI runs a node under inference mode (execution.py), the engines within it."""
    with torch.inference_mode():
        yield


def defaults(node_id, *parts):
    return {name: options[1]["default"] for part in parts or ("required",)
            for name, options in spec(node_id).get(part, {}).items() if "default" in options[1]}


def config_fields(kind):
    return [f.name for config in tts.node_configs(kind) for f in dataclasses.fields(config)]


def config_defaults(kind):
    return {k: v for config in tts.node_configs(kind) for k, v in dataclasses.asdict(config()).items()}


def check_widgets(inputs):
    for part in ("required", "optional"):
        for name, options in inputs.get(part, {}).items():
            assert options[1].get("tooltip"), name
            if options[0] != "AUDIO":
                assert options[1].get("multiline", False) == (name in MULTILINE), name


def test_the_script_default_lang_select():
    # every language a pack TTS engine speaks (Qwen3-TTS 10 and its Turkish fine-tune, VoxCPM2 30, ZONOS3-Mini 43,
    # IndexTTS-2.5 5), and zh-TW and pt-BR
    choices = spec("BCVScriptParse")["required"]["default_lang"][0]
    assert choices == list(tts.SCRIPT_LANGUAGES)
    codes = list(tts.SCRIPT_LANGUAGES.values())
    assert codes == sorted(codes) and len(codes) == 49
    assert set(codes) == {*tts.qwen3.CODES, "tr", *tts.voxcpm2.LANGUAGES, *tts.zonos3.LANGUAGES,
                          *tts.indextts2.LANGUAGE_LABELS.values(), "zh-TW", "pt-BR"}
    assert len(tts.voxcpm2.LANGUAGES) == 30 and len(tts.zonos3.LANGUAGES) == 43
    assert {"zh-TW — Chinese (Taiwan)", "pt-BR — Portuguese (Brazil)", "en — English", "my — Burmese",
            "or — Odia", "uk — Ukrainian"} <= set(choices)
    # a tag inside the script still takes any code
    (script,) = tts.BCVScriptParse().parse("[A|xx-YY] one\ntwo", "A", "pt-BR — Portuguese (Brazil)", "", 0.2)
    assert [l["lang"] for l in script["lines"]] == ["xx-YY", "pt-BR"]
    with pytest.raises(ValueError, match="unknown default_lang 'en'"):
        tts.BCVScriptParse().parse("one", "A", "en", "", 0.2)


def test_the_language_labels_come_from_one_table():
    assert tts.language_labels(("tr", "zh-TW")) == {"tr — Turkish": "tr", "zh-TW — Chinese (Taiwan)": "zh-TW"}
    assert all(tts.NAMES[code] == name.split(" — ")[1] for name, code in tts.SCRIPT_LANGUAGES.items())


def test_script_parse():
    required = spec("BCVScriptParse")["required"]
    assert list(required) == ["text", "default_speaker", "default_lang", "default_style", "pause_s"]
    assert defaults("BCVScriptParse") == {"text": "", "default_speaker": "A", "default_lang": "en — English",
                                          "default_style": "", "pause_s": 0.4}
    assert required["text"][1]["multiline"] is True
    assert all(options[1].get("tooltip") for options in required.values())
    (script,) = tts.BCVScriptParse().parse("[A|zh-TW] 你好\nhello", " B ", "tr — Turkish", "", 0.2)
    assert script == tts.parse_script("[A|zh-TW] 你好\nhello", "B", "tr", "", 0.2)
    cls = tts.BCVScriptParse
    assert cls.RETURN_TYPES == (tts.SCRIPT_TYPE,) == ("BCV_SCRIPT",) and cls.CATEGORY == tts.AUDIO_CATEGORY


@pytest.mark.parametrize("node_id", sorted(VOICE_NODES))
def test_a_voice_nodes_widgets_are_its_configs(node_id):
    kind, reference, optional = VOICE_NODES[node_id]
    inputs = spec(node_id)
    widgets = [name for part in ("required", "optional") for name in inputs.get(part, {})
               if inputs[part][name][0] != "AUDIO"]
    assert sorted(widgets) == sorted(config_fields(kind))
    assert defaults(node_id, "required", "optional") == config_defaults(kind)
    if reference == "required":
        assert list(inputs["required"])[0] == "reference_audio" and inputs["required"]["reference_audio"][0] == "AUDIO"
        assert list(inputs.get("optional", {})) == optional
        assert list(inputs["required"])[1:] == [f for f in config_fields(kind) if f != "reference_text"]
        types = {"reference_text": "STRING", "emotion_audio": "AUDIO"}
        assert all(inputs["optional"][name][0] == types[name] for name in optional)
    else:
        assert "optional" not in inputs and list(inputs["required"]) == config_fields(kind)
    check_widgets(inputs)
    cls = getattr(tts, node_id)
    assert cls.KIND == kind and cls.RETURN_TYPES == (tts.VOICE_TYPE,) and cls.RETURN_NAMES == ("voice",)
    assert cls.CATEGORY == tts.AUDIO_CATEGORY == "BCVideoNodes/Audio"


@pytest.mark.parametrize("node_id", sorted(DESIGN_NODES))
def test_a_design_nodes_widgets_are_its_configs_and_it_outputs_audio(node_id):
    kind = DESIGN_NODES[node_id]
    inputs = spec(node_id)
    assert list(inputs) == ["required"] and list(inputs["required"]) == config_fields(kind)
    assert defaults(node_id) == config_defaults(kind)
    assert "reference_audio" not in inputs["required"] and "sample_text" in inputs["required"]
    check_widgets(inputs)
    cls = getattr(tts, node_id)
    assert cls.KIND == kind and cls.RETURN_TYPES == ("AUDIO",) and cls.RETURN_NAMES == ("reference_audio",)
    assert cls.CATEGORY == tts.AUDIO_CATEGORY


def test_each_node_shows_only_the_widgets_its_job_uses():
    widgets = {node_id: set(spec(node_id)["required"]) | set(spec(node_id).get("optional", {}))
               for node_id in (*VOICE_NODES, *DESIGN_NODES)}
    assert widgets["BCVQwen3TTSVoiceDesign"] >= {"instruct", "sample_text", "language", "seed"}
    assert not widgets["BCVQwen3TTSVoiceDesign"] & {"model", "speaker", "reference_text", "x_vector_only"}
    assert not widgets["BCVQwen3TTSClone"] & {"instruct", "speaker", "sample_text"}
    assert not widgets["BCVQwen3TTSCustomVoice"] & {"reference_text", "x_vector_only", "sample_text"}
    assert not widgets["BCVVoxCPM2VoiceDesign"] & {"mode", "reference_text", "ultimate_reference"}
    assert not widgets["BCVVoxCPM2Clone"] & {"sample_text"}
    assert not widgets["BCVZonos3Clone"] & {"speaker", "reference_text", "precision"}
    assert widgets["BCVZonos3Voice"] - widgets["BCVZonos3Clone"] == {"speaker"}
    assert widgets["BCVZonos3Clone"] - widgets["BCVZonos3Voice"] == {"reference_audio"}
    assert not widgets["BCVIndexTTSClone"] & {"reference_text", "speaker", "x_vector_only"}
    assert {node_id for node_id, names in widgets.items() if "runtime" in names or "optimize" in names} == set()
    assert spec("BCVQwen3TTSClone")["required"]["model"][0] == ["1.7B-Base", "0.6B-Base", "0.6B-Turkish"]
    assert spec("BCVQwen3TTSCustomVoice")["required"]["model"][0] == ["1.7B-CustomVoice", "0.6B-CustomVoice"]
    assert spec("BCVVoxCPM2Clone")["required"]["mode"][0] == ["controlled_clone", "ultimate_clone"]
    for node_id in ("BCVQwen3TTSClone", "BCVQwen3TTSCustomVoice", "BCVQwen3TTSVoiceDesign", "BCVVoxCPM2Clone",
                    "BCVVoxCPM2VoiceDesign", "BCVIndexTTSClone"):
        assert spec(node_id)["required"]["precision"][0] == ["INT8 ConvRot", "BF16"]


@pytest.mark.parametrize("node_id, first, extra", [
    ("BCVQwen3TTSClone", "per line — each line's own language", ["tr — Turkish"]),
    ("BCVQwen3TTSCustomVoice", "per line — each line's own language", []),
    ("BCVQwen3TTSVoiceDesign", "auto — the model picks", [])])
def test_the_qwen3_language_select(node_id, first, extra):
    language = spec(node_id)["required"]["language"]
    assert language[0] == [first, *tts.qwen3.LANGUAGE_LABELS, *extra] and language[1]["default"] == first
    assert len(language[0]) == 11 + len(extra) and language[0][1] == "zh — Chinese" and language[0][10] == "it — Italian"


def test_the_zonos3_and_indextts2_language_selects():
    per_line = "per line — each line's own language"
    for node_id in ("BCVZonos3Clone", "BCVZonos3Voice"):
        language = spec(node_id)["required"]["language"]
        assert language[0] == [per_line, *tts.language_labels(tts.zonos3.LANGUAGES)] and language[1]["default"] == per_line
        assert len(language[0]) == 44 and "tr — Turkish" in language[0] and "no — Norwegian" in language[0]
    language = spec("BCVIndexTTSClone")["required"]["language"]
    assert language[0] == [per_line, "zh — Chinese", "en — English", "ja — Japanese", "es — Spanish", "ar — Arabic"]


def test_voxcpm2_has_no_language_widget():
    for node_id in ("BCVVoxCPM2Clone", "BCVVoxCPM2VoiceDesign"):
        inputs = spec(node_id)
        assert not {"language", "lang"} & {*inputs["required"], *inputs.get("optional", {})}
        assert "reads" in getattr(tts, node_id).DESCRIPTION and "no language setting" in getattr(tts, node_id).DESCRIPTION


def test_the_speaker_selects():
    speaker = spec("BCVQwen3TTSCustomVoice")["required"]["speaker"]
    assert speaker[0] == list(tts.qwen3.SPEAKER_LABELS)
    assert speaker[0][1] == "Serena — Chinese, warm, gentle young female"
    assert speaker[1]["default"] == "Vivian — Chinese, bright, slightly edgy young female"
    assert "all 10 Qwen3-TTS languages" in speaker[1]["tooltip"]
    assert "1.7B" in spec("BCVQwen3TTSCustomVoice")["required"]["instruct"][1]["tooltip"]
    zonos3 = spec("BCVZonos3Voice")["required"]["speaker"]
    assert zonos3[0] == list(tts.zonos3.SPEAKER_LABELS) and len(zonos3[0]) == 27
    assert zonos3[1]["default"] == "Cillian — English, Irish, male"


def test_the_official_defaults():
    for node_id in ("BCVQwen3TTSClone", "BCVQwen3TTSCustomVoice", "BCVQwen3TTSVoiceDesign"):
        qwen = defaults(node_id)
        assert qwen["precision"] == "INT8 ConvRot" and not {"runtime", "dtype", "attention"} & set(qwen)
        assert (qwen["temperature"], qwen["top_k"], qwen["top_p"], qwen["repetition_penalty"]) == (0.9, 50, 1.0, 1.05)
    assert defaults("BCVQwen3TTSClone")["model"] == "1.7B-Base"
    assert defaults("BCVQwen3TTSCustomVoice")["model"] == "1.7B-CustomVoice"
    assert defaults("BCVQwen3TTSVoiceDesign")["language"] == "auto — the model picks"
    for node_id in ("BCVVoxCPM2Clone", "BCVVoxCPM2VoiceDesign"):
        vox = defaults(node_id)
        assert (vox["cfg_value"], vox["inference_timesteps"], vox["max_len"]) == (2.0, 10, 4096)
        assert vox["precision"] == "INT8 ConvRot" and "optimize" not in vox
    assert defaults("BCVVoxCPM2Clone")["mode"] == "controlled_clone"
    for node_id in ("BCVZonos3Clone", "BCVZonos3Voice"):
        zonos3 = defaults(node_id)
        assert (zonos3["cfg_scale"], zonos3["temperature"], zonos3["top_k"], zonos3["top_p"],
                zonos3["repetition_penalty"]) == (1.5, 0.75, 80, 0.69, 2.4)
        assert zonos3["speaking_rate"] == 0.0 and "precision" not in zonos3
    index = defaults("BCVIndexTTSClone")
    assert (index["emotion_alpha"], index["temperature"], index["top_k"], index["top_p"], index["repetition_penalty"],
            index["beams"], index["precision"]) == (1.0, 0.8, 30, 0.8, 10.0, 3, "INT8 ConvRot")


def engines():
    return tts.qwen3.Qwen3TTSEngine, tts.voxcpm2.VoxCPM2Engine


def test_the_clone_nodes_make_their_voices(monkeypatch, tmp_path):
    tts_fakes.install(monkeypatch, tmp_path)
    qwen3_tts_fakes.place("1.7B-Base")
    voxcpm2_fakes.place()
    reference = tts_fakes.reference(seconds=1.0)
    short = tts_fakes.reference(seconds=0.05)  # within the tiny VoxCPM2's 128 positions
    (voice,) = tts.BCVQwen3TTSClone().voice(reference_audio=reference, reference_text="words",
                                            **defaults("BCVQwen3TTSClone"))
    assert voice["engine"] == "qwen3_tts" and voice["model"] == "1.7B-Base" and voice["params"]["mode"] == "clone"
    assert voice["load"] == {"precision": "INT8 ConvRot"} and voice["prompt"]["text"] == "words"
    assert voice["prompt"]["codes"].shape[1] == qwen3_tts_fakes.GROUPS
    # reference_text is optional: without it the voice is cloned from the speaker embedding
    (alone,) = tts.BCVQwen3TTSClone().voice(reference_audio=reference, **defaults("BCVQwen3TTSClone"))
    assert alone["prompt"]["codes"] is None and alone["prompt"]["text"] is None
    (vox,) = tts.BCVVoxCPM2Clone().voice(reference_audio=short, **{**defaults("BCVVoxCPM2Clone"),
                                                                        "control": "calm"})
    assert vox["engine"] == "voxcpm2" and vox["params"]["mode"] == "controlled_clone"
    assert vox["prompt"]["reference"] is not None and vox["params"]["control"] == "calm"
    (ultimate,) = tts.BCVVoxCPM2Clone().voice(reference_audio=short, reference_text="the words",
                                              **{**defaults("BCVVoxCPM2Clone"), "mode": "ultimate_clone"})
    assert ultimate["params"]["mode"] == "ultimate_clone" and ultimate["prompt"]["prompt_text"] == "the words"
    assert ultimate["prompt"]["prompt_audio"] is not None


def test_the_custom_voice_node_maps_its_speaker_and_keeps_its_language(monkeypatch, tmp_path):
    tts_fakes.install(monkeypatch, tmp_path)
    qwen3_tts_fakes.place("1.7B-CustomVoice")
    built = []
    real = qwen3_tts_fakes.qwen3.text.custom_voice

    def custom_voice(*args, **kwargs):
        built.append(args[2:])
        return real(*args, **kwargs)

    monkeypatch.setattr(qwen3_tts_fakes.qwen3.text, "custom_voice", custom_voice)
    values = {**defaults("BCVQwen3TTSCustomVoice"), "speaker": tts_fakes.speaker("Ono_Anna"),
              "language": "ja — Japanese"}
    (voice,) = tts.BCVQwen3TTSCustomVoice().voice(**values)
    assert voice["params"]["speaker"] == "Ono_Anna" and voice["lang"] == "ja"
    tts.speak(tts.parse_script("[A|en] Hello."), {1: voice}, "*|* = 1", 24000)
    assert built == [("Hello.", "Japanese", "Ono_Anna", "")]


@pytest.mark.parametrize("node_id, rate", [("BCVQwen3TTSVoiceDesign", 24000), ("BCVVoxCPM2VoiceDesign", 48000)])
def test_a_design_node_speaks_its_sample_once_as_one_passage(monkeypatch, tmp_path, node_id, rate):
    tts_fakes.install(monkeypatch, tmp_path)
    qwen = node_id.startswith("BCVQwen3")
    if qwen:
        qwen3_tts_fakes.place("1.7B-VoiceDesign")
    else:
        voxcpm2_fakes.place()
    spoken = tts_fakes.record_speech(monkeypatch, *engines())
    # the tiny VoxCPM2 holds 128 positions: its line capped well inside them
    values = {**defaults(node_id), "instruct" if qwen else "control": "a calm low voice", "seed": 11,
              "sample_text": "First sentence.\n  Second   sentence.\n", **({} if qwen else {"max_len": 32})}
    (audio,) = getattr(tts, node_id)().design(**values)
    (call,) = spoken
    assert (call.text, call.style, call.seed, call.rate) == ("First sentence. Second sentence.", "", 11, rate)
    assert call.lang == ("auto" if qwen else "")
    # the clip as the engine spoke it: mono, at its own rate, not normalised
    assert audio["sample_rate"] == rate and audio["waveform"].dtype == torch.float32
    assert audio["waveform"].shape == (1, 1, len(call.samples)) and torch.equal(audio["waveform"][0, 0], call.samples)


def test_a_design_node_needs_a_sample(monkeypatch, tmp_path):
    tts_fakes.install(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="write the passage"):
        tts.BCVVoxCPM2VoiceDesign().design(**{**defaults("BCVVoxCPM2VoiceDesign"), "control": "calm",
                                               "sample_text": " \n "})


def test_a_wrong_config_raises():
    with pytest.raises(TypeError, match="qwen3_tts_clone node takes Qwen3CloneConfig, Qwen3Settings"):
        tts.make_voice("qwen3_tts_clone", [tts.Qwen3CustomVoiceConfig(), tts.Qwen3Settings()])


class Recorder:
    """A TTS engine that records what make_voice gets and speaks a ramp of 2400 samples at 24 kHz."""
    made = []

    def make_voice(self, settings, reference):
        Recorder.made.append((settings, reference))
        return {"engine": "recorder", "settings": settings, "lang": "", "seed": settings["seed"]}

    def speak(self, voice, text, lang, style, seed):
        return torch.linspace(-0.5, 0.5, 2400), 24000


@pytest.fixture
def recorder(monkeypatch):
    """Recorder, registered under each name in `engines`: register(*engines)."""
    Recorder.made = []

    def register(*engines):
        for engine in engines:
            monkeypatch.setitem(tts.registry._entries["tts_engine"], engine, tts.registry.Entry(Recorder))
        return Recorder

    return register


def test_the_design_sample_feeds_a_clone(recorder):
    recorder("qwen3_tts")
    (sample,) = tts.BCVQwen3TTSVoiceDesign().design(**{**defaults("BCVQwen3TTSVoiceDesign"), "instruct": "warm",
                                                       "sample_text": "A short passage."})
    (voice,) = tts.BCVQwen3TTSClone().voice(reference_audio=sample, reference_text="A short passage.",
                                            **defaults("BCVQwen3TTSClone"))
    (_, design), (settings, reference) = Recorder.made
    assert design is None and reference is sample and settings["reference_text"] == "A short passage."
    assert sample["sample_rate"] == 24000 and torch.equal(sample["waveform"][0, 0], torch.linspace(-0.5, 0.5, 2400))


@pytest.mark.parametrize("node_id, engine", [("BCVZonos3Clone", "zonos3"), ("BCVZonos3Voice", "zonos3"),
                                             ("BCVIndexTTSClone", "indextts2")])
def test_the_new_voice_nodes_hand_their_widgets_and_inputs_to_their_engine(recorder, node_id, engine):
    recorder(engine)
    kind, reference, optional = VOICE_NODES[node_id]
    values = {**defaults(node_id), "seed": 9}
    clip = tts_fakes.reference(seconds=0.5) if reference else None
    inputs = {} if clip is None else {"reference_audio": clip}
    (voice,) = getattr(tts, node_id)().voice(**inputs, **values)
    expected = {**config_defaults(kind), "seed": 9}
    if "emotion_audio" in optional:
        expected["emotion_audio"] = None
    assert Recorder.made == [(expected, clip)] and voice["settings"] == expected
    if "emotion_audio" in optional:
        emotion = tts_fakes.reference(seconds=0.25)
        getattr(tts, node_id)().voice(reference_audio=clip, emotion_audio=emotion, **values)
        assert Recorder.made[1][0]["emotion_audio"] is emotion


def test_the_speech_router_node(monkeypatch, tmp_path):
    inputs = spec("BCVSpeechRouter")
    assert list(inputs["required"]) == ["script", "voice_1", "routes", "sample_rate"]
    assert list(inputs["optional"]) == ["voice_2", "voice_3", "voice_4"]
    assert inputs["required"]["script"][0] == "BCV_SCRIPT" and inputs["required"]["voice_1"][0] == "BCV_TTS_VOICE"
    assert defaults("BCVSpeechRouter") == {"routes": "*|* = 1", "sample_rate": 48000}
    assert inputs["required"]["routes"][1]["multiline"] is True
    cls = tts.BCVSpeechRouter
    assert cls.RETURN_TYPES == ("BCV_SPEECH", "AUDIO") and cls.RETURN_NAMES == ("speech", "audio")

    tts_fakes.install(monkeypatch, tmp_path)
    qwen3_tts_fakes.place("1.7B-CustomVoice")
    voxcpm2_fakes.place()
    spoken = tts_fakes.record_speech(monkeypatch, *engines())
    (one,) = tts.BCVQwen3TTSCustomVoice().voice(**defaults("BCVQwen3TTSCustomVoice"))
    (three,) = tts.BCVVoxCPM2Clone().voice(reference_audio=tts_fakes.reference(seconds=0.05),
                                           **{**defaults("BCVVoxCPM2Clone"), "control": "calm"})
    script = tts.parse_script("[A|en] Hello.\n[B|tr] Merhaba.")
    speech, audio = cls().route(script, one, "A|* = 1\nB|* = 3", 44100, voice_3=three)
    assert audio is speech["audio"] and audio["sample_rate"] == 44100 and audio["waveform"].dtype == torch.float32
    assert [l["text"] for l in speech["lines"]] == ["Hello.", "Merhaba."]
    assert [(c.engine, c.text) for c in spoken] == [("qwen3_tts", "Hello."), ("voxcpm2", "Merhaba.")]
    with pytest.raises(ValueError, match="voice_2, which is not connected"):
        cls().route(script, one, "A|* = 1\nB|* = 2", 44100, voice_3=three)
