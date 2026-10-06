"""nodes/tts.py: Script Parse, the voice nodes, the design nodes and the Speech Router: their widgets (each
node's are its configs' fields; a clone node's reference_audio required and first, its reference_text
optional), their defaults where an official source sets them, the types they pass, and one run of each
through the fake engine libraries of tests/tts_fakes.py."""
import dataclasses

import pytest
import torch

import tts_fakes
from names import spec
from tts_fakes import tts

# node -> (kind, where its reference_audio is: "required", "optional" or None)
VOICE_NODES = {
    "BCVQwen3TTSClone": ("qwen3_tts_clone", "required"),
    "BCVQwen3TTSCustomVoice": ("qwen3_tts_custom_voice", None),
    "BCVVoxCPM2Clone": ("voxcpm2_clone", "required"),
    "BCVBreezyVoiceVoice": ("breezyvoice", "optional"),
}
DESIGN_NODES = {"BCVQwen3TTSVoiceDesign": "qwen3_tts_design", "BCVVoxCPM2VoiceDesign": "voxcpm2_design"}
MULTILINE = ("reference_text", "instruct", "control", "sample_text")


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
            if options[0] == "AUDIO":
                continue
            assert options[1].get("tooltip"), name
            assert options[1].get("multiline", False) == (name in MULTILINE), name


def test_the_script_default_lang_select():
    # every language a pack TTS engine speaks (Qwen3-TTS 10, VoxCPM2 30, BreezyVoice zh / en), and zh-TW and pt-BR
    choices = spec("BCVScriptParse")["required"]["default_lang"][0]
    assert choices == list(tts.SCRIPT_LANGUAGES)
    codes = list(tts.SCRIPT_LANGUAGES.values())
    assert codes == sorted(codes) and len(codes) == 32
    assert set(codes) == {*tts.qwen3.CODES, *tts.voxcpm2.LANGUAGES, "zh", "en", "zh-TW", "pt-BR"}
    assert len(tts.voxcpm2.LANGUAGES) == 30
    assert {"zh-TW — Chinese (Taiwan)", "pt-BR — Portuguese (Brazil)", "en — English", "my — Burmese"} <= set(choices)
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
    kind, reference = VOICE_NODES[node_id]
    inputs = spec(node_id)
    widgets = [name for part in ("required", "optional") for name in inputs.get(part, {})
               if inputs[part][name][0] != "AUDIO"]
    assert sorted(widgets) == sorted(config_fields(kind))
    assert defaults(node_id, "required", "optional") == config_defaults(kind)
    if reference == "required":
        assert list(inputs["required"])[0] == "reference_audio" and inputs["required"]["reference_audio"][0] == "AUDIO"
        assert list(inputs["optional"]) == ["reference_text"] and inputs["optional"]["reference_text"][0] == "STRING"
        assert list(inputs["required"])[1:] == [f for f in config_fields(kind) if f != "reference_text"]
    elif reference == "optional":
        assert list(inputs["optional"]) == ["reference_audio"] and list(inputs["required"]) == config_fields(kind)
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
    assert spec("BCVQwen3TTSClone")["required"]["model"][0] == ["1.7B-Base", "0.6B-Base"]
    assert spec("BCVQwen3TTSCustomVoice")["required"]["model"][0] == ["1.7B-CustomVoice", "0.6B-CustomVoice"]
    assert spec("BCVVoxCPM2Clone")["required"]["mode"][0] == ["controlled_clone", "ultimate_clone"]


@pytest.mark.parametrize("node_id, first", [("BCVQwen3TTSClone", "per line — each line's own language"),
                                            ("BCVQwen3TTSCustomVoice", "per line — each line's own language"),
                                            ("BCVQwen3TTSVoiceDesign", "auto — the model picks")])
def test_the_qwen3_language_select(node_id, first):
    language = spec(node_id)["required"]["language"]
    assert language[0] == [first, *tts.qwen3.LANGUAGE_LABELS] and language[1]["default"] == first
    assert len(language[0]) == 11 and language[0][1] == "zh — Chinese" and language[0][-1] == "it — Italian"


def test_voxcpm2_has_no_language_widget():
    for node_id in ("BCVVoxCPM2Clone", "BCVVoxCPM2VoiceDesign"):
        inputs = spec(node_id)
        assert not {"language", "lang"} & {*inputs["required"], *inputs.get("optional", {})}
        assert "reads" in getattr(tts, node_id).DESCRIPTION and "no language setting" in getattr(tts, node_id).DESCRIPTION


def test_the_custom_voice_speaker_select():
    speaker = spec("BCVQwen3TTSCustomVoice")["required"]["speaker"]
    assert speaker[0] == list(tts.qwen3.SPEAKER_LABELS)
    assert speaker[0][1] == "Serena — Chinese, warm, gentle young female"
    assert speaker[1]["default"] == "Vivian — Chinese, bright, slightly edgy young female"
    assert "all 10 Qwen3-TTS languages" in speaker[1]["tooltip"]
    assert "1.7B" in spec("BCVQwen3TTSCustomVoice")["required"]["instruct"][1]["tooltip"]


def test_the_official_defaults():
    for node_id in ("BCVQwen3TTSClone", "BCVQwen3TTSCustomVoice", "BCVQwen3TTSVoiceDesign"):
        qwen = defaults(node_id)
        assert qwen["runtime"] == "cuda_graphs" and not {"dtype", "attention"} & set(qwen)
        assert (qwen["temperature"], qwen["top_k"], qwen["top_p"], qwen["repetition_penalty"]) == (0.9, 50, 1.0, 1.05)
    assert defaults("BCVQwen3TTSClone")["model"] == "1.7B-Base"
    assert defaults("BCVQwen3TTSCustomVoice")["model"] == "1.7B-CustomVoice"
    assert defaults("BCVQwen3TTSVoiceDesign")["language"] == "auto — the model picks"
    for node_id in ("BCVVoxCPM2Clone", "BCVVoxCPM2VoiceDesign"):
        vox = defaults(node_id)
        assert (vox["cfg_value"], vox["inference_timesteps"], vox["max_len"]) == (2.0, 10, 4096)
    assert defaults("BCVVoxCPM2Clone")["mode"] == "controlled_clone"
    assert defaults("BCVBreezyVoiceVoice") == {"reference_text": "", "bopomofo": "rare", "seed": 0}


def test_the_clone_nodes_make_their_voices(monkeypatch, tmp_path):
    fake = tts_fakes.install(monkeypatch, tmp_path)
    reference = tts_fakes.reference()
    (voice,) = tts.BCVQwen3TTSClone().voice(reference_audio=reference, reference_text="words",
                                            **defaults("BCVQwen3TTSClone"))
    assert voice["engine"] == "qwen3_tts" and voice["model"] == "1.7B-Base" and voice["params"]["mode"] == "clone"
    assert fake.named("create_voice_clone_prompt")[0]["ref_text"] == "words"
    # reference_text is optional: without it the voice is cloned from the speaker embedding
    tts.BCVQwen3TTSClone().voice(reference_audio=reference, **defaults("BCVQwen3TTSClone"))
    assert fake.named("create_voice_clone_prompt")[1]["x_vector_only_mode"] is True
    (vox,) = tts.BCVVoxCPM2Clone().voice(reference_audio=reference, **{**defaults("BCVVoxCPM2Clone"),
                                                                        "control": "calm"})
    assert vox["engine"] == "voxcpm2" and vox["params"]["mode"] == "controlled_clone" and vox["prompt"] is not None
    (ultimate,) = tts.BCVVoxCPM2Clone().voice(reference_audio=reference, reference_text="the words",
                                              **{**defaults("BCVVoxCPM2Clone"), "mode": "ultimate_clone"})
    assert ultimate["params"]["mode"] == "ultimate_clone"
    assert fake.named("build_prompt_cache")[1]["prompt_text"] == "the words"


def test_the_custom_voice_node_maps_its_speaker_and_keeps_its_language(monkeypatch, tmp_path):
    fake = tts_fakes.install(monkeypatch, tmp_path)
    values = {**defaults("BCVQwen3TTSCustomVoice"), "speaker": tts_fakes.speaker("Ono_Anna"),
              "language": "ja — Japanese"}
    (voice,) = tts.BCVQwen3TTSCustomVoice().voice(**values)
    assert voice["params"]["speaker"] == "Ono_Anna" and voice["lang"] == "ja"
    tts.speak(tts.parse_script("[A|en] Hello."), {1: voice}, "*|* = 1", 24000)
    call = fake.named("generate_custom_voice")[0]
    assert (call["speaker"], call["language"]) == ("Ono_Anna", "Japanese")


@pytest.mark.parametrize("node_id, call, rate", [("BCVQwen3TTSVoiceDesign", "generate_voice_design", 24000),
                                                 ("BCVVoxCPM2VoiceDesign", "generate_with_prompt_cache", 48000)])
def test_a_design_node_speaks_its_sample_once_as_one_passage(monkeypatch, tmp_path, node_id, call, rate):
    fake = tts_fakes.install(monkeypatch, tmp_path)
    description = "instruct" if node_id.startswith("BCVQwen3") else "control"
    values = {**defaults(node_id), description: "a calm low voice", "seed": 11,
              "sample_text": "First sentence.\n  Second   sentence.\n"}
    (audio,) = getattr(tts, node_id)().design(**values)
    calls = fake.named(call)
    assert len(calls) == 1 and calls[0]["seed"] == 11
    text = calls[0]["text"] if call == "generate_voice_design" else calls[0]["target_text"]
    assert text.endswith("First sentence. Second sentence.")
    assert audio["sample_rate"] == rate and audio["waveform"].dtype == torch.float32
    assert audio["waveform"].shape[:2] == (1, 1) and audio["waveform"].shape[-1] > 0
    # the clip as generated: the fake's ramp from -0.5 to 0.5, not normalised
    assert audio["waveform"].min() == -0.5 and audio["waveform"].max() == 0.5
    if call == "generate_voice_design":
        assert calls[0]["instruct"] == "a calm low voice" and calls[0]["language"] == "Auto"
        assert fake.named("FasterQwen3TTS.from_pretrained")[0]["path"].endswith("Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    else:
        assert text == "(a calm low voice)First sentence. Second sentence." and calls[0]["prompt_cache"] is None


def test_a_design_node_needs_a_sample(monkeypatch, tmp_path):
    tts_fakes.install(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="write the passage"):
        tts.BCVVoxCPM2VoiceDesign().design(**{**defaults("BCVVoxCPM2VoiceDesign"), "control": "calm",
                                               "sample_text": " \n "})


def test_the_design_sample_feeds_a_clone(monkeypatch, tmp_path):
    fake = tts_fakes.install(monkeypatch, tmp_path)
    (sample,) = tts.BCVQwen3TTSVoiceDesign().design(**{**defaults("BCVQwen3TTSVoiceDesign"), "instruct": "warm",
                                                       "sample_text": "A short passage."})
    (voice,) = tts.BCVQwen3TTSClone().voice(reference_audio=sample, reference_text="A short passage.",
                                            **defaults("BCVQwen3TTSClone"))
    prompt = fake.named("create_voice_clone_prompt")[0]
    assert prompt["rate"] == 24000 and prompt["ref_text"] == "A short passage."
    torch.testing.assert_close(torch.from_numpy(prompt["wav"]), sample["waveform"][0, 0])
    assert voice["prompt"] is not None


def test_a_wrong_config_raises():
    with pytest.raises(TypeError, match="qwen3_tts_clone node takes Qwen3CloneConfig, Qwen3Settings"):
        tts.make_voice("qwen3_tts_clone", [tts.Qwen3CustomVoiceConfig(), tts.Qwen3Settings()])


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
    (one,) = tts.BCVQwen3TTSCustomVoice().voice(**defaults("BCVQwen3TTSCustomVoice"))
    (three,) = tts.BCVVoxCPM2Clone().voice(reference_audio=tts_fakes.reference(),
                                           **{**defaults("BCVVoxCPM2Clone"), "control": "calm"})
    script = tts.parse_script("[A|en] Hello.\n[B|tr] Merhaba.")
    speech, audio = cls().route(script, one, "A|* = 1\nB|* = 3", 44100, voice_3=three)
    assert audio is speech["audio"] and audio["sample_rate"] == 44100 and audio["waveform"].dtype == torch.float32
    assert [l["text"] for l in speech["lines"]] == ["Hello.", "Merhaba."]
    assert len(fake.named("generate_custom_voice")) == 1 and len(fake.named("generate_with_prompt_cache")) == 1
    with pytest.raises(ValueError, match="voice_2, which is not connected"):
        cls().route(script, one, "A|* = 1\nB|* = 2", 44100, voice_3=three)
