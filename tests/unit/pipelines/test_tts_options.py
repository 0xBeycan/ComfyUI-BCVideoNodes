"""pipelines/tts.py's Options and ZONOS3-Mini Voice Design: without an Options node every engine gets the settings the
voice nodes handed it before the split (so the same audio), an Options node's values reach the engine, a foreign
Options raises; ZONOS3-Mini's widget values as its engine reads them (Zyphra's unknowns, blend, the design merged) and
the Voice Design's controls (the studio's sliders and accents, the persona presets, the emotions outside the studio,
the hidden Hindi accent, the raw JSON) as doses of the bundle's direction ids; IndexTTS-2.5's emotion select."""
import dataclasses

import pytest

import tts_fakes
from tts_fakes import tts

# what each voice node handed its engine before the Options nodes (its widgets' defaults, seed 0): the same audio
BEFORE = {
    "qwen3_tts_clone": {"model": "1.7B-Base", "language": "per line — each line's own language", "reference_text": "",
                        "x_vector_only": False, "temperature": 0.9, "top_k": 50, "top_p": 1.0,
                        "repetition_penalty": 1.05, "chars_per_second": 2.0, "precision": "INT8 ConvRot", "seed": 0},
    "voxcpm2_clone": {"mode": "controlled_clone", "control": "", "reference_text": "", "ultimate_reference": True,
                      "cfg_value": 2.0, "inference_timesteps": 10, "min_len": 2, "max_len": 4096, "normalize": False,
                      "retry_badcase": True, "retry_badcase_max_times": 3, "retry_badcase_ratio_threshold": 6.0,
                      "precision": "INT8 ConvRot", "seed": 0},
    # the one change: cfg_scale at Zyphra's default, where the node handed 1.5 (test_the_official_defaults)
    "zonos3_clone": {"language": "per line — each line's own language", "speaking_rate": 0.0, "cfg_scale": 1.0,
                     "temperature": 0.75, "top_k": 80, "top_p": 0.69, "repetition_penalty": 2.4,
                     "chars_per_second": 2.0, "seed": 0},
    "indextts2_clone": {"emotion_alpha": 1.0, "language": "per line — each line's own language", "temperature": 0.8,
                        "top_k": 30, "top_p": 0.8, "repetition_penalty": 10.0, "beams": 3, "chars_per_second": 2.0,
                        "precision": "INT8 ConvRot", "seed": 0, "emotion_audio": None},
}


class Recorder:
    """A TTS engine that records the settings make_voice gets."""
    made = []

    def make_voice(self, settings, reference):
        Recorder.made.append(settings)
        return {"engine": "recorder", "lang": "", "seed": settings["seed"]}


@pytest.fixture
def recorder(monkeypatch):
    Recorder.made = []
    for engine in ("qwen3_tts", "voxcpm2", "zonos3", "indextts2"):
        monkeypatch.setitem(tts.registry._entries["tts_engine"], engine, tts.registry.Entry(Recorder))
    return Recorder


def made(kind, options=None, **inputs):
    *own, _ = tts_fakes.configs(kind)
    tts.make_voice(kind, own, None, options, **inputs)
    return Recorder.made[-1]


@pytest.mark.parametrize("kind", ["qwen3_tts_clone", "voxcpm2_clone"])
def test_without_options_the_engine_gets_the_settings_of_before(recorder, kind):
    assert made(kind) == BEFORE[kind]


def test_without_options_zonos3_reads_what_it_read_before(recorder):
    settings = made("zonos3_clone")
    assert {k: settings[k] for k in BEFORE["zonos3_clone"]} == BEFORE["zonos3_clone"]
    options = tts.zonos3.Options.of(settings)
    # each new key at the engine's own default, or at the value its None stands for
    assert options.speaker_mode == "embedding" and options.blend is None
    assert (options.control_span_rate, options.control_span_lead, options.control_span_lag) == (
        tts.steering.DEFAULT_FRAMES_PER_CHAR, 1.0, 0.0)
    span_follow = tts.zonos3.span_follow.FollowConfig()
    assert (span_follow.lead, span_follow.lag) == (1.0, 0.0)
    plain = dataclasses.replace(options, speaker_mode=None, control_span_rate=None, control_span_lead=None,
                                control_span_lag=None)
    assert plain == tts.zonos3.Options()
    assert tts.zonos3.Options.of(made("zonos3_voice")).speaker_mode == "reference"  # a voice's default, as before


def test_without_options_indextts2_reads_what_it_read_before(recorder):
    settings = made("indextts2_clone", emotion_audio=None)  # what the node hands on, connected or not
    assert {k: settings[k] for k in BEFORE["indextts2_clone"]} == BEFORE["indextts2_clone"]
    rest = {k: v for k, v in settings.items() if k not in BEFORE["indextts2_clone"]}
    # the engine's own defaults (what it filled in before), the emotion its default rule picks, upstream's code cap
    assert rest == {**tts.indextts2.DEFAULTS, "emotion": "reference_audio", "max_codes": tts.indextts2.gpt.MAX_CODES}


def test_an_options_node_reaches_the_engine(recorder):
    assert made("qwen3_tts_clone", tts.Qwen3Options(temperature=0.5, precision="BF16"))["temperature"] == 0.5
    assert made("voxcpm2_clone", tts.VoxCPM2Options(ultimate_reference=False))["ultimate_reference"] is False
    settings = made("indextts2_clone", tts.IndexTTS2Options(beams=1, glossary="AI: A I", max_codes=1815))
    assert (settings["beams"], settings["glossary"], settings["max_codes"]) == (1, "AI: A I", 1815)
    with pytest.raises(TypeError, match="qwen3_tts_clone node takes Qwen3Options .*got VoxCPM2Options"):
        made("qwen3_tts_clone", tts.VoxCPM2Options())


def test_zonos3_options_as_the_engine_reads_them(recorder):
    settings = made("zonos3_clone", tts.Zonos3Options(loudness=-23.0, fmax=11000, silence_frames=0, laci=True,
                                                     cfg_scale=1.0, min_p=0.05))
    assert (settings["loudness"], settings["fmax"], settings["silence_frames"]) == (-23.0, 11000, 0)
    assert (settings["laci"], settings["cfg_scale"], settings["min_p"]) == (True, 1.0, 0.05)
    unknown = made("zonos3_clone")
    assert (unknown["loudness"], unknown["fmax"], unknown["silence_frames"]) == (None, None, None)


def test_zonos3_blend_needs_blend_audio(recorder):
    clip = tts_fakes.reference(seconds=0.25)
    assert made("zonos3_clone", blend_audio=clip)["blend"] == {"reference": clip, "t": 0.5}
    assert made("zonos3_clone")["blend"] is None


def design(**changes):
    return tts.zonos3_design(tts.Zonos3DesignConfig(**changes))


def test_the_voice_designs_widgets_follow_the_studio():
    fields = [f.name for f in dataclasses.fields(tts.Zonos3DesignConfig)]
    studio = list(tts.steering.DESIGN)
    # the studio's 25 sliders in its order, the accent after the Who group, then the controls outside the studio
    assert len(studio) == 25 and fields[:4] == studio[:4] and fields[4:6] == ["accent", "accent_strength"]
    assert fields[6:27] == studio[4:]
    assert fields[27:] == ["persona", "persona_strength", "emotion", "emotion_space", "emotion_strength",
                           "steer_hold", "steer_onset_seconds", "steer_ramp_seconds", "controls_cfg_scale",
                           "controls", "control_spans"]
    gender = next(f for f in dataclasses.fields(tts.Zonos3DesignConfig) if f.name == "gender")
    assert (gender.default, gender.metadata["min"], gender.metadata["max"]) == (0.0, -3.0, 3.0)
    assert "needs speaker_mode embedding" in gender.metadata["tooltip"]
    calm = next(f for f in dataclasses.fields(tts.Zonos3DesignConfig) if f.name == "calm")
    assert "both speaker modes" in calm.metadata["tooltip"] and calm.metadata["max"] == 8.0


def test_the_default_design_steers_nothing():
    assert design() == {"design": {}, "accent": None, "controls": {}, "control_spans": None, "steer_hold": 0.35,
                        "steer_onset_seconds": 4.0, "steer_ramp_seconds": 1.0, "controls_cfg_scale": 1.0}


def test_a_design_is_the_doses_of_the_bundles_directions():
    out = design(gender=1.5, calm=4.0, accent="british — England", accent_strength=1.5,
                 persona="BBC newsreader", persona_strength=0.5, emotion="surprised", emotion_space="embedding",
                 emotion_strength=3.0, controls='{"mood.dominance": 2, "speaker_traits.clean": 0.5}',
                 control_spans='[{"start": 0, "end": 4, "controls": {"emphasis_nv_nodur.emphasis": 4}}]')
    assert out["design"] == {"gender": 1.5, "calm": 4.0} and out["accent"] == ("british", 1.5)
    # presets.json's BBC newsreader at half dose, the raw clean added to its own
    assert out["controls"] == {"speaker_traits.british": 0.75, "speaker_traits.authoritative": 1.5,
                               "speaker_traits.clean": 1.0 + 0.5, "speaker_emotions.surprised": 3.0,
                               "mood.dominance": 2.0}
    assert out["control_spans"] == [{"start": 0, "end": 4, "controls": {"emphasis_nv_nodur.emphasis": 4}}]
    hindi = design(accent="hindi_hidden — Hindi, hidden space", accent_strength=1.0, emotion="angry")
    assert hindi["accent"] is None
    assert hindi["controls"] == {"accent_directions.hin": 1.0, "ears_emotions.angry": 2.0}


@pytest.mark.parametrize("changes, message", [
    ({"controls": "{mood: 1}"}, "controls is not JSON"),
    ({"controls": '{"mood": 1}'}, "maps \"<set>.<direction>\" to a finite dose"),
    ({"controls": '{"mood.valence": true}'}, "finite dose"),
    ({"control_spans": '{"start": 0}'}, "control_spans is a list"),
    ({"accent": "klingon"}, "accent is 'klingon'"),
    ({"persona": "pirate"}, "persona is 'pirate'")])
def test_a_wrong_design_raises(changes, message):
    with pytest.raises(ValueError, match=message):
        design(**changes)


def test_a_design_reaches_the_zonos3_engine_as_its_options(recorder):
    steer = design(pace=-1.0, accent="spa — Spanish", controls='{"mood.dominance": 2}', steer_hold=1.0)
    settings = made("zonos3_voice", design=steer)
    # the Voice Design's keys in place of the input: its sliders are the engine's `design`
    assert settings["design"] == {"pace": -1.0} and settings["accent"] == ("spa", 1.0)
    options = tts.zonos3.Options.of(settings)
    assert options.design == {"pace": -1.0} and options.accent == ("spa", 1.0)
    assert options.controls == {"mood.dominance": 2.0} and options.steer_hold == 1.0
    assert tts.steering.design_doses(options.design, options.accent) == {"delivery.tempo": -1.0,
                                                                         "accents_l1.spa": 1.0}


def test_indextts2s_audio_emotion_is_the_reference_or_emotion_audio(recorder):
    assert made("indextts2_clone")["emotion"] == "reference_audio"
    clip = tts_fakes.reference(seconds=0.25)
    assert made("indextts2_clone", emotion_audio=clip)["emotion"] == "emotion_audio"
    *own, _ = tts_fakes.configs("indextts2_clone", emotion="vector", happy=0.6)
    tts.make_voice("indextts2_clone", own, None, None, emotion_audio=None)
    assert Recorder.made[-1]["emotion"] == "vector" and Recorder.made[-1]["happy"] == 0.6
