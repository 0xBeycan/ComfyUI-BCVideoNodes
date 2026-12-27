"""The speech nodes' settings, as config dataclasses (the nodes' widgets are generated from them), and
what the nodes make with them through the engine (models/<engine>/, by its tts_engine registry name):

- a voice (make_voice): the engine loads its model, computes the speaker prompt from the reference
  once, and returns the voice handle (libs/script.TtsVoice) the speech router speaks lines with;
- a designed voice's sample (design_sample): the engine's design mode speaks one passage once, as
  one AUDIO clip, the reference a clone node then takes. A design node is not a voice: designing
  again on every line would give every line another speaker.

An engine with several nodes keeps the settings they share in one dataclass (Qwen3Settings,
VoxCPM2Settings, Zonos3Settings) beside each node's own."""
import dataclasses
from dataclasses import dataclass

from ..libs.config_widgets import choice, number, widget
from ..libs.script import language_labels
from ..models.indextts2.engine import (LANGUAGE_LABELS as INDEXTTS2_LANGUAGES, PER_LINE as INDEXTTS2_PER_LINE,
                                       PRECISIONS as INDEXTTS2_PRECISIONS, INT8 as INDEXTTS2_INT8)
from ..models.qwen3_tts.engine import (AUTO as QWEN3_AUTO, CODES as QWEN3_CODES, FINE_TUNE_LANGUAGES,
                                       INT8 as QWEN3_INT8, LANGUAGE_LABELS as QWEN3_LANGUAGES, MODELS as QWEN3_MODELS,
                                       PER_LINE as QWEN3_PER_LINE, PRECISIONS as QWEN3_PRECISIONS, SPEAKER_LABELS)
from ..models.voxcpm2.engine import (CLONE_MODES as VOXCPM2_CLONE_MODES, CONTROLLED_CLONE, DESIGN as VOXCPM2_DESIGN,
                                     INT8 as VOXCPM2_INT8, LANGUAGES as VOXCPM2_LANGUAGES,
                                     PRECISIONS as VOXCPM2_PRECISIONS)
from ..models.zonos3.engine import (LANGUAGES as ZONOS3_LANGUAGES, PER_LINE as ZONOS3_PER_LINE,
                                    SPEAKER_LABELS as ZONOS3_SPEAKERS)

SEED_MAX = 0xFFFFFFFF
# Script Parse's default_lang choices -> the code: every language a TTS engine of the pack speaks, and the region
# codes the pack routes on (zh-TW: Breeze-ASR-25; pt-BR), by code
SCRIPT_LANGUAGES = language_labels(sorted({*QWEN3_CODES, *FINE_TUNE_LANGUAGES.values(), *VOXCPM2_LANGUAGES,
                                           *ZONOS3_LANGUAGES, *INDEXTTS2_LANGUAGES.values(), "zh-TW", "pt-BR"}))
SCRIPT_DEFAULT_LANGUAGE = "en — English"
# the Qwen3-TTS model of the design node
QWEN3_DESIGN_MODEL = "1.7B-VoiceDesign"
_LANGUAGE = ("per line: each line is spoken in its own language (the script's). A language: every line routed to this "
             "voice is spoken in it.")


def _seed():
    return number(0, 0, SEED_MAX, 1, "The Speech Router speaks line k of the script with seed + k, so a line comes "
                                     "out the same on every run; a design node speaks its sample with seed. Every "
                                     "random draw of a line comes from one generator seeded so.")


def _sample_text():
    return widget("", "The passage the designed voice speaks: aim for about 8-12 s of speech, not much more or less "
                      "(Qwen3-TTS Base clones from as little as 3 s; a longer reference only slows every line). "
                      "Multi-line text is spoken as one passage.")


def _reference_text(what):
    return widget("", f"The reference's exact words. {what}")


def _precision(default, choices):
    return choice(default, choices, "INT8 ConvRot: the language model's block linears in ComfyUI core's int8 ConvRot "
                                    "format (smaller, on core's int8 kernels), every other layer as released. BF16: "
                                    "the weights as released.")


def _chars_per_second(unit):
    return number(2.0, 0.5, 30.0, 0.1, f"The slowest rate this voice speaks, in characters per second: a line's {unit} "
                                       f"cap is its length at this rate (at least 2 s). A line that reaches the cap "
                                       f"raises instead of coming out cut.")


def _qwen3_language(*extra):
    """A Qwen3-TTS voice node's language: each line's own (the first choice) or one of the ten for every line, then
    `extra` (the fine-tunes' own languages)."""
    return choice(QWEN3_PER_LINE, (QWEN3_PER_LINE, *QWEN3_LANGUAGES, *extra),
                  _LANGUAGE + (" tr — Turkish: only 0.6B-Turkish speaks it, and it speaks nothing else." if extra
                               else ""))


@dataclass
class Qwen3Settings:
    """The load and sampling settings of the Qwen3-TTS nodes (models/qwen3_tts/engine.py)."""
    temperature: float = number(0.9, 0.05, 2.0, 0.05, "Sampling temperature.")
    top_k: int = number(50, 1, 1000, 1, "Top-k sampling.")
    top_p: float = number(1.0, 0.0, 1.0, 0.01, "Nucleus sampling.")
    repetition_penalty: float = number(1.05, 1.0, 2.0, 0.01, "Penalty on repeated codec tokens.")
    chars_per_second: float = _chars_per_second("token")
    precision: str = _precision(QWEN3_INT8, QWEN3_PRECISIONS)
    seed: int = _seed()


@dataclass
class Qwen3VoiceDesignConfig:
    """Qwen3-TTS Voice Design: the 1.7B-VoiceDesign model speaks one sample of a voice described in words."""
    instruct: str = widget("", "The voice, described in words (age, gender, timbre, accent, manner).")
    sample_text: str = _sample_text()
    language: str = choice(QWEN3_AUTO, (QWEN3_AUTO, *QWEN3_LANGUAGES), "The sample's language, or auto: the model "
                                                                      "picks.")


@dataclass
class Qwen3CloneConfig:
    """Qwen3-TTS Clone: a Base model (or a fine-tune of one) clones reference_audio."""
    model: str = choice("1.7B-Base", [m for m, mode in QWEN3_MODELS.items() if mode == "clone"],
                        "The Base model that clones reference_audio. 0.6B-Turkish (erkamk/qwen3-0.6b-tr): Turkish "
                        "only, cloned from the speaker embedding alone (it reads neither reference_text nor "
                        "x_vector_only).")
    language: str = _qwen3_language(*FINE_TUNE_LANGUAGES)
    reference_text: str = _reference_text("Given: in-context cloning, closer to the reference. Empty: the voice is "
                                          "cloned from the speaker embedding alone (as x_vector_only).")
    x_vector_only: bool = widget(False, "Clone from the speaker embedding alone, even with reference_text (less "
                                        "close, but no reference words leak into other languages).")


@dataclass
class Qwen3CustomVoiceConfig:
    """Qwen3-TTS Custom Voice: a CustomVoice model's built-in speaker."""
    model: str = choice("1.7B-CustomVoice", [m for m, mode in QWEN3_MODELS.items() if mode == "custom_voice"],
                        "The CustomVoice model; only 1.7B takes instruct.")
    speaker: str = choice(next(iter(SPEAKER_LABELS)), SPEAKER_LABELS,
                          "The built-in speaker: its native language and character. Every speaker speaks all 10 "
                          "Qwen3-TTS languages, most naturally its native one.")
    language: str = _qwen3_language()
    instruct: str = widget("", "1.7B-CustomVoice only: an optional style instruction (the 0.6B model takes none). A "
                               "line's style is added after it.")


@dataclass
class VoxCPM2Settings:
    """The generation settings of the VoxCPM2 nodes (models/voxcpm2/engine.py)."""
    cfg_value: float = number(2.0, 0.1, 10.0, 0.1, "Guidance scale.")
    inference_timesteps: int = number(10, 1, 100, 1, "Diffusion steps per patch.")
    min_len: int = number(2, 1, 1000, 1, "The shortest line, in model tokens.")
    max_len: int = number(4096, 16, 8192, 16, "The longest line, in model tokens (6.25 per second).")
    normalize: bool = widget(False, "Run VoxCPM2's text normaliser (numbers, symbols) before speaking: optional "
                                    "packages, named with their install line when missing.")
    retry_badcase: bool = widget(True, "Speak a line again (whole) when its audio is far too long for its text.")
    retry_badcase_max_times: int = number(3, 1, 10, 1, "With retry_badcase: how many times a line is spoken at most, "
                                                       "the first time included (1: never again).")
    retry_badcase_ratio_threshold: float = number(6.0, 1.0, 20.0, 0.5, "Audio-to-text length ratio above which a "
                                                                       "line is spoken again.")
    precision: str = _precision(VOXCPM2_INT8, VOXCPM2_PRECISIONS)
    seed: int = _seed()


@dataclass
class VoxCPM2VoiceDesignConfig:
    """VoxCPM2 Voice Design: one sample of a voice described in words. VoxCPM2 reads the language from the text, so
    no node of it has a language widget."""
    control: str = widget("", "The voice, described in words (\"a young woman, gentle and sweet voice\"), written in "
                              "parentheses before the sample.")
    sample_text: str = _sample_text()


@dataclass
class VoxCPM2CloneConfig:
    """VoxCPM2 Clone: reference_audio's voice. VoxCPM2 reads each line's language from its text."""
    mode: str = choice(CONTROLLED_CLONE, VOXCPM2_CLONE_MODES,
                       "controlled_clone: reference_audio's timbre, steered by control. ultimate_clone: "
                       "reference_audio continued from its exact words (reference_text).")
    control: str = widget("", "controlled_clone: an optional style (\"slightly faster, cheerful tone\"), written in "
                              "parentheses before each line. A line's style is added after it.")
    reference_text: str = _reference_text("ultimate_clone needs them; controlled_clone does not read them.")
    ultimate_reference: bool = widget(True, "ultimate_clone: the reference also as the isolated voice reference, as "
                                            "the official README advises for better similarity.")


@dataclass
class Zonos3VoiceConfig:
    """ZONOS3-Mini Voice: one of Zyphra's released voices."""
    speaker: str = choice(next(iter(ZONOS3_SPEAKERS)), ZONOS3_SPEAKERS,
                          "One of Zyphra's 27 released voices, listed with its language, style and gender "
                          "(Zyphra's voices.json).")


@dataclass
class Zonos3Settings:
    """The generation settings of the ZONOS3-Mini nodes (models/zonos3/engine.py), Zyphra's defaults. The model runs
    in BF16 alone (most of its weights are MoE experts, which int8 ConvRot does not hold), so no widget picks a
    precision."""
    language: str = choice(ZONOS3_PER_LINE, (ZONOS3_PER_LINE, *language_labels(ZONOS3_LANGUAGES)),
                           _LANGUAGE + " The language picks the text normalisation (numbers, dates, units written "
                                       "out); the model reads no language token.")
    speaking_rate: float = number(0.0, 0.0, 40.0, 0.5, "The pace, in UTF-8 bytes of text per second (about 6.5 to 30 "
                                                       "in speech); 0: unknown, the model's own pace.")
    cfg_scale: float = number(1.5, 1.0, 5.0, 0.05, "Speaker guidance: how strongly the line follows the voice; 1: "
                                                   "off (no second pass).")
    temperature: float = number(0.75, 0.05, 2.0, 0.05, "Sampling temperature.")
    top_k: int = number(80, 1, 4098, 1, "Top-k sampling.")
    top_p: float = number(0.69, 0.0, 1.0, 0.01, "Nucleus sampling (0 or 1: off).")
    repetition_penalty: float = number(2.4, 1.0, 5.0, 0.05, "Penalty on codec tokens repeated in the last 96 frames.")
    chars_per_second: float = _chars_per_second("frame")
    seed: int = _seed()


@dataclass
class IndexTTS2CloneConfig:
    """IndexTTS-2.5 Clone: reference_audio's voice, its emotion from emotion_audio when connected
    (models/indextts2/engine.py); upstream's defaults."""
    emotion_alpha: float = number(1.0, 0.0, 1.0, 0.05, "With emotion_audio: how far the emotion moves from "
                                                       "reference_audio's toward emotion_audio's (1: emotion_audio's "
                                                       "own). Without it the reference's own emotion is used.")
    language: str = choice(INDEXTTS2_PER_LINE, (INDEXTTS2_PER_LINE, *INDEXTTS2_LANGUAGES), _LANGUAGE)
    temperature: float = number(0.8, 0.05, 2.0, 0.05, "Sampling temperature.")
    top_k: int = number(30, 1, 1000, 1, "Top-k sampling.")
    top_p: float = number(0.8, 0.0, 1.0, 0.01, "Nucleus sampling.")
    repetition_penalty: float = number(10.0, 1.0, 20.0, 0.1, "Penalty on repeated speech codes.")
    beams: int = number(3, 1, 10, 1, "Beam sampling width; 1: plain sampling (faster).")
    chars_per_second: float = _chars_per_second("code")
    precision: str = _precision(INDEXTTS2_INT8, INDEXTTS2_PRECISIONS)
    seed: int = _seed()


# each voice node, by its kind: its engine (tts_engine registry name) and its configs, in widget order
VOICES = {
    "qwen3_tts_clone": ("qwen3_tts", (Qwen3CloneConfig, Qwen3Settings)),
    "qwen3_tts_custom_voice": ("qwen3_tts", (Qwen3CustomVoiceConfig, Qwen3Settings)),
    "voxcpm2_clone": ("voxcpm2", (VoxCPM2CloneConfig, VoxCPM2Settings)),
    "zonos3_clone": ("zonos3", (Zonos3Settings,)),
    "zonos3_voice": ("zonos3", (Zonos3VoiceConfig, Zonos3Settings)),
    "indextts2_clone": ("indextts2", (IndexTTS2CloneConfig,)),
}
# each design node, by its kind: its engine, its configs, and the settings that pick the engine's design mode
DESIGNS = {
    "qwen3_tts_design": ("qwen3_tts", (Qwen3VoiceDesignConfig, Qwen3Settings), {"model": QWEN3_DESIGN_MODEL}),
    "voxcpm2_design": ("voxcpm2", (VoxCPM2VoiceDesignConfig, VoxCPM2Settings), {"mode": VOXCPM2_DESIGN}),
}


def node_configs(kind):
    """The config dataclasses of the speech node `kind` (a VOICES or DESIGNS key), in widget order."""
    return (VOICES.get(kind) or DESIGNS[kind])[1]


def tts_engine(name):
    """The TTS engine registered as `name` (models/__init__.py imports the engines' packages)."""
    from ..models.common import registry

    if name not in registry.names("tts_engine"):
        raise ValueError(f"unknown TTS engine {name!r}; expected one of {', '.join(registry.names('tts_engine'))}.")
    return registry.get("tts_engine", name).implementation()


def _settings(kind, configs):
    """The engine settings of the configs `configs` of the speech node `kind`: their fields in one dict."""
    expected = node_configs(kind)
    if tuple(type(c) for c in configs) != expected:
        raise TypeError(f"the {kind} node takes {', '.join(c.__name__ for c in expected)}, got "
                        f"{', '.join(type(c).__name__ for c in configs)}.")
    settings = {}
    for config in configs:
        settings.update(dataclasses.asdict(config))
    return settings


def make_voice(kind, configs, reference=None, **inputs):
    """The voice of the voice node `kind` (a VOICES key) with `configs` (its config dataclasses, in order), cloned
    from `reference` (AUDIO) when given; `inputs` are the node's other inputs the engine reads beside its settings
    (IndexTTS-2.5's emotion_audio). The voice keeps the settings and the reference as its `source` (the speech router
    makes a fine-tune's voice from them)."""
    settings = {**_settings(kind, configs), **inputs}
    voice = tts_engine(VOICES[kind][0]).make_voice(settings, reference)
    voice["source"] = {"settings": settings, "reference": reference}
    return voice


def one_passage(text):
    """`text` as one passage: its lines and runs of white space joined by single spaces."""
    passage = " ".join(text.split())
    if not passage:
        raise ValueError("The design node speaks sample_text: write the passage the designed voice speaks.")
    return passage


def design_sample(kind, configs):
    """The sample of the design node `kind` (a DESIGNS key) with `configs`: its sample_text, as one passage, spoken
    once by the engine's design mode with the configs' seed; AUDIO, mono, at the engine's own rate, as generated."""
    from ..libs.audio import audio_dict

    name, _, design = DESIGNS[kind]
    settings = {**_settings(kind, configs), **design}
    text = one_passage(settings.pop("sample_text"))
    engine = tts_engine(name)
    voice = engine.make_voice(settings, None)
    samples, rate = engine.speak(voice, text, voice["lang"], "", voice["seed"])
    return audio_dict(samples[None, None], rate)
