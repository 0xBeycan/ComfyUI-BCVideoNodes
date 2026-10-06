"""The speech nodes' settings, as config dataclasses (the nodes' widgets are generated from them), and
what the nodes make with them through the engine (models/<engine>/, by its tts_engine registry name):

- a voice (make_voice): the engine loads its model, computes the speaker prompt from the reference
  once, and returns the voice handle (libs/script.TtsVoice) the speech router speaks lines with;
- a designed voice's sample (design_sample): the engine's design mode speaks one passage once, as
  one AUDIO clip, the reference a clone node then takes. A design node is not a voice: designing
  again on every line would give every line another speaker.

An engine with several nodes keeps the settings they share in one dataclass (Qwen3Settings,
VoxCPM2Settings) beside each node's own."""
import dataclasses
from dataclasses import dataclass

from ..libs.config_widgets import choice, number, widget
from ..libs.script import language_labels
from ..models.breezyvoice.engine import BOPOMOFO, LANGUAGES as BREEZYVOICE_LANGUAGES, RARE
from ..models.qwen3_tts.engine import (AUTO as QWEN3_AUTO, CODES as QWEN3_CODES, CUDA_GRAPHS,
                                       LANGUAGE_LABELS as QWEN3_LANGUAGES, MODELS as QWEN3_MODELS,
                                       PER_LINE as QWEN3_PER_LINE, RUNTIMES, SPEAKER_LABELS)
from ..models.voxcpm2.engine import (CLONE_MODES as VOXCPM2_CLONE_MODES, CONTROLLED_CLONE, DESIGN as VOXCPM2_DESIGN,
                                     LANGUAGES as VOXCPM2_LANGUAGES)

SEED_MAX = 0xFFFFFFFF
# Script Parse's default_lang choices -> the code: every language a TTS engine of the pack speaks, and the region
# codes the pack routes on (zh-TW: BreezyVoice and Breeze-ASR-25; pt-BR), by code
SCRIPT_LANGUAGES = language_labels(sorted({*QWEN3_CODES, *VOXCPM2_LANGUAGES, *BREEZYVOICE_LANGUAGES, "zh-TW",
                                           "pt-BR"}))
SCRIPT_DEFAULT_LANGUAGE = "en — English"
# the Qwen3-TTS model of the design node
QWEN3_DESIGN_MODEL = "1.7B-VoiceDesign"


def _seed():
    return number(0, 0, SEED_MAX, 1, "The Speech Router speaks line k of the script with seed + k, so a line comes "
                                     "out the same on every run; a design node speaks its sample with seed.")


def _sample_text():
    return widget("", "The passage the designed voice speaks: aim for about 8-12 s of speech, not much more or less "
                      "(Qwen3-TTS Base clones from as little as 3 s; a longer reference only slows every line). "
                      "Multi-line text is spoken as one passage.")


def _reference_text(what):
    return widget("", f"The reference's exact words. {what}")


def _qwen3_language():
    """A Qwen3-TTS voice node's language: each line's own (the first choice) or one of the ten for every line."""
    return choice(QWEN3_PER_LINE, (QWEN3_PER_LINE, *QWEN3_LANGUAGES),
                  "per line: each line is spoken in its own language (the script's). A language: every line routed to "
                  "this voice is spoken in it.")


@dataclass
class Qwen3Settings:
    """The load and sampling settings of the Qwen3-TTS nodes (models/qwen3_tts/engine.py)."""
    runtime: str = choice(CUDA_GRAPHS, RUNTIMES, "cuda_graphs: the faster-qwen3-tts runtime (CUDA graphs, about 5x "
                                                 "faster). Without a CUDA device or without faster-qwen3-tts installed "
                                                 "it falls back to transformers, with a warning in the log. "
                                                 "transformers: the official qwen_tts generate.")
    temperature: float = number(0.9, 0.05, 2.0, 0.05, "Sampling temperature.")
    top_k: int = number(50, 1, 1000, 1, "Top-k sampling.")
    top_p: float = number(1.0, 0.0, 1.0, 0.01, "Nucleus sampling.")
    repetition_penalty: float = number(1.05, 1.0, 2.0, 0.01, "Penalty on repeated codec tokens.")
    chars_per_second: float = number(2.0, 0.5, 30.0, 0.1, "The slowest rate this voice speaks, in characters per "
                                                          "second: a line's token cap is its length at this rate "
                                                          "(at least 2 s). A line that reaches the cap raises "
                                                          "instead of coming out cut.")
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
    """Qwen3-TTS Clone: a Base model clones reference_audio."""
    model: str = choice("1.7B-Base", [m for m, mode in QWEN3_MODELS.items() if mode == "clone"],
                        "The Base model that clones reference_audio.")
    language: str = _qwen3_language()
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
    normalize: bool = widget(False, "Run the package's text normaliser (numbers, symbols) before speaking.")
    retry_badcase: bool = widget(True, "Speak a line again (whole) when its audio is far too long for its text.")
    retry_badcase_max_times: int = number(3, 1, 10, 1, "With retry_badcase: how many times a line is spoken at most, "
                                                       "the first time included (1: never again).")
    retry_badcase_ratio_threshold: float = number(6.0, 1.0, 20.0, 0.5, "Audio-to-text length ratio above which a "
                                                                       "line is spoken again.")
    optimize: bool = widget(True, "torch.compile the model when it loads (CUDA only); slower first load, faster lines.")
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
class BreezyVoiceVoiceConfig:
    """BreezyVoice (models/breezyvoice/engine.py): Taiwanese Mandarin."""
    reference_text: str = widget("", "The reference's exact words (BreezyVoice clones from the reference and its "
                                     "transcript).")
    bopomofo: str = choice(RARE, BOPOMOFO, "rare: rare characters and uncommon readings of polyphones get their "
                                           "bopomofo (G2PW) appended, as BreezyVoice's own script does. off: the "
                                           "text as written; a reading you write after a character (好[:ㄏㄠ3]) is "
                                           "kept either way.")
    seed: int = _seed()


# each voice node, by its kind: its engine (tts_engine registry name) and its configs, in widget order
VOICES = {
    "qwen3_tts_clone": ("qwen3_tts", (Qwen3CloneConfig, Qwen3Settings)),
    "qwen3_tts_custom_voice": ("qwen3_tts", (Qwen3CustomVoiceConfig, Qwen3Settings)),
    "voxcpm2_clone": ("voxcpm2", (VoxCPM2CloneConfig, VoxCPM2Settings)),
    "breezyvoice": ("breezyvoice", (BreezyVoiceVoiceConfig,)),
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


def make_voice(kind, configs, reference=None):
    """The voice of the voice node `kind` (a VOICES key) with `configs` (its config dataclasses, in order), cloned
    from `reference` (AUDIO) when given."""
    return tts_engine(VOICES[kind][0]).make_voice(_settings(kind, configs), reference)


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
