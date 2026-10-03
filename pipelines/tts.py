"""The voice nodes' settings, one config dataclass per TTS engine (the node's widgets are generated
from it), and the voice they make: the engine (models/<engine>/, by its tts_engine registry name)
loads its model, computes the speaker prompt from the reference once, and returns the voice handle
(libs/script.TtsVoice) the speech router speaks lines with."""
import dataclasses
from dataclasses import dataclass, field

from ..models.breezyvoice.engine import BOPOMOFO, RARE
from ..models.chatterbox.engine import MODELS as CHATTERBOX_MODELS
from ..models.qwen3_tts.engine import ATTENTIONS, DTYPES, MODELS as QWEN3_MODELS, RUNTIMES, TRANSFORMERS
from ..models.voxcpm2.engine import CONTROLLED_CLONE, MODES as VOXCPM2_MODES

SEED_MAX = 0xFFFFFFFF


def _number(default, lo, hi, step, doc):
    return field(default=default, metadata={"min": lo, "max": hi, "step": step, "tooltip": doc})


def _choice(default, choices, doc):
    return field(default=default, metadata={"choices": tuple(choices), "tooltip": doc})


def _text(default, doc):
    return field(default=default, metadata={"tooltip": doc})


def _flag(default, doc):
    return field(default=default, metadata={"tooltip": doc})


def _seed():
    return _number(0, 0, SEED_MAX, 1, "Line k of the script is generated with seed + k, so a line comes out the "
                                      "same on every run.")


_LANGUAGE = ("Empty: each line is spoken in its own language (the script's). A code (zh-TW, pt-BR, tr, en, ...) "
             "speaks every line routed to this voice in that language.")


@dataclass
class ChatterboxVoiceConfig:
    """Chatterbox Multilingual V3 (models/chatterbox/engine.py)."""
    model: str = _choice("multilingual_v3", CHATTERBOX_MODELS,
                         "multilingual_v3: the 23-language V3 checkpoint (ResembleAI/chatterbox). pt_br: the "
                         "Brazilian Portuguese single-language pack (ResembleAI/Chatterbox-Multilingual-pt-br), "
                         "Portuguese lines only.")
    language: str = _text("", _LANGUAGE)
    exaggeration: float = _number(0.5, 0.25, 2.0, 0.05, "Emotion intensity; 0.5 is neutral. Expressive speech: about "
                                                       "0.7 with cfg_weight about 0.3.")
    cfg_weight: float = _number(0.5, 0.0, 1.0, 0.05, "Guidance (pace). 0 keeps the reference's accent out when it "
                                                    "speaks another language than the lines.")
    temperature: float = _number(0.8, 0.05, 5.0, 0.05, "Sampling temperature.")
    top_p: float = _number(0.95, 0.0, 1.0, 0.01, "Nucleus sampling: 0.95 is the official V3 Space's value (the pip "
                                                "package passes 1.0).")
    min_p: float = _number(0.05, 0.0, 1.0, 0.01, "Min-p sampling.")
    repetition_penalty: float = _number(1.2, 1.0, 2.0, 0.05, "Penalty on repeated speech tokens.")
    reference_vad: bool = _flag(True, "On: the reference is prepared as the official V3 Space prepares it: the speech "
                                      "Silero VAD finds, up to reference_seconds, with 10 ms fades, for both of the "
                                      "model's conditionings. Off: the pip package's raw first 10 s and 6 s.")
    reference_seconds: float = _number(6.0, 1.0, 10.0, 0.5, "With reference_vad: how much of the reference's speech "
                                                            "conditions the voice (the Space's 6 s).")
    watermark: bool = _flag(True, "Resemble AI's Perth watermark in every line, as the package applies it. Off: "
                                  "Perth's DummyWatermarker (rounds the samples to 5 decimals).")
    seed: int = _seed()


@dataclass
class Qwen3TTSVoiceConfig:
    """Qwen3-TTS (models/qwen3_tts/engine.py)."""
    model: str = _choice("1.7B-Base", QWEN3_MODELS,
                         "Base: clones reference_audio. VoiceDesign: the voice described in instruct. CustomVoice: "
                         "a built-in speaker (speaker), optionally steered by instruct (1.7B only).")
    runtime: str = _choice(TRANSFORMERS, RUNTIMES, "transformers: the official qwen_tts generate. cuda_graphs: the "
                                                   "faster-qwen3-tts runtime (CUDA graphs; CUDA only).")
    dtype: str = _choice("bfloat16", DTYPES, "The weights' precision.")
    attention: str = _choice("sdpa", ATTENTIONS, "The attention implementation.")
    language: str = _text("", _LANGUAGE + " auto lets the model pick.")
    reference_text: str = _text("", "Base: the reference's exact words (in-context cloning).")
    x_vector_only: bool = _flag(False, "Base: clone from the speaker embedding alone, without reference_text (less "
                                       "close, but no reference words leak into other languages).")
    instruct: str = _text("", "VoiceDesign: the voice, described in words. CustomVoice 1.7B: an optional style "
                              "instruction. A line's style is added after it.")
    speaker: str = _text("", "CustomVoice: the built-in speaker's name.")
    temperature: float = _number(0.9, 0.05, 2.0, 0.05, "Sampling temperature.")
    top_k: int = _number(50, 1, 1000, 1, "Top-k sampling.")
    top_p: float = _number(1.0, 0.0, 1.0, 0.01, "Nucleus sampling.")
    repetition_penalty: float = _number(1.05, 1.0, 2.0, 0.01, "Penalty on repeated codec tokens.")
    chars_per_second: float = _number(2.0, 0.5, 30.0, 0.1, "The slowest rate this voice speaks, in characters per "
                                                          "second: a line's token cap is its length at this rate "
                                                          "(at least 2 s). A line that reaches the cap raises "
                                                          "instead of coming out cut.")
    seed: int = _seed()


@dataclass
class VoxCPM2VoiceConfig:
    """VoxCPM2 (models/voxcpm2/engine.py). VoxCPM2 reads each line's language from its text."""
    mode: str = _choice(CONTROLLED_CLONE, VOXCPM2_MODES,
                        "design: the voice described in control, no reference. controlled_clone: reference_audio's "
                        "timbre, steered by control. ultimate_clone: reference_audio continued from its exact words "
                        "(reference_text).")
    control: str = _text("", "Written in parentheses before each line: design: the voice (\"a young woman, gentle "
                             "and sweet voice\"); controlled_clone: an optional style (\"slightly faster, cheerful "
                             "tone\"). A line's style is added after it.")
    reference_text: str = _text("", "ultimate_clone: the reference's exact words.")
    ultimate_reference: bool = _flag(True, "ultimate_clone: the reference also as the isolated voice reference, as "
                                           "the official README advises for better similarity.")
    cfg_value: float = _number(2.0, 0.1, 10.0, 0.1, "Guidance scale.")
    inference_timesteps: int = _number(10, 1, 100, 1, "Diffusion steps per patch.")
    min_len: int = _number(2, 1, 1000, 1, "The shortest line, in model tokens.")
    max_len: int = _number(4096, 16, 8192, 16, "The longest line, in model tokens (6.25 per second).")
    normalize: bool = _flag(False, "Run the package's text normaliser (numbers, symbols) before speaking.")
    retry_badcase: bool = _flag(True, "Speak a line again (whole) when its audio is far too long for its text.")
    retry_badcase_max_times: int = _number(3, 0, 10, 1, "How many times a line is spoken again at most.")
    retry_badcase_ratio_threshold: float = _number(6.0, 1.0, 20.0, 0.5, "Audio-to-text length ratio above which a "
                                                                        "line is spoken again.")
    optimize: bool = _flag(True, "torch.compile the model when it loads (CUDA only); slower first load, faster lines.")
    seed: int = _seed()


@dataclass
class BreezyVoiceVoiceConfig:
    """BreezyVoice (models/breezyvoice/engine.py): Taiwanese Mandarin."""
    reference_text: str = _text("", "The reference's exact words (BreezyVoice clones from the reference and its "
                                     "transcript).")
    bopomofo: str = _choice(RARE, BOPOMOFO, "rare: rare characters and uncommon readings of polyphones get their "
                                            "bopomofo (G2PW) appended, as BreezyVoice's own script does. off: the "
                                            "text as written; a reading you write after a character (好[:ㄏㄠ3]) is "
                                            "kept either way.")
    seed: int = _seed()


# the voice node of each engine: its config and its tts_engine registry name
CONFIGS = {
    "chatterbox": ChatterboxVoiceConfig,
    "qwen3_tts": Qwen3TTSVoiceConfig,
    "voxcpm2": VoxCPM2VoiceConfig,
    "breezyvoice": BreezyVoiceVoiceConfig,
}


def tts_engine(name):
    """The TTS engine registered as `name` (models/__init__.py imports the engines' packages)."""
    from ..models.common import registry

    if name not in registry.names("tts_engine"):
        raise ValueError(f"unknown TTS engine {name!r}; expected one of {', '.join(registry.names('tts_engine'))}.")
    return registry.get("tts_engine", name).implementation()


def make_voice(name, config, reference=None):
    """The voice of engine `name` with `config` (its CONFIGS dataclass), cloned from `reference`
    (AUDIO) when given."""
    if not isinstance(config, CONFIGS[name]):
        raise TypeError(f"the {name} voice takes a {CONFIGS[name].__name__}, got {type(config).__name__}.")
    return tts_engine(name).make_voice(dataclasses.asdict(config), reference)
