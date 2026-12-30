"""The speech nodes' settings, as config dataclasses (the nodes' widgets are generated from them), and
what the nodes make with them through the engine (models/<engine>/, by its tts_engine registry name):

- a voice (make_voice): the engine loads its model, computes the speaker prompt from the reference
  once, and returns the voice handle (libs/script.TtsVoice) the speech router speaks lines with;
- a designed voice's sample (design_sample): the engine's design mode speaks one passage once, as
  one AUDIO clip, the reference a clone node then takes. A design node is not a voice: designing
  again on every line would give every line another speaker.

Each engine's settings are split by one rule. The voice node keeps what defines the voice and what a user sets for
each voice: its inputs, the model, speaker or mode that picks it, the words that describe or steer it, its language,
the controls that change how it sounds (emotion, speaker mode, blend, pace) and its seed. What tunes how the engine
draws and bounds a line (the sampler, guidance scales and steps, the caps and retries, text normalisation, the output
stage, the precision) is the engine's Options node (Qwen3Options, VoxCPM2Options, Zonos3Options, IndexTTS2Options),
at upstream's defaults when it is not connected. An engine with several nodes keeps the settings they share in one
dataclass (Qwen3Settings, VoxCPM2Settings, Zonos3Settings) beside each node's own.

ZONOS3-Mini Voice Design (Zonos3DesignConfig, zonos3_design) is no design node of this kind: its steering controls
are fixed direction vectors, the same on every line, so its output plugs into a ZONOS3-Mini voice node."""
import dataclasses
import json
import math
from dataclasses import dataclass

from ..libs.config_widgets import choice, number, widget
from ..libs.script import language_labels
from ..models.indextts2.engine import (FROM_AUDIO as INDEXTTS2_FROM_AUDIO, FROM_REFERENCE as INDEXTTS2_FROM_REFERENCE,
                                       FROM_TEXT as INDEXTTS2_FROM_TEXT, FROM_VECTOR as INDEXTTS2_FROM_VECTOR,
                                       LANGUAGE_LABELS as INDEXTTS2_LANGUAGES, PER_LINE as INDEXTTS2_PER_LINE,
                                       PRECISIONS as INDEXTTS2_PRECISIONS, INT8 as INDEXTTS2_INT8)
from ..models.indextts2.gpt import MAX_CODES as INDEXTTS2_MAX_CODES
from ..models.qwen3_tts.engine import (AUTO as QWEN3_AUTO, CODES as QWEN3_CODES, FINE_TUNE_LANGUAGES,
                                       INT8 as QWEN3_INT8, LANGUAGE_LABELS as QWEN3_LANGUAGES, MODELS as QWEN3_MODELS,
                                       PER_LINE as QWEN3_PER_LINE, PRECISIONS as QWEN3_PRECISIONS, SPEAKER_LABELS)
from ..models.voxcpm2.engine import (CLONE_MODES as VOXCPM2_CLONE_MODES, CONTROLLED_CLONE, DESIGN as VOXCPM2_DESIGN,
                                     INT8 as VOXCPM2_INT8, LANGUAGES as VOXCPM2_LANGUAGES,
                                     PRECISIONS as VOXCPM2_PRECISIONS)
from ..models.zonos3 import steering as zonos3_steering
from ..models.zonos3.engine import (EMBEDDING as ZONOS3_EMBEDDING, INT8 as ZONOS3_INT8, LANGUAGES as ZONOS3_LANGUAGES,
                                    PRECISIONS as ZONOS3_PRECISIONS,
                                    PER_LINE as ZONOS3_PER_LINE, REFERENCE as ZONOS3_REFERENCE,
                                    SHORT_TEXT_MODES as ZONOS3_SHORT_TEXT, SPAN_FOLLOW_MODES as ZONOS3_SPAN_FOLLOW,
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
# a select's "nothing chosen"
NONE = "none"
# IndexTTS-2.5's emotion select: `audio` is upstream's two audio modes, told apart by emotion_audio being connected
INDEXTTS2_AUDIO = "audio"
INDEXTTS2_EMOTIONS = (INDEXTTS2_AUDIO, INDEXTTS2_FROM_VECTOR, INDEXTTS2_FROM_TEXT)
# the Voice Design's accent select: "<id> — <label>" -> the studio's accent id or the hidden Hindi one
ZONOS3_ACCENTS = {NONE: None, **{f"{aid} — {spec[0]}": aid for aid, spec in zonos3_steering.ACCENTS.items()},
                  **{f"{aid} — {spec[0]}": aid for aid, spec in zonos3_steering.HIDDEN_ACCENTS.items()}}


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


def _precision(default, choices, models="the language model's"):
    return choice(default, choices, f"INT8 ConvRot: {models} transformer block linears in ComfyUI core's int8 ConvRot "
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
    """The per-voice setting the Qwen3-TTS nodes share."""
    seed: int = _seed()


@dataclass
class Qwen3Options:
    """Qwen3-TTS Options: what the Qwen3-TTS nodes rarely change (models/qwen3_tts/engine.py): the models'
    generation_config, the cap, the precision."""
    temperature: float = number(0.9, 0.05, 2.0, 0.05, "Sampling temperature.")
    top_k: int = number(50, 1, 1000, 1, "Top-k sampling.")
    top_p: float = number(1.0, 0.0, 1.0, 0.01, "Nucleus sampling.")
    repetition_penalty: float = number(1.05, 1.0, 2.0, 0.01, "Penalty on repeated codec tokens.")
    chars_per_second: float = _chars_per_second("token")
    precision: str = _precision(QWEN3_INT8, QWEN3_PRECISIONS)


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
    """The per-voice setting the VoxCPM2 nodes share."""
    seed: int = _seed()


@dataclass
class VoxCPM2Options:
    """VoxCPM2 Options: what the VoxCPM2 nodes rarely change (models/voxcpm2/engine.py), voxcpm's defaults."""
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
    ultimate_reference: bool = widget(True, "VoxCPM2 Clone's ultimate_clone: the reference also as the isolated voice "
                                            "reference, as the official README advises for better similarity.")
    precision: str = _precision(VOXCPM2_INT8, VOXCPM2_PRECISIONS)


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


_ZONOS3_RAW = "the Voice Design's Who, Texture, Room, accent, persona and embedding-space emotion controls and blend"


@dataclass
class Zonos3CloneConfig:
    """ZONOS3-Mini Clone: reference_audio's voice, in either of Zyphra's speaker modes."""
    speaker_mode: str = choice(ZONOS3_EMBEDDING, (ZONOS3_EMBEDDING, ZONOS3_REFERENCE),
                               f"embedding: reference_audio's 192-d speaker embedding in the speaker row (MECT, in "
                               f"the main model file); {_ZONOS3_RAW} need it. reference: the clip itself, encoded by "
                               f"Zyphra's ZAC-1 encoder (a 4.8 GB download on first use) and placed before each line "
                               f"(Zyphra's default for an uploaded clip); the raw-space controls raise there.")


@dataclass
class Zonos3VoiceConfig:
    """ZONOS3-Mini Voice: one of Zyphra's released voices."""
    speaker: str = choice(next(iter(ZONOS3_SPEAKERS)), ZONOS3_SPEAKERS,
                          "One of Zyphra's 27 released voices, listed with its language, style and gender "
                          "(Zyphra's voices.json).")
    speaker_mode: str = choice(ZONOS3_REFERENCE, (ZONOS3_REFERENCE, ZONOS3_EMBEDDING),
                               f"reference: the voice's precomputed codec codes placed before each line (Zyphra's "
                               f"default). embedding: its stored speaker embedding in the speaker row; {_ZONOS3_RAW} "
                               f"need it.")


@dataclass
class Zonos3Settings:
    """The per-voice settings of the ZONOS3-Mini voice nodes (models/zonos3/engine.py), Zyphra's defaults. The model
    runs in BF16 alone (most of its weights are MoE experts, which int8 ConvRot does not hold), so no widget picks a
    precision."""
    language: str = choice(ZONOS3_PER_LINE, (ZONOS3_PER_LINE, *language_labels(ZONOS3_LANGUAGES)),
                           _LANGUAGE + " The language picks the text normalisation (numbers, dates, units written "
                                       "out); the model reads no language token.")
    speaking_rate: float = number(0.0, 0.0, 40.0, 0.5, "The pace, in UTF-8 bytes of text per second (about 6.5 to 30 "
                                                       "in speech); 0: unknown, the model's own pace.")
    blend: float = number(0.5, 0.0, 1.0, 0.05, "With blend_audio connected: how far the speaker embedding moves "
                                               "toward blend_audio's (a slerp; 0: this voice, 1: blend_audio's). "
                                               "Needs speaker_mode embedding.")
    seed: int = _seed()


@dataclass
class Zonos3Options:
    """ZONOS3-Mini Options: what the ZONOS3-Mini nodes rarely change (models/zonos3/engine.py Options and the
    sampler), Zyphra's defaults. 0 (or -1) on the condition and silence widgets is Zyphra's unknown / automatic."""
    cfg_scale: float = number(1.0, 1.0, 5.0, 0.05, "Speaker guidance: how strongly the line follows the voice; 1: "
                                                   "off (no second pass), Zyphra's default. Above 1, short_text is "
                                                   "skipped and laci refused.")
    temperature: float = number(0.75, 0.05, 2.0, 0.05, "Sampling temperature.")
    top_k: int = number(80, 1, 4098, 1, "Top-k sampling.")
    top_p: float = number(0.69, 0.0, 1.0, 0.01, "Nucleus sampling (0 or 1: off).")
    repetition_penalty: float = number(2.4, 1.0, 5.0, 0.05, "Penalty on codec tokens repeated in the last 96 frames.")
    min_p: float = number(0.0, 0.0, 1.0, 0.01, "Min-p sampling: tokens below this share of the likeliest one's "
                                               "probability are dropped; 0: off.")
    chars_per_second: float = _chars_per_second("frame")
    reference_seconds: float = number(60.0, 1.0, 60.0, 1.0, "speaker_mode reference: how many seconds of the clip (or "
                                                            "of a released voice's codes) go before each line; "
                                                            "Zyphra's 60 at most.")
    loudness: float = number(0.0, -40.0, 0.0, 0.5, "The loudness condition, in LUFS (the training data's run about "
                                                   "-30 to -16); 0: unknown, Zyphra's default.")
    fmax: int = number(0, 0, 22050, 50, "The bandwidth condition, the highest frequency in Hz (the training data's run "
                                        "about 8400 to 20000); 0: unknown, Zyphra's default.")
    silence_frames: int = number(-1, -1, 30, 1, "The silence frames each line's prompt ends with (15 a second); -1: "
                                                "Zyphra's 3, or none when the line starts at once.")
    start_immediately: bool = widget(False, "Start speaking at once: Zyphra's start marker before every line and no "
                                            "silence frames (a line that starts with the marker, U+E002, does so "
                                            "anyway).")
    text_normalization: bool = widget(True, "Write numbers, dates, currencies and units out before speaking "
                                            "(zyphra-textnorm), as the model was trained.")
    short_text: str = choice("auto", ZONOS3_SHORT_TEXT, "auto: a line of one or two words is generated with a filler "
                                                        "sentence and cut where the filler starts (Zyphra's default; "
                                                        "only without CFG); off: as it is.")
    laci: bool = widget(False, "LACI: each line read back while it is generated, a skipped, hallucinated or cut part "
                               "generated again (from the failure, with another seed). Runs without CFG: set cfg_scale "
                               "and the Voice Design's controls_cfg_scale to 1.")
    decode_context: bool = widget(False, "speaker_mode reference: decode each line after the tail of the reference "
                                         "codes (decode_context_frames), so its start continues the reference's "
                                         "sound.")
    decode_context_frames: int = number(30, 1, 300, 1, "With decode_context: the reference frames decoded before the "
                                                       "line (15 a second).")
    headroom_db: float = number(3.0, 0.0, 24.0, 0.5, "The output's headroom, in dB, before Zyphra's soft limiter above "
                                                     "-1 dBFS.")
    fade_out_ms: float = number(0.0, 0.0, 1000.0, 5.0, "A fade at each line's end, in ms; 0: none.")
    control_span_rate: float = number(1.0, 0.1, 5.0, 0.05, "The Voice Design's control_spans: the frames per character "
                                                           "they are placed by (follow rate); 1: the release model's "
                                                           "own, unsteered.")
    control_span_follow: str = choice("rate", ZONOS3_SPAN_FOLLOW, "The Voice Design's control_spans: rate places them by "
                                                                  "control_span_rate; reading follows the model's "
                                                                  "reading position (the language's alignment heads).")
    control_span_lead: float = number(1.0, 0.0, 10.0, 0.5, "control_span_follow reading: a span ramps in when the "
                                                           "reading is this many tokens before its first token.")
    control_span_lag: float = number(0.0, 0.0, 10.0, 0.5, "control_span_follow reading: a span ramps out this many "
                                                          "tokens after its last token.")
    precision: str = _precision(ZONOS3_INT8, ZONOS3_PRECISIONS, "the ZAC-1 codec's (its encoder's, its teacher's and "
                                                                "the full_mr decoder's)")


def _design_slider(name):
    """A Voice Design slider of the studio control `name` (steering.DESIGN): its range, 0 by default, its group,
    label, poles, safe range and effect note, and the speaker mode it works in."""
    group, poles, _, (low, high), (safe_low, safe_high) = zonos3_steering.DESIGN[name]
    label, effect = zonos3_steering.LABELS[name]
    pole = f"{poles[0]} (-) to {poles[1]} (+)" if poles else "0: off"
    space = ("Moves the speaker embedding: needs speaker_mode embedding." if group in zonos3_steering.EMBEDDING_GROUPS
             else "Hidden space: works in both speaker modes.")
    return number(0.0, float(low), float(high), 0.1, f"{group.title()}, {label}: {pole}; safe {safe_low:g} to "
                                                     f"{safe_high:g}. {effect}. {space}")


def _design_fields():
    """Zonos3DesignConfig's fields: the studio's sliders in its group order (who, accent, texture, room, delivery,
    mood), then the sets outside the studio bundle, steer then hold, controls CFG and the raw fields."""
    sliders = [(name, float, _design_slider(name)) for name in zonos3_steering.DESIGN]
    who = sum(1 for spec in zonos3_steering.DESIGN.values() if spec[0] == "who")
    accent = [
        ("accent", str, choice(NONE, ZONOS3_ACCENTS,
                               "Zyphra's studio accents (speaker-embedding directions: need speaker_mode embedding), "
                               "and Hindi in the hidden space (works in both speaker modes). " + "; ".join(
                                   f"{aid}: {effect}" for aid, effect in zonos3_steering.ACCENT_EFFECTS.items()))),
        ("accent_strength", float, number(1.0, 0.0, 2.0, 0.05, "The accent's dose; safe up to 1.5 (Mandarin's "
                                                               "most)."))]
    extra = [
        ("persona", str, choice(NONE, (NONE, *zonos3_steering.PERSONAS),
                                "One of Zyphra's persona presets over the speaker_traits set (speaker-embedding "
                                "directions: needs speaker_mode embedding); a persona is a different speaker by "
                                "design. " + "; ".join(f"{name}: " + ", ".join(f"{d} {v:g}" for d, v in doses.items())
                                                       for name, doses in zonos3_steering.PERSONAS.items()))),
        ("persona_strength", float, number(1.0, 0.0, 2.0, 0.05, "The persona's doses scaled; 1: Zyphra's preset.")),
        ("emotion", str, choice(NONE, (NONE, *zonos3_steering.EMOTIONS),
                                "One of the six EARS emotions against neutral, outside the studio's Mood group: "
                                "fearful, disgusted and surprised are only here.")),
        ("emotion_space", str, choice("hidden", tuple(zonos3_steering.EMOTION_SETS),
                                      "hidden: the language model's hidden space (ears_emotions; works in both speaker "
                                      "modes). embedding: the speaker embedding (speaker_emotions; moves the heard "
                                      "emotion most, at a larger cost to the voice; needs speaker_mode embedding).")),
        ("emotion_strength", float, number(2.0, 0.0, 4.0, 0.1, "The emotion's dose (Zyphra measured 2 and 4).")),
        ("steer_hold", float, number(0.35, 0.0, 1.0, 0.05, "Steer then hold: the hidden-space controls run at full dose "
                                                           "for steer_onset_seconds of speech, then ramp to this share "
                                                           "of it (the studio's 0.35; 1: constant). Pace and whisper "
                                                           "stay constant.")),
        ("steer_onset_seconds", float, number(4.0, 0.0, 60.0, 0.5, "Steer then hold: seconds of speech at full dose.")),
        ("steer_ramp_seconds", float, number(1.0, 0.0, 30.0, 0.25, "Steer then hold: seconds of the ramp to the hold.")),
        ("controls_cfg_scale", float, number(1.0, 1.0, 5.0, 0.05, "Controls CFG: each step also runs unsteered and the "
                                                                  "steering is pushed by this scale; 1: off.")),
        ("controls", str, widget("", "Advanced: raw controls as JSON, {\"<set>.<direction>\": dose, ...} (e.g. "
                                     "{\"mood.dominance\": 2, \"ears_moods.proud\": 3}), added to the sliders'. The "
                                     "bundle's sets: identity, pitch, accents_en, accents_l1, mandarin, "
                                     "mandarin_hidden, texture, room, delivery, expressive, disfluency, mood, emotions, "
                                     "emphasis_nv_nodur, speaker_traits, speaker_emotions, ears_emotions, "
                                     "accent_directions.")),
        ("control_spans", str, widget("", "Advanced: hidden-space controls on character ranges of each line this voice "
                                          "speaks, as JSON, [{\"start\": 0, \"end\": 12, \"controls\": "
                                          "{\"emphasis_nv_nodur.emphasis\": 4}}, ...] (ZONOS3-Mini Options places them: "
                                          "control_span_*)."))]
    return [*sliders[:who], *accent, *sliders[who:], *extra]


# ZONOS3-Mini Voice Design: Zyphra's steering controls (models/zonos3/steering.py), the studio's sliders and the sets
# outside the studio bundle, for a ZONOS3-Mini voice node; its fields made from the studio's table, never restated
Zonos3DesignConfig = dataclasses.make_dataclass("Zonos3DesignConfig", _design_fields())
Zonos3DesignConfig.__module__ = __name__


def _json_controls(text):
    """The raw controls JSON of the Voice Design: {"<set>.<direction>": dose}; {} for an empty text."""
    if not text.strip():
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"The Voice Design's controls is not JSON ({error}): write {{\"<set>.<direction>\": dose}}, "
                         f"e.g. {{\"mood.dominance\": 2}}.") from None
    if not isinstance(value, dict) or not all(
            isinstance(k, str) and "." in k and isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) for k, v in value.items()):
        raise ValueError("The Voice Design's controls maps \"<set>.<direction>\" to a finite dose, e.g. "
                         "{\"mood.dominance\": 2}.")
    return {k: float(v) for k, v in value.items()}


def _json_spans(text):
    """The control spans JSON of the Voice Design: [{"start", "end", "controls"}]; None for an empty text (the engine
    checks each span against its line)."""
    if not text.strip():
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"The Voice Design's control_spans is not JSON ({error}).") from None
    if not isinstance(value, list) or not all(
            isinstance(s, dict) and isinstance(s.get("start"), int) and isinstance(s.get("end"), int)
            and isinstance(s.get("controls"), dict) for s in value):
        raise ValueError("The Voice Design's control_spans is a list of {\"start\": first character, \"end\": the "
                         "character after the last, \"controls\": {\"<set>.<direction>\": dose}}.")
    return value


def zonos3_design(config):
    """The ZONOS3-Mini Voice Design's output (BCV_ZONOS3_DESIGN) of `config` (Zonos3DesignConfig): the engine Options
    keys it sets: the studio sliders (`design`, the non-zero ones), the studio accent (`accent`), the doses of the
    persona, the emotion, the hidden accent and the raw controls summed per direction (`controls`), `control_spans`,
    steer then hold and controls CFG."""
    values = dataclasses.asdict(config)
    controls = {}

    def add(doses, scale):
        for direction, dose in doses.items():
            controls[direction] = controls.get(direction, 0.0) + scale * float(dose)

    for name, choices in (("accent", ZONOS3_ACCENTS), ("persona", (NONE, *zonos3_steering.PERSONAS)),
                          ("emotion", (NONE, *zonos3_steering.EMOTIONS)),
                          ("emotion_space", zonos3_steering.EMOTION_SETS)):
        if values[name] not in choices:
            raise ValueError(f"The Voice Design's {name} is {values[name]!r}; pick one of: {'; '.join(choices)}.")
    accent = None
    accent_id = ZONOS3_ACCENTS[values["accent"]]
    if accent_id in zonos3_steering.ACCENTS:
        accent = (accent_id, float(values["accent_strength"]))
    elif accent_id is not None:
        add(zonos3_steering.HIDDEN_ACCENTS[accent_id][1], values["accent_strength"])
    if values["persona"] != NONE:
        add({f"{zonos3_steering.PERSONA_SET}.{d}": v for d, v in zonos3_steering.PERSONAS[values["persona"]].items()},
            values["persona_strength"])
    if values["emotion"] != NONE:
        add({f"{zonos3_steering.EMOTION_SETS[values['emotion_space']]}.{values['emotion']}": 1.0},
            values["emotion_strength"])
    add(_json_controls(values["controls"]), 1.0)
    return {"design": {name: float(values[name]) for name in zonos3_steering.DESIGN if values[name]},
            "accent": accent, "controls": {d: v for d, v in controls.items() if v},
            "control_spans": _json_spans(values["control_spans"]),
            **{key: float(values[key]) for key in ("steer_hold", "steer_onset_seconds", "steer_ramp_seconds",
                                                   "controls_cfg_scale")}}


def _weight(name):
    return number(0.0, 0.0, 1.0, 0.05, f"emotion vector: the weight of {name} (webui's slider; the sum is scaled to "
                                       f"0.8 at most).")


@dataclass
class IndexTTS2CloneConfig:
    """IndexTTS-2.5 Clone: reference_audio's voice and its emotion (models/indextts2/engine.py), upstream's
    defaults."""
    language: str = choice(INDEXTTS2_PER_LINE, (INDEXTTS2_PER_LINE, *INDEXTTS2_LANGUAGES), _LANGUAGE)
    emotion: str = choice(INDEXTTS2_AUDIO, INDEXTTS2_EMOTIONS,
                          "audio: emotion_audio's emotion when it is connected (by emotion_alpha), else "
                          "reference_audio's own. vector: the eight weights below. text: the weights QwenEmotion reads "
                          "in a text (each line's style, else emotion_text, else the line itself; its own model, "
                          "downloaded on first use).")
    emotion_alpha: float = number(1.0, 0.0, 1.0, 0.05, "How far the emotion moves from reference_audio's toward "
                                                       "emotion_audio's (audio, 1: emotion_audio's own) or the "
                                                       "vector's (vector, text).")
    happy: float = _weight("happy")
    angry: float = _weight("angry")
    sad: float = _weight("sad")
    afraid: float = _weight("afraid")
    disgusted: float = _weight("disgusted")
    melancholic: float = _weight("melancholic")
    surprised: float = _weight("surprised")
    calm: float = _weight("calm")
    emotion_text: str = widget("", "emotion text: the text QwenEmotion reads the emotion in for every line without a "
                                   "style; empty: each line's own text.")
    duration_factor: float = number(1.0, 0.5, 2.0, 0.05, "Stretches the speech: each line's mel frames times this "
                                                         "(1: upstream's length).")
    seed: int = _seed()


@dataclass
class IndexTTS2Options:
    """IndexTTS-2.5 Options: what the IndexTTS-2.5 node rarely changes (models/indextts2/engine.py), upstream's
    defaults."""
    temperature: float = number(0.8, 0.05, 2.0, 0.05, "Sampling temperature.")
    top_k: int = number(30, 1, 1000, 1, "Top-k sampling.")
    top_p: float = number(0.8, 0.0, 1.0, 0.01, "Nucleus sampling.")
    repetition_penalty: float = number(10.0, 1.0, 20.0, 0.1, "Penalty on repeated speech codes.")
    beams: int = number(3, 1, 10, 1, "Beam sampling width; 1: plain sampling (faster).")
    do_sample: bool = widget(True, "Sample the codes; off: greedy with 1 beam, beam search with more.")
    length_penalty: float = number(0.0, -2.0, 2.0, 0.1, "The beams' length penalty (above 0 favours longer lines).")
    max_codes: int = number(INDEXTTS2_MAX_CODES, 50, 1815, 1, "The most codes a line may take (25 a second; "
                                                              "upstream's 1500, the model's 1815 at most).")
    chars_per_second: float = _chars_per_second("code")
    text_normalization: bool = widget(True, "Run the language's text normaliser (numbers, symbols); off: only "
                                            "upstream's punctuation map and casing.")
    glossary: str = widget("", "Term readings as YAML (term: reading), applied in the Chinese and English normaliser "
                               "(upstream's glossary).")
    emotion_random: bool = widget(False, "vector and text emotions: the emotion rows drawn at random (once per voice, "
                                         "from its seed) instead of the ones nearest the speaker's style.")
    precision: str = _precision(INDEXTTS2_INT8, INDEXTTS2_PRECISIONS, "the GPT's, w2v-BERT's and QwenEmotion's")


# each voice node, by its kind: its engine (tts_engine registry name), its configs in widget order, its Options
VOICES = {
    "qwen3_tts_clone": ("qwen3_tts", (Qwen3CloneConfig, Qwen3Settings), Qwen3Options),
    "qwen3_tts_custom_voice": ("qwen3_tts", (Qwen3CustomVoiceConfig, Qwen3Settings), Qwen3Options),
    "voxcpm2_clone": ("voxcpm2", (VoxCPM2CloneConfig, VoxCPM2Settings), VoxCPM2Options),
    "zonos3_clone": ("zonos3", (Zonos3CloneConfig, Zonos3Settings), Zonos3Options),
    "zonos3_voice": ("zonos3", (Zonos3VoiceConfig, Zonos3Settings), Zonos3Options),
    "indextts2_clone": ("indextts2", (IndexTTS2CloneConfig,), IndexTTS2Options),
}
# each design node, by its kind: its engine, its configs, its Options, and the settings that pick the engine's design
# mode
DESIGNS = {
    "qwen3_tts_design": ("qwen3_tts", (Qwen3VoiceDesignConfig, Qwen3Settings), Qwen3Options,
                         {"model": QWEN3_DESIGN_MODEL}),
    "voxcpm2_design": ("voxcpm2", (VoxCPM2VoiceDesignConfig, VoxCPM2Settings), VoxCPM2Options,
                       {"mode": VOXCPM2_DESIGN}),
}


def node_configs(kind):
    """The config dataclasses of the speech node `kind` (a VOICES or DESIGNS key), in widget order."""
    return (VOICES.get(kind) or DESIGNS[kind])[1]


def node_options(kind):
    """The Options dataclass of the speech node `kind`'s engine (its Options node's)."""
    return (VOICES.get(kind) or DESIGNS[kind])[2]


def tts_engine(name):
    """The TTS engine registered as `name` (models/__init__.py imports the engines' packages)."""
    from ..models.common import registry

    if name not in registry.names("tts_engine"):
        raise ValueError(f"unknown TTS engine {name!r}; expected one of {', '.join(registry.names('tts_engine'))}.")
    return registry.get("tts_engine", name).implementation()


def _settings(kind, configs, options):
    """The engine settings of the speech node `kind` from its configs `configs` and its Options `options` (None: the
    defaults): their fields in one dict."""
    expected = node_configs(kind)
    if tuple(type(c) for c in configs) != expected:
        raise TypeError(f"the {kind} node takes {', '.join(c.__name__ for c in expected)}, got "
                        f"{', '.join(type(c).__name__ for c in configs)}.")
    options_class = node_options(kind)
    if options is None:
        options = options_class()
    elif type(options) is not options_class:
        raise TypeError(f"the {kind} node takes {options_class.__name__} (its engine's Options node), got "
                        f"{type(options).__name__}.")
    settings = {}
    for config in (*configs, options):
        settings.update(dataclasses.asdict(config))
    return settings


def zonos3_settings(settings):
    """ZONOS3-Mini's engine settings from its nodes' values: 0 on loudness and fmax and -1 on silence_frames as None
    (Zyphra's unknown / automatic), blend_audio and blend as the engine's blend (none without blend_audio), the Voice
    Design's keys (`design`, a BCV_ZONOS3_DESIGN) merged."""
    settings = dict(settings)
    design = settings.pop("design", None) or {}
    blend_audio, t = settings.pop("blend_audio", None), settings.pop("blend", None)
    settings["blend"] = None if blend_audio is None else {"reference": blend_audio, "t": t}
    for key in ("loudness", "fmax"):
        if settings.get(key) == 0:
            settings[key] = None
    if settings.get("silence_frames", 0) < 0:
        settings["silence_frames"] = None
    return {**settings, **design}


def _indextts2_settings(settings):
    """IndexTTS-2.5's engine settings: the emotion select's `audio` as emotion_audio's mode when it is connected,
    else the reference's own."""
    if settings["emotion"] == INDEXTTS2_AUDIO:
        settings = {**settings, "emotion": INDEXTTS2_FROM_AUDIO if settings.get("emotion_audio") is not None
                    else INDEXTTS2_FROM_REFERENCE}
    return settings


_ENGINE_SETTINGS = {"zonos3": zonos3_settings, "indextts2": _indextts2_settings}


def make_voice(kind, configs, reference=None, options=None, **inputs):
    """The voice of the voice node `kind` (a VOICES key) with `configs` (its config dataclasses, in order) and
    `options` (its engine's Options; None: the defaults), cloned from `reference` (AUDIO) when given; `inputs` are the
    node's other inputs the engine reads beside its settings (IndexTTS-2.5's emotion_audio, ZONOS3-Mini's design and
    blend_audio). The voice keeps the engine settings and the reference as its `source` (the speech router makes a
    fine-tune's voice from them)."""
    engine = VOICES[kind][0]
    settings = _ENGINE_SETTINGS.get(engine, dict)({**_settings(kind, configs, options), **inputs})
    voice = tts_engine(engine).make_voice(settings, reference)
    voice["source"] = {"settings": settings, "reference": reference}
    return voice


def one_passage(text):
    """`text` as one passage: its lines and runs of white space joined by single spaces."""
    passage = " ".join(text.split())
    if not passage:
        raise ValueError("The design node speaks sample_text: write the passage the designed voice speaks.")
    return passage


def design_sample(kind, configs, options=None):
    """The sample of the design node `kind` (a DESIGNS key) with `configs` and `options`: its sample_text, as one
    passage, spoken once by the engine's design mode with the configs' seed; AUDIO, mono, at the engine's own rate,
    as generated."""
    from ..libs.audio import audio_dict

    name, _, _, design = DESIGNS[kind]
    settings = {**_settings(kind, configs, options), **design}
    text = one_passage(settings.pop("sample_text"))
    engine = tts_engine(name)
    voice = engine.make_voice(settings, None)
    samples, rate = engine.speak(voice, text, voice["lang"], "", voice["seed"])
    return audio_dict(samples[None, None], rate)
