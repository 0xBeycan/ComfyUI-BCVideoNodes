"""The speech nodes: Script Parse (text -> BCV_SCRIPT), the voice nodes (-> BCV_TTS_VOICE: Qwen3-TTS Clone
and Custom Voice, VoxCPM2 Clone, ZONOS3-Mini Clone and Voice, IndexTTS-2.5 Clone), the design nodes (a voice
described in words -> one sample AUDIO, the reference a clone node takes: Qwen3-TTS and VoxCPM2 Voice Design),
each engine's Options node (the settings its nodes rarely change -> the nodes' optional `options`), ZONOS3-Mini
Voice Design (steering controls -> a ZONOS3-Mini voice node's `design`), and the Speech Router (script + voices ->
BCV_SPEECH and its AUDIO). The engines (models/<engine>/engine.py) are imported only when a voice or design node
runs; which settings go to the Options node: pipelines/tts.py."""

from ..libs.av_types import SCRIPT_TYPE, SPEECH_TYPE
from ..libs.script import VOICE_TYPE
from .common import AUDIO, _config, _ConfigNode

# the speech nodes' text widgets that hold sentences (or JSON / YAML)
_MULTILINE = ("reference_text", "instruct", "control", "sample_text", "emotion_text", "glossary", "controls",
              "control_spans")
_REFERENCE = ("AUDIO", {"tooltip": "The voice to clone: one clip of the speaker, alone, at 16 kHz or more."})
_QWEN3_REFERENCE = ("AUDIO", {"tooltip": "The voice to clone: one clip of the speaker, alone, at 16 kHz or more. Not "
                                         "connected: only for 0.6B-Base with hcfk/qwen3-tts-turkish attached by a TTS "
                                         "LoRA node, which then speaks the voice it learned."})
_EMOTION = ("AUDIO", {"tooltip": "Optional: a clip whose emotion the voice takes with emotion audio (emotion_alpha "
                                 "sets how far); not connected: the reference's own emotion."})
_DESIGN = ("BCV_ZONOS3_DESIGN", {"tooltip": "Optional: ZONOS3-Mini Voice Design's steering controls, on every line of "
                                            "this voice. Its Who, Texture, Room, accent, persona and embedding-space "
                                            "emotion controls need speaker_mode embedding."})
_BLEND = ("AUDIO", {"tooltip": "Optional: a second speaker's clip; the speaker embedding moves toward its embedding by "
                               "blend. Needs speaker_mode embedding."})
# the engines' Options types, each the output of its Options node and an optional input of its nodes
QWEN3_OPTIONS = "BCV_QWEN3_TTS_OPTIONS"
VOXCPM2_OPTIONS = "BCV_VOXCPM2_OPTIONS"
ZONOS3_OPTIONS = "BCV_ZONOS3_OPTIONS"
INDEXTTS2_OPTIONS = "BCV_INDEXTTS_OPTIONS"
ZONOS3_DESIGN = _DESIGN[0]


def _multiline(widgets):
    """`widgets` with the text widgets that hold sentences multiline."""
    for name in _MULTILINE:
        if name in widgets:
            widgets[name][1]["multiline"] = True
    return widgets


def _options_input(node):
    """A voice or design node's optional `options` input: its engine's Options node."""
    return {"options": (node.OPTIONS, {"tooltip": f"{node.OPTIONS_NODE}: the settings that rarely change; not "
                                                  f"connected: their defaults."})}


class BCVScriptParse:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.tts import SCRIPT_DEFAULT_LANGUAGE, SCRIPT_LANGUAGES

        return {
            "required": {
                "text": ("STRING", {"default": "", "multiline": True, "tooltip": "One spoken line per line: [speaker|lang|style] text. The tag's fields are optional from the right and may be empty ([A] text, [A|pt-BR] text, [|zh-TW|calm] text); an untagged line and an empty field take the defaults below. [pause:0.8] on a line of its own or at the end of a line sets the silence after that line."}),
                "default_speaker": ("STRING", {"default": "A", "tooltip": "The speaker of a line whose tag names none."}),
                "default_lang": (list(SCRIPT_LANGUAGES), {"default": SCRIPT_DEFAULT_LANGUAGE, "tooltip": "The language of a line whose tag names none: every language a TTS engine of the pack speaks, and zh-TW and pt-BR. A tag inside the script takes any code."}),
                "default_style": ("STRING", {"default": "", "tooltip": "The style or emotion of a line whose tag names none; empty for none. Engines that take no style log that they do not use it."}),
                "pause_s": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 30.0, "step": 0.05, "tooltip": "The silence between two lines, in seconds, where no [pause:...] says otherwise. Nothing follows the last line unless a pause marker does."}),
            }
        }

    RETURN_TYPES = (SCRIPT_TYPE,)
    RETURN_NAMES = ("script",)
    FUNCTION = "parse"
    CATEGORY = AUDIO
    DESCRIPTION = "Parses a script into its spoken lines: speaker, language, style, text and the pause after each. A line is always spoken whole; a pause inside a line raises."

    def parse(self, text, default_speaker, default_lang, default_style, pause_s):
        from ..libs.script import parse_script
        from ..pipelines.tts import SCRIPT_LANGUAGES

        if default_lang not in SCRIPT_LANGUAGES:
            raise ValueError(f"unknown default_lang {default_lang!r}; pick one of: {'; '.join(SCRIPT_LANGUAGES)}.")
        return (parse_script(text, default_speaker.strip(), SCRIPT_LANGUAGES[default_lang], default_style.strip(),
                             pause_s),)


class _SpeechNode:
    """A voice or design node: its widgets are its configs' fields (pipelines/tts.node_configs of its KIND); its
    engine's Options node (OPTIONS, the type; OPTIONS_NODE, its name) plugs into its optional `options`."""

    KIND = None
    OPTIONS = None
    OPTIONS_NODE = None
    CATEGORY = AUDIO

    @classmethod
    def _configs(cls):
        from ..pipelines.tts import node_configs

        return node_configs(cls.KIND)

    @classmethod
    def _widgets(cls):
        from ..libs.config_widgets import config_inputs

        widgets = {}
        for config in cls._configs():
            widgets.update(config_inputs(config))
        return _multiline(widgets)

    def _built(self, values):
        return [_config(config, values) for config in self._configs()]


class _VoiceNode(_SpeechNode):
    """A voice node: its widgets and its reference_audio, as REFERENCE says: "required" (a clone node: the
    first input, and its reference_text, when its engine reads one, an optional widget), an optional input's spec (a
    clone node whose engine can speak without a reference: the first optional input, before reference_text) or None
    (no reference); then its other optional inputs (INPUTS, which the engine reads beside its settings) and
    `options`."""

    REFERENCE: str | tuple | None = "required"
    INPUTS = {}
    RETURN_TYPES = (VOICE_TYPE,)
    RETURN_NAMES = ("voice",)
    FUNCTION = "voice"

    @classmethod
    def INPUT_TYPES(cls):
        widgets = cls._widgets()
        optional = {}
        if isinstance(cls.REFERENCE, tuple):
            optional["reference_audio"] = cls.REFERENCE
        elif cls.REFERENCE == "required":
            widgets = {"reference_audio": _REFERENCE, **widgets}
        if cls.REFERENCE is not None and "reference_text" in widgets:
            optional["reference_text"] = widgets.pop("reference_text")
        return {"required": widgets, "optional": {**optional, **cls.INPUTS, **_options_input(cls)}}

    def voice(self, reference_audio=None, options=None, **values):
        from ..pipelines.tts import make_voice

        inputs = {name: values.get(name) for name in self.INPUTS}
        return (make_voice(self.KIND, self._built(values), reference_audio, options=options, **inputs),)


class _DesignNode(_SpeechNode):
    """A design node: a voice described in words, one sample of it spoken once (pipelines/tts.design_sample)."""

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("reference_audio",)
    FUNCTION = "design"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": cls._widgets(), "optional": _options_input(cls)}

    def design(self, options=None, **values):
        from ..pipelines.tts import design_sample

        return (design_sample(self.KIND, self._built(values), options),)


class _OptionsNode(_ConfigNode):
    """An engine's Options node: the settings its nodes rarely change (CONFIG, a pipelines/tts dataclass), at
    upstream's defaults; a node without it uses those defaults."""

    CATEGORY = AUDIO
    RETURN_NAMES = ("options",)
    CONFIG: str

    @classmethod
    def _config_class(cls):
        from ..pipelines import tts

        return getattr(tts, cls.CONFIG)

    @classmethod
    def INPUT_TYPES(cls):
        from ..libs.config_widgets import config_inputs

        return {"required": _multiline(config_inputs(cls._config_class()))}


_DESIGN_FLOW = ("It is not a voice: designing on every line would give every line another speaker. Design once, "
                "audition seeds, save the sample you like and feed it to a clone node's reference_audio.")
_ZONOS3_INPUTS = {"design": _DESIGN, "blend_audio": _BLEND}


class BCVQwen3TTSVoiceDesign(_DesignNode):
    KIND = "qwen3_tts_design"
    OPTIONS, OPTIONS_NODE = QWEN3_OPTIONS, "Qwen3-TTS Options"
    DESCRIPTION = ("Qwen3-TTS VoiceDesign (1.7B): a voice described in instruct speaks sample_text once, as one "
                   "passage with seed, and comes out as one AUDIO clip at 24 kHz, as generated. " + _DESIGN_FLOW)


class BCVQwen3TTSClone(_VoiceNode):
    KIND = "qwen3_tts_clone"
    REFERENCE = _QWEN3_REFERENCE
    OPTIONS, OPTIONS_NODE = QWEN3_OPTIONS, "Qwen3-TTS Options"
    DESCRIPTION = ("A Qwen3-TTS voice (10 languages; Turkish through the 0.6B-Turkish model, which speaks Turkish "
                   "alone) cloned by a Base model from reference_audio: in context with its exact words "
                   "(reference_text), or from the speaker embedding alone. The clone prompt is computed once here. "
                   "With hcfk/qwen3-tts-turkish attached (TTS LoRA node, 0.6B-Base), reference_audio is optional: "
                   "connected, the LoRA speaks Turkish in its voice; not connected, in the voice the LoRA learned. "
                   "Feed it to the Speech Router.")


class BCVQwen3TTSCustomVoice(_VoiceNode):
    KIND = "qwen3_tts_custom_voice"
    REFERENCE = None
    OPTIONS, OPTIONS_NODE = QWEN3_OPTIONS, "Qwen3-TTS Options"
    DESCRIPTION = ("A Qwen3-TTS CustomVoice built-in speaker (9 speakers, each speaking all 10 languages, most "
                   "naturally its native one), optionally steered by instruct (1.7B only). Feed it to the Speech "
                   "Router.")


class BCVQwen3TTSOptions(_OptionsNode):
    CONFIG = "Qwen3Options"
    RETURN_TYPES = (QWEN3_OPTIONS,)
    DESCRIPTION = ("The Qwen3-TTS settings that rarely change, at the models' defaults (generation_config, the cap, "
                   "INT8 ConvRot), for the Qwen3-TTS Voice Design, Clone and Custom Voice nodes' options. Without it "
                   "they use these defaults.")


class BCVVoxCPM2VoiceDesign(_DesignNode):
    KIND = "voxcpm2_design"
    OPTIONS, OPTIONS_NODE = VOXCPM2_OPTIONS, "VoxCPM2 Options"
    DESCRIPTION = ("VoxCPM2 design: a voice described in control speaks sample_text once, as one passage with seed, "
                   "and comes out as one AUDIO clip at 48 kHz, as generated; VoxCPM2 reads the language from the text "
                   "(no language setting). " + _DESIGN_FLOW)


class BCVVoxCPM2Clone(_VoiceNode):
    KIND = "voxcpm2_clone"
    OPTIONS, OPTIONS_NODE = VOXCPM2_OPTIONS, "VoxCPM2 Options"
    DESCRIPTION = ("A VoxCPM2 voice (30 languages, 48 kHz) cloned from reference_audio: a controlled clone of its "
                   "timbre, steered by control, or an ultimate clone continuing from it and its exact words "
                   "(reference_text). It reads each line's language from its text (no language setting). The reference "
                   "is encoded once here. Feed it to the Speech Router.")


class BCVVoxCPM2Options(_OptionsNode):
    CONFIG = "VoxCPM2Options"
    RETURN_TYPES = (VOXCPM2_OPTIONS,)
    DESCRIPTION = ("The VoxCPM2 settings that rarely change, at voxcpm's defaults (guidance, diffusion steps, the "
                   "length bounds and retries, the text normaliser, INT8 ConvRot), for the VoxCPM2 Voice Design and "
                   "Clone nodes' options. Without it they use these defaults.")


class BCVZonos3Clone(_VoiceNode):
    KIND = "zonos3_clone"
    OPTIONS, OPTIONS_NODE, INPUTS = ZONOS3_OPTIONS, "ZONOS3-Mini Options", _ZONOS3_INPUTS
    DESCRIPTION = ("A ZONOS3-Mini voice (Zyphra; 43 languages, 44.1 kHz) cloned from reference_audio, computed once "
                   "here: its speaker embedding (speaker_mode embedding) or the clip itself through Zyphra's ZAC-1 "
                   "encoder (reference); optionally steered by a ZONOS3-Mini Voice Design and blended toward "
                   "blend_audio's speaker. The language picks each line's text normalisation. Feed it to the Speech "
                   "Router.")


class BCVZonos3Voice(_VoiceNode):
    KIND = "zonos3_voice"
    REFERENCE = None
    OPTIONS, OPTIONS_NODE, INPUTS = ZONOS3_OPTIONS, "ZONOS3-Mini Options", _ZONOS3_INPUTS
    DESCRIPTION = ("One of Zyphra's 27 released ZONOS3-Mini voices (43 languages, 44.1 kHz): its precomputed codes "
                   "(speaker_mode reference) or its stored speaker embedding (embedding); optionally steered by a "
                   "ZONOS3-Mini Voice Design and blended toward blend_audio's speaker. The language picks each line's "
                   "text normalisation. Feed it to the Speech Router.")


class BCVZonos3VoiceDesign(_ConfigNode):
    CATEGORY = AUDIO
    RETURN_TYPES = (ZONOS3_DESIGN,)
    RETURN_NAMES = ("design",)
    DESCRIPTION = ("ZONOS3-Mini's steering controls for a ZONOS3-Mini Clone or Voice node's design: Zyphra's measured "
                   "directions that move a voice's identity, accent, texture, room, delivery and mood without "
                   "changing the model, the same on every line. The studio's 25 sliders in its groups (Who, accent, "
                   "Texture, Room, Delivery, Mood), Zyphra's persona presets and emotions outside the studio, steer "
                   "then hold, controls CFG and raw controls. Who, Texture, Room, the accents, the personas and the "
                   "embedding-space emotions move the speaker embedding and need the voice's speaker_mode embedding.")

    @classmethod
    def _config_class(cls):
        from ..pipelines.tts import Zonos3DesignConfig

        return Zonos3DesignConfig

    @classmethod
    def INPUT_TYPES(cls):
        from ..libs.config_widgets import config_inputs

        return {"required": _multiline(config_inputs(cls._config_class()))}

    def build(self, **values):
        from ..pipelines.tts import zonos3_design

        return (zonos3_design(self._config_class()(**values)),)


class BCVZonos3Options(_OptionsNode):
    CONFIG = "Zonos3Options"
    RETURN_TYPES = (ZONOS3_OPTIONS,)
    DESCRIPTION = ("The ZONOS3-Mini settings that rarely change, at Zyphra's defaults (sampling and speaker guidance, "
                   "the cap, the reference length, the loudness and bandwidth conditions, the start and silence, text "
                   "normalisation, short texts, LACI, the decode context, the output stage, the placing of control "
                   "spans), for the ZONOS3-Mini Clone and Voice nodes' options. Without it they use these defaults.")


class BCVIndexTTSClone(_VoiceNode):
    KIND = "indextts2_clone"
    OPTIONS, OPTIONS_NODE = INDEXTTS2_OPTIONS, "IndexTTS-2.5 Options"
    INPUTS = {"emotion_audio": _EMOTION}
    DESCRIPTION = ("An IndexTTS-2.5 voice (bilibili IndexTeam, under the bilibili Model Use License Agreement; zh, "
                   "en, ja, es, ar; 22.05 kHz) cloned from reference_audio, its emotion from audio (emotion_audio when "
                   "connected, by emotion_alpha, else the reference's own), from eight weights (vector) or read in a "
                   "text by QwenEmotion (text). The voice's prompt is computed once here. Feed it to the Speech "
                   "Router.")


class BCVIndexTTSOptions(_OptionsNode):
    CONFIG = "IndexTTS2Options"
    RETURN_TYPES = (INDEXTTS2_OPTIONS,)
    DESCRIPTION = ("The IndexTTS-2.5 settings that rarely change, at upstream's defaults (sampling and beams, the "
                   "code cap, text normalisation and glossary, random emotion rows, INT8 ConvRot), for the "
                   "IndexTTS-2.5 Clone node's options. Without it it uses these defaults.")


class BCVSpeechRouter:
    @classmethod
    def INPUT_TYPES(cls):
        voice = (VOICE_TYPE, {"tooltip": "A voice from a voice node; the routing table refers to it by its number."})
        return {
            "required": {
                "script": (SCRIPT_TYPE, {"tooltip": "The script, from Script Parse."}),
                "voice_1": voice,
                "routes": ("STRING", {"default": "*|* = 1", "multiline": True, "tooltip": "Which voice speaks which line, one rule per line: speaker|lang = voice number, * for any speaker or language. The most specific rule wins (speaker and language, then speaker, then language, then *|*). Example: A|zh-TW = 1, A|* = 2, B|* = 3, *|* = 4."}),
                "sample_rate": ("INT", {"default": 48000, "min": 8000, "max": 192000, "step": 1, "tooltip": "The speech's sample rate: every line is resampled to it."}),
            },
            "optional": {f"voice_{slot}": voice for slot in (2, 3, 4)},
        }

    RETURN_TYPES = (SPEECH_TYPE, "AUDIO")
    RETURN_NAMES = ("speech", "audio")
    FUNCTION = "route"
    CATEGORY = AUDIO
    DESCRIPTION = "Speaks every line of the script once, whole, with the voice the routing table gives it, resamples it to sample_rate and joins the lines with the script's pauses as silence. The speech is never stretched, split or normalised. Outputs the speech (the audio and each line's start and end, for the AV nodes) and its AUDIO."

    def route(self, script, voice_1, routes, sample_rate, voice_2=None, voice_3=None, voice_4=None):
        from ..pipelines.speech_router import speak

        voices = {slot: v for slot, v in enumerate((voice_1, voice_2, voice_3, voice_4), start=1) if v is not None}
        speech = speak(script, voices, routes, sample_rate)
        return (speech, speech["audio"])
