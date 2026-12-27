"""The speech nodes: Script Parse (text -> BCV_SCRIPT), the voice nodes (-> BCV_TTS_VOICE: Qwen3-TTS Clone
and Custom Voice, VoxCPM2 Clone, BreezyVoice Voice), the design nodes (a voice described in words -> one
sample AUDIO, the reference a clone node takes: Qwen3-TTS and VoxCPM2 Voice Design), and the Speech Router
(script + voices -> BCV_SPEECH and its AUDIO). The engines are optional libraries, imported only when a
voice or design node runs (models/<engine>/engine.py)."""

from ..libs.av_types import SCRIPT_TYPE, SPEECH_TYPE
from ..libs.script import VOICE_TYPE
from .common import AUDIO, _config

# the speech nodes' text widgets that hold sentences
_MULTILINE = ("reference_text", "instruct", "control", "sample_text")
_REFERENCE = ("AUDIO", {"tooltip": "The voice to clone: one clip of the speaker, alone, at 16 kHz or more."})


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
    """A voice or design node: its widgets are its configs' fields (pipelines/tts.node_configs of its KIND)."""

    KIND = None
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
        for name in _MULTILINE:
            if name in widgets:
                widgets[name][1]["multiline"] = True
        return widgets

    def _built(self, values):
        return [_config(config, values) for config in self._configs()]


class _VoiceNode(_SpeechNode):
    """A voice node: its widgets and its reference_audio, as REFERENCE says: "required" (a clone node: the
    first input, and its reference_text an optional widget), "optional", or None (no reference)."""

    REFERENCE = "required"
    RETURN_TYPES = (VOICE_TYPE,)
    RETURN_NAMES = ("voice",)
    FUNCTION = "voice"

    @classmethod
    def INPUT_TYPES(cls):
        widgets = cls._widgets()
        if cls.REFERENCE == "required":
            optional = {"reference_text": widgets.pop("reference_text")}
            return {"required": {"reference_audio": _REFERENCE, **widgets}, "optional": optional}
        if cls.REFERENCE == "optional":
            return {"required": widgets, "optional": {"reference_audio": _REFERENCE}}
        return {"required": widgets}

    def voice(self, reference_audio=None, **values):
        from ..pipelines.tts import make_voice

        return (make_voice(self.KIND, self._built(values), reference_audio),)


class _DesignNode(_SpeechNode):
    """A design node: a voice described in words, one sample of it spoken once (pipelines/tts.design_sample)."""

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("reference_audio",)
    FUNCTION = "design"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": cls._widgets()}

    def design(self, **values):
        from ..pipelines.tts import design_sample

        return (design_sample(self.KIND, self._built(values)),)


_DESIGN_FLOW = ("It is not a voice: designing on every line would give every line another speaker. Design once, "
                "audition seeds, save the sample you like and feed it to a clone node's reference_audio.")


class BCVQwen3TTSVoiceDesign(_DesignNode):
    KIND = "qwen3_tts_design"
    DESCRIPTION = ("Qwen3-TTS VoiceDesign (1.7B): a voice described in instruct speaks sample_text once, as one "
                   "passage with seed, and comes out as one AUDIO clip at 24 kHz, as generated. " + _DESIGN_FLOW)


class BCVQwen3TTSClone(_VoiceNode):
    KIND = "qwen3_tts_clone"
    DESCRIPTION = ("A Qwen3-TTS voice (10 languages, no Turkish) cloned by a Base model from reference_audio: in "
                   "context with its exact words (reference_text), or from the speaker embedding alone. The clone "
                   "prompt is computed once here. Feed it to the Speech Router.")


class BCVQwen3TTSCustomVoice(_VoiceNode):
    KIND = "qwen3_tts_custom_voice"
    REFERENCE = None
    DESCRIPTION = ("A Qwen3-TTS CustomVoice built-in speaker (9 speakers, each speaking all 10 languages, most "
                   "naturally its native one), optionally steered by instruct (1.7B only). Feed it to the Speech "
                   "Router.")


class BCVVoxCPM2VoiceDesign(_DesignNode):
    KIND = "voxcpm2_design"
    DESCRIPTION = ("VoxCPM2 design: a voice described in control speaks sample_text once, as one passage with seed, "
                   "and comes out as one AUDIO clip at 48 kHz, as generated; VoxCPM2 reads the language from the text "
                   "(no language setting). " + _DESIGN_FLOW)


class BCVVoxCPM2Clone(_VoiceNode):
    KIND = "voxcpm2_clone"
    DESCRIPTION = ("A VoxCPM2 voice (30 languages, 48 kHz) cloned from reference_audio: a controlled clone of its "
                   "timbre, steered by control, or an ultimate clone continuing from it and its exact words "
                   "(reference_text). It reads each line's language from its text (no language setting). The reference "
                   "is encoded once here. Feed it to the Speech Router.")


class BCVBreezyVoiceVoice(_VoiceNode):
    KIND = "breezyvoice"
    REFERENCE = "optional"
    DESCRIPTION = "A BreezyVoice voice (Taiwanese Mandarin, with English): cloned from reference_audio and its transcript, with bopomofo for rare characters and polyphones. Feed it to the Speech Router."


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
