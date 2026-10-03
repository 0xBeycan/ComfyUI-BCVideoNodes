"""The speech nodes: Script Parse (text -> BCV_SCRIPT), one voice node per TTS engine (-> BCV_TTS_VOICE),
and the Speech Router (script + voices -> BCV_SPEECH and its AUDIO). The engines are optional
libraries, imported only when a voice node runs (models/<engine>/engine.py)."""

from ..libs.av_types import SCRIPT_TYPE, SPEECH_TYPE
from ..libs.script import VOICE_TYPE
from .common import AUDIO, _config

# the voice nodes' text widgets that hold sentences
_MULTILINE = ("reference_text", "instruct", "control")
_REFERENCE = ("AUDIO", {"tooltip": "The voice to clone: one clip of the speaker, alone, at 16 kHz or more."})


class BCVScriptParse:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"default": "", "multiline": True, "tooltip": "One spoken line per line: [speaker|lang|style] text. The tag's fields are optional from the right and may be empty ([A] text, [A|pt-BR] text, [|zh-TW|calm] text); an untagged line and an empty field take the defaults below. [pause:0.8] on a line of its own or at the end of a line sets the silence after that line."}),
                "default_speaker": ("STRING", {"default": "A", "tooltip": "The speaker of a line whose tag names none."}),
                "default_lang": ("STRING", {"default": "en", "tooltip": "The language of a line whose tag names none: a language code (zh-TW, pt-BR, tr, en, ...)."}),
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

        return (parse_script(text, default_speaker.strip(), default_lang.strip(), default_style.strip(), pause_s),)


class _VoiceNode:
    """A voice node: its widgets are its engine's config (pipelines/tts.CONFIGS), plus reference_audio."""

    ENGINE = None
    RETURN_TYPES = (VOICE_TYPE,)
    RETURN_NAMES = ("voice",)
    FUNCTION = "voice"
    CATEGORY = AUDIO

    @classmethod
    def INPUT_TYPES(cls):
        from ..libs.config_widgets import config_inputs
        from ..pipelines.tts import CONFIGS

        required = config_inputs(CONFIGS[cls.ENGINE])
        for name in _MULTILINE:
            if name in required:
                required[name][1]["multiline"] = True
        return {"required": required, "optional": {"reference_audio": _REFERENCE}}

    def voice(self, reference_audio=None, **values):
        from ..pipelines.tts import CONFIGS, make_voice

        return (make_voice(self.ENGINE, _config(CONFIGS[self.ENGINE], values), reference_audio),)


class BCVChatterboxVoice(_VoiceNode):
    ENGINE = "chatterbox"
    DESCRIPTION = "A Chatterbox Multilingual V3 voice (23 languages; the pt_br model is the Brazilian Portuguese pack): cloned from reference_audio, prepared as the official V3 Space prepares it, or the model's built-in voice without one. Perth watermark on by default. Feed it to the Speech Router."


class BCVQwen3TTSVoice(_VoiceNode):
    ENGINE = "qwen3_tts"
    DESCRIPTION = "A Qwen3-TTS voice (10 languages, no Turkish): Base clones reference_audio (with its transcript, or from the speaker embedding alone), VoiceDesign speaks a voice described in words, CustomVoice a built-in speaker. The clone prompt is computed once here. Feed it to the Speech Router."


class BCVVoxCPM2Voice(_VoiceNode):
    ENGINE = "voxcpm2"
    DESCRIPTION = "A VoxCPM2 voice (30 languages, 48 kHz): designed from words, a controlled clone of reference_audio, or an ultimate clone continuing from reference_audio and its transcript. The reference is encoded once here. Feed it to the Speech Router."


class BCVBreezyVoiceVoice(_VoiceNode):
    ENGINE = "breezyvoice"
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
