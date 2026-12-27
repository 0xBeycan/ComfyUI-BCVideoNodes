"""The speech edit nodes (BCV_SPEECH -> BCV_SPEECH and its AUDIO), the edit pass before the speech stem is locked:
Step-Audio-EditX Edit (emotion, style, paralinguistics; it runs in a worker process of its own venv,
models/step_audio_editx/, never in ComfyUI's process) and ZONOS3-Mini Speech Edit (words regenerated in place, picked
on its speech view, web/js/zonos3_speech_edit.js; pipelines/zonos3_edit.py)."""

from ..libs.av_types import SPEECH_TYPE
from ..libs.script import VOICE_TYPE
from .common import AUDIO, LastResult, _config


class BCVStepAudioEdit:
    @classmethod
    def INPUT_TYPES(cls):
        from ..libs.config_widgets import config_inputs
        from ..pipelines.speech_edit import StepAudioEditConfig

        widgets = config_inputs(StepAudioEditConfig)
        widgets["target_text"][1]["multiline"] = True
        return {"required": {"speech": (SPEECH_TYPE, {"tooltip": "The speech to edit (Speech Router, Speech Segments). Edit it before the video is generated on it: after that the speech stem must not change."}),
                             **widgets}}

    RETURN_TYPES = (SPEECH_TYPE, "AUDIO")
    RETURN_NAMES = ("speech", "audio")
    FUNCTION = "edit"
    CATEGORY = AUDIO
    DESCRIPTION = "Edits lines of a speech with Step-Audio-EditX (emotion, style, speed, paralinguistic sounds, denoise, silence removal; zh, en, ja, ko): each selected line is re-synthesised from its own audio and text, the timeline rebuilt (later lines move, pauses kept), the other lines untouched, at the speech's sample rate. An edit layer before the speech stem is locked: run it before the video is generated on the speech, never after. Step-Audio-EditX runs in a worker process in its own venv (docs: the setup); its code and weights are Apache-2.0."

    def edit(self, speech, **values):
        from ..pipelines.speech_edit import StepAudioEditConfig, edit_speech

        edited = edit_speech(speech, _config(StepAudioEditConfig, values))
        return (edited, edited["audio"])


class BCVZonos3SpeechEdit:
    @classmethod
    def INPUT_TYPES(cls):
        from ..libs.config_widgets import config_inputs
        from ..pipelines.zonos3_edit import Zonos3EditConfig

        widgets = config_inputs(Zonos3EditConfig)
        widgets["target_text"][1]["multiline"] = True
        return {"required": {"speech": (SPEECH_TYPE, {"tooltip": "The speech to edit (Speech Router, Load Speech, Speech Segments). Edit it before the video is generated on it: after that the speech stem must not change."}),
                             **widgets},
                "optional": {"voice": (VOICE_TYPE, {"tooltip": "Optional: a ZONOS3-Mini voice (Clone or Voice) whose sampling, Options and Voice Design steer the edit; its speaker is not used (the speaker row is the line's own). Not connected: Zyphra's defaults."}),
                             "words": ("STRING", {"forceInput": True, "tooltip": "Optional: Speech QA's metrics with word_timestamps on, the words to pick from. Not connected: the node times the words itself once per speech (the pack's ASR engines)."})}}

    RETURN_TYPES = (SPEECH_TYPE, "AUDIO")
    RETURN_NAMES = ("speech", "audio")
    FUNCTION = "edit"
    CATEGORY = AUDIO
    DESCRIPTION = "Regenerates words of a speech's lines with ZONOS3-Mini's speech editing (Zyphra's speech-edit LoRA; 43 languages): pick words on the node's speech view and type what they become (empty deletes them), or select a time span on a line without words; every other codec frame of the line is kept, the line decoded whole, the timeline rebuilt (later lines move, pauses kept), at the speech's sample rate. Takes show as tabs on the view, which picks the one that goes out; the original and the edit play A/B. An edit layer before the speech stem is locked: run it before the video is generated on the speech."

    def edit(self, speech, voice=None, words=None, **values):
        from ..pipelines import zonos3_edit

        edited, payload = zonos3_edit.edit(speech, _config(zonos3_edit.Zonos3EditConfig, values), voice, words,
                                           kept=_KEPT)
        return {"ui": {zonos3_edit.UI_KEY: [payload]}, "result": (edited, edited["audio"])}


# the last speech's words and each edited line's takes: another take or another line reuses them
_KEPT = LastResult()
