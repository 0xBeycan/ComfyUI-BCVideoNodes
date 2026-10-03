"""The speech edit node: Step-Audio-EditX Edit (BCV_SPEECH -> BCV_SPEECH and its AUDIO), the edit pass
before the speech stem is locked. Step-Audio-EditX runs in a worker process of its own venv
(models/step_audio_editx/), never in ComfyUI's process."""

from ..libs.av_types import SPEECH_TYPE
from .common import AUDIO, _config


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
    DESCRIPTION = "Edits lines of a speech with Step-Audio-EditX (emotion, style, speed, paralinguistic sounds, denoise, silence removal; zh, en, ja, ko): each selected line is re-synthesised from its own audio and text, the timeline rebuilt (later lines move, pauses kept), the other lines untouched, at the speech's sample rate. An edit layer before the speech stem is locked: run it before the video is generated on the speech, never after. Step-Audio-EditX runs in a worker process in its own venv (docs: the setup); its code is Apache-2.0, its weights' licence is not stated: confirm with StepFun before commercial use."

    def edit(self, speech, **values):
        from ..pipelines.speech_edit import StepAudioEditConfig, edit_speech

        edited = edit_speech(speech, _config(StepAudioEditConfig, values))
        return (edited, edited["audio"])
