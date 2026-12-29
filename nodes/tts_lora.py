"""TTS LoRA: a voice (BCV_TTS_VOICE) with a LoRA from its engine's loras/ folder added, at a strength
(pipelines/tts_lora.py). Several chain, each adding its own."""

from ..libs.script import VOICE_TYPE
from .common import AUDIO


class BCVTTSLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.tts_lora import choices

        return {
            "required": {
                "voice": (VOICE_TYPE, {"tooltip": "The voice the LoRA is added to: a voice node's, or another TTS LoRA node's."}),
                "lora": (choices(), {"tooltip": "The LoRA: <engine>/<file> in ComfyUI/models/tts/<engine>/loras/, picked for the voice's engine (another engine's raises). A LoRA fine-tune of the list is downloaded on first use."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip": "How strongly the LoRA changes the model; 0 leaves the voice as it is, a negative value works against it."}),
            }
        }

    RETURN_TYPES = (VOICE_TYPE,)
    RETURN_NAMES = ("voice",)
    FUNCTION = "apply"
    CATEGORY = AUDIO
    DESCRIPTION = "Adds a LoRA to a voice: every line of the voice runs on its model patched with the LoRA at strength, as ComfyUI patches any model; other voices of the same model run without it. Several TTS LoRA nodes chain. A LoRA fine-tune of the list runs its card's way (its languages, its language id, its layout); hcfk/qwen3-tts-turkish speaks in the voice of the clone's reference_audio, or, with none connected, in the voice it learned."

    def apply(self, voice, lora, strength):
        from ..pipelines.tts_lora import with_lora

        return (with_lora(voice, lora, strength),)
