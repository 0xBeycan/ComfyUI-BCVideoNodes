"""Prompt Relay: local prompts that each hold a stretch of the window's frames (pipelines/prompt_relay.py)."""

from .common import WAN


class BCVPromptRelay:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "A Wan model; its text cross-attention is patched. Prompt Relay is reference-tested on Wan 2.2 T2V: patch both experts (the same settings) when the window runs on two."}),
                "clip": ("CLIP", {"tooltip": "Wan's text encoder (umt5-xxl)."}),
                "global_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Conditions the whole window: the characters, objects and scene every segment shares."}),
                "local_prompts": ("STRING", {"multiline": True, "default": "", "tooltip": "One prompt per line, in the order they play; each holds its segment of the window."}),
                "segment_lengths": ("STRING", {"default": "", "tooltip": "Each local prompt's segment in frames, comma-separated, summing to the window's length (4k + 1: 81, 77, ...), e.g. 41, 40. Converted to latent frames: a segment starts at the latent frame holding its first frame. Empty: each window is split evenly (ceil(latent frames / prompts) each)."}),
                "epsilon": ("FLOAT", {"default": 0.001, "min": 0.000001, "max": 0.99, "step": 0.0001, "tooltip": "How far a local prompt fades outside its segment: sigma = 1 / ln(1 / epsilon) (paper default 0.001: sharp boundaries)."}),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "positive")
    FUNCTION = "relay"
    CATEGORY = WAN
    DESCRIPTION = "Prompt Relay (training-free temporal prompts): the global prompt and the local prompts are encoded as one prompt (positive), and on the positive pass the model's text cross-attention lowers each local prompt for the frames away from its segment, relu(|frame - midpoint| - w)^2 / (2 sigma^2) with w = segment // 2 - 2 latent frames. It applies per sampling window, from the window's own frames: per chunk in a chunked run. Use a plain text encode for the negative."

    def relay(self, model, clip, global_prompt, local_prompts, segment_lengths, epsilon):
        from ..pipelines import prompt_relay

        return prompt_relay.prompt_relay(model, clip, global_prompt, local_prompts, segment_lengths, epsilon)
