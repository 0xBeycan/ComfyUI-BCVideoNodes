"""FlashVSR+ Upscale and FlashVSR+ Options. The upscale keeps its last chunks' latents (the pipeline's `kept`), so a
decode setting reuses them without running the DiT again."""

from .common import VIDEO, LastResult, _ConfigNode


class BCVFlashVSRPlusOptions(_ConfigNode):
    CATEGORY = VIDEO
    RETURN_TYPES = ("FLASHVSR_PLUS_OPTIONS",)
    RETURN_NAMES = ("options",)
    DESCRIPTION = "The FlashVSR+ Upscale settings that rarely change, at the official defaults. Without it the node uses these defaults."

    @classmethod
    def _config_class(cls):
        from ..pipelines.flashvsr_plus import FlashVSRPlusOptions

        return FlashVSRPlusOptions


class BCVFlashVSRPlusUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines import flashvsr_plus as vsr

        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The video frames. Their count and frame rate never change."}),
                "mode": (["turbo", "base"], {"default": "turbo", "tooltip": "turbo: most attention layers local (the official hybrid schedule), faster and lighter. base: full sparse attention in every layer, slightly more detail, about 1.2x the time and a larger cache. The model files are downloaded from beycanai/video-models on first use."}),
                "target_resolution": (list(vsr.TARGETS), {"default": vsr.DEFAULT_TARGET, "tooltip": "The output's short side; the long side follows the clip's aspect ratio (even). The model renders this size directly. A target not above the clip's short side stops with an error."}),
                "temporal_compression": (list(vsr.COMPRESSIONS), {"default": vsr.DEFAULT_COMPRESSION, "tooltip": "Input frames per latent frame. 4 is the model's own; 2 and 1 repeat every frame 2 or 4 times before the model (better detail in large motion, at about 2x or 4x the time) and merge the repeats back (FlashVSR+ Options' temporal_merge)."}),
                "decoder": (list(vsr.DECODERS), {"default": "tiny", "tooltip": "tiny: FlashVSR+'s own decoder (TCDecoder), which also reads the upscaled frames; fast and light. vae: the Wan 2.1 VAE, decoded chunk by chunk with its causal cache. Changing it reuses the DiT's latents."}),
                "color_correction": ("BOOLEAN", {"default": True, "tooltip": "On: the result's low frequencies (colour, brightness) matched to the upscaled input's with a wavelet split, the model's detail kept. Off: the model's own colour."}),
                "color_correction_levels": ("INT", {"default": 5, "min": 1, "max": 8, "tooltip": "Wavelet levels of the colour correction: what is larger than about 2^levels pixels counts as colour and comes from the input."}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "The noise the one denoising step starts from."}),
            },
            "optional": {
                "options": ("FLASHVSR_PLUS_OPTIONS", {"tooltip": "FlashVSR+ Options; without it the official defaults."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "upscale"
    CATEGORY = VIDEO
    DESCRIPTION = "Upscales a video to 720p, 1080p, 1440p or 2160p with FlashVSR+ (OpenImagingLab), a one-step streaming video super-resolution DiT: the clip runs 16 frames at a time, each step seeing the frames before it through a bounded cache, so the time and VRAM of a step do not grow with the clip. Every frame is kept, at the input's frame rate. The output is allocated once, float16 for a float16 input (Load Video's fp16), else float32. The attention kernel, the KV cache's place and the decoder's batch are chosen from the GPU's free memory and logged."

    def upscale(self, images, mode, target_resolution, temporal_compression, decoder, color_correction,
                color_correction_levels, seed, options=None):
        from ..pipelines import flashvsr_plus as vsr

        return (vsr.upscale(images, mode, target_resolution, temporal_compression, decoder, color_correction,
                            color_correction_levels, seed, options=options, kept=_KEPT),)


# the last chunks' latents: the decode settings re-run the node and reuse them
_KEPT = LastResult()
