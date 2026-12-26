"""Color Match: a video's colour matched to a reference with core's SeedVR2 colour transfers or
FlashVSR+'s wavelet colour correction (pipelines/color_match.py)."""

from .common import VIDEO


class BCVColorMatch:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.color_match import METHODS

        return {"required": {
            "images": ("IMAGE", {"tooltip": "The video whose colour is matched."}),
            "reference": ("IMAGE", {"tooltip": "One frame per video frame (frame i is matched to reference frame i), or a single image every frame is matched to. Resized to the video's size when it differs."}),
            "method": (list(METHODS), {"default": "lab", "tooltip": "lab: the reference's low frequencies under the frame's detail, then the colour (CIELAB a, b) histogram-matched and the lightness 20% matched; the most faithful. wavelet: the frame's detail over the reference's low frequencies. adain: each channel's mean and std set to the reference's; a global tint, the fastest. lab and wavelet copy the reference's blurred picture, so they need a reference showing the same picture in the same place (an upscale's source). Every method needs that: adain's statistics come from the content too, so a reference of other content (a video model's input image) shifts the colour wrongly. flashvsr_wavelet: FlashVSR+'s colour correction, the frame minus its low frequencies plus the reference's (levels: flashvsr_levels); like wavelet, it needs the same picture in the same place."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "How much of the match is applied: frame + strength x (matched - frame). 1: the method's result, 0: the frame unchanged."}),
            "flashvsr_levels": ("INT", {"default": 5, "min": 1, "max": 8, "tooltip": "Used only by flashvsr_wavelet: its wavelet levels, as FlashVSR+'s color_correction_levels. What is larger than about 2^levels pixels counts as colour and comes from the reference."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "match"
    CATEGORY = VIDEO
    DESCRIPTION = ("Matches the colour of a video to a reference with ComfyUI core's SeedVR2 colour-correction methods (lab, "
                   "wavelet, adain) or FlashVSR+'s wavelet colour correction (flashvsr_wavelet), on the GPU: each frame "
                   "against its reference frame, or every frame against a single reference image. lab, wavelet and "
                   "flashvsr_wavelet need a reference showing the same picture in the same place (the source of an "
                   "upscale); adain matches each channel's statistics, which also follow the content, so it needs the same "
                   "picture too. The output keeps the frames' count and size, "
                   "float16 for a float16 input.")

    def match(self, images, reference, method, strength, flashvsr_levels):
        from ..pipelines.color_match import color_match

        return (color_match(images, reference, method, strength, flashvsr_levels),)
