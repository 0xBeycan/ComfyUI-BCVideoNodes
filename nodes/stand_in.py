"""Stand-In Preprocess: the reference face image and its strength (BCV_STAND_IN), which the Wan T2V
Sampler's `stand_in` input runs Stand-In with; pipelines/stand_in.py."""

from ..libs.av_types import STAND_IN_TYPE, StandIn
from .common import WAN_STAND_IN


class BCVStandInPreprocess:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The photo of the person: one, or a batch (one reference per photo)."}),
                "mask": ("MASK", {"tooltip": "The person's mask on the photo, 1 on the person and 0 on the background, which is painted white (ComfyUI-BCNodes' BiRefNet background removal makes it; a soft mask is blended over white). Hair, neck and clothes stay, as in Stand-In's training references."}),
                "crop_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 3.0, "step": 0.05, "tooltip": "The square cut around the face: this many times the face box's longer side (official 1.5)."}),
                "size": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 16, "tooltip": "The reference's side in pixels (official 512)."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Multiplies Stand-In's LoRA on the reference tokens (official 1.0)."}),
            },
        }

    RETURN_TYPES = (STAND_IN_TYPE, "IMAGE")
    RETURN_NAMES = ("stand_in", "reference")
    FUNCTION = "preprocess"
    CATEGORY = WAN_STAND_IN
    DESCRIPTION = "The reference face image for Stand-In, made as Stand-In's official preprocessor makes it: the largest person's face (YOLOv10x and the ViTPose-H face keypoints, Face Crop's face box), a square of crop_scale times the face box around it, padded with white where it leaves the photo, resized to size x size, the background (mask 0) painted white. A photo without a person is used whole, padded to a square. The models are downloaded on first use. stand_in (the reference and the strength) goes to the Wan T2V Sampler's stand_in input; reference is the image, for a preview."

    def preprocess(self, image, mask, crop_scale, size, strength):
        from ..models.common import loader
        from ..pipelines import stand_in

        detector, pose_model = loader.load_pose_models()
        reference = stand_in.reference_face(image, mask, detector, pose_model, crop_scale, size)
        return StandIn(reference=reference, strength=strength), reference
