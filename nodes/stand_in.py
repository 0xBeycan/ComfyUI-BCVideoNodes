"""Stand-In: the reference face image (Stand-In Preprocess) and the model patched with it (Stand-In
Apply), pipelines/stand_in.py."""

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
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("reference",)
    FUNCTION = "preprocess"
    CATEGORY = WAN_STAND_IN
    DESCRIPTION = "The reference face image for Stand-In Apply, made as Stand-In's official preprocessor makes it: the largest person's face (YOLOv10x and the ViTPose-H face keypoints, Face Crop's face box), a square of crop_scale times the face box around it, padded with white where it leaves the photo, resized to size x size, the background (mask 0) painted white. A photo without a person is used whole, padded to a square. The models are downloaded on first use."

    def preprocess(self, image, mask, crop_scale, size):
        from ..models.common import loader
        from ..pipelines import stand_in

        detector, pose_model = loader.load_pose_models()
        return (stand_in.reference_face(image, mask, detector, pose_model, crop_scale, size),)


class BCVStandInApply:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {
                "model": ("MODEL", {"tooltip": "One Wan 2.2 T2V A14B expert (high noise or low noise). Stand-In has no I2V weights: an I2V model is refused."}),
                "vae": ("VAE", {"tooltip": "The Wan 2.1 VAE, which encodes the reference as one latent frame."}),
                "reference": ("IMAGE", {"tooltip": "One reference face image, from Stand-In Preprocess."}),
                "weights": (folder_paths.get_filename_list("loras"), {"tooltip": "This expert's Stand-In weights from models/loras: Stand-In_wan2.2_T2V_A14B_HIGH for the high-noise expert, LOW for the low-noise one (Kijai's fp16 safetensors, or the official .ckpt when torch reads it weights-only)."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Multiplies Stand-In's LoRA on the reference tokens (official 1.0)."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = WAN_STAND_IN
    DESCRIPTION = "Stand-In identity on one Wan 2.2 T2V A14B expert: the reference face runs through every block beside the video (timestep 0, Stand-In's LoRA on its q, k and v, attending to itself only, no text) and the video attends to its keys too, at the official RoPE positions. Its keys are computed once per sampling run and reused for every step and the uncond pass. Apply it to both experts, each with its own weights and the same reference."

    def apply(self, model, vae, reference, weights, strength):
        import folder_paths

        from ..pipelines import stand_in

        return (stand_in.stand_in(model, vae, reference, folder_paths.get_full_path_or_raise("loras", weights), strength),)
