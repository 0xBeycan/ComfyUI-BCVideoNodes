"""SAM 3 for both packs: the default checkpoint they download and its load through the model center (center.py),
one SAM 3 checkpoint held at a time. comfy is imported on the first load."""

import os

from . import center

KIND = "sam3"
FOLDER = "checkpoints"
DEFAULT = "sam3.1_multiplex_fp16.safetensors"
# an unchanged copy of Comfy-Org/sam3.1's file
URL = f"https://huggingface.co/beycanai/utility-models/resolve/main/checkpoints/{DEFAULT}"


def _no_text_encoder(name):
    return ValueError(f"{name} holds no SAM 3 text encoder, which the text prompts need: pick {DEFAULT} or another "
                      "SAM 3 checkpoint")


def load(path, name=None, text_encoder=False, step=None):
    """(model, clip) of the SAM 3 checkpoint at `path`, through core's checkpoint load: the model a ModelPatcher,
    clip None when the file holds no text encoder. Loading another file drops the one held. A file ComfyUI does not
    read as SAM 3 (SAM 3.1 included) is an error naming it (`name`, the file name by default), never held; with
    `text_encoder` so is one without SAM 3's text encoder. `step`: as center.load's."""
    name = name or os.path.basename(path)

    def build(file):
        import comfy.sd
        import comfy.supported_models

        model, clip = comfy.sd.load_checkpoint_guess_config(file, output_vae=False, output_clip=True)[:2]
        config = model.model.model_config
        if not isinstance(config, comfy.supported_models.SAM3):
            problem = ValueError(f"{name} is not a SAM 3 checkpoint (ComfyUI reads it as {type(config).__name__}): "
                                 f"pick {DEFAULT} or another SAM 3 checkpoint")
        elif text_encoder and clip is None:
            problem = _no_text_encoder(name)
        else:
            return model, clip
        del model, clip  # the error's traceback keeps this frame: it must not keep the checkpoint loaded
        raise problem

    model, clip = center.load(KIND, path, build, single=True, step=step)
    if text_encoder and clip is None:  # held for a caller that needs no text encoder
        raise _no_text_encoder(name)
    return model, clip
