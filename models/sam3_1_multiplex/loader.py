"""The SAM 3.1 Multiplex checkpoint as a ComfyUI model and the CLIP that encodes the prompt, through
the model center (models/shared/sam3.py): one SAM 3 checkpoint held at a time and shared with
ComfyUI-BCNodes when both packs are installed; the default checkpoint is downloaded into
models/checkpoints on first use."""
import os

from ...libs import log
from ...libs.tensor_bytes import module_bytes
from ..common.download import download
from ..shared import sam3


def unload():
    """Drops the held SAM 3 checkpoint's model and text encoder, whichever pack loaded it (the next
    load_sam3_1_multiplex call loads them again): {checkpoint name: bytes of their weights}, {} when
    none was loaded. The full clear calls it (nodes/full_clear.py)."""
    from ..shared import center

    return {os.path.basename(real): module_bytes(model.model, getattr(clip, "cond_stage_model", None))
            for _, real, (model, clip) in center.drop([sam3.KIND])}


def load_sam3_1_multiplex(name=sam3.DEFAULT):
    """(model, clip): the SAM3 checkpoint `name` as a ComfyUI model and the CLIP that encodes
    the prompt (None when the checkpoint carries no text encoder); the default checkpoint is
    downloaded into models/checkpoints when it is missing."""
    import folder_paths

    path = folder_paths.get_full_path(sam3.FOLDER, name)
    if path is None and name == sam3.DEFAULT:
        path = os.path.join(folder_paths.get_folder_paths(sam3.FOLDER)[0], name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        download(sam3.URL, path)
    if path is None:
        raise FileNotFoundError(f"SAM3 checkpoint {name} is not in models/checkpoints")
    return sam3.load(path, name, step=log.step)
