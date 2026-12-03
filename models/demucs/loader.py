"""htdemucs_ft (Demucs v4 fine-tuned; no licence stated for the weights) through the optional `demucs`
package (MIT), from ComfyUI's models/separation/htdemucs_ft (htdemucs_ft.yaml and its four .th files,
the layout demucs' LocalRepo reads), built once and kept, run through ComfyUI's model management. A
missing file is downloaded there from the folder's copy in beycanai/tts-models' separation/."""
from ...libs import log
from ...libs.optional import missing_package
from ...libs.tensor_bytes import module_bytes

FOLDER = "separation"
NAME = "htdemucs_ft"
# demucs/remote/htdemucs_ft.yaml and the four .th files it names
FILES = (NAME + ".yaml", "f7e0c4bc-ba3fe64a.th", "d12395a8-e57c48e6.th", "92cfc3b6-ef3bcb9c.th", "04573f0d-f3cf25b2.th")
VOCALS = "vocals"
# demucs' own separate.py defaults
SHIFTS = 1
OVERLAP = 0.25

_loaded = {"model": None, "patcher": None}


def unload():
    """Drops the model (the next load builds it again): {name: bytes of its weights}, {} when none was
    loaded. The full clear calls it (nodes/full_clear.py)."""
    held = {NAME: module_bytes(_loaded["model"])} if _loaded["model"] is not None else {}
    _loaded["model"] = _loaded["patcher"] = None
    return held


def load_htdemucs_ft():
    """(model, patcher): the htdemucs_ft bag of models in eval mode, built once and kept."""
    if _loaded["model"] is None:
        from pathlib import Path

        from comfy import model_management as mm
        from comfy.model_patcher import ModelPatcher

        try:
            from demucs.pretrained import get_model
        except ImportError as error:
            raise missing_package("demucs (the htdemucs_ft separator)", "python -m pip install demucs",
                                  error) from error
        from ..common.download import TTS_MODELS, model_dir

        folder = model_dir(FOLDER, NAME, FILES, TTS_MODELS)
        with log.step("loading htdemucs_ft"):
            model = get_model(NAME, repo=Path(folder)).eval()
            patcher = ModelPatcher(model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())
        _loaded["model"], _loaded["patcher"] = model, patcher
    return _loaded["model"], _loaded["patcher"]
