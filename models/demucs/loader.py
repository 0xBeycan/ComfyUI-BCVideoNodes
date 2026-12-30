"""htdemucs_ft (Demucs v4 fine-tuned; its weights' licence is unclear, says the author's README: trained on MusDB,
partly research-only, and Meta-internal data): a bag of four HTDemucs models (net.py), each making one source, from
their official safetensors files (adefossez/HTDemucs-ft, each model's class arguments in its metadata; float16, named
<model>_fp16.safetensors here) in ComfyUI's models/separation/htdemucs_ft. Only the models a stem needs are loaded
(`needed`), each built once and held by the model center (models/shared/center.py, this pack's kind KIND, one entry per
file) and run through ComfyUI's model management. A missing file is downloaded there from its copy in
beycanai/tts-models' separation/htdemucs_ft/."""
import json
import os
from fractions import Fraction

from ...libs import log
from ...libs.tensor_bytes import module_bytes

FOLDER = "separation"
NAME = "htdemucs_ft"
# htdemucs_ft.yaml: the bag's models and each one's weight per source (SOURCES, the order its models' metadata gives):
# every source comes from one model
MODELS = ("f7e0c4bc", "d12395a8", "92cfc3b6", "04573f0d")
WEIGHTS = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
SOURCES = ("drums", "bass", "other", "vocals")
VOCALS = "vocals"
# demucs' own separate.py defaults
SHIFTS = 1
OVERLAP = 0.25
# the seed the shifts are drawn from (apply.apply_bag): demucs draws them unseeded, so its stems change run to run
SEED = 0
KIND = "bcvideonodes/htdemucs_ft"
# the class an official file's metadata names (demucs' hf.py writes klass, args and kwargs as JSON)
CLASS = "demucs.htdemucs.HTDemucs"


def unload():
    """Drops the models the model center holds (the next load builds them again): {file name: bytes of its weights},
    {} when none was loaded. The full clear calls it (nodes/full_clear.py)."""
    from ..shared import center

    return {os.path.basename(real): module_bytes(model) for _, real, (model, _) in center.drop([KIND])}


def needed(stem):
    """The indices in MODELS of the models whose weight for `stem` is not 0: the only ones its estimate needs."""
    if stem not in SOURCES:
        raise ValueError(f"htdemucs_ft has no stem {stem!r}; expected one of {', '.join(SOURCES)}")
    source = SOURCES.index(stem)
    return [i for i, row in enumerate(WEIGHTS) if row[source]]


def _fraction(value):
    """demucs' JSON for a Fraction ({"_type": "fraction", ...}) as the Fraction."""
    return Fraction(value["numerator"], value["denominator"]) if value.get("_type") == "fraction" else value


def model_config(metadata, path):
    """The HTDemucs keyword arguments the metadata of the official file `path` holds."""
    metadata = metadata or {}
    if metadata.get("klass") != CLASS or json.loads(metadata.get("args", "null")) != []:
        raise ValueError(f"{path}: expected an official HTDemucs safetensors file ({CLASS} in its metadata, as "
                         f"adefossez/HTDemucs-ft's), found {metadata.get('klass')!r}")
    return json.loads(metadata["kwargs"], object_hook=_fraction)


def _build(path):
    """(model, patcher) of the HTDemucs safetensors file `path`, in eval mode."""
    if not path.endswith(".safetensors"):
        raise ValueError(f"{path}: expected a .safetensors file; htdemucs_ft loads its official safetensors files")
    import comfy.utils
    from comfy import model_management as mm
    from comfy.model_patcher import ModelPatcher

    from ..common.tts import weights
    from .net import HTDemucs

    state, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    with weights.rng_kept():  # its default init draws; the file's fp16 weights are cast into its fp32 ones below
        model = HTDemucs(**model_config(metadata, path))
    if tuple(model.sources) != SOURCES:
        raise ValueError(f"{path}: its sources are {model.sources}, htdemucs_ft's are {list(SOURCES)}")
    model.load_state_dict(state)  # the file's fp16 weights into the fp32 model, as demucs loads them
    model.eval()
    return model, ModelPatcher(model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())


def load_htdemucs_ft(stem):
    """([model or None per model of MODELS], [the loaded models' patchers]): the HTDemucs models the estimate of
    `stem` needs (`needed`), in eval mode, each built once and held by the model center; None for the others."""
    from ..common.download import TTS_MODELS, model_dir
    from ..shared import center

    files = {i: f"{MODELS[i]}_fp16.safetensors" for i in needed(stem)}
    folder = model_dir(FOLDER, NAME, list(files.values()), TTS_MODELS)
    held = {i: center.load(KIND, os.path.join(folder, name), _build, step=log.step) for i, name in files.items()}
    return [held[i][0] if i in held else None for i in range(len(MODELS))], [patcher for _, patcher in held.values()]
