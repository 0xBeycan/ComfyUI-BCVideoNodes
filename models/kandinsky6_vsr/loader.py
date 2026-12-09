# _patcher and _codec_dtype derive from kandinskylab/kandinsky-video-sr (commit 2c9f25d),
# comfyui/kandinsky6_vsr/nodes.py (_patcher, _weight_dtype),
# Apache-2.0 (models/kandinsky6_vsr/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""The three models of Kandinsky 6.0 VSR 2.0 as ComfyUI models: the SR DiT, the KVAE and the latent
upscaler of a scale, each built once from its file and held by the model center (models/shared/center.py,
this pack's kinds DIT_KIND, KVAE_KIND and LATENT_UPSCALER_KIND, the variants of FAMILY: one file per model at
a time, replaced when another file is asked for), each in its own ModelPatcher, so core's model management
moves their weights between devices. A default file missing from its model folder is downloaded from
beycanai/video-models on first use.

The DiT is built from core's Kandinsky 5 layers with the operations core picks for a diffusion model
of its file (mixed precision for an int8 ConvRot file: comfy.ops.pick_operations with the file's quant
config; the plain or manual-cast ones for a bf16 file), computing in core's diffusion dtype. The KVAE
and the upscalers are plain torch modules (vendored), in bfloat16 where the device supports it, else
float32, as the official node runs them; they load whole (no partial loading)."""
import os
from typing import NamedTuple

import torch

from ...libs import log
from ...libs.tensor_bytes import module_bytes
from . import config, keys

REPO = "beycanai/video-models"
DIT_FOLDER, VAE_FOLDER, LATENT_UPSCALER_FOLDER = "diffusion_models", "vae", "latent_upscale_models"
DEFAULT_DIT = "kandinsky6_vsr_2.0_int8_convrot.safetensors"
DEFAULT_VAE = "kandinsky6_vsr_kvae_bf16.safetensors"
# the upscaler file of each tiling scale (no widget picks it)
LATENT_UPSCALERS = {2: "kandinsky6_vsr_latent_upscaler_x2_bf16.safetensors",
                    4: "kandinsky6_vsr_latent_upscaler_x4_bf16.safetensors"}
# (folder, file) -> its path in REPO: the files downloaded when they are missing
DOWNLOADS = {
    (DIT_FOLDER, DEFAULT_DIT): f"{DIT_FOLDER}/{DEFAULT_DIT}",
    (VAE_FOLDER, DEFAULT_VAE): f"{VAE_FOLDER}/{DEFAULT_VAE}",
    **{(LATENT_UPSCALER_FOLDER, name): f"{LATENT_UPSCALER_FOLDER}/{name}" for name in LATENT_UPSCALERS.values()},
}
# the DiT's dtypes (official supported_inference_dtypes)
DIT_DTYPES = [torch.bfloat16, torch.float32]
FAMILY = "bcvideonodes/kandinsky6_vsr"
DIT_KIND, KVAE_KIND, LATENT_UPSCALER_KIND = f"{FAMILY}:dit", f"{FAMILY}:kvae", f"{FAMILY}:latent_upscaler"


class DiT(NamedTuple):
    patcher: object       # comfy.model_patcher.ModelPatcher of `module`
    module: object        # dit.Kandinsky6SRDiT
    compute_dtype: object  # the dtype its inputs are cast to
    sampling: dict        # config.dit_config's sampling settings


class KVAE(NamedTuple):
    patcher: object
    module: object        # kvae.model.KVAE
    scaling_factor: float


class LatentUpscaler(NamedTuple):
    patcher: object
    module: object        # latent_upscaler.model.LatentUpscaler
    scaling_factor: float  # the KVAE scaling factor its file names


def unload():
    """Drops the three models the model center holds (the next load builds them again): {file name: bytes of
    its weights}, {} when none was loaded. The full clear calls it (nodes/full_clear.py)."""
    from ..shared import center

    return {os.path.basename(real): module_bytes(model.module) for _, real, model in center.drop([FAMILY])}


def choices(folder, default):
    """The files of ComfyUI's model folder `folder`, sorted, with `default` among them even before it is
    downloaded."""
    import folder_paths

    return sorted({*folder_paths.get_filename_list(folder), default})


def _path(folder, name):
    """The full path of `name` in the model folder `folder`, a DOWNLOADS file downloaded when missing. Any other name
    is one of the folder's list: a value over a link or in an API prompt reaches here unchecked
    (docs/process/security.md, Untrusted input)."""
    import folder_paths

    if (folder, name) in DOWNLOADS:
        from ..common.download import model_path, repo_url

        return model_path(folder, name, repo_url(REPO) + DOWNLOADS[(folder, name)])
    path = folder_paths.get_full_path(folder, name) if name in folder_paths.get_filename_list(folder) else None
    if path is None:
        raise FileNotFoundError(f"{name} is not in ComfyUI's models/{folder} folder (nor in any {folder} path of "
                                f"extra_model_paths.yaml); put it there or pick another file.")
    return path


def _held(kind, folder, name, build):
    """The model of the file `name` in the model folder `folder`, held by the model center as `kind`: `build(path)`
    makes it, in a logged step, when the center does not hold that file (another file of `kind` dropped first)."""
    from ..shared import center

    return center.load(kind, _path(folder, name), build, single=True, step=log.step)


def _patcher(module, load_device, offload_device):
    import comfy.model_patcher

    patcher_type = getattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher)
    return patcher_type(module, load_device=load_device, offload_device=offload_device)


def _codec_dtype(device):
    """The KVAE's and the upscalers' dtype: bfloat16 where the device supports it (official _weight_dtype)."""
    import comfy.model_management as mm

    return torch.bfloat16 if mm.should_use_bf16(device) else torch.float32


def dit_operations(state):
    """(operations, weight dtype, compute dtype) for the DiT state dict, as core's diffusion-model loader
    picks them (comfy.sd.load_diffusion_model_state_dict): a file with .comfy_quant tensors gets the
    mixed-precision operations computing in core's manual-cast dtype; a plain file the dtype core picks
    for its weights."""
    import types

    import comfy.model_management as mm
    import comfy.ops
    import comfy.utils

    load_device = mm.get_torch_device()
    quant_config = comfy.utils.detect_layer_quantization(state, "")
    parameters = comfy.utils.calculate_parameters(state)
    weight_dtype = None if quant_config else comfy.utils.weight_dtype(state)
    dtype = mm.unet_dtype(model_params=parameters, supported_dtypes=DIT_DTYPES, weight_dtype=weight_dtype)
    manual_cast = mm.unet_manual_cast(None if quant_config else dtype, load_device, DIT_DTYPES)
    model_config = types.SimpleNamespace(quant_config=quant_config) if quant_config else None
    operations = comfy.ops.pick_operations(dtype, manual_cast, model_config=model_config)
    return operations, dtype, manual_cast or dtype


def _check_keys(missing, unexpected, path, what):
    if missing or unexpected:
        raise ValueError(f"{path} does not hold the {what} the pack builds: missing {sorted(missing)[:8]}"
                         f"{' ...' if len(missing) > 8 else ''}, unexpected {sorted(unexpected)[:8]}"
                         f"{' ...' if len(unexpected) > 8 else ''}. Pick the file of {REPO}.")


def build_dit(state, metadata, path):
    """The DiT of a state dict and its file's metadata (load_dit without the file and the model center)."""
    import comfy.model_management as mm

    from .dit import Kandinsky6SRDiT

    module_config, sampling = config.dit_config(metadata, path)
    state = keys.native_dit_state(state)
    operations, dtype, compute_dtype = dit_operations(state)
    module = Kandinsky6SRDiT(module_config, dtype=dtype, operations=operations).eval().requires_grad_(False)
    mm.archive_model_dtypes(module)  # as core's BaseModel does, before the weights are loaded
    _check_keys(*module.load_state_dict(state, strict=False), path, "Kandinsky 6.0 VSR SR DiT")
    return DiT(_patcher(module, mm.get_torch_device(), mm.unet_offload_device()), module, compute_dtype, sampling)


def load_dit(name=DEFAULT_DIT):
    """The SR DiT of the diffusion_models file `name` (DiT)."""
    def build(path):
        import comfy.utils

        state, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        return build_dit(state, metadata, path)

    return _held(DIT_KIND, DIT_FOLDER, name, build)


def _plain_module(module_on_meta, state, path, what, device):
    """A vendored module built on the meta device with `state` assigned (no init, no float32 copy),
    in the codec dtype of `device`."""
    try:
        module_on_meta.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as error:
        raise ValueError(f"{path} does not hold the {what} the pack builds ({error}). Pick the file of {REPO}.") from error
    return module_on_meta.eval().requires_grad_(False).to(dtype=_codec_dtype(device))


def build_kvae(state, metadata, path):
    """The KVAE of a state dict and its file's metadata (load_kvae without the file and the model center)."""
    import comfy.model_management as mm

    from .kvae.model import KVAE as Module

    scaling_factor, encoder_params, decoder_params = config.kvae_config(metadata, path)
    with torch.device("meta"):
        module = Module(encoder_params, decoder_params)
    module = _plain_module(module, state, path, "Kandinsky 6.0 VSR KVAE", mm.vae_device())
    return KVAE(_patcher(module, mm.vae_device(), mm.vae_offload_device()), module, scaling_factor)


def load_kvae(name=DEFAULT_VAE):
    """The KVAE of the vae file `name` (KVAE)."""
    def build(path):
        import comfy.utils

        state, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        return build_kvae(state, metadata, path)

    return _held(KVAE_KIND, VAE_FOLDER, name, build)


def build_latent_upscaler(state, metadata, path, scale):
    """The latent upscaler of a state dict and its file's metadata, checked to be the `scale` one."""
    import comfy.model_management as mm

    from .latent_upscaler.model import UNUSED, LatentUpscaler as Module

    entry, model_config, scaling_factor = config.latent_upscaler_config(metadata, path)
    if entry != f"x{scale}":
        raise ValueError(f"{path} is the {entry[1:]}x latent upscaler; {scale}x tiling needs the {scale}x one "
                         f"({LATENT_UPSCALERS[scale]}).")
    state = {key: tensor for key, tensor in state.items() if not key.startswith(UNUSED[entry])}
    with torch.device("meta"):
        module = Module(model_config, entry)
    module = _plain_module(module, state, path, f"Kandinsky 6.0 VSR {scale}x latent upscaler", mm.get_torch_device())
    return LatentUpscaler(_patcher(module, mm.get_torch_device(), mm.unet_offload_device()), module, scaling_factor)


def load_latent_upscaler(scale):
    """The latent upscaler of the tiling scale 2 or 4 (LATENT_UPSCALERS), from latent_upscale_models."""
    def build(path):
        import comfy.utils

        state, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        return build_latent_upscaler(state, metadata, path, scale)

    return _held(LATENT_UPSCALER_KIND, LATENT_UPSCALER_FOLDER, LATENT_UPSCALERS[scale], build)
