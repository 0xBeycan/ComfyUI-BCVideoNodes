"""FlashVSR+'s models as ComfyUI models: the DiT of a mode with its LQ projection and the fixed prompt embedding, the
TCDecoder and the Wan 2.1 VAE. Each is built once from its files (downloaded from beycanai/video-models when missing),
held by the model center (models/shared/center.py, this pack's kinds DIT_KIND, TCDECODER_KIND and WAN_VAE_KIND of
FAMILY: one file per kind at a time; the DiT of the other mode replaces it) in its own ModelPatcher, so core's model
management moves its weights between devices; the full clear drops them (unload).

The DiT is built on the operations core picks for its file (models/common/operations.py: int8 ConvRot block linears
on core's int8 kernels, computing in core's diffusion dtype); the TCDecoder is a plain module in bfloat16 where the
device supports it (the official dtype), else float32; the Wan 2.1 VAE is core's (comfy.sd.VAE)."""
import os
from typing import NamedTuple

import torch

from ...libs import log
from . import config

REPO = "beycanai/video-models"
DIT_FOLDER, VAE_FOLDER = "diffusion_models", "vae"
# (folder, file) -> its path in REPO
DIT_FILES = {mode: f"flashvsr_plus_{mode}_dit_int8_convrot.safetensors" for mode in config.MODES}
LQ_FILES = {mode: f"flashvsr_plus_{mode}_lq_proj_in_bf16.safetensors" for mode in config.MODES}
CONTEXT_FILE = "flashvsr_plus_prompt_context_bf16.safetensors"
TCDECODER_FILE = "flashvsr_plus_tcdecoder.safetensors"
WAN_VAE_FILE = "wan_2.1_vae.safetensors"
DOWNLOADS = {
    **{(DIT_FOLDER, name): f"{DIT_FOLDER}/flashvsr_plus/{name}" for name in (*DIT_FILES.values(), *LQ_FILES.values(),
                                                                            CONTEXT_FILE)},
    (VAE_FOLDER, TCDECODER_FILE): f"{VAE_FOLDER}/{TCDECODER_FILE}",
    (VAE_FOLDER, WAN_VAE_FILE): f"{VAE_FOLDER}/{WAN_VAE_FILE}",
}
# the DiT's dtypes (the official runs bf16)
DIT_DTYPES = [torch.bfloat16, torch.float32]
CONTEXT_KEY = "context"


FAMILY = "bcvideonodes/flashvsr_plus"
DIT_KIND, TCDECODER_KIND, WAN_VAE_KIND = f"{FAMILY}:dit", f"{FAMILY}:tcdecoder", f"{FAMILY}:wan_vae"


class DiT(NamedTuple):
    patcher: object        # comfy.model_patcher.ModelPatcher of `module`
    module: object         # dit.FlashVSRDiT
    compute_dtype: object  # its inputs' dtype
    context: object        # the prompt embedding [1, tokens, 4096] on the CPU


class Decoder(NamedTuple):
    patcher: object
    module: object         # tiny_decoder.TCDecoder, or comfy.sd.VAE for the Wan 2.1 VAE
    dtype: object


def unload():
    """Drops the models the model center holds (the next load builds them again): {file name: bytes of its weights},
    {} when none was loaded. The full clear calls it (nodes/full_clear.py)."""
    from ...libs.tensor_bytes import module_bytes
    from ..shared import center

    return {os.path.basename(real): module_bytes(model.patcher.model) for _, real, model in center.drop([FAMILY])}


def _path(folder, name):
    from ..common.download import model_path, repo_url

    return model_path(folder, name, repo_url(REPO) + DOWNLOADS[(folder, name)])


def _held(kind, path, build):
    """The model of the file at `path`, held by the model center as `kind`: `build(path)` makes it, in a logged step,
    when the center does not hold that file."""
    from ..shared import center

    return center.load(kind, path, build, single=True, step=log.step)


def _patcher(module, load_device, offload_device):
    import comfy.model_patcher

    patcher_type = getattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher)
    return patcher_type(module, load_device=load_device, offload_device=offload_device)


def _check_keys(missing, unexpected, what):
    if missing or unexpected:
        raise ValueError(f"the {what} files do not hold the model the pack builds: missing {sorted(missing)[:8]}, "
                         f"unexpected {sorted(unexpected)[:8]}. Delete them from ComfyUI's models folder so the files "
                         f"of {REPO} are downloaded again.")


def build_dit(mode, state, lq_state, context):
    """The DiT of `mode` from its state dict, its LQ projection's and the prompt embedding (load_dit without the
    files and the held model)."""
    import comfy.model_management as mm

    from ..common.operations import diffusion_operations
    from .dit import FlashVSRDiT

    operations, dtype, compute_dtype = diffusion_operations(state, DIT_DTYPES)
    module = FlashVSRDiT(mode, operations, dtype=dtype).eval().requires_grad_(False)
    mm.archive_model_dtypes(module)
    state = {**state, **{f"LQ_proj_in.{key}": value for key, value in lq_state.items()}}
    _check_keys(*module.load_state_dict(state, strict=False), f"FlashVSR+ {mode} DiT")
    return DiT(_patcher(module, mm.get_torch_device(), mm.unet_offload_device()), module, compute_dtype, context)


def load_dit(mode):
    """The DiT of `mode` (config.MODES)."""
    def build(path):
        import comfy.utils

        state = comfy.utils.load_torch_file(path, safe_load=True)
        lq_state = comfy.utils.load_torch_file(_path(DIT_FOLDER, LQ_FILES[mode]), safe_load=True)
        context = comfy.utils.load_torch_file(_path(DIT_FOLDER, CONTEXT_FILE), safe_load=True)[CONTEXT_KEY]
        return build_dit(mode, state, lq_state, context.reshape(1, -1, config.DIT.text_dim))

    return _held(DIT_KIND, _path(DIT_FOLDER, DIT_FILES[mode]), build)


def decoder_dtype(device):
    """The TCDecoder's dtype: bfloat16 where the device supports it (the official), else float32."""
    import comfy.model_management as mm

    return torch.bfloat16 if mm.should_use_bf16(device) else torch.float32


def build_tcdecoder(state):
    """The TCDecoder of its state dict, on the meta device with the weights assigned, in decoder_dtype."""
    import comfy.model_management as mm

    from .tiny_decoder import TCDecoder

    device = mm.vae_device()
    with torch.device("meta"):
        module = TCDecoder()
    try:
        module.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as error:
        _check_keys({str(error)}, (), "FlashVSR+ TCDecoder")
    dtype = decoder_dtype(device)
    module = module.eval().requires_grad_(False).to(dtype=dtype)
    module.reset()
    return Decoder(_patcher(module, device, mm.vae_offload_device()), module, dtype)


def load_decoder(kind):
    """The decoder `kind`: "tiny" (the TCDecoder) or "vae" (core's Wan 2.1 VAE)."""
    def tiny(path):
        import comfy.utils

        return build_tcdecoder(comfy.utils.load_torch_file(path, safe_load=True))

    def vae(path):
        import comfy.sd
        import comfy.utils

        model = comfy.sd.VAE(sd=comfy.utils.load_torch_file(path, safe_load=True))
        if model.latent_channels != config.DIT.out_channels or model.latent_dim != 3:
            raise ValueError(f"{path} is not the Wan 2.1 VAE; delete it so the file of {REPO} is downloaded again.")
        return Decoder(model.patcher, model, model.vae_dtype)

    if kind == "tiny":
        return _held(TCDECODER_KIND, _path(VAE_FOLDER, TCDECODER_FILE), tiny)
    if kind == "vae":
        return _held(WAN_VAE_KIND, _path(VAE_FOLDER, WAN_VAE_FILE), vae)
    raise ValueError(f"decoder must be tiny or vae; got {kind!r}.")
