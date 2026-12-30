"""The S2V module attach: a Wan 14B trunk (a T2V, I2V or Bernini-R expert; int8 convrot, fp8 or
16-bit) and the S2V-only module (the 165 tensors of audio_injector, casual_audio_encoder,
cond_encoder, frame_packer and trainable_cond_mask, as drozbay's Wan2.2-S2V-14B-module holds them)
in one state dict that core detects as WAN22_S2V (comfy/model_detection.py:761 reads
casual_audio_encoder.encoder.final_linear.weight), or a full S2V / IS2V / Bernini-R-S2V file alone.

Core loads the result (comfy.sd.load_diffusion_model_state_dict) with the trunk's own metadata, so
the trunk loads exactly as it loads alone: its key prefix, its quantisation metadata
(_quantization_metadata, turned into per-layer comfy_quant tensors by core's convert_old_quants)
and its config. The module's tensors join under the trunk's prefix; a quantised module brings
its quantisation along as comfy_quant tensors (core's convert_old_quants on the module alone).

The module (MODULE_FILES: bf16, and an int8 convrot conversion of it) is downloaded on first use from
beycanai/video-models: no core loader can attach it to a trunk. Another conversion of it (made with
convert_to_quant: docs/guide/wan-audio.md) is read from models/diffusion_models, listed by the word in its name
(MODULE_WORD).

comfy.* and the download (folder_paths) are imported inside the functions, so this module imports
without ComfyUI.
"""

# the S2V-only submodules of core's WanModel_S2V (comfy/ldm/wan/model.py:1289): what the module adds
# to a trunk, and what a full S2V file holds beyond one
S2V_MODULES = ("audio_injector", "casual_audio_encoder", "cond_encoder", "frame_packer", "trainable_cond_mask")
# the key core detects an S2V model by (comfy/model_detection.py:761)
DETECTION_KEY = "casual_audio_encoder.encoder.final_linear.weight"
# a Wan trunk's head (comfy/model_detection.py:770, `head.modulation`: [1, 2, dim])
HEAD_KEY = "head.modulation"

# the S2V modules s2v_module lists before they are downloaded: drozbay's bf16 extraction of Wan2.2-S2V-14B's
# S2V-only tensors (drozbay/Wan2.2-S2V-14B-module) and its int8 convrot conversion, by their path in MODULE_FOLDER
# (a saved workflow's s2v_module value, as ComfyUI lists the file once it is there); the chosen one is downloaded on
# first use from the same path of beycanai/video-models' diffusion_models/ (download.model_file)
MODULE_DIR = "wan_2.2/s2v"
MODULE_FILES = tuple(f"{MODULE_DIR}/{name}" for name in ("wan22_s2v_module_bf16.safetensors",
                                                         "wan22_s2v_module_int8_convrot.safetensors"))
# the model folder it is read from and downloaded into: the trunk's (core's Load Diffusion Model's)
MODULE_FOLDER = "diffusion_models"
# what the name of a conversion of the module holds (an int8 convrot one: docs/guide/wan-audio.md), so
# s2v_module lists it
MODULE_WORD = "s2v_module"

# Load Diffusion Model's weight_dtype widget values and the model options they set (core nodes.py
# UNETLoader.load_unet)
WEIGHT_DTYPES = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")


def weight_dtype_options(weight_dtype):
    """The model options core's UNETLoader sets for its weight_dtype widget value."""
    import torch

    if weight_dtype not in WEIGHT_DTYPES:
        raise ValueError(f"weight_dtype must be one of {', '.join(WEIGHT_DTYPES)}, got {weight_dtype!r}.")
    return {"default": {}, "fp8_e4m3fn": {"dtype": torch.float8_e4m3fn},
            "fp8_e4m3fn_fast": {"dtype": torch.float8_e4m3fn, "fp8_optimizations": True},
            "fp8_e5m2": {"dtype": torch.float8_e5m2}}[weight_dtype]


def s2v_module_path(name):
    """The S2V module file `name` (one of MODULE_FILES) at its path in models/diffusion_models or a path mapped to it,
    downloaded there on first use (models/common/download.model_file)."""
    from ..common.download import VIDEO_MODELS, model_file

    return model_file(MODULE_FOLDER, name, VIDEO_MODELS)


def module_files():
    """The S2V module files s2v_module offers: MODULE_FILES (listed before they are downloaded), then every
    other file in the diffusion_models folders with MODULE_WORD in its name (another conversion of it: fp8).
    ComfyUI lists a file in a subfolder with the system's separator: compared with "/", as MODULE_FILES writes it."""
    import os

    import folder_paths

    return list(MODULE_FILES) + [name for name in folder_paths.get_filename_list(MODULE_FOLDER)
                                 if MODULE_WORD in os.path.basename(name).lower()
                                 and name.replace(os.sep, "/") not in MODULE_FILES]


def module_file_path(name):
    """The path of the S2V module file `name` (one of module_files()): one of MODULE_FILES downloaded on first
    use, another conversion read from the diffusion_models folders."""
    import folder_paths

    return s2v_module_path(name) if name in MODULE_FILES else folder_paths.get_full_path_or_raise(MODULE_FOLDER, name)


def unet_prefix(state_dict):
    """The prefix core strips from a diffusion model file's keys before it detects the model, or ""
    (comfy/sd.py load_diffusion_model_state_dict: unet_prefix_from_state_dict, kept when a key has it)."""
    import comfy.model_detection

    prefix = comfy.model_detection.unet_prefix_from_state_dict(state_dict)
    return prefix if any(key.startswith(prefix) for key in state_dict) else ""


def _root(key, prefix):
    """The top-level submodule a key belongs to, past the file's prefix."""
    return key[len(prefix):].split(".", 1)[0]


def attach_module(trunk, module, module_metadata=None):
    """`trunk` (a Wan trunk's state dict, as its file holds it) with the S2V module's tensors added
    under the trunk's own prefix, in place; returns it. The module must hold only S2V tensors, of
    the trunk's width, and the trunk none."""
    import comfy.utils

    trunk_prefix, module_prefix = unet_prefix(trunk), unet_prefix(module)
    head = trunk.get(trunk_prefix + HEAD_KEY)
    if head is None:
        raise ValueError(f"The model file is not a Wan diffusion model (no {HEAD_KEY}): pick a Wan 2.1 / 2.2 14B "
                         "T2V, I2V or Bernini-R expert.")
    if trunk_prefix + DETECTION_KEY in trunk:
        raise ValueError("The model file already holds the S2V layers (an S2V, IS2V or Bernini-R-S2V file): set s2v_module "
                         "to none, or pick a plain T2V / I2V / Bernini-R trunk.")
    module, _ = comfy.utils.convert_old_quants(module, module_prefix, metadata=module_metadata)
    roots = {_root(key, module_prefix) for key in module}
    if roots != set(S2V_MODULES) or module_prefix + DETECTION_KEY not in module:
        raise ValueError("The s2v_module file is not the S2V module: it must hold {} and nothing else (found {}).".format(
            ", ".join(S2V_MODULES), ", ".join(sorted(roots)) or "nothing"))
    width = module[module_prefix + "trainable_cond_mask.weight"].shape[-1]
    if width != head.shape[-1]:
        raise ValueError(f"The S2V module is {width} wide and the trunk {head.shape[-1]}: the module fits Wan 14B trunks "
                         "(5120) only.")
    for key in list(module):
        trunk[trunk_prefix + key[len(module_prefix):]] = module.pop(key)
    return trunk


def load_s2v_model(trunk_path, module_path=None, model_options=None, disable_dynamic=False):
    """The WAN22_S2V model (a ModelPatcher) of the trunk file with the S2V module file attached, or of
    a full S2V file alone (module_path None), loaded by core with the trunk's metadata. Also the
    patcher's cached_patcher_init, so core can load it again (a non-dynamic delegate, a multi-GPU
    clone)."""
    import comfy.model_base
    import comfy.sd
    import comfy.utils

    model_options = dict(model_options or {})
    state_dict, metadata = comfy.utils.load_torch_file(trunk_path, safe_load=True, return_metadata=True)
    if module_path is not None:
        module, module_metadata = comfy.utils.load_torch_file(module_path, safe_load=True, return_metadata=True)
        attach_module(state_dict, module, module_metadata)
        del module
    elif unet_prefix(state_dict) + DETECTION_KEY not in state_dict:
        raise ValueError("The model file has no S2V layers: pick the S2V module file in s2v_module, or a full S2V, IS2V or "
                         "Bernini-R-S2V model.")
    patcher = comfy.sd.load_diffusion_model_state_dict(state_dict, model_options=model_options, metadata=metadata,
                                                       disable_dynamic=disable_dynamic)
    if patcher is None or not isinstance(patcher.model, comfy.model_base.WAN22_S2V):
        found = "nothing" if patcher is None else type(patcher.model).__name__
        raise RuntimeError(f"Core did not load the files as a Wan S2V model (it loaded {found}). Update ComfyUI, or check the "
                           "files are a Wan 14B trunk and the S2V module.")
    patcher.cached_patcher_init = (load_s2v_model, (trunk_path, module_path, model_options))
    return patcher
