"""Sapiens2 pose (Meta, facebookresearch/sapiens2) for both packs: the files of Pose Detection's Sapiens2 `pose_model`
choices, the module built from a file and its load through the model center (center.py), one copy of each file in the
process. Each pack's pose pipeline runs it for the body, the feet and the hands and takes the face from ViTPose-H.

The model file: one safetensors file holding the module's state dict (sapiens2_net.py) and the model-file metadata of
pose_checkpoint.py (format_version, architecture, config, dtype). Two kinds:
- plain (bf16): every tensor is a module tensor;
- quantized (int8_convrot, made from the plain file by convert_to_quant, which keeps the metadata): the quantized
  Linear layers carry an int8 `.weight`, a `.weight_scale` and a `.comfy_quant` JSON tensor
  ({"format": "int8_tensorwise", "convrot": true, "orig_dtype": ...}); every other tensor is plain.
pose_checkpoint.load builds plain `nn` layers and wants one floating precision, so the module is built here (build):
the layers from comfy.ops the way core loads a detection model of either kind (comfy_extras/nodes_sam3d_body.py
SAM3DBody_Loader): a quantized file with the operations core picks for a quantized diffusion model
(comfy.ops.pick_operations with the file's quant config -> mixed_precision_ops), computing in the file's orig_dtype; a
plain file with the operations core picks for the weight dtype (unet_dtype / unet_manual_cast / pick_operations).

The files are in their own repository, REPO, at its top level, and go into ComfyUI's detection model folder: bf16 made
by ComfyUI-BCVideoNodes' scripts/convert_sapiens2.py from the transformers checkpoints, int8_convrot made by
convert_to_quant from the file that script writes (fp32 for 0.4b and 5b, bf16 for 0.8b and 1b). comfy is imported on
the first load.
"""

import json

import torch

from . import center
from . import pose_checkpoint as checkpoint
from .sapiens2_net import Sapiens2PoseNet

ARCHITECTURE = "sapiens2_pose"
# the model center kind of a Sapiens2 file's module; a forced precision is its variant ("sapiens2_pose:float32"). Not a
# variant of pose_checkpoint.KIND: an entry here is (ModelPatcher, compute dtype, quantized), not a ModelPatcher
KIND = "sapiens2_pose"
FOLDER = checkpoint.FOLDER
REPO = "beycanai/sapiens2-convrot"
URL = f"https://huggingface.co/{REPO}/resolve/main/"
# The files of Pose Detection's Sapiens2 `pose_model` choices, in the order the widgets list them: the largest model
# first, int8 ConvRot before bf16. The file sapiens2_pose_<size>_<precision>.safetensors is the choice
# "Sapiens2 <size> <precision>", its precision's "_" a space (FILES).
_FILES = (
    "sapiens2_pose_5b_int8_convrot.safetensors",
    "sapiens2_pose_5b_bf16.safetensors",
    "sapiens2_pose_1b_int8_convrot.safetensors",
    "sapiens2_pose_1b_bf16.safetensors",
    "sapiens2_pose_0.8b_int8_convrot.safetensors",
    "sapiens2_pose_0.8b_bf16.safetensors",
    "sapiens2_pose_0.4b_int8_convrot.safetensors",
    "sapiens2_pose_0.4b_bf16.safetensors",
)


def _choice(file):
    size, precision = file.removeprefix("sapiens2_pose_").removesuffix(".safetensors").split("_", 1)
    return f"Sapiens2 {size} {precision.replace('_', ' ')}"


# {pose_model choice: its file}, in the widgets' order
FILES = {_choice(file): file for file in _FILES}
# Sapiens2 runs in bf16 (its training precision) or fp32; fp16 is not offered
SUPPORTED_DTYPES = [torch.bfloat16, torch.float32]


def quant_compute_dtype(state):
    """The compute dtype of a quantized state dict (the first .comfy_quant's orig_dtype), None when the
    state dict carries no .comfy_quant tensor."""
    for key, value in state.items():
        if key.endswith(".comfy_quant"):
            conf = json.loads(value.numpy().tobytes())
            name = str(conf.get("orig_dtype", "bfloat16")).replace("torch.", "")
            dtype = getattr(torch, name, None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f"{key}: orig_dtype {conf.get('orig_dtype')!r} is not a torch dtype")
            return dtype
    return None


def operations_for(state, load_device, dtype=None):
    """(operations, build dtype, compute dtype, quantized) for a state dict, as core picks them.
    `dtype` forces the precision of a plain file (float32 for a parity check)."""
    import types

    import comfy.model_management as mm
    import comfy.ops
    import comfy.utils

    quant_config = comfy.utils.detect_layer_quantization(state, "")
    if quant_config is not None:
        if dtype is not None:
            raise ValueError("a quantized model file computes in its own orig_dtype; do not force a dtype")
        compute = quant_compute_dtype(state)
        ops = comfy.ops.pick_operations(None, compute, load_device=load_device,
                                        model_config=types.SimpleNamespace(quant_config=quant_config))
        return ops, compute, compute, True
    if dtype is not None:
        return comfy.ops.pick_operations(dtype, None, load_device=load_device, disable_fast_fp8=True), dtype, dtype, False
    weight_dtype = comfy.utils.weight_dtype(state)
    storage = mm.unet_dtype(device=load_device, model_params=-1, supported_dtypes=SUPPORTED_DTYPES,
                            weight_dtype=weight_dtype)
    manual_cast = mm.unet_manual_cast(storage, load_device, supported_dtypes=SUPPORTED_DTYPES)
    ops = comfy.ops.pick_operations(storage, manual_cast, load_device=load_device, disable_fast_fp8=True)
    return ops, storage, manual_cast or storage, False


def build(state, config, load_device, dtype=None, source="state dict"):
    """(net, compute dtype, quantized): the module built from `config` with the operations for `state`,
    `state` loaded into it. Missing or unexpected tensors are refused, every one listed."""
    ops, build_dtype, compute, quantized = operations_for(state, load_device, dtype)
    net = Sapiens2PoseNet(config, dtype=build_dtype, operations=ops).eval()
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"{source} does not match the Sapiens2 pose module its config describes: "
                         f"missing {sorted(missing)[:8]}{' ...' if len(missing) > 8 else ''}, "
                         f"unexpected {sorted(unexpected)[:8]}{' ...' if len(unexpected) > 8 else ''}")
    return net, compute, quantized


def patcher(path, dtype=None, converter=None, step=None):
    """(the ModelPatcher of the Sapiens2 module in `path`, its compute dtype, whether the file is quantized), built once
    per process and file (center.load, kind KIND): both packs' Sapiens2 wrappers run this one. A quantized module
    computes in its orig_dtype, not in its int8 weights' dtype: the wrapper casts its input to the compute dtype.
    `dtype` forces a plain file's precision (float32 for a parity check; its own kind variant), None is core's choice.
    `converter`: the script a file of another format version is to be written again with
    (pose_checkpoint.model_config), None to say download it again. `step`: as center.load's."""
    kind = KIND if dtype is None else f"{KIND}:{str(dtype).replace('torch.', '')}"

    def build_patcher(file):
        import comfy.model_management as mm
        import comfy.model_patcher
        import comfy.utils

        state, metadata = comfy.utils.load_torch_file(file, safe_load=True, return_metadata=True)
        config = checkpoint.model_config(metadata or {}, file, ARCHITECTURE, converter)
        net, compute, quantized = build(state, config, mm.get_torch_device(), dtype, source=file)
        held = comfy.model_patcher.CoreModelPatcher(net, load_device=mm.get_torch_device(),
                                                    offload_device=mm.unet_offload_device())
        return held, compute, quantized

    return center.load(kind, path, build_patcher, step=step)
