"""The pose model files both packs load, their format, and their load through the model center (center.py).

YOLOv10x (the person box) and ViTPose-H (the 133 COCO-WholeBody keypoints) are native torch modules (yolo_net.py,
vitpose_net.py). Each file is one safetensors file holding the module's own state dict and, in the safetensors
metadata, which module it is and the config that module is built from. The file needs nothing else to be loaded,
and nothing reads ONNX at runtime: ComfyUI-BCVideoNodes' scripts/convert_models.py writes the files from the ONNX
exports (save, below) into beycanai/utility-models, detection/, and both packs download them from there into
ComfyUI's detection model folder.

A file that is not what the module expects is refused with what was expected and what was found. There is no
fallback: a model that quietly half-loads is a model nobody can debug.
"""

import json

import torch

from . import center

FOLDER = "detection"
URL = "https://huggingface.co/beycanai/utility-models/resolve/main/detection/"
YOLOV10X = "yolov10x_fp32.safetensors"
VITPOSE_H = "vitpose_h_wholebody_fp16.safetensors"

# bump when a module's config or parameter layout changes incompatibly; files written by another format version
# are refused rather than guessed at
FORMAT_VERSION = 1


def architectures():
    """{architecture name in a file's metadata: the module class}."""
    from .vitpose_net import ViTPoseNet
    from .yolo_net import YOLOv10Net

    return {"vitpose": ViTPoseNet, "yolov10": YOLOv10Net}


# the model center family of the pose modules: an `architecture` file's module is kind f"{KIND}:{architecture}"
KIND = "pose"


def kind(architecture):
    """The model center kind of an `architecture` file's module."""
    return f"{KIND}:{architecture}"


def build(architecture, config, device="meta"):
    """The module for `architecture` from its config, with empty parameters on `device`
    (the meta device by default, so building costs no memory until the weights arrive)."""
    known = architectures()
    if architecture not in known:
        raise ValueError(f"unknown model architecture {architecture!r}; expected one of {sorted(known)}")
    with torch.device(device):
        return known[architecture](config).eval()


def save(net, architecture, path, dtype, extra=None):
    """Writes `net`'s state dict, floating tensors cast to `dtype`, with the architecture and the config the net was
    built from in the metadata. `extra` is more metadata (string values), e.g. where the weights came from."""
    from safetensors.torch import save_file

    expected = architectures().get(architecture)
    if type(net) is not expected:
        raise TypeError(f"{type(net).__name__} is not the {architecture} module "
                        f"({expected.__name__ if expected else 'none known'})")
    tensors = {name: (t.to(dtype) if t.is_floating_point() else t).contiguous().cpu()
               for name, t in net.state_dict().items()}
    metadata = {"format_version": str(FORMAT_VERSION), "architecture": architecture,
                "config": json.dumps(net.config), "dtype": str(dtype).replace("torch.", "")}
    metadata.update(extra or {})
    save_file(tensors, path, metadata=metadata)


def read_metadata(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        return f.metadata() or {}


def model_config(metadata, path, architecture, converter=None):
    """The module config in a model file's `metadata`, after checking the file holds an `architecture` module of
    this format version. A file of another version is to be replaced: written again with `converter` (a script) when
    one is named, else downloaded again."""
    found = metadata.get("architecture")
    if found != architecture:
        raise ValueError(f"{path}: expected a {architecture} model file, found "
                         f"{'no architecture in its metadata' if found is None else repr(found)}")
    version = metadata.get("format_version")
    if version != str(FORMAT_VERSION):
        fix = f"convert the model again with {converter}" if converter else \
            "delete it and the node downloads the current file again"
        raise ValueError(f"{path}: expected model file format {FORMAT_VERSION}, found {version!r}; {fix}")
    if "config" not in metadata:
        raise ValueError(f"{path}: expected the model config in the file metadata, found none")
    return json.loads(metadata["config"])


def load(path, architecture, device="cpu"):
    """The module stored in `path`, which has to be an `architecture` file, with its weights on `device` in the
    file's own precision. A new module each call: patcher() is the load that keeps one per file."""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device=str(device)) as f:
        net = build(architecture, model_config(f.metadata() or {}, path, architecture))
        state = {name: f.get_tensor(name) for name in f.keys()}
    check_state(net, state, path)
    net.load_state_dict(state, strict=True, assign=True)
    return net


def check_state(net, state, source):
    """Raises when `state` does not have exactly the tensors `net` expects, in shape and
    in one floating precision, listing every difference."""
    expected = {name: tuple(t.shape) for name, t in net.state_dict().items()}
    found = {name: tuple(t.shape) for name, t in state.items()}
    problems = []
    missing = sorted(set(expected) - set(found))
    unexpected = sorted(set(found) - set(expected))
    if missing:
        problems.append(f"missing {len(missing)} tensors: {', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
    if unexpected:
        problems.append(f"{len(unexpected)} unexpected tensors: {', '.join(unexpected[:8])}"
                        f"{' ...' if len(unexpected) > 8 else ''}")
    for name in sorted(set(expected) & set(found)):
        if expected[name] != found[name]:
            problems.append(f"{name}: expected shape {list(expected[name])}, found {list(found[name])}")
    dtypes = sorted({str(t.dtype) for t in state.values() if t.is_floating_point()})
    if len(dtypes) > 1:
        problems.append(f"expected one floating precision, found {', '.join(dtypes)}")
    if problems:
        raise ValueError(f"{source} does not match the {type(net).__name__} its config describes:\n  "
                         + "\n  ".join(problems))


def patcher(path, architecture, step=None):
    """The `architecture` module of the file at `path` in a ModelPatcher ComfyUI's model management loads and
    offloads like any other model, built once per process (center.load): both packs' pose wrappers run this one.
    `step`: as center.load's."""

    def build_patcher(file):
        import comfy.model_management as mm
        import comfy.model_patcher

        return comfy.model_patcher.CoreModelPatcher(load(file, architecture), load_device=mm.get_torch_device(),
                                                    offload_device=mm.unet_offload_device())

    return center.load(kind(architecture), path, build_patcher, step=step)
