"""LoRA on a TTS engine's model, run beside the weights as the adapter's own runtime runs it: the LoRA file's layers
mapped onto the modules of the engine's ModelPatcher (models/common/engine.EngineModel), read into core's patch objects
(comfy.lora.load_lora), and put on a clone of that patcher (patched) as unmerged branches (Branches): a Linear's output
plus, for each LoRA on it, strength x alpha / rank x up @ (down @ x) computed in float32, added in float32 and rounded
once to the output's dtype, as PEFT's LoRA Linear computes it. The weights stay as loaded: a bf16 weight is not
rounded again with the LoRA's small change merged in, an int8 ConvRot weight is not dequantized and quantized again,
and a LoRA set switches without moving a weight. Core merges a LoRA into the weight in its LoRA dtype (float16 on a GPU
of compute capability 8 or newer: comfy/model_management.lora_compute_dtype) and rounds it to the weight's dtype
(comfy/model_patcher.ModelPatcher.patch_weight_to_device), which keeps only part of a small change; core's own bypass
mode (comfy/weight_adapter/bypass.py) computes the branch in the Linear's dtype. A LoRA on another layer (a
convolution's or an embedding's weight), and a DoRA or LoCon one, is merged by core's patches as core merges any
model's (ModelPatcher.add_patches), and the log says so. The one place the pack reaches core's LoRA internals.

The file is safetensors (weights.read). Its formats, by the names of its tensors:
- PEFT: `<module>.lora_A.weight` / `.lora_B.weight` (also `.default.`), names under `base_model.model.`; its scale
  lora_alpha / r (alpha_pattern, use_rslora) from the adapter_config.json PEFT writes beside the file;
- VoxCPM's: `<module>.lora_A` / `.lora_B`, the scale alpha / r from the lora_config.json beside the file;
- kohya and ComfyUI's own: `<module>.lora_down.weight` / `.lora_up.weight` with `<module>.alpha` (dots, or kohya's
  underscores after `lora_`), and the diffusers spellings core reads.
A file with no alpha anywhere is scaled 1 (alpha = rank, core's rule), and the log says so.

A module name is matched on the engine's names (`names`): each weight's own name in the patcher, and its name in the
engine's released checkpoint (the engine's prefixes: {patcher module: released prefix}). A LoRA trained on a part of
the model (PEFT on a submodule) names its modules below that part: the part under which every module of the file is a
weight of the model whose shape its factors fit, the shortest such part, then the one of the engine's first module
(its prefixes' order: the language model first). A tensor that no format names, a module no weight matches, or
factors of another shape raise naming them."""
import functools
import json
import os
import re
from typing import NamedTuple

import torch
import torch.nn.functional as F

from ....libs import log
from . import weights

# the key of a LoRA set's branches among its clone's injections (ModelPatcher.set_injections), and the prefix of the
# buffers an attached branch puts on its Linear
INJECTION = "tts_lora"
PEFT_ROOT = "base_model.model."
KOHYA = ("lora_unet_", "lora_te_", "lora_")
# the files PEFT and VoxCPM write beside the LoRA weights: its alpha and rank
CONFIGS = ("adapter_config.json", "lora_config.json")
# the tensor names of the LoRA formats core reads (comfy.weight_adapter.LoRAAdapter.load, comfy.lora.load_lora), after
# the module's name: (suffix, part); the longest first
_PARTS = {".lora_up.weight": "up", ".lora_down.weight": "down", ".lora_mid.weight": "mid",
          "_lora.up.weight": "up", "_lora.down.weight": "down", ".lora_B.weight": "up", ".lora_A.weight": "down",
          ".lora.up.weight": "up", ".lora.down.weight": "down", ".lora_B": "up", ".lora_A": "down",
          ".lora_linear_layer.up.weight": "up", ".lora_linear_layer.down.weight": "down",
          ".lora_B.default.weight": "up", ".lora_A.default.weight": "down", ".alpha": "alpha",
          ".dora_scale": "dora_scale"}
SUFFIXES = tuple(sorted(_PARTS, key=len, reverse=True))


class Lora(NamedTuple):
    """A LoRA a voice runs: its `name` in the TTS LoRA list below its engine's loras/ folder, its file, its strength."""
    name: str
    path: str
    strength: float


def _split(key):
    """(module name, part) of a LoRA tensor name, or None for a name no format gives."""
    suffix = next((s for s in SUFFIXES if key.endswith(s)), None)
    return None if suffix is None else (key[:-len(suffix)], _PARTS[suffix])


def _config(path):
    """The alpha settings beside the LoRA file `path`: PEFT's adapter_config.json (lora_alpha, r, alpha_pattern,
    use_rslora) or VoxCPM's lora_config.json (lora_config: alpha, r), as {"alpha", "patterns", "rslora"}; None."""
    folder = os.path.dirname(path)
    for name in CONFIGS:
        found = os.path.join(folder, name)
        if os.path.isfile(found):
            with open(found, encoding="utf-8") as f:
                data = json.load(f)
            if "lora_alpha" in data:
                return {"alpha": float(data["lora_alpha"]), "patterns": data.get("alpha_pattern") or {},
                        "rslora": bool(data.get("use_rslora"))}
            inner = data.get("lora_config") or {}
            if "alpha" in inner:
                return {"alpha": float(inner["alpha"]), "patterns": {}, "rslora": False}
    return None


def _alpha(module, rank, config):
    """The alpha core's scale alpha / rank reads for `module` of rank `rank`: its PEFT alpha_pattern's, else the
    config's; rsLoRA's scale alpha / sqrt(rank) as alpha x sqrt(rank)."""
    alpha = next((float(value) for pattern, value in config["patterns"].items()
                  if re.match(rf"(.*\.)?({pattern})$", module)), config["alpha"])
    return alpha * rank ** 0.5 if config["rslora"] else alpha


def read(path):
    """(the LoRA file's tensors, {module name: {part: tensor name}}), its module names below PEFT's root, with an
    `<module>.alpha` tensor for each module from the config beside it when the file holds none."""
    state, _ = weights.read(path)
    modules, unknown = {}, []
    for key in state:
        split = _split(key)
        if split is None:
            unknown.append(key)
        else:
            modules.setdefault(split[0], {})[split[1]] = key
    if unknown or not modules:
        raise ValueError(f"{os.path.basename(path)} holds tensors no LoRA format names ({', '.join(unknown[:3])}); a "
                         f"TTS LoRA is a LoRA (PEFT, kohya, ComfyUI's).")
    if modules and all(name.startswith(PEFT_ROOT) for name in modules):
        state = {key[len(PEFT_ROOT):]: tensor for key, tensor in state.items()}
        modules = {name[len(PEFT_ROOT):]: {part: key[len(PEFT_ROOT):] for part, key in parts.items()}
                   for name, parts in modules.items()}
    if not any("alpha" in parts for parts in modules.values()):
        config = _config(path)
        if config is None:
            log.warning(f"{os.path.basename(path)} gives no alpha (no .alpha tensors, no adapter_config.json or "
                        f"lora_config.json beside it): it is scaled 1, as core scales such a LoRA")
        else:
            for name, parts in modules.items():
                if "down" in parts:
                    rank = state[parts["down"]].shape[0]
                    parts["alpha"] = f"{name}.alpha"
                    state[parts["alpha"]] = torch.tensor(_alpha(name, rank, config))
    return state, modules


def names(keys, prefixes):
    """{name: weight key} of the patcher's weight keys `keys` ("<module>.<...>.weight"): each by its own name (the key
    without .weight) and, for a module in `prefixes` ({patcher module: the released checkpoint's prefix of its
    tensors}), by its released name; a name two keys share maps to None."""
    found = {}

    def add(name, key):
        found[name] = key if found.get(name, key) == key else None

    for key in keys:
        if not key.endswith(".weight"):
            continue
        own = key[:-len(".weight")]
        add(own, key)
        module, _, rest = own.partition(".")
        if module in prefixes:
            add(prefixes[module] + rest, key)
    return found


def _flat(names_map):
    """`names_map` by kohya's names: every dot an underscore (a name two keys share maps to None)."""
    flat = {}
    for name, key in names_map.items():
        name = name.replace(".", "_")
        flat[name] = key if flat.get(name, key) == key else None
    return flat


def resolve(modules, names_map, fits=None, order=()):
    """{LoRA module name: weight key}: every module of `modules` (names, PEFT's root removed) matched on `names_map`
    (names()) below one part of the model under which all of them match, and their factors fit (`fits(module, key)`)
    where one does: the shortest part, then the one of the earliest patcher module in `order`. Kohya's names (no dot,
    after `lora_`) match on the names with dots as underscores. Raises naming the modules that match nowhere."""
    modules = sorted(modules)
    sep, table, lookup = ".", names_map, {m: m for m in modules}
    if all("." not in m and m.startswith("lora_") for m in modules):
        sep, table = "_", _flat(names_map)
        lookup = {m: m[len(next(p for p in KOHYA if m.startswith(p))):] for m in modules}
    first = lookup[modules[0]]

    def rank(root):
        module = (table.get(root + first) or "").partition(".")[0]
        return root.count(sep), order.index(module) if module in order else len(order), root

    roots = sorted({name[:len(name) - len(first)] for name in table if name == first or name.endswith(sep + first)},
                   key=rank)
    missing, named = modules, None
    for root in roots:
        mapped = {m: table.get(root + lookup[m]) for m in modules}
        unmatched = [m for m, key in mapped.items() if not key]
        if not unmatched:
            if fits is None or all(fits(m, key) for m, key in mapped.items()):
                return mapped
            named = named or mapped  # every name matches, a factor does not fit: the caller names it
        missing = min(missing, unmatched, key=len)
    if named is not None:
        return named
    raise ValueError(f"the LoRA's layers {', '.join(missing[:3])}{' ...' if len(missing) > 3 else ''} are no layers "
                     f"of this model: is it a LoRA of this engine and model?")


def _fits(parts, state, shape):
    """Whether a module's LoRA factors (`parts` of `state`) patch a weight of `shape`: up [out, rank, ...], down
    [rank, in, ...]; a format without both (LoCon's mid) is left to core."""
    if "up" not in parts or "down" not in parts or "mid" in parts:
        return True
    up, down = state[parts["up"]], state[parts["down"]]
    return (up.shape[0], down[0].numel(), up[0].numel()) == (shape[0], _numel(shape[1:]), down.shape[0])


def patches(path, keys, prefixes, shapes):
    """{weight key: core's patch} of the LoRA file `path` on the patcher weights `keys` (names(); `shapes`: {key: the
    weight's shape}), raising for a module no weight matches or factors of another shape."""
    import comfy.lora

    state, modules = read(path)
    mapping = resolve(modules, names(keys, prefixes), lambda module, key: _fits(modules[module], state, shapes[key]),
                      tuple(prefixes))
    for module, key in mapping.items():
        if not _fits(modules[module], state, shapes[key]):
            up, down = state[modules[module]["up"]], state[modules[module]["down"]]
            raise ValueError(f"{os.path.basename(path)}: {module} holds factors up {tuple(up.shape)}, down "
                             f"{tuple(down.shape)}, which do not patch the model's {key} {tuple(shapes[key])}: a LoRA "
                             f"of another model size?")
    loaded = comfy.lora.load_lora(state, mapping, log_missing=False)
    unread = sorted(module for module, key in mapping.items() if key not in loaded)
    if unread:
        raise ValueError(f"{os.path.basename(path)}: core reads no LoRA from {', '.join(unread[:3])}")
    return loaded


def _numel(shape):
    out = 1
    for size in shape:
        out *= int(size)
    return out


class Branch(NamedTuple):
    """One LoRA's branch on a Linear: its factors in float32, down [rank, in] and up [out, rank], and its scale
    (strength x alpha / rank, core's scale)."""
    down: torch.Tensor
    up: torch.Tensor
    scale: float


def _linear(module):
    """Whether `module` is a Linear, out = x @ weight^T + bias: torch's and comfy.ops' Linear, and the mixed-precision
    ops' (an int8 / fp8 weight), whose weight is [out_features, in_features]."""
    import comfy.ops

    if not isinstance(module, (torch.nn.Linear, comfy.ops.MixedPrecisionOp)):
        return False
    weight = getattr(module, "weight", None)
    return weight is not None and tuple(weight.shape) == (getattr(module, "out_features", None),
                                                          getattr(module, "in_features", None))


def _branch(model, key, patch, strength):
    """(the Linear, its Branch) of core's patch `patch` (patches()) on the weight `key` of `model` at `strength`; None
    for a patch that is no plain LoRA on a Linear's weight (a convolution's or an embedding's, DoRA, LoCon's mid)."""
    import comfy.weight_adapter

    if not key.endswith(".weight") or not isinstance(patch, comfy.weight_adapter.LoRAAdapter):
        return None
    up, down, alpha, mid, dora_scale, reshape = patch.weights
    if mid is not None or dora_scale is not None or reshape is not None:
        return None
    module = model.get_submodule(key[:-len(".weight")])
    if not _linear(module):
        return None
    rank = down.shape[0]
    scale = strength * (1.0 if alpha is None else float(alpha) / rank)
    return module, Branch(down.reshape(rank, -1).float(), up.reshape(up.shape[0], -1).float(), scale)


def _branched(placed, module, args, kwargs, output):
    """The Linear `module`'s `output` plus its branches `placed` ([(down, up, scale)]) of its input, as PEFT's LoRA
    Linear adds them (peft.tuners.lora.layer.Linear.forward): the input cast to the factors' float32, result +
    up(down(x)) x scale for each in turn (float32 from the first), cast back to the output's dtype."""
    x = (args[0] if args else kwargs["input"]).to(torch.float32)
    result = output
    for down, up, scale in placed:
        result = result + F.linear(F.linear(x, down), up) * scale
    return result.to(output.dtype)


_UNSET = object()


class Branches:
    """A LoRA set's branches ({Linear: [Branch], in the set's order}) as core's PatcherInjection on its patcher clone
    (comfy/patcher_extension.py): ModelPatcher attaches them (inject_model) when it has loaded the clone and takes them
    off (eject_model) when it lets the clone go for another one, evicts the model, moves its weights or the clone is
    collected (comfy/model_patcher.py; comfy/model_management.load_models_gpu detaches every other clone of the model
    first).

    Attached, a Linear runs its own forward, then a forward hook adds its branches (_branched). The factors and scales
    are on the patcher's compute device, placed there once and kept with the set, and while attached they are buffers
    of their Linear (out of its state dict), so a CUDA graph that read the Linear is captured again once a set is put
    on or taken off (decode.GraphedStep.valid compares the addresses of its weights' parameters and buffers; the scale
    is read from memory, so a set placed where a dropped one was replays right). `comfy_force_forward` is set, as core's
    bypass hooks set it, so that core's fused linear paths call the Linear rather than read its weight."""

    def __init__(self, modules):
        self.modules = modules
        self._placed = {}  # {device: {Linear: [(down, up, scale)]}}
        self._attached = []  # [(Linear, its hook's handle, its buffers' names, its own comfy_force_forward)]

    def injection(self):
        from comfy.patcher_extension import PatcherInjection

        return PatcherInjection(inject=self.attach, eject=self.detach)

    def _on(self, device):
        if device not in self._placed:
            self._placed[device] = {
                module: [(b.down.to(device), b.up.to(device), torch.tensor(b.scale, dtype=torch.float32, device=device))
                         for b in branches] for module, branches in self.modules.items()}
        return self._placed[device]

    def attach(self, patcher):
        self.detach(patcher)
        for module, placed in self._on(patcher.load_device).items():
            names = []
            for i, tensors in enumerate(placed):
                for part, tensor in zip(("down", "up", "scale"), tensors):
                    names.append(f"{INJECTION}_{i}_{part}")
                    module.register_buffer(names[-1], tensor, persistent=False)
            hook = module.register_forward_hook(functools.partial(_branched, placed), with_kwargs=True)
            self._attached.append((module, hook, names, module.__dict__.get("comfy_force_forward", _UNSET)))
            module.comfy_force_forward = True

    def detach(self, patcher):
        while self._attached:
            module, hook, names, forced = self._attached.pop()
            hook.remove()
            for name in names:
                delattr(module, name)
            if forced is _UNSET:
                module.__dict__.pop("comfy_force_forward", None)
            else:
                module.comfy_force_forward = forced


def patched(patcher, loras, prefixes):
    """A clone of the ModelPatcher `patcher` running `loras` (Lora, in order) at their strengths: their branches on its
    Linears (Branches), core's merged patches on any other layer; the engine's `prefixes` name its modules' released
    checkpoint prefixes (names). A LoRA at strength 0 is read (a misfit raises) and adds nothing."""
    model = patcher.model
    state = model.state_dict()
    keys = list(state)
    shapes = {key: tuple(tensor.shape) for key, tensor in state.items()}
    clone = patcher.clone()
    branches = {}
    for lora in loras:
        strength, merged = float(lora.strength), {}
        for key, patch in patches(lora.path, keys, prefixes, shapes).items():
            found = _branch(model, key, patch, strength)
            if found is None:
                merged[key] = patch
            elif found[1].scale:
                branches.setdefault(found[0], []).append(found[1])
        if merged and strength:
            log.warning(f"{os.path.basename(lora.path)}: {len(merged)} of its layers ({', '.join(sorted(merged)[:3])}"
                        f"{' ...' if len(merged) > 3 else ''}) are no plain LoRA on a Linear (a convolution's or an "
                        f"embedding's, DoRA, LoCon): merged into their weights as ComfyUI merges any model's")
            clone.add_patches(merged, strength)
    if branches:
        clone.set_injections(INJECTION, [Branches(branches).injection()])
    return clone
