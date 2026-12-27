"""LoRA on a TTS engine's model, through ComfyUI's own weight patches: the LoRA file's layers mapped onto the modules of
the engine's ModelPatcher (models/common/engine.EngineModel), read into core's patch objects (comfy.lora.load_lora) and
added to a clone of that patcher at the LoRA's strength. Loading the clone patches the weights as core patches any
model's: the weight plus strength x scale x up @ down, computed in core's LoRA dtype and rounded to the weight's dtype;
an int8 ConvRot weight is dequantized, patched and quantized again (core's mixed-precision set_weight: its own int8
rounding); unloading restores the weights. The one place the pack reaches core's LoRA internals.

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
import json
import os
import re
from typing import NamedTuple

import torch

from ....libs import log
from . import weights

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


def patched(patcher, loras, prefixes):
    """A clone of the ModelPatcher `patcher` with the patches of `loras` (Lora, in order) at their strengths; the
    engine's `prefixes` name its modules' released checkpoint prefixes (names)."""
    state = patcher.model.state_dict()
    keys = list(state)
    shapes = {key: tuple(tensor.shape) for key, tensor in state.items()}
    clone = patcher.clone()
    for lora in loras:
        clone.add_patches(patches(lora.path, keys, prefixes, shapes), float(lora.strength))
    return clone
