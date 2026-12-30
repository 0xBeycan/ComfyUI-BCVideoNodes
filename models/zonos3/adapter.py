# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/models/accent_format.py (load_adapter, fit_head,
# lora_target, served_exact_name, TARGETS, GrownVocabulary) and model/src/zonos3/reference/accents.py (AccentState).
# Modified: ported onto this pack's layers; the adapter read from a safetensors file.
"""ZONOS3-Mini's LoRA adapters (Zyphra's "accent adapters", `zonos-accent-lora/1`, `/2` and `/3`): a line runs
base + strength x adapter, the adapter's shifts computed beside the base layers, as Zyphra's runtime serves them.

An adapter shifts the flat [out, in] product of a target Linear by (x @ down^T) x strength @ up (TARGETS: the attention
and Gated DeltaNet projections, the feed-forward and MoE latent projections, the router logits, the output head), the
routers' balancing biases by strength x a float32 vector, and (`/2`) each routed (token, expert) pair's gate/up
pre-activation and expert output by strength x up_e @ (down_e @ row) (Zyphra's SonicExperts layout: the w13 rows
interleave gate and up). A `/3` adapter (the speech-edit LoRA) also carries the vocabulary it was trained on
(`GrownVocabulary`: the span-end audio id 4098, three edit-marker text rows, their embedding and head rows), which the
model takes as extra rows (Zonos3LM.grow); a line that never reads or samples them runs as the release model.

The file is the release `.pt` export written as safetensors (`export_tensors`, the models job's recipe): every tensor
under its path in the export joined by "/" (`factors/<target>/down`, `exact/<name>`, `grown/<name>`), the format,
the trained shapes and the grown ids in the metadata. Zyphra ships one adapter, the speech-edit LoRA
(Zyphra/ZONOS3-Mini lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.pt, `/3`); a user's own `/1` or `/2` export,
converted the same way, runs through the same path."""
import json
from dataclasses import dataclass, field, replace

import torch

FORMAT, FORMAT_EXPERTS, FORMAT_GROWN = "zonos-accent-lora/1", "zonos-accent-lora/2", "zonos-accent-lora/3"
FORMATS = (FORMAT, FORMAT_EXPERTS, FORMAT_GROWN)
EXPERT_WEIGHTS = ("w13", "w2")
BALANCING_BIASES = ".balancing_biases"
_LEGACY_BALANCING_BIASES = ".parametrizations.balancing_biases.original"
_DROPPED_ROUTER_STATE = (".router.ent_denom", ".router.normalized_entropy")
# Zyphra's lingua apps.zonos.lora.DEFAULT_TARGETS
TARGETS = ("attention.wq", "attention.wkv", "attention.wo", "attention.gater", "attention.in_proj", "feed_forward.w_in",
           "feed_forward.w_out", "feed_forward.latent_down", "feed_forward.latent_up", "router.router_linear",
           "multi_output")
SEPARATOR = "/"


def lora_target(module: str) -> str | None:
    """The TARGETS entry a module name matches (lingua's suffix rule), or None."""
    return next((t for t in TARGETS if module == t or module.endswith("." + t)), None)


@dataclass(frozen=True)
class GrownVocabulary:
    """The vocabulary a `/3` adapter needs: the span-end audio id, the extra text rows and the rows they add (tensor
    name -> float32 rows: each audio embedder's span-end row [1, dim], the text embedder's extra rows [extra, dim],
    the output head's span-end row of each codebook block [codebooks, dim])."""
    span_end_id: int
    text_extra_tokens: int
    rows: dict


@dataclass(frozen=True)
class Adapter:
    """One parsed adapter: `linear` module -> (down [K, in], up [K, out]) float32 (the shift (x @ down^T) @ up on the
    flat [out, in] product), `shapes` the weight shape each was trained on, `experts` experts module -> weight (w13,
    w2) -> (up [E, out, r], down [E, r, in]), `router_bias` router module -> float32 [experts], `grown` (`/3`)."""
    name: str
    format: str
    linear: dict = field(default_factory=dict)
    shapes: dict = field(default_factory=dict)
    experts: dict = field(default_factory=dict)
    router_bias: dict = field(default_factory=dict)
    grown: GrownVocabulary | None = None
    # (device, dtype, head rows) -> the factors placed there (attach): the same tensors at every attach, so a step
    # captured as a CUDA graph keeps reading them
    placed: dict = field(default_factory=dict, compare=False, repr=False)


def export_tensors(export: dict) -> tuple[dict, dict]:
    """(tensors, metadata) of a release `.pt` adapter export (the dict torch.load(weights_only=True) gives), for
    safetensors: every tensor under its path joined by SEPARATOR, the rest as JSON metadata."""
    fmt = export.get("format")
    if fmt not in FORMATS:
        raise ValueError(f"not a {' / '.join(FORMATS)} adapter export (format {fmt!r})")
    tensors, shapes, experts = {}, {}, {}
    for target, pair in export["factors"].items():
        tensors[SEPARATOR.join(("factors", target, "down"))] = pair["down"].contiguous()
        tensors[SEPARATOR.join(("factors", target, "up"))] = pair["up"].contiguous()
        shapes[target] = [int(v) for v in pair["shape"]]
        if "experts" in pair:
            experts[target] = int(pair["experts"])
    for name, shift in export["exact"].items():
        tensors[SEPARATOR.join(("exact", name))] = shift.contiguous()
    metadata = {"format": fmt, "shapes": json.dumps(shapes), "experts": json.dumps(experts)}
    if fmt == FORMAT_GROWN:
        g = export["grown"]
        for name, rows in g["rows"].items():
            tensors[SEPARATOR.join(("grown", name))] = rows.contiguous()
        metadata["grown"] = json.dumps({"span_end_id": int(g["span_end_id"]),
                                        "text_extra_tokens": int(g["text_extra_tokens"])})
    return tensors, metadata


def parse(name: str, tensors: dict, metadata: dict) -> Adapter:
    """The Adapter of a converted file's tensors and metadata (export_tensors); raises ValueError for a file no line
    can apply (load_adapter's checks)."""
    fmt = metadata.get("format")
    if fmt not in FORMATS:
        raise ValueError(f"{name}: not a {' / '.join(FORMATS)} adapter (format {fmt!r})")
    shapes, counts = json.loads(metadata.get("shapes", "{}")), json.loads(metadata.get("experts", "{}"))
    groups: dict = {"factors": {}, "exact": {}, "grown": {}}
    for key, tensor in tensors.items():
        group, _, rest = key.partition(SEPARATOR)
        if group not in groups:
            raise ValueError(f"{name}: unexpected tensor {key!r}")
        if group == "factors":
            target, _, part = rest.rpartition(SEPARATOR)
            groups["factors"].setdefault(target, {})[part] = tensor
        else:
            groups[group][rest] = tensor
    grown = None
    if fmt == FORMAT_GROWN:
        g = json.loads(metadata["grown"])
        grown = GrownVocabulary(int(g["span_end_id"]), int(g["text_extra_tokens"]),
                                {key: rows.float() for key, rows in groups["grown"].items()})
    router_bias = {}
    for target, shift in groups["exact"].items():
        if any(part in target for part in _DROPPED_ROUTER_STATE):
            continue
        served, zero_mean = target, False
        if target.endswith(_LEGACY_BALANCING_BIASES):
            served, zero_mean = target.removesuffix(_LEGACY_BALANCING_BIASES) + BALANCING_BIASES, True
        if not served.endswith(".router" + BALANCING_BIASES):
            raise ValueError(f"{name}: shifts {target}; an adapter applies only linear factors and router balancing "
                             "biases")
        shift = shift.float()
        router_bias[served.removesuffix(BALANCING_BIASES)] = shift - shift.mean() if zero_mean else shift
    linear, trained, experts = {}, {}, {}
    for target, pair in groups["factors"].items():
        if ".experts." in target or target in counts:
            if fmt == FORMAT:
                raise ValueError(f"{name}: a {FORMAT} adapter shifts MoE expert weights ({target})")
            module, _, weight = target.rpartition(".")
            if not module.endswith("feed_forward.experts") or weight not in EXPERT_WEIGHTS:
                raise ValueError(f"{name}: shifts expert tensor {target!r}; expert factors are "
                                 f"<layer>.feed_forward.experts.{{{','.join(EXPERT_WEIGHTS)}}}")
            up, down, shape = pair["up"], pair["down"], tuple(shapes[target])
            if (len(shape) != 3 or counts.get(target) != shape[0] or tuple(up.shape) != (shape[0], shape[1],
                                                                                        down.shape[-2])
                    or tuple(down.shape) != (shape[0], down.shape[-2], shape[2])):
                raise ValueError(f"{name}: {target} factors up {tuple(up.shape)}, down {tuple(down.shape)} do not "
                                 f"shift the [E, out, in] weight {shape}")
            experts.setdefault(module, {})[weight] = (up.float(), down.float())
            continue
        if not target.endswith(".weight"):
            raise ValueError(f"{name}: factor {target!r} is not a weight")
        module = target.removesuffix(".weight")
        if lora_target(module) is None:
            raise ValueError(f"{name}: shifts {module!r}, outside the LoRA targets {', '.join(TARGETS)}")
        linear[module] = (pair["down"].float(), pair["up"].float().T)
        trained[module] = tuple(shapes[target])
    return Adapter(name, fmt, linear, trained, experts, router_bias, grown)


def load(path: str) -> Adapter:
    """The adapter of a converted safetensors file (its stem is its name)."""
    import os

    from ..common.tts import weights

    state, metadata = weights.read(path)
    return parse(os.path.splitext(os.path.basename(path))[0], state, metadata)


def fit_head(adapter: Adapter, head_rows: int) -> Adapter:
    """`adapter` on an output head of `head_rows` rows: an adapter trained before the vocabulary grew (a `/3`
    adapter's) shifts the old rows only, so its head factor gains a zero up column at each block's new row."""
    shape = adapter.shapes.get("multi_output")
    if shape is None or shape[0] >= head_rows or shape[0] % (head_rows - shape[0]):
        return adapter
    blocks = head_rows - shape[0]
    down, up = adapter.linear["multi_output"]
    k = up.shape[0]
    up = torch.cat((up.view(k, blocks, -1), up.new_zeros(k, blocks, 1)), 2).reshape(k, head_rows)
    return replace(adapter, linear={**adapter.linear, "multi_output": (down, up)},
                   shapes={**adapter.shapes, "multi_output": (head_rows, *shape[1:])})


def adapted(module, x):
    """`module(x)` (a Linear) plus the shift of the adapter attached to it (attach): Zyphra's
    y + ((x @ down^T) * strength) @ up."""
    y = module(x)
    lora = module.__dict__.get("lora")
    if lora is None:
        return y
    down, up, strength = lora
    return y + ((x @ down.T) * strength) @ up


def _flat(shape):
    out = 1
    for size in shape[:-1]:
        out *= int(size)
    return out, int(shape[-1])


def _place(adapter: Adapter, device, dtype, head_rows: int):
    """`adapter` fitted to a head of `head_rows` rows, its factors on `device` in `dtype` (the router shifts float32),
    made once per placement."""
    key = (str(device), dtype, head_rows)
    if key not in adapter.placed:
        fitted = fit_head(adapter, head_rows)
        linear = {m: (down.to(device, dtype), up.to(device, dtype)) for m, (down, up) in fitted.linear.items()}
        experts = {m: {w: (up.to(device, dtype), down.to(device, dtype)) for w, (up, down) in factors.items()}
                   for m, factors in fitted.experts.items()}
        router = {m: shift.to(device, torch.float32) for m, shift in fitted.router_bias.items()}
        adapter.placed[key] = (linear, fitted.shapes, experts, router)
    return adapter.placed[key]


def attach(model, adapter: Adapter, strength: float, grown: bool = False):
    """Puts `adapter` at `strength` on the Zonos3LM `model` (its factors on the model's device and dtype, checked
    against its weights): the Linear shifts (adapted), the router bias shifts and the expert factors its MoE layers
    read; `grown`: the lines it runs read the grown head (a speech-edit fill), whose new rows a `/3` adapter leaves
    unshifted (fit_head). A Gated DeltaNet layer's fused in_proj factor is split as its four projections split the
    fused weight (qkv, z, a, b). detach() takes it off."""
    head = model.multi_output.weight
    blocks = model.head_extra.shape[0] if grown else 0
    linear, shapes, experts, router_bias = _place(adapter, head.device, head.dtype, head.shape[0] + blocks)
    strength = float(strength)
    detach(model)
    for module, (down, up) in linear.items():
        targets = _modules(model, module)
        out = sum(target.weight.shape[0] for _, target in targets) + (blocks if module == "multi_output" else 0)
        if _flat(shapes[module]) != (out, targets[0][1].weight.shape[1]):
            raise ValueError(f"{adapter.name}: {module} was trained on a {tuple(shapes[module])} weight, the model's "
                             f"is [{out}, {targets[0][1].weight.shape[1]}]")
        if module == "multi_output":
            model.head_lora = (down, up, strength)
            continue
        start = 0
        for _, target in targets:
            width = target.weight.shape[0]
            target.__dict__["lora"] = (down, up[:, start:start + width], strength)
            start += width
    for module, shift in router_bias.items():
        router = _get(model, module)
        if router.balancing_biases.shape != shift.shape:
            raise ValueError(f"{adapter.name}: shifts {module}.balancing_biases, not a router of the model")
        router.__dict__["shift"] = (shift, strength)
    for module, factors in experts.items():
        moe = _get(model, module.removesuffix(".experts"))
        served = {"w13": moe.experts.gate_up_proj, "w2": moe.experts.down_proj}
        for weight, (up, down) in factors.items():
            if (up.shape[0], up.shape[1], down.shape[2]) != tuple(served[weight].shape):
                raise ValueError(f"{adapter.name}: {module}.{weight} factors do not shift the model's [E, out, in] "
                                 f"{tuple(served[weight].shape)}")
        moe.__dict__["lora"] = (factors, strength)
    model.adapter = (adapter.name, strength, grown)


def detach(model):
    """Takes the attached adapter off `model` (nothing when none is attached)."""
    for module in model.modules():
        module.__dict__.pop("lora", None)
        module.__dict__.pop("shift", None)
    model.head_lora = None
    model.adapter = None


def _get(model, name):
    module = model
    for part in name.split("."):
        module = getattr(module, part) if not part.isdigit() else module[int(part)]
    return module


def _modules(model, name):
    """[(name, Linear)] the release module `name` is in this port: a Gated DeltaNet layer's in_proj is its four
    projections and its wo the out_proj; every other target keeps its name."""
    if name == "multi_output":
        return [(name, model.multi_output)]
    parent, _, leaf = name.rpartition(".")
    owner = _get(model, parent)
    if hasattr(owner, "in_proj_qkv"):
        if leaf == "in_proj":
            return [(f"{parent}.{part}", getattr(owner, part))
                    for part in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")]
        if leaf == "wo":
            return [(f"{parent}.out_proj", owner.out_proj)]
    found = getattr(owner, leaf, None)
    if found is None or not hasattr(found, "weight"):
        raise ValueError(f"the adapter targets {name!r}, which the model lacks")
    return [(name, found)]
