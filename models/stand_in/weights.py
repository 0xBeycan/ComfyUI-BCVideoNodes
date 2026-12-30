"""Stand-In's weights: a rank-128 LoRA on the q, k and v projections of the reference tokens in every
self-attention block, one file per Wan 2.2 T2V A14B expert (high noise, low noise; BowenXue/Stand-In's),
downloaded from beycanai/video-models' stand_in/ into ComfyUI's models/stand_in/ on first use
(models/common/download.model_path: no core loader loads them).

The files are safetensors: beycanai/video-models holds the official checkpoints' tensors unchanged
(`blocks.<i>.self_attn.<q|k|v>_loras.<down|up>.weight`, fp32; BowenXue/Stand-In releases them as torch
pickles), and another conversion may carry the same keys with `diffusion_model.` in front, as Kijai's
fp16 files. Any other file is refused, so no pickle is ever read."""
import re

# each expert's file, and the models folder it goes into (and beycanai/video-models holds it in)
HIGH = "Stand-In_wan2.2_T2V_A14B_high_fp32.safetensors"
LOW = "Stand-In_wan2.2_T2V_A14B_low_fp32.safetensors"
FOLDER = "stand_in"

PROJECTIONS = ("q", "k", "v")
_KEY = re.compile(r"^(?:diffusion_model\.)?blocks\.(\d+)\.self_attn\.([qkv])_loras\.(down|up)\.weight$")


def parse(state_dict):
    """The LoRA of each block, in block order: [{"q": (down, up), "k": ..., "v": ...}], down [rank, dim]
    and up [dim, rank] as the file holds them. Raises on a key that is not Stand-In's, a missing
    block or projection, or shapes that do not chain."""
    found = {}
    unknown = []
    for key, tensor in state_dict.items():
        match = _KEY.match(key)
        if match is None:
            unknown.append(key)
            continue
        block, projection, part = int(match.group(1)), match.group(2), match.group(3)
        found.setdefault(block, {}).setdefault(projection, {})[part] = tensor
    if unknown:
        raise ValueError(f"not a Stand-In weights file: {len(unknown)} keys are not Stand-In LoRA keys, e.g. "
                         f"{unknown[:3]}; expected blocks.<i>.self_attn.<q|k|v>_loras.<down|up>.weight "
                         f"(with or without diffusion_model.)")
    if sorted(found) != list(range(len(found))) or not found:
        raise ValueError(f"Stand-In weights hold blocks {sorted(found)}; expected 0 .. n-1 with none missing")
    blocks = []
    for index in range(len(found)):
        entry = {}
        for projection in PROJECTIONS:
            parts = found[index].get(projection, {})
            if set(parts) != {"down", "up"}:
                raise ValueError(f"Stand-In weights: block {index} {projection}_loras holds {sorted(parts)}; "
                                 f"expected down and up")
            down, up = parts["down"], parts["up"]
            if down.ndim != 2 or up.ndim != 2 or up.shape[1] != down.shape[0] or up.shape[0] != down.shape[1]:
                raise ValueError(f"Stand-In weights: block {index} {projection}_loras down {tuple(down.shape)} and "
                                 f"up {tuple(up.shape)} do not chain (down [rank, dim], up [dim, rank])")
            entry[projection] = (down, up)
        blocks.append(entry)
    return blocks


def load(path):
    """`parse` of the safetensors file at `path`; any other file is refused before it is opened."""
    import comfy.utils

    if not path.lower().endswith((".safetensors", ".sft")):
        raise ValueError(f"{path}: Stand-In weights are read from safetensors only; take the files of "
                         f"beycanai/video-models' stand_in/ (docs/guide/stand-in.md).")
    return parse(comfy.utils.load_torch_file(path, safe_load=True))
