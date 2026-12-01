"""The CoInteract checkpoint (georgexin/cointeract checkpoint.safetensors, or checkpoint_pose.safetensors for
the pose variant: the same 1502 bf16 tensors, other values) read for core's Wan S2V model. No core
loader reads it, so it is downloaded into models/cointeract on first use (checkpoint_path).

What the file holds (the trainable parameters of the official training, train.sh):
- a rank-128 PEFT LoRA, `<module>.lora_A.default.weight` / `.lora_B.default.weight`, no alpha, on
  every block's self- and cross-attention q, k, v, o, every block's FFN Linears and the 12 audio
  injectors' q, k, v, o. The keys have no `diffusion_model.` prefix, and the FFN's carry the name
  the official MoE wrapper gives the original FFN (`ffn.ffn_base.0`, `ffn.ffn_base.2`), which core's
  model does not have: as it is, core's LoRA loader matches none of them. Renamed here to
  `diffusion_model.<module>` with `ffn.ffn_base.N` -> `ffn.N`, core's generic LoRA key, which
  core's own loader reads (`.default.` included: comfy/weight_adapter/lora.py);
- the Human-Aware MoE of every block: `blocks.<i>.ffn.router.{0,2,3}` (Linear, SiLU, LayerNorm,
  Linear to 3 logits: base, hand, face), `blocks.<i>.ffn.{hand,face}_expert.fc{1,2}` (Linear,
  GELU tanh, Linear);
- the training-only HOI branch (`depth_*`, `blocks.<i>.depth_modulation`): the official inference
  never enables it, so its tensors are left out.

A key of any other form raises: the file is not a CoInteract checkpoint. An optional
`diffusion_model.` prefix on every key (a re-saved file) is accepted. Standard library only at
module level."""
import re

PREFIX = "diffusion_model."
# the checkpoint variants (the pose one for a clip with a pose video), each its source Hugging Face repository and file
STANDARD, POSE = "standard", "pose"
VARIANTS = {STANDARD: ("georgexin/cointeract", "checkpoint.safetensors"),
            POSE: ("georgexin/cointeract", "checkpoint_pose.safetensors")}
# the model folder they are downloaded into: models/cointeract
FOLDER = "cointeract"
# the LoRA targets: block attention, the FFN under the official MoE wrapper's name, the audio injectors
_LORA = re.compile(r"^(?P<module>blocks\.\d+\.(?:self_attn|cross_attn)\.[qkvo]|blocks\.\d+\.ffn\.ffn_base\.[02]"
                   r"|audio_injector\.injector\.\d+\.[qkvo])\.lora_(?P<part>[AB])\.default\.weight$")
_MOE = re.compile(r"^blocks\.(?P<block>\d+)\.ffn\.(?P<name>(?:router\.[023]|hand_expert\.fc[12]|face_expert\.fc[12])"
                  r"\.(?:weight|bias))$")
_HOI = re.compile(r"^(?:depth_\w+\.|blocks\.\d+\.depth_modulation$)")
# the MoE tensors every block holds
MOE_KEYS = tuple(f"{module}.{param}" for module in ("router.0", "router.2", "router.3", "hand_expert.fc1",
                                                    "hand_expert.fc2", "face_expert.fc1", "face_expert.fc2")
                 for param in ("weight", "bias"))


def lora_key(module):
    """Core's generic LoRA key of a CoInteract LoRA module: `diffusion_model.` before it, the official
    MoE wrapper's `ffn.ffn_base.N` back to core's `ffn.N`."""
    return PREFIX + module.replace(".ffn.ffn_base.", ".ffn.")


def split(state_dict):
    """(lora, moe) of a CoInteract checkpoint's state dict: `lora` the LoRA tensors under core's keys
    (`diffusion_model.<module>.lora_{A,B}.default.weight`), `moe` {block index: {MOE_KEYS name:
    tensor}}, every block with all of MOE_KEYS. The HOI branch is left out; any other key raises."""
    lora, moe, unknown = {}, {}, []
    parts = {}
    for key, tensor in state_dict.items():
        name = key[len(PREFIX):] if key.startswith(PREFIX) else key
        if _HOI.match(name):
            continue
        match = _LORA.match(name)
        if match is not None:
            module = lora_key(match.group("module"))
            lora[f"{module}.lora_{match.group('part')}.default.weight"] = tensor
            parts.setdefault(module, set()).add(match.group("part"))
            continue
        match = _MOE.match(name)
        if match is not None:
            moe.setdefault(int(match.group("block")), {})[match.group("name")] = tensor
            continue
        unknown.append(key)
    if unknown:
        raise ValueError(f"Not a CoInteract checkpoint: {len(unknown)} keys are neither its LoRA, its MoE nor its HOI branch, "
                         f"e.g. {unknown[:3]}. Delete it from models/cointeract to download it again.")
    halves = sorted(module for module, found in parts.items() if found != {"A", "B"})
    if halves:
        raise ValueError(f"The CoInteract checkpoint has half a LoRA (lora_A without lora_B, or the reverse) for {halves[:3]}.")
    if not lora:
        raise ValueError("The CoInteract checkpoint holds no LoRA. Delete it from models/cointeract to download it "
                         "again.")
    for block, tensors in moe.items():
        missing = [name for name in MOE_KEYS if name not in tensors]
        if missing:
            raise ValueError(f"The CoInteract checkpoint's MoE of block {block} lacks {missing}.")
    return lora, moe


def checkpoint_path(variant):
    """The file of the checkpoint `variant` (a VARIANTS name) in models/cointeract, downloaded from its
    repository on first use."""
    from ..common.download import model_path, repo_url

    repo, filename = VARIANTS[variant]
    return model_path(FOLDER, filename, repo_url(repo) + filename)


def load(path):
    """`split` of the checkpoint file at `path` (safetensors)."""
    import comfy.utils

    return split(comfy.utils.load_torch_file(path, safe_load=True))
