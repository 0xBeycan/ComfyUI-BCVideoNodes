"""CoInteract on core's Wan 2.2 S2V model (comfy/ldm/wan/model.py WanModel_S2V), per model: the ModelPatcher
it is handed (a sampler's one clone), patched in place with the checkpoint's LoRA as core's weight patches
and the Human-Aware MoE added to every block's FFN: its weights by object patches, the FFN's forward
replaced while the model samples (models/common/while_sampling.py), and a DIFFUSION_MODEL wrapper. Core's
classes are untouched.

The official MoE (luoxyhappy/CoInteract diffsynth/models/moe_ffn.py, wan_video_dit_s2v.py,
pipelines/wan_video_new.py): out = ffn(x) + routing * (w_hand * hand_expert(x) + w_face *
face_expert(x)), [w_base, w_hand, w_face] = softmax(router(x)), x the FFN's input (the block's
modulated norm2 output). The base class has no expert. It runs on the target video's tokens only,
the first seq_len of the sequence ([target, reference, motion]); the reference and motion tokens
take the FFN alone ("to avoid flicker from inconsistent routing of motion latents"). routing is 0
while the model's timestep is at or above 900 (1000 x sigma on Wan's flow sampling: sigma >= 0.9)
and 1 below; the official inference calls the negative pass with the same routing as the positive,
so cond and uncond route alike (and batch).

- The LoRA: core's own loader (comfy.lora.load_lora on core's generic keys, checkpoint.py's rename)
  and ModelPatcher.add_patches at `lora_strength` (the official --lora_alpha, 1.0: W + B @ A). A
  LoRA module that does not land on the model raises (core would only log it).
- The MoE weights: one HumanAwareMoE per block, set as a new attribute of the block
  (`diffusion_model.blocks.<i>.cointeract_moe`, an object patch), so core's model management loads
  and offloads them with the model while it is patched; the patcher's size counts them. A module
  that holds nothing of the block, which core's restore deletes again: no reference cycle.
- The FFN: `diffusion_model.blocks.<i>.ffn.forward`, set while the model samples
  (while_sampling.set_while_sampling, never core's object patch of a method), runs the FFN's own
  forward and adds the MoE's contribution on the target tokens.
- The DIFFUSION_MODEL wrapper puts the call's model, its target token count and its routing on a
  per-thread slot for the FFN patches (one model call per thread), so every patched function
  resolves the model it runs on at call time, never at patch time: core may apply the patches to
  a reloaded copy of the model.

The offline route for the 32 GB card (merge the LoRA into the bf16 S2V and re-quantise it to int8
convrot, the MoE kept bf16) is not done here: docs/guide/cointeract.md.

comfy.* is imported inside the functions that use it.
"""
import math
import threading

import torch

from ...libs.tensor_bytes import module_bytes
from ..common.while_sampling import set_while_sampling

# the DIFFUSION_MODEL wrapper's key; a model that has it carries the CoInteract MoE
KEY = "bcvideonodes_cointeract"
# the attribute each block's MoE is set as, and the patched FFN forward
MOE_ATTR = "cointeract_moe"
MOE_MODULE = "diffusion_model.blocks.{}." + MOE_ATTR
FFN_FORWARD = "diffusion_model.blocks.{}.ffn.forward"
# Wan's flow sampling hands the model timestep = TIMESTEPS x sigma (ModelSamplingSD3's multiplier)
TIMESTEPS = 1000
# the official routing threshold, in sigma: experts off at and above it (moe_ffn.py routing_timestep_threshold)
ROUTING_SIGMA = 0.9

# the model call in progress on this thread: (the diffusion model, its target token count, the
# routing: None (off for every sample), 1.0 (on for every one) or a [batch, 1, 1] 0 / 1 tensor)
_call = threading.local()


class _Expert(torch.nn.Module):
    """A lightweight expert: Linear, GELU (tanh), Linear (the official LightweightFFN)."""

    def __init__(self, ops, dim, hidden):
        super().__init__()
        self.fc1 = ops.Linear(dim, hidden, device="meta")
        self.fc2 = ops.Linear(hidden, dim, device="meta")

    def forward(self, x):
        return self.fc2(torch.nn.functional.gelu(self.fc1(x), approximate="tanh"))


class HumanAwareMoE(torch.nn.Module):
    """One block's Human-Aware MoE, the official MoEFFN's router and experts under their own names
    (router: Linear, SiLU, LayerNorm, Linear to the [base, hand, face] logits; hand_expert,
    face_expert), built on `tensors` (checkpoint.MOE_KEYS) without a copy. forward gives the
    experts' contribution w_hand * hand_expert(x) + w_face * face_expert(x). The layers are core's
    manual_cast ops: cast to the input's dtype and device when called, loaded by core's model
    management with the model."""

    def __init__(self, tensors):
        import comfy.ops

        super().__init__()
        ops = comfy.ops.manual_cast
        hidden, dim = tensors["router.0.weight"].shape
        expert = tensors["hand_expert.fc1.weight"].shape[0]
        self.router = torch.nn.Sequential(ops.Linear(dim, hidden, device="meta"), torch.nn.SiLU(),
                                          ops.LayerNorm(hidden, device="meta"), ops.Linear(hidden, 3, device="meta"))
        self.hand_expert = _Expert(ops, dim, expert)
        self.face_expert = _Expert(ops, dim, expert)
        self.load_state_dict(tensors, assign=True)
        self.requires_grad_(False)
        self.dim = dim

    def forward(self, x):
        weights = torch.softmax(self.router(x), dim=-1)
        _, hand, face = weights.chunk(3, dim=-1)
        return hand * self.hand_expert(x) + face * self.face_expert(x)


def target_tokens(x, patch_size):
    """The target video's tokens in the model's sequence for the latent `x` [batch, channels, latents,
    height, width]: its patch grid, the latent padded up to whole patches as core pads it."""
    return math.prod(-(-size // patch) for size, patch in zip(x.shape[2:], patch_size))


def routing(timestep, routing_sigma, dtype):
    """The MoE's routing for a model call at `timestep` ([batch], or [batch, tokens] with the target's
    first): None when the experts are off for every sample (timestep >= routing_sigma x TIMESTEPS),
    1.0 when on for every one, else a [batch, 1, 1] 0 / 1 tensor of `dtype`."""
    on = timestep.reshape(timestep.shape[0], -1)[:, 0] < routing_sigma * TIMESTEPS
    if not bool(on.any()):
        return None
    if bool(on.all()):
        return 1.0
    return on.to(dtype).reshape(-1, 1, 1)


def _routed_call(routing_sigma):
    """The DIFFUSION_MODEL wrapper of a model patched at `routing_sigma`: the call's model, target token
    count and routing onto this thread's slot while it runs."""

    def wrapper(executor, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={}, **kwargs):
        model = executor.class_obj
        outer = getattr(_call, "current", None)
        _call.current = (model, target_tokens(x, model.patch_size), routing(timestep, routing_sigma, x.dtype))
        try:
            return executor(x, timestep, context, clip_fea, time_dim_concat, transformer_options, **kwargs)
        finally:
            _call.current = outer

    return wrapper


def _moe_ffn(index):
    """Block `index`'s FFN forward patch: the FFN's own forward, plus the MoE's contribution on the
    target tokens while routing is on."""

    def forward(x):
        current = getattr(_call, "current", None)
        if current is None:
            raise RuntimeError("The CoInteract FFN ran outside the model's forward (something called forward_orig directly), "
                               "where the pack's MoE cannot reach the call's routing: sample through the model's own forward.")
        model, seq_len, scale = current
        block = model.blocks[index]
        out = type(block.ffn).forward(block.ffn, x)
        if scale is None:
            return out
        contribution = getattr(block, MOE_ATTR)(x[:, :seq_len])
        out[:, :seq_len] += contribution if isinstance(scale, float) else contribution * scale
        return out

    return forward


def _lora_patches(patcher, lora):
    """Core's weight patches of the renamed LoRA `lora` on `patcher`'s model, every module checked to
    land on a weight of its shape."""
    import comfy.lora

    patches = comfy.lora.load_lora(lora, comfy.lora.model_lora_keys_unet(patcher.model, {}), log_missing=False)
    modules = {key[:-len(".lora_A.default.weight")] for key in lora if key.endswith(".lora_A.default.weight")}
    if len(patches) != len(modules):
        missing = sorted(module for module in modules if module + ".weight" not in patches)
        raise ValueError(f"{len(missing)} CoInteract LoRA modules have no weight in this model (e.g. {missing[:3]}): the "
                         "checkpoint fits Wan 2.2 S2V 14B (load it with Wan S2V Model Loader).")
    weights = patcher.model.state_dict()
    for key, adapter in patches.items():
        up, down = adapter.weights[0], adapter.weights[1]
        if tuple(weights[key].shape) != (up.shape[0], down.shape[1]):
            raise ValueError(f"The CoInteract LoRA of {key} is {up.shape[0]} x {down.shape[1]} and the model's weight "
                             f"{tuple(weights[key].shape)}: the checkpoint fits Wan 2.2 S2V 14B.")
    return patches


def check_model(patcher):
    """Raises unless `patcher` is a core WAN22_S2V model."""
    import comfy.model_base

    if not isinstance(patcher.model, comfy.model_base.WAN22_S2V):
        raise ValueError(f"The model is {type(patcher.model).__name__}, not a Wan S2V model: CoInteract is trained on Wan 2.2 "
                         "S2V 14B (load it with Wan S2V Model Loader).")


def cointeract_patched(patcher, lora, moe, lora_strength=1.0, routing_sigma=ROUTING_SIGMA):
    """`patcher` (a core WAN22_S2V model, check_model) patched in place and returned, with CoInteract:
    `lora` and `moe` as checkpoint.split gives them, the LoRA at `lora_strength`, the MoE's experts on
    while the timestep is below routing_sigma x TIMESTEPS (0: never, the MoE not loaded)."""
    import comfy.patcher_extension

    check_model(patcher)
    patcher.add_patches(_lora_patches(patcher, lora), lora_strength)
    if routing_sigma <= 0:
        return patcher
    blocks = len(patcher.get_model_object("diffusion_model.blocks"))
    if sorted(moe) != list(range(blocks)):
        raise ValueError(f"The CoInteract checkpoint holds the MoE of {len(moe)} blocks and the model has {blocks}: the "
                         "checkpoint fits Wan 2.2 S2V 14B.")
    dim = patcher.get_model_object("diffusion_model").dim
    modules = []
    for index in range(blocks):
        module = HumanAwareMoE(moe[index])
        if module.dim != dim:
            raise ValueError(f"The CoInteract MoE is {module.dim} wide and the model {dim}: the checkpoint fits Wan 2.2 S2V 14B.")
        patcher.add_object_patch(MOE_MODULE.format(index), module)
        modules.append(module)
    set_while_sampling(patcher, {FFN_FORWARD.format(index): _moe_ffn(index) for index in range(blocks)})
    patcher.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, _routed_call(routing_sigma))
    # the MoE joins the model while it is patched: core's memory estimates count it
    patcher.size = patcher.model_size() + module_bytes(*modules)
    return patcher
