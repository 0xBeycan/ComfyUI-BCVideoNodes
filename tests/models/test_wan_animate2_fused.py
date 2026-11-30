"""fused_self_attention against core: core's WanAnimate2SelfAttention.forward_gen (its per-frame
loop) and the fused forward_gen (the gen keys and the pose frames as two calls combined by their
LSE) on the same core module, inputs and attention options, in float32; with and without the
seed-frame bias (the bias override installed as the sampler installs it), the reference strength,
an attn1 patch, a 22- and a 14-frame clip, the combination over one slice and over many. The LSE
kernel is written out in float64 (the stand-in for Patch Sage Attention's attend_with_lse); core's
side runs PyTorch SDPA. Core's own classes, on CPU, where ComfyUI is importable (with the ComfyUI
root on PYTHONPATH).
"""

import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True
animate2 = pytest.importorskip("comfy.ldm.wan.model_animate2")

import comfy.ldm.modules.attention  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402

from sampler_fakes import LSEKernel, adapters, fused  # noqa: E402
from while_sampling_fakes import sampling  # noqa: E402

DIM, HEADS = 64, 4
GH, GW = 2, 3
HW = GH * GW
CPU = torch.device("cpu")


def sdpa(func, q, k, v, **kwargs):
    """The override core's side runs: PyTorch SDPA (core's attention_pytorch)."""
    return comfy.ldm.modules.attention.attention_pytorch(q, k, v, **kwargs)


def module():
    torch.manual_seed(0)
    attn = animate2.WanAnimate2SelfAttention(DIM, HEADS, operation_settings={"operations": comfy.ops.disable_weight_init,
                                                                             "device": CPU, "dtype": torch.float32})
    for p in attn.parameters():
        p.data.normal_(0, 0.3)
    return attn


def inputs(frames, pose=True):
    """x, rotary freqs, pose K / V and the buffers core's forward_orig hands forward_gen."""
    tokens = frames * HW
    d = DIM // HEADS
    x = torch.randn(1, tokens, DIM)
    angles = torch.rand(tokens, d // 2) * 6.28
    cos, sin = angles.cos(), angles.sin()
    freqs = torch.stack((torch.stack((cos, -sin), -1), torch.stack((sin, cos), -1)), -2)[None, :, None]
    k_pose = torch.randn(1, (frames - 1) * HW, HEADS, d) if pose else None
    v_pose = torch.randn(1, (frames - 1) * HW, HEADS, d) if pose else None
    buffers = (x.new_empty(1, tokens + HW, HEADS, d), x.new_empty(1, tokens + HW, HEADS, d), x.new_empty(1, tokens, DIM))
    return x, freqs, k_pose, v_pose, buffers


def options(frames, log_scale, counts):
    """transformer_options as core's forward_orig sets them for a gen block, with the override the
    sampler installs (the seed-frame bias over core's SDPA when log_scale is not 0) and an attn1 patch."""
    override = adapters.seed_frame_attention_bias(log_scale, sdpa, counts) if log_scale else sdpa
    patch = lambda args: args["x"] + 0.1 * args["q"].flatten(2).mean(-1, keepdim=True)  # noqa: E731
    return {"block_type": "double", "grid_sizes": (frames, GH, GW), "optimized_attention_override": override,
            "patches": {"attn1_patch": [patch]}}


def run_both(frames, log_scale, ref_strength, pose=True, kernel=None):
    attn = module()
    x, freqs, k_pose, v_pose, buffers = inputs(frames, pose)
    counts = adapters.AttentionCounts()
    transformer_options = options(frames, log_scale, counts)
    core = attn.forward_gen(x, freqs, k_pose, v_pose, frames, HW, buffers, ref_strength=ref_strength,
                            transformer_options=transformer_options).clone()
    counts.reset()
    kernels = ((adapters.SAGE, kernel or LSEKernel()), (adapters.FLASH, adapters.flash_with_lse))
    forward = adapters.fused_forward_gen(attn, attn.forward_gen, log_scale, kernels, counts)
    return core, forward(x, freqs, k_pose, v_pose, frames, HW, buffers, ref_strength=ref_strength,
                         transformer_options=transformer_options), counts


@pytest.mark.parametrize("frames", [22, 14])
@pytest.mark.parametrize("log_scale", [0.0, -1.3])
@pytest.mark.parametrize("ref_strength", [1.0, 0.7])
@pytest.mark.parametrize("combine_tokens", [16384, 2 * HW])  # one slice, and three frames at a time
def test_fused_equals_core(monkeypatch, frames, log_scale, ref_strength, combine_tokens):
    monkeypatch.setattr(fused, "COMBINE_TOKENS", combine_tokens)
    core, fused_out, counts = run_both(frames, log_scale, ref_strength)
    torch.testing.assert_close(fused_out, core, atol=1e-5, rtol=1e-5)
    assert counts.fused == {adapters.SAGE: 1}
    assert counts.biased == ({adapters.SAGE: 1} if log_scale else {})  # the fused call applies the bias once


def test_without_pose_it_is_core(monkeypatch):
    core, fused_out, counts = run_both(22, -1.3, 1.0, pose=False)
    assert torch.equal(fused_out, core) and counts.fused == {}
    assert counts.biased == {adapters.SDPA: 1}  # core's single call, biased by the override


def test_a_refused_call_runs_cores_loop():
    """The second kernel call (the pose frames) is refused, flash refuses on the CPU: core's loop,
    counted, and the bias override takes its biased calls as before."""
    core, fused_out, counts = run_both(22, -1.3, 1.0, kernel=LSEKernel(refuse=4))
    assert torch.equal(fused_out, core)
    assert counts.fused == {adapters.CORE: 1}
    # flash refuses the fused call; core's biased calls never try flash
    assert counts.refused == {adapters.SAGE: {"refused": 1}, adapters.FLASH: {"not on CUDA": 1}}
    assert counts.biased == {adapters.SDPA: 22}


class Block(torch.nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.self_attn = attn


class Holder(torch.nn.Module):
    """The BaseModel a ModelPatcher holds, as far as patch_model reaches: diffusion_model.blocks."""

    def __init__(self, attns):
        super().__init__()
        self.diffusion_model = torch.nn.Module()
        self.diffusion_model.blocks = torch.nn.ModuleList(Block(a) for a in attns)


@pytest.mark.parametrize("log_scale", [0.0, -1.3])
def test_patch_model_installs_the_fused_forward_on_every_block_while_it_samples(log_scale):
    attns = [module(), module()]
    patcher = comfy.model_patcher.ModelPatcher(Holder(attns), load_device=CPU, offload_device=CPU)
    adapter = adapters.WanAnimate2Adapter("node", "fit")
    adapter._log_scale, adapter._fused, adapter._counts = log_scale, True, adapters.AttentionCounts()  # what prepare sets
    assert adapter.patch_model(patcher, {}) is patcher
    overrides = patcher.model_options["transformer_options"]
    assert ("optimized_attention_override" in overrides) == bool(log_scale)
    core_methods = [a.forward_gen for a in attns]
    sampled = sampling(patcher, lambda: [a.forward_gen for a in attns])
    assert all(f.__qualname__.endswith("fused_forward_gen.<locals>.forward_gen") for f in sampled)
    assert [a.forward_gen for a in attns] == core_methods
    assert not any("forward_gen" in vars(a) for a in attns)  # nothing left on the modules: core's method is the class's
