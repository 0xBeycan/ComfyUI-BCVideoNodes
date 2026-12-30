"""Bernini's guidance for a Bernini-R redub on the S2V sampler, as a sampler_cfg_function set in place
on the sampler's one clone of the model. The pack's path is Bernini's official mode `v2v`: plain CFG
with the context latents on both branches (core's BerniniConditioning sets them on the positive and the
negative alike), two forwards. `v2v_apg` is the official default of Bernini's v2v, ads2v and mv2v tasks
(bytedance/Bernini gradio_demo.py, scripts/bernini_r/run_v2v.sh): the same two forwards guided by
APG on the x0 predictions (wan_diffusion.py: _normalize_diff, normalized_guidance and the v2v_apg
branch): x0 = noisy - sigma x v for both, their difference (momentum 0) clipped to a norm of
`norm_threshold` per frame, split into its part along the cond x0 and the rest, the parallel part
weighted by `eta`, scaled by the guidance scale onto the uncond x0. Every norm runs over a frame's
channels, rows and columns (dims -1, -2, -4 of [batch, channels, frames, height, width]); core's
APG node norms per channel (over frames, rows, columns), so it is not Bernini's.

The scale is the sampler's cfg as core's CFG hands it to the function, so each expert samples at its
own (cfg, cfg_low). v2v_apg is a pod harness arm (nodes/ab.py: bernini_guidance), not a widget.

torch at module level; comfy.* inside the functions.
"""
import torch

V2V = "v2v"
V2V_APG = "v2v_apg"
GUIDANCES = (V2V, V2V_APG)
# Bernini's official APG settings (bernini/cli.py: --eta 0.5, --norm_threshold 50, --momentum 0)
APG_ETA = 0.5
APG_NORM_THRESHOLD = 50.0
# a frame's channels, rows and columns in [batch, channels, frames, height, width]
_FRAME_DIMS = (-1, -2, -4)


def apg(cond, uncond, scale, eta=APG_ETA, norm_threshold=APG_NORM_THRESHOLD):
    """The guided x0 of the cond and uncond x0 predictions [batch, channels, frames, height, width]:
    uncond + scale x (the difference's part orthogonal to cond + eta x its part along cond), the
    difference first clipped to `norm_threshold` per frame (0: not clipped); the split in float64,
    as Bernini's _normalize_diff."""
    diff = cond - uncond
    if norm_threshold > 0:
        norm = diff.norm(p=2, dim=_FRAME_DIMS, keepdim=True)
        diff = diff * torch.minimum(torch.ones_like(norm), norm_threshold / norm)
    unit = torch.nn.functional.normalize(cond.double(), dim=_FRAME_DIMS)  # ty: ignore[invalid-argument-type]  normalize annotates dim int, but its docstring takes "int or tuple of ints" and its body passes dim to Tensor.norm, which reduces over the tuple
    parallel = (diff.double() * unit).sum(dim=_FRAME_DIMS, keepdim=True) * unit
    orthogonal = diff.double() - parallel
    return uncond + scale * (orthogonal.to(diff.dtype) + eta * parallel.to(diff.dtype))


def guided(patcher, guidance=V2V, eta=APG_ETA, norm_threshold=APG_NORM_THRESHOLD):
    """`patcher` as it is (v2v: core's CFG), or patched in place to guide with Bernini's APG (v2v_apg)
    at `eta` and `norm_threshold`; returned. At cfg 1 the uncond still runs: APG at scale 1 is not the
    cond."""
    if guidance not in GUIDANCES:
        raise ValueError(f"bernini_guidance must be one of {', '.join(GUIDANCES)}, got {guidance!r}.")
    if guidance == V2V:
        return patcher

    def bernini_apg(args):
        # core's CFG hands the x0 predictions and takes back input - x0 (comfy/samplers.py cfg_function)
        return args["input"] - apg(args["cond_denoised"], args["uncond_denoised"], args["cond_scale"], eta, norm_threshold)

    patcher.set_model_sampler_cfg_function(bernini_apg, disable_cfg1_optimization=True)
    return patcher
