"""Wan Animate 2's attention on a CUDA GPU: the seed-frame bias and fused_self_attention, against a
float32 reference and in time. Not part of the test suite.

    PYTHONPATH=/path/to/ComfyUI python tests/compare_wan_animate2_attention.py [--bcnodes DIR]

Needs torch with CUDA and ComfyUI on PYTHONPATH; the SageAttention rows need ComfyUI-BCNodes
(--bcnodes, default the sibling folder ../ComfyUI-BCNodes, whose Patch Sage Attention has
attend_with_lse) and SageAttention 2.x. Without a CUDA GPU it prints SKIP and exits 0. Exit 1 when
a check fails. The pack's own code runs every row (models/wan_animate2/attention.py; BCNodes'
SageOverride as the node builds it, nan_guard off so no row pays a GPU sync per call).

1. The biased per-frame call (q = one latent frame, k = all gen tokens + its pose frame; 22
   frames at 480p and 720p; fp16 and bf16; randn, and randn with a per-channel offset on K) with
   attn_log_scale -1.3, against float32 SDPA with the bias as an additive mask: core's masked
   SDPA in the input dtype (the path without an LSE kernel), flash LSE, and SageAttention LSE per
   mode the node accepts; the plain unbiased kernel call against its own float32 reference is the
   error SageAttention has anyway. Checks: SageAttention LSE cosine >= 0.999 and mean error at
   most 1.5x the unbiased call's; flash LSE mean error at most 1.5x masked SDPA's. Timed per
   call, with whether flash LSE is faster than masked SDPA (the override does not try flash: it
   was not, on an RTX 5090; the row stays to show it on other GPUs).
2. One block's generation self-attention (q / k / v of the whole clip, the pose frames' K / V;
   22 and 14 frames at 720p, 22 at 480p; fp16; attn_log_scale 0 and -1.3): core's per-frame loop
   (as comfy/ldm/wan/model_animate2.py forward_gen runs it: the shared keys plus the frame's pose
   keys, one call per frame, through the override chain the sampler installs) against the fused
   attention (fused_gen_attention), each on SageAttention and on flash / SDPA, against a float32
   per-frame reference. Checks: fused on SageAttention cosine >= 0.999 against the reference and
   against core's loop on SageAttention; fused on flash mean error at most 1.5x core's loop on
   SDPA. Timed per block (the attention only: the projections are the same both ways) with the
   peak VRAM each path adds.
"""

import argparse
import importlib
import logging
import os
import sys
import time
import types

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
HEADS, HEAD_DIM = 40, 128
LOG_SCALE = -1.3
K_OFFSET = 4.0  # std of the per-channel offset added to K in the second input set
ITERS = 3
SIZES = {"480p": (30, 52), "720p": (45, 80)}  # (gh, gw): latent grid / 2x2 patches


def bind(name, path):
    """The folder `path` as the package `name`, its __init__ not run (as scripts/ bind the pack)."""
    package = types.ModuleType(name)
    package.__path__ = [path]
    sys.modules[name] = package


def table(headers, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    lines = [headers, ["-" * w for w in widths]] + list(rows)
    return "\n".join("  ".join(str(x).ljust(w) for x, w in zip(row, widths)).rstrip() for row in lines)


def metrics(out, ref):
    out, ref = out.float().flatten(), ref.float().flatten()
    err = (out - ref).abs()
    return F.cosine_similarity(out, ref, dim=0).item(), err.max().item(), err.mean().item()


def fmt(m):
    return ["{:.6f}".format(m[0]), "{:.4f}".format(m[1]), "{:.6f}".format(m[2])]


def time_ms(fn, *tensors):
    """fn(*tensors) per call, in ms. The tensors go in as arguments, not as names the closure reads from
    its section: each section deletes them at its end to free the GPU, and ruff reads a closure over a
    name deleted later in the scope as an undefined name, though every call comes before the del."""
    fn(*tensors)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        fn(*tensors)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / ITERS


def peak_mb(fn, *tensors):
    """The VRAM fn(*tensors) adds at its peak over what is allocated before it, in MB."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn(*tensors)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def randn(shape, gen, device):
    return torch.randn(shape, device=device, generator=gen)


def with_offset(k, gen, device):
    """K (..., H*D) plus a per-channel offset, the case smooth_k exists for."""
    return k + randn(HEADS * HEAD_DIM, gen, device) * K_OFFSET


def reference(q, k, v, hw=None):
    """float32 SDPA, (B, N, H*D) in and out; with `hw`, LOG_SCALE on the keys hw .. 2*hw as an
    additive mask."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    b = q.shape[0]
    split = [t.float().view(b, -1, HEADS, HEAD_DIM).transpose(1, 2) for t in (q, k, v)]
    mask = None
    if hw is not None:
        mask = torch.zeros(1, 1, 1, k.shape[1], device=q.device)
        mask[..., hw:2 * hw] = LOG_SCALE
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        out = F.scaled_dot_product_attention(*split, attn_mask=mask)
    return out.transpose(1, 2).reshape(b, -1, HEADS * HEAD_DIM)


def sage_actives(sa, device):
    """{mode: Active} for the modes the node accepts here whose kernel returns the LSE."""
    actives = {}
    for mode in ("auto",) + tuple(sa.KERNELS):
        active = sa.resolve(mode, "auto", device)
        if not isinstance(active, str) and getattr(active.kernel, "supports_lse", False):
            actives[mode] = active
    return actives


def biased_call_section(att, sa, actives, device, failures):
    import comfy.ldm.modules.attention as core_attention

    print("\n== 1. The biased per-frame call (attn_log_scale {}), against float32 masked SDPA".format(LOG_SCALE))
    flash_faster = []
    for size, (gh, gw) in SIZES.items():
        hw = gh * gw
        lk = 22 * hw + hw
        for dtype in (torch.float16, torch.bfloat16):
            for offset in (False, True):
                gen = torch.Generator(device=device).manual_seed(0)
                q = randn((1, hw, HEADS * HEAD_DIM), gen, device)
                k = randn((1, lk, HEADS * HEAD_DIM), gen, device)
                v = randn((1, lk, HEADS * HEAD_DIM), gen, device)
                if offset:
                    k = with_offset(k, gen, device)
                q, k, v = (t.to(dtype) for t in (q, k, v))
                ref = reference(q, k, v, hw)
                options = {"block_type": "double", "grid_sizes": (22, gh, gw)}
                rows = []

                def masked(q, k, v):
                    mask = q.new_zeros(1, 1, 1, lk)
                    mask[..., hw:2 * hw] = LOG_SCALE
                    return core_attention.attention_pytorch(q, k, v, HEADS, mask=mask)

                sdpa_m = metrics(masked(q, k, v), ref)
                sdpa_ms = time_ms(masked, q, k, v)
                rows.append(["masked SDPA (core)", *fmt(sdpa_m), "{:.2f}".format(sdpa_ms), "1.00x", ""])
                counts = att.AttentionCounts()  # flash measured directly: the bias override does not try it
                kernels = ((att.FLASH, att.flash_with_lse),)
                call = lambda q, k, v: att.biased_attention(q, k, v, hw, LOG_SCALE, kernels, counts,
                                                            {"heads": HEADS, "transformer_options": options})
                out = call(q, k, v)
                if counts.biased.get(att.FLASH):
                    m, ms = metrics(out, ref), time_ms(call, q, k, v)
                    rows.append(["flash LSE", *fmt(m), "{:.2f}".format(ms), "{:.2f}x".format(sdpa_ms / ms), ""])
                    flash_faster.append(ms < sdpa_ms)
                    if m[2] > 1.5 * sdpa_m[2]:
                        failures.append("flash LSE error {} {} {}".format(size, dtype, offset))
                else:
                    rows.append(["flash LSE", "-", "-", "-", "-", "-", "refused: {}".format(att.refusals(counts.refused))])
                for mode, active in actives.items():
                    sage = sa.SageOverride(active, None, False, False)
                    counts = att.AttentionCounts()
                    override = att.seed_frame_attention_bias(LOG_SCALE, sage, counts)
                    call = lambda q, k, v: override(None, q, k, v, heads=HEADS, transformer_options=options)
                    out = call(q, k, v)
                    base = metrics(sa.attend(active, q, k, v, HEADS, False, False, None), reference(q, k, v))
                    if not counts.biased.get(att.SAGE):
                        rows.append(["sage LSE " + mode, "-", "-", "-", "-", "-", "refused: {}".format(att.refusals(counts.refused))])
                        failures.append("sage LSE refused {} {}".format(mode, size))
                        continue
                    m, ms = metrics(out, ref), time_ms(call, q, k, v)
                    rows.append(["sage LSE " + mode, *fmt(m), "{:.2f}".format(ms), "{:.2f}x".format(sdpa_ms / ms),
                                 "unbiased call: cos {:.6f} mean {:.6f}".format(base[0], base[2])])
                    if m[0] < 0.999 or m[2] > 1.5 * base[2]:
                        failures.append("sage LSE accuracy {} {} {} {}".format(mode, size, dtype, offset))
                print("\n-- {} per-frame call: q {} tokens, k {} tokens, {} {}, inputs {}\n".format(
                    size, hw, lk, HEADS, str(dtype).removeprefix("torch."), "randn + K offset" if offset else "randn"))
                print(table(["path", "cosine", "max abs", "mean abs", "ms/call", "vs masked", "note"], rows))
                del q, k, v, ref
                torch.cuda.empty_cache()
    if flash_faster:
        print("\nflash LSE faster than masked SDPA in {} of {} cases: {}".format(
            sum(flash_faster), len(flash_faster), "always: flash could be the path without SageAttention" if all(flash_faster)
            else "not always: the biased call without SageAttention stays on masked SDPA"))


def core_loop(override, q, k, v, k_pose, v_pose, f_gen, hw, options, func):
    """comfy/ldm/wan/model_animate2.py WanAnimate2SelfAttention.forward_gen's attention loop, as core
    runs it: kbuf / vbuf hold the gen keys and the frame's pose keys, one call per frame."""
    b, s, n, d = q.shape
    kbuf, vbuf, out = q.new_empty(b, s + hw, n, d), q.new_empty(b, s + hw, n, d), q.new_empty(b, s, n * d)
    kbuf[:, :s] = k
    vbuf[:, :s] = v
    for j in range(f_gen):
        q_j = q[:, j * hw:(j + 1) * hw].reshape(b, hw, n * d)
        if j == 0:
            kk, vv = k, v
        else:
            kbuf[:, s:] = k_pose[:, (j - 1) * hw:j * hw]
            vbuf[:, s:] = v_pose[:, (j - 1) * hw:j * hw]
            kk, vv = kbuf, vbuf
        out[:, j * hw:(j + 1) * hw] = override(func, q_j, kk.reshape(b, kk.shape[1], n * d), vv.reshape(b, kk.shape[1], n * d),
                                               heads=n, transformer_options=options)
    return out


def loop_reference(q, k, v, k_pose, v_pose, f_gen, hw, log_scale):
    """The per-frame attention in float32, the bias as an additive mask."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    b, s, n, d = q.shape
    out = torch.empty(b, s, n * d, device=q.device)
    for j in range(f_gen):
        kk = k if j == 0 else torch.cat((k, k_pose[:, (j - 1) * hw:j * hw]), 1)
        vv = v if j == 0 else torch.cat((v, v_pose[:, (j - 1) * hw:j * hw]), 1)
        mask = torch.zeros(1, 1, 1, kk.shape[1], device=q.device)
        mask[..., hw:2 * hw] = log_scale
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            o = F.scaled_dot_product_attention(q[:, j * hw:(j + 1) * hw].float().transpose(1, 2), kk.float().transpose(1, 2),
                                               vv.float().transpose(1, 2), attn_mask=mask)
        out[:, j * hw:(j + 1) * hw] = o.transpose(1, 2).reshape(b, hw, n * d)
    return out


def fused_block_section(att, sa, actives, device, failures):
    import comfy.ldm.modules.attention as core_attention

    print("\n== 2. One block's generation self-attention: core's per-frame loop vs fused, fp16")
    func = lambda q, k, v, heads, **kw: core_attention.attention_pytorch(q, k, v, heads, **kw)
    for size, frames in (("720p", 22), ("720p", 14), ("480p", 22)):
        gh, gw = SIZES[size]
        hw = gh * gw
        s = frames * hw
        gen = torch.Generator(device=device).manual_seed(0)
        q, k, v = (randn((1, s, HEADS, HEAD_DIM), gen, device).half() for _ in range(3))
        k_pose, v_pose = (randn((1, (frames - 1) * hw, HEADS, HEAD_DIM), gen, device).half() for _ in range(2))
        for log_scale in (0.0, LOG_SCALE):
            ref = loop_reference(q, k, v, k_pose, v_pose, frames, hw, log_scale)
            options = {"block_type": "double", "grid_sizes": (frames, gh, gw)}
            rows = []
            sage_kernels = [(mode, sa.SageOverride(active, None, False, False)) for mode, active in actives.items()]
            backends = [("sdpa / flash", None)] + sage_kernels
            for name, inner in backends:
                counts = att.AttentionCounts()
                if log_scale:
                    override = att.seed_frame_attention_bias(log_scale, inner, counts)
                elif inner is not None:
                    override = inner
                else:
                    override = lambda f, *a, **kw: f(*a, **kw)
                loop = lambda q, k, v, k_pose, v_pose: core_loop(override, q, k, v, k_pose, v_pose, frames, hw, options, func)
                core_out = loop(q, k, v, k_pose, v_pose)
                core_m = metrics(core_out, ref)
                core_ms, core_mb = time_ms(loop, q, k, v, k_pose, v_pose), peak_mb(loop, q, k, v, k_pose, v_pose)
                out_buffer = torch.empty(1, s, HEADS * HEAD_DIM, device=device, dtype=q.dtype)
                kernels = att.lse_kernels(inner)
                fused = lambda q, k, v, k_pose, v_pose: att.fused_gen_attention(q, k, v, k_pose, v_pose, frames, hw, log_scale,
                                                                                kernels, counts, options, out_buffer)
                fused_out = fused(q, k, v, k_pose, v_pose)
                label = "sage " + name if inner is not None else name
                rows.append([label + " core loop", *fmt(core_m), "{:.1f}".format(core_ms), "", "{:.0f}".format(core_mb), ""])
                if isinstance(fused_out, str):
                    rows.append([label + " fused", "-", "-", "-", "-", "-", "-", "refused: " + fused_out])
                    failures.append("fused refused {} {} {}".format(label, size, frames))
                    continue
                fused_m = metrics(fused_out, ref)
                fused_ms, fused_mb = time_ms(fused, q, k, v, k_pose, v_pose), peak_mb(fused, q, k, v, k_pose, v_pose)
                against_core = metrics(fused_out, core_out)[0]
                rows.append([label + " fused", *fmt(fused_m), "{:.1f}".format(fused_ms), "{:.2f}x".format(core_ms / fused_ms),
                             "{:.0f}".format(fused_mb), "cos vs core loop {:.6f}; ran {}".format(against_core, att.by_path(counts.fused))])
                if inner is not None and (fused_m[0] < 0.999 or against_core < 0.999):
                    failures.append("fused sage accuracy {} {} {} {}".format(name, size, frames, log_scale))
                if inner is None and fused_m[2] > 1.5 * core_m[2]:
                    failures.append("fused flash error {} {} {}".format(size, frames, log_scale))
            print("\n-- {} {} frames ({} tokens, pose {} tokens), attn_log_scale {}\n".format(size, frames, s, (frames - 1) * hw, log_scale))
            print(table(["path", "cosine", "max abs", "mean abs", "ms/block", "speed vs loop", "peak MB", "note"], rows))
            del ref
            torch.cuda.empty_cache()
        del q, k, v, k_pose, v_pose
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bcnodes", default=os.path.join(os.path.dirname(PACK), "ComfyUI-BCNodes"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("SKIP: no CUDA GPU; this script measures Wan Animate 2's attention on one.")
        return 0
    logging.disable(logging.WARNING)
    bind("bcvideonodes", PACK)
    att = importlib.import_module("bcvideonodes.models.wan_animate2.attention")
    device = torch.device("cuda", torch.cuda.current_device())
    print("GPU: {}, torch {}, CUDA {}".format(torch.cuda.get_device_name(device), torch.__version__, torch.version.cuda))
    sa, actives = None, {}
    if os.path.isdir(os.path.join(args.bcnodes, "libs")):
        bind("bcnodes_compare", args.bcnodes)
        sa = importlib.import_module("bcnodes_compare.libs.sage_attention")
        if not hasattr(sa.SageOverride, "attend_with_lse"):
            print("ComfyUI-BCNodes at {} has no attend_with_lse: the SageAttention rows are skipped; update it.".format(args.bcnodes))
        else:
            actives = sage_actives(sa, device)
            print("SageAttention modes with LSE here: " + (", ".join("{} ({})".format(m, a.describe()) for m, a in actives.items()) or "none"))
    else:
        print("ComfyUI-BCNodes not found at {}: the SageAttention rows are skipped (--bcnodes DIR).".format(args.bcnodes))
    failures = []
    biased_call_section(att, sa, actives, device, failures)
    fused_block_section(att, sa, actives, device, failures)
    print("\n" + ("FAILED: " + "; ".join(failures) if failures else "All checks passed."))
    return 1 if failures else 0


if __name__ == "__main__":
    started = time.monotonic()
    code = main()
    print("\n({:.0f} s)".format(time.monotonic() - started))
    sys.exit(code)
