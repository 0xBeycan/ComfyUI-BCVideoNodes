"""Wan Animate 2's attention: the seed-frame bias (the official log_scale) as an attention
override, and the fused generation self-attention (the sampler's fused_self_attention).

Both split one attention's keys into groups, run each group as its own kernel call that also
returns the log-sum-exp of its logits (LSE), and combine the groups exactly: softmax over all
keys is each group's softmax reweighted by exp(lse_group - lse_all), so a logit bias on one
group is a shift of that group's LSE, and core's per-frame loop over shared keys is one call over
the shared keys plus one batched call over the per-frame keys. The combination runs in float32
and is rounded once.

The kernels that return the LSE, in the order they are tried: the SageAttention override
installed before this one (ComfyUI-BCNodes' Patch Sage Attention, found by its
`attend_with_lse`), then, for a fused block only, PyTorch's flash attention. A call none of them
takes runs as before: the biased call on core's SDPA with an additive mask, the fused block on
core's own loop. Flash is not tried for a biased call: on an RTX 5090 its three calls took as
long as core's one masked SDPA call (29.9 against 29.5 ms at 720p, faster in 1 of 8 shapes and
dtypes; tests/compare_wan_animate2_attention.py), where a fused block on flash was 1.03-1.04x
faster than core's loop.
"""

import torch

SAGE = "SageAttention LSE"
FLASH = "flash LSE"
SDPA = "masked SDPA"
CORE = "core loop"
# query tokens combined at a time: bounds the float32 temporaries (about 335 MB each at 5120
# channels); rounded down to whole frames
COMBINE_TOKENS = 16384


class AttentionCounts:
    """One chunk's calls, read and reset by the adapter after every chunk: the calls that got
    the seed-frame bias and the fused blocks, each by the path it ran, and why a kernel refused
    a call (its name -> {reason: calls})."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.biased = {}
        self.fused = {}
        self.refused = {}

    def ran(self, kind, path):
        counts = getattr(self, kind)
        counts[path] = counts.get(path, 0) + 1

    def refuse(self, path, reason):
        reasons = self.refused.setdefault(path, {})
        reasons[reason] = reasons.get(reason, 0) + 1


def by_path(counts):
    """The calls of each path, in the order the paths are tried: e.g. "8790 via SageAttention
    LSE, 10 via masked SDPA"."""
    order = (SAGE, FLASH, SDPA, CORE)
    return ", ".join("{} via {}".format(counts[path], path) for path in order if counts.get(path))


def refusals(refused):
    """Why kernels refused calls, e.g. "SageAttention LSE: dtype float32 3; flash LSE: not on CUDA 3"."""
    return "; ".join("{}: {}".format(path, ", ".join("{} {}".format(reason, n) for reason, n in reasons.items()))
                     for path, reasons in refused.items())


def flash_with_lse(q, k, v, heads, skip_reshape=False, **kwargs):
    """PyTorch's flash attention with its LSE, as `attend_with_lse` is called: q / k / v
    (B, N, H*D) -> (out (B, N, H, D), lse (B, H, N) float32, natural log), or the reason (a str)
    it does not run."""
    if skip_reshape:
        return "skip_reshape"
    if q.device.type != "cuda":
        return "not on CUDA"
    if not q.dtype == k.dtype == v.dtype or q.dtype not in (torch.float16, torch.bfloat16):
        return "dtype {}".format(str(q.dtype).removeprefix("torch."))
    dim_head = q.shape[-1] // heads
    if dim_head > 256:
        return "head_dim {}".format(dim_head)
    split = [t.reshape(t.shape[0], t.shape[1], heads, dim_head).transpose(1, 2) for t in (q, k, v)]
    try:
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(*split, scale=kwargs.get("scale"))[:2]
    except (RuntimeError, NotImplementedError) as e:  # a build or GPU without flash attention
        return "flash error {}".format(type(e).__name__)
    return out.transpose(1, 2), lse


def lse_kernels(inner, flash=True):
    """(path, attend) in the order they are tried: `inner`'s attend_with_lse when it has one, then
    flash when `flash`."""
    sage = getattr(inner, "attend_with_lse", None)
    kernels = ((SAGE, sage),) if sage is not None else ()
    return kernels + ((FLASH, flash_with_lse),) if flash else kernels


def seed_frame_groups(hw, keys, log_scale):
    """The key groups of a generation self-attention, (start, stop, LSE shift): the keys of
    latent frame 1 (the seed frame) shifted by log_scale, the keys before and after it not; one
    group without a bias. Empty groups are left out (a 2-frame clip has no keys after the seed
    frame's)."""
    if log_scale == 0.0:
        return ((0, keys, 0.0),)
    groups = ((0, hw, 0.0), (hw, 2 * hw, log_scale), (2 * hw, keys, 0.0))
    return tuple(group for group in groups if group[1] > group[0])


def grouped(attend, q, k, v, heads, groups, kwargs):
    """Each key group of k / v as one `attend` call: -> [(out, lse)] with each group's LSE
    shifted, or the reason (a str) a group was refused."""
    parts = []
    for start, stop, shift in groups:
        result = attend(q, k[:, start:stop], v[:, start:stop], heads, **kwargs)
        if isinstance(result, str):
            return result
        out, lse = result
        parts.append((out, lse + shift if shift else lse))
    return parts


def token_part(out, lse):
    """A part whose tokens are its own: take(a, z) -> its (B, z-a, H, D) out and (B, H, z-a) LSE."""
    return lambda a, z: (out[:, a:z], lse[:, :, a:z])


def frames_part(out, lse, batch, hw):
    """A batched per-frame call, out (B*F, hw, H, D) and lse (B*F, H, hw), read as the F frames'
    tokens in order; take(a, z) at whole frames (a and z multiples of hw)."""
    frames_out, frames_lse = out.unflatten(0, (batch, -1)), lse.unflatten(0, (batch, -1))

    def take(a, z):
        j0, j1 = a // hw, z // hw
        return frames_out[:, j0:j1].flatten(1, 2), frames_lse[:, j0:j1].permute(0, 2, 1, 3).flatten(2)
    return take


def combine(parts, out, hw):
    """The LSE combination of `parts` written into out (B, N, H*D): each part (take, first,
    stop) covers query tokens first .. stop and every token is covered by at least one. In
    float32, COMBINE_TOKENS tokens (whole frames) at a time, rounded once to out's dtype."""
    batch, length, channels = out.shape
    step = hw * max(1, COMBINE_TOKENS // hw)
    cuts = sorted({0, length, *(c for _, first, stop in parts for c in (first, stop))})
    for low, high in zip(cuts, cuts[1:]):
        for a in range(low, high, step):
            z = min(a + step, high)
            taken = [take(a - first, z - first) for take, first, stop in parts if first <= a and z <= stop]
            top = taken[0][1]
            for _, lse in taken[1:]:
                top = torch.maximum(top, lse)
            total = weights = None
            for part, lse in taken:
                weight = torch.exp(lse - top).transpose(1, 2).unsqueeze(-1)  # (B, tokens, H, 1)
                term = part.float() * weight
                total = term if total is None else total.add_(term)
                weights = weight if weights is None else weights + weight
            out[:, a:z] = total.div_(weights).reshape(batch, z - a, channels)
    return out


def seed_frame_attention_bias(log_scale, inner=None, counts=None):
    """Wan Animate 2's ``log_scale`` (wanxiang/models/wan_animate_2_model.py _score_mod_impl): in
    every generation self-attention the keys of latent frame 1 - the previous chunk's last frame
    on chained chunks, grey fill on the first - get ``log_scale`` added to their logits. The
    official distilled checkpoint runs with -1.3 (infer/wan_animate_2_distillation.yaml), the
    base one with 0.0; core has no equivalent, so distilled weights attend to the seed frame
    e^1.3 = 3.7x harder than they were trained to.

    Installed as transformer_options["optimized_attention_override"]. The generation calls are
    told apart by shape: per frame (q = hw tokens, k = all gen tokens, plus that frame's pose
    tokens) or the whole clip when the pose branch is windowed out; cross-attention and the pose
    branch have other shapes and pass through untouched to ``inner``, the override installed
    before this one (KJNodes' sage / flash / NABLA patches and BCNodes' Patch Sage Attention
    write the same slot), or to core's attention when there is none.

    A biased call runs as three key groups (before, at and after the seed frame) combined by
    their LSE, the seed frame's shifted by log_scale, on ``inner``'s attend_with_lse when it
    takes all three (flash is not faster than the masked call: the module docstring); else on
    core's SDPA with the bias as an additive mask. ``counts``
    (AttentionCounts) gets each call's path and each refusal's reason."""
    kernels = lse_kernels(inner, flash=False)
    counts = counts if counts is not None else AttentionCounts()

    def override(func, q, k, v, **kwargs):
        options = kwargs.get("transformer_options") or {}
        grid = options.get("grid_sizes")
        if options.get("block_type") == "double" and grid is not None:
            frames, gh, gw = grid
            hw = gh * gw
            tokens = frames * hw
            lq, lk = q.shape[1], k.shape[1]
            if (lq == hw and lk in (tokens, tokens + hw)) or (lq == tokens and lk == tokens):
                return biased_attention(q, k, v, hw, log_scale, kernels, counts, kwargs)
        if inner is not None:
            return inner(func, q, k, v, **kwargs)
        return func(q, k, v, **kwargs)

    override.counts = counts
    return override


def biased_attention(q, k, v, hw, log_scale, kernels, counts, kwargs):
    """One biased generation call: its key groups on the first kernel that takes them all,
    combined by their LSE; else core's SDPA with the bias as an additive mask."""
    groups = seed_frame_groups(hw, k.shape[1], log_scale)
    rest = {key: value for key, value in kwargs.items() if key != "heads"}
    for path, attend in kernels:
        parts = grouped(attend, q, k, v, kwargs["heads"], groups, rest)
        if isinstance(parts, str):
            counts.refuse(path, parts)
            continue
        counts.ran("biased", path)
        out = q.new_empty(q.shape)
        return combine([(token_part(o, lse), 0, q.shape[1]) for o, lse in parts], out, hw)
    import comfy.ldm.modules.attention

    counts.ran("biased", SDPA)
    bias = q.new_zeros(1, 1, 1, k.shape[1])
    bias[..., hw:2 * hw] = log_scale
    return comfy.ldm.modules.attention.attention_pytorch(q, k, v, mask=bias, **kwargs)


def fused_gen_attention(q, k, v, k_pose, v_pose, f_gen, hw, log_scale, kernels, counts, transformer_options, out):
    """The attention core's WanAnimate2SelfAttention.forward_gen computes frame by frame (frame
    j's queries over every gen key plus pose frame j-1's keys; frame 0 over the gen keys only),
    as two kernel calls combined by their LSE: every gen query over the gen keys (in the
    seed-frame groups when log_scale is not 0), and frames 1.. over their pose frames as one
    batched call. q / k / v (B, S, H, D) and k_pose / v_pose (B, (F-1)*hw, H, D), the values
    already scaled as core scales them. Written into out (B, S, H*D); -> out, or the reason (a
    str) the last kernel refused, its path in `counts`."""
    batch, length, heads, dim_head = q.shape
    flat = [t.reshape(batch, length, heads * dim_head) for t in (q, k, v)]
    pose = [t.reshape(batch * (f_gen - 1), hw, heads * dim_head) for t in (q[:, hw:], k_pose, v_pose)]
    options = {"transformer_options": transformer_options}
    reason = "no kernel"
    for path, attend in kernels:
        gen = grouped(attend, *flat, heads, seed_frame_groups(hw, length, log_scale), options)
        frames = gen if isinstance(gen, str) else grouped(attend, *pose, heads, ((0, hw, 0.0),), options)
        if isinstance(frames, str):
            counts.refuse(path, frames)
            reason = frames
            continue
        counts.ran("fused", path)
        if log_scale != 0.0:
            counts.ran("biased", path)
        parts = [(token_part(o, lse), 0, length) for o, lse in gen]
        parts.append((frames_part(*frames[0], batch, hw), hw, length))
        return combine(parts, out, hw)
    return reason


def fused_forward_gen(attn, original, log_scale, kernels, counts):
    """core's WanAnimate2SelfAttention.forward_gen (comfy/ldm/wan/model_animate2.py) for the
    module `attn`, with its per-frame attention loop fused (fused_gen_attention): installed as an
    object patch of the block's self_attn.forward_gen, so modulation, cross-attention, the FFN and
    pose_strength stay core's. Every step of core's method but the loop is kept as core writes
    it: the projections, the reference strength on frame 0's values, the attn1 patches, the output
    projection. Without pose (windowed out) and when no kernel takes the call it is `original`,
    core's method (the seed-frame bias override then takes its biased calls)."""

    def forward_gen(x, freqs, k_pose, v_pose, f_gen, hw, buffers, ref_strength=1.0, transformer_options={}):
        if k_pose is None:
            return original(x, freqs, k_pose, v_pose, f_gen, hw, buffers, ref_strength=ref_strength,
                            transformer_options=transformer_options)
        q, k, v = attn.qkv(x, freqs)
        if ref_strength != 1.0:
            v[:, :hw] *= ref_strength  # frame 0 is the reference image's slot
        out = fused_gen_attention(q, k, v, k_pose, v_pose, f_gen, hw, log_scale, kernels, counts, transformer_options, buffers[2])
        if isinstance(out, str):
            counts.ran("fused", CORE)
            return original(x, freqs, k_pose, v_pose, f_gen, hw, buffers, ref_strength=ref_strength,
                            transformer_options=transformer_options)
        return attn.o(attn._attn1_patch(out, q, k, transformer_options))
    return forward_gen
