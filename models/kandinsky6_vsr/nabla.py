# Copyright (c) 2026 kandinskylab
# validate_shape, the fractal flatten helpers, attention and warmup derive from
# kandinskylab/kandinsky-video-sr (commit 2c9f25d), comfyui/kandinsky6_vsr/nabla.py,
# Apache-2.0 (models/kandinsky6_vsr/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""NABLA sparse attention of the SR DiT (the node's use_nabla): the tokens in 8x8 blocks, a block mask
built from block-averaged queries and keys (top-CDF at P, plus a static spatio-temporal window), and
PyTorch's flex attention over it. CUDA only.

local_patching, local_merge, fast_sta_nabla and nablaT_v2_doc (top-CDF only) are vendored from
kandinskylab's Kandinsky 6.0 video-sr (commit 2c9f25d, src/kandinsky_sr/core/components/model/
utils.py, MIT: LICENSE in the package folder); the fractal flatten helpers, attention and warmup follow
the official ComfyUI node's nabla.py. Changed: flex attention and the mask builder are compiled on
first use (compiled()), not when the module is imported; the static window is traced inside the
mask builder instead of being compiled on its own."""
import functools
import math
import threading

import torch

from ...libs import log

# side of the 8x8 token block of the fractal (NABLA) layout
FRACTAL_BLOCK_SIZE = 8

_warmup_lock = threading.Lock()
_warmed_devices = set()


def validate_shape(shape):
    """Raises unless the token grid's height and width are multiples of the 8x8 block."""
    _t, height, width = shape
    if height % FRACTAL_BLOCK_SIZE or width % FRACTAL_BLOCK_SIZE:
        raise ValueError(f"NABLA requires token height/width divisible by {FRACTAL_BLOCK_SIZE}, got {height}x{width}.")


def local_patching(x, shape, group_size, dim=0):
    """Rearrange tensor into local spatial patches."""
    duration, height, width = shape
    g1, g2, g3 = group_size
    x = x.reshape(*x.shape[:dim], duration // g1, g1, height // g2, g2, width // g3, g3, *x.shape[dim + 3:])
    x = x.permute(*range(len(x.shape[:dim])), dim, dim + 2, dim + 4, dim + 1, dim + 3, dim + 5, *range(dim + 6, len(x.shape)))
    return x.flatten(dim, dim + 2).flatten(dim + 1, dim + 3)


def local_merge(x, shape, group_size, dim=0):
    """Reverse local patching, restoring the original spatial layout."""
    duration, height, width = shape
    g1, g2, g3 = group_size
    x = x.reshape(*x.shape[:dim], duration // g1, height // g2, width // g3, g1, g2, g3, *x.shape[dim + 2:])
    x = x.permute(*range(len(x.shape[:dim])), dim, dim + 3, dim + 1, dim + 4, dim + 2, dim + 5, *range(dim + 6, len(x.shape)))
    return x.flatten(dim, dim + 1).flatten(dim + 1, dim + 2).flatten(dim + 2, dim + 3)


def fractal_flatten_batch(x, shape):
    """[B, T, H, W, ...] raster tokens -> [B, T*H*W, ...] in the 8x8 block order."""
    validate_shape(shape)
    block = FRACTAL_BLOCK_SIZE
    return torch.stack([local_patching(sample, shape, (1, block, block), dim=0).flatten(0, 1) for sample in x], dim=0)


def fractal_flatten_grid(x, shape):
    """One [T, H, W, ...] raster grid -> [T*H*W, ...] in the 8x8 block order."""
    validate_shape(shape)
    block = FRACTAL_BLOCK_SIZE
    return local_patching(x, shape, (1, block, block), dim=0).flatten(0, 1)


def fractal_unflatten_batch(x, shape):
    """The inverse of fractal_flatten_batch: [B, T*H*W, ...] -> [B, T, H, W, ...]."""
    validate_shape(shape)
    block = FRACTAL_BLOCK_SIZE
    return torch.stack([local_merge(sample.reshape(-1, block**2, *sample.shape[1:]), shape, (1, block, block), dim=0)
                        for sample in x], dim=0)


@torch.no_grad()
def fast_sta_nabla(T, H, W, wT=3, wH=3, wW=3, device="cuda"):
    """Static spatio-temporal neighbourhood mask (T*H*W, T*H*W) over the blocks."""
    max_dim = max(T, H, W)
    r = torch.arange(0, max_dim, 1, dtype=torch.int16, device=device)
    mat = (r.unsqueeze(1) - r.unsqueeze(0)).abs()
    sta_t, sta_h, sta_w = mat[:T, :T].flatten(), mat[:H, :H].flatten(), mat[:W, :W].flatten()
    sta_t = sta_t <= wT // 2
    sta_h = sta_h <= wH // 2
    sta_w = sta_w <= wW // 2
    sta_hw = (sta_h.unsqueeze(1) * sta_w.unsqueeze(0)).reshape(H, H, W, W).transpose(1, 2).flatten()
    sta = (sta_t.unsqueeze(1) * sta_hw.unsqueeze(0)).reshape(T, T, H * W, H * W).transpose(1, 2)
    return sta.reshape(T * H * W, T * H * W)


@torch.no_grad()
def nablaT_v2_doc(q, k, seq, T, H, W, *, wT=3, wH=3, wW=3, thr=0.9, add_sta=True):
    """Dynamic sparse attention BlockMask (block 64) with document boundaries: an attention map
    estimated from block-averaged queries and keys, binarized by its CDF at 1 - thr (top-CDF),
    joined with the static window, limited to each document."""
    from torch.nn.attention.flex_attention import BlockMask

    device = q.device
    seq = seq.to(device=device)

    B, h, S, D = q.shape
    qa = q.reshape(B, h, S // 64, 64, D).mean(-2)
    ka = k.reshape(B, h, S // 64, 64, D).mean(-2).transpose(-2, -1)
    attn_map = qa @ ka

    d = torch.diff(seq)
    doc = (torch.eye(d.numel(), dtype=torch.bool, device=device)
           .repeat_interleave(d * H * W, dim=0)
           .repeat_interleave(d * H * W, dim=1))
    attn_map += doc.log()
    attn_map = torch.softmax(attn_map / math.sqrt(D), dim=-1)
    vals, inds = attn_map.sort(-1)
    cvals = vals.cumsum_(-1)
    mask = (cvals >= 1 - thr).int()
    mask = mask.gather(-1, inds.argsort(-1))

    if add_sta:
        sta = fast_sta_nabla(T, H, W, wT, wH, wW, device=device).unsqueeze_(0).unsqueeze_(0)
        mask = torch.logical_or(mask, sta)
    mask = torch.logical_and(mask, doc)

    kv_nb = mask.sum(-1).to(torch.int32)
    kv_inds = mask.argsort(dim=-1, descending=True).to(torch.int32)
    return BlockMask.from_kv_blocks(torch.zeros_like(kv_nb), kv_inds, kv_nb, kv_inds, BLOCK_SIZE=64, mask_mod=None)


@functools.cache
def compiled():
    """The compiled kernels, built once on first use: flex attention and the mask builder (the static
    window traced inside it); the official compiles them at import."""
    from torch.nn.attention.flex_attention import flex_attention

    return {
        "flex": torch.compile(flex_attention, mode="max-autotune-no-cudagraphs", dynamic=True),
        "mask": torch.compile(nablaT_v2_doc, dynamic=True),
    }


def attention(query, key, value, shape, config):
    """NABLA attention of query, key, value [B, S, heads, head_dim] (tokens in the 8x8 block order,
    S = T*H*W of `shape`) -> [B, S, heads * head_dim]; the B samples are packed as documents.
    `config`: the transformer config's attention parameters (P, wT, wH, wW, add_sta)."""
    validate_shape(shape)
    if config.get("method", "topcdf") != "topcdf":
        raise ValueError(f"NABLA method {config.get('method')!r} is not supported; the release runs topcdf.")
    batch, sequence, heads, head_dim = query.shape
    q = query.reshape(batch * sequence, heads, head_dim).unsqueeze(0).transpose(1, 2).contiguous()
    k = key.reshape(batch * sequence, heads, head_dim).unsqueeze(0).transpose(1, 2).contiguous()
    v = value.reshape(batch * sequence, heads, head_dim).unsqueeze(0).transpose(1, 2).contiguous()

    duration, height, width = shape
    visual_seqlens = torch.arange(0, (batch + 1) * duration, duration, dtype=torch.int32, device=query.device)
    kernels = compiled()
    block_mask = kernels["mask"](q, k, visual_seqlens, batch * duration, height // FRACTAL_BLOCK_SIZE,
                                 width // FRACTAL_BLOCK_SIZE, wT=int(config["wT"]), wH=int(config["wH"]),
                                 wW=int(config["wW"]), thr=float(config["P"]), add_sta=bool(config["add_sta"]))
    out = kernels["flex"](q, k, v, block_mask=block_mask, kernel_options={"BLOCK_M": 64, "BLOCK_N": 64})
    return out.transpose(1, 2).squeeze(0).reshape(batch, sequence, heads * head_dim).contiguous()


@torch.no_grad()
def warmup(device, config, *, heads, head_dim):
    """Compiles the NABLA kernels once per device on the release's default duration (121 frames, 31
    latent frames, at 512x512), so the first DiT call does not pay for it. No-op off CUDA."""
    device = torch.device(device)
    if device.type != "cuda":
        return
    with _warmup_lock:
        if str(device) in _warmed_devices:
            return
        log.info(f"Kandinsky VSR: compiling the NABLA flex-attention kernels on {device}")
        shape = (31, 32, 32)
        q = torch.zeros((1, 31 * 1024, heads, head_dim), device=device, dtype=torch.bfloat16)
        attention(q, q, q, shape, config)
        torch.cuda.synchronize(device)
        del q
        torch.cuda.empty_cache()
        _warmed_devices.add(str(device))
