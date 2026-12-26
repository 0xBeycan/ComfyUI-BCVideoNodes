# Derived from OpenImagingLab/FlashVSR_Plus (commit b515ffc): models/attention.py (RMSNorm, BlockSparseSelfAttention,
# SlidingLocalSelfAttention, CrossAttention), models/embeddings.py (rope_angles_3d, apply_rope_3d),
# models/attention_backends/sparse.py (partition_heads, reverse_heads, _stream_candidate_mask, _grouped_topk,
# build_stream_sparse_layout), models/attention_backends/kernels.py (_expand_block_mask), Apache-2.0
# (models/flashvsr_plus/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""FlashVSR+'s self-attention as the stream preset runs it: the chunk's tokens cut into 2x8x8 windows of 128
tokens, the layer's KV cache of earlier windows in front of them, and a block mask that keeps, per query window,
the spatially local key windows with the highest pooled scores (top-k, the official draft mask). Turbo's sliding
layers use a 3-window local range and keep one temporal window of cache; the other layers 11 and three.

The masked attention runs FlashVSR+'s Triton kernel on CUDA (triton_attention.py), else PyTorch SDPA with the mask
expanded to tokens: the same masked softmax, so the same result to rounding."""
import math

import torch
import torch.nn.functional as F

from . import config


class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps, operations, dtype=None, device=None):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim, dtype=dtype, device=device))

    def forward(self, x):
        value = x.float()
        value = value * torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return value.to(x.dtype) * self.weight.to(dtype=x.dtype, device=x.device)


def _axis_pairs(pairs):
    base = pairs // 3
    return pairs - 2 * base, base, base


def rope_tables(shape, head_dim, device, temporal_offset):
    """(cos, sin) [tokens, head_dim / 2] float64 of the 3D RoPE of a (frames, height, width) token grid whose first
    frame is `temporal_offset` (the official angles: theta 10000, the pairs split t / h / w as head_dim/2 - 2b, b,
    b; the angles in float32, rotated in float64)."""
    frames, height, width = shape
    axes = (torch.arange(temporal_offset, temporal_offset + frames, device=device).view(frames, 1, 1),
            torch.arange(height, device=device).view(1, height, 1),
            torch.arange(width, device=device).view(1, 1, width))
    chunks = []
    for positions, pairs in zip(axes, _axis_pairs(head_dim // 2)):
        inverse = 10000.0 ** (-torch.arange(pairs, device=device).float() / max(pairs, 1))
        chunks.append(positions.expand(frames, height, width).reshape(-1, 1).float() * inverse)
    angles = torch.cat(chunks, dim=-1).to(torch.float64)
    return angles.cos(), angles.sin()


def apply_rope(x, tables):
    """x [B, H, tokens, head_dim] rotated by the RoPE `tables` (rope_tables), in float64, back in x's dtype."""
    cos, sin = tables
    pairs = x.to(torch.float64).reshape(*x.shape[:-1], -1, 2)
    first, second = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def partition(value, shape):
    """[B, H, tokens, D] of a (frames, height, width) grid divisible by the window -> [B, H, windows, 128, D]."""
    batch, heads, _, dim = value.shape
    frames, height, width = shape
    wf, wh, ww = config.WINDOW
    nf, nh, nw = frames // wf, height // wh, width // ww
    value = value.view(batch, heads, nf, wf, nh, wh, nw, ww, dim).permute(0, 1, 2, 4, 6, 3, 5, 7, 8)
    return value.reshape(batch, heads, nf * nh * nw, wf * wh * ww, dim)


def unpartition(windows, shape):
    """The inverse of partition: [B, H, windows, 128, D] -> [B, H, tokens, D]."""
    batch, heads, _, _, dim = windows.shape
    frames, height, width = shape
    wf, wh, ww = config.WINDOW
    nf, nh, nw = frames // wf, height // wh, width // ww
    value = windows.view(batch, heads, nf, nh, nw, wf, wh, ww, dim).permute(0, 1, 2, 5, 3, 6, 4, 7, 8)
    return value.reshape(batch, heads, frames * height * width, dim)


def _local_candidates(query_blocks, key_blocks, rows, cols, local_range, device):
    """[Q, K] bool: the key windows within `local_range` (a square of that many windows, starting local_range // 2
    before the query's) of each query window's spatial position, any temporal window."""
    q_spatial = torch.arange(query_blocks, device=device) % (rows * cols)
    k_spatial = torch.arange(key_blocks, device=device) % (rows * cols)
    q_row, q_col = q_spatial // cols, q_spatial % cols
    k_row, k_col = k_spatial // cols, k_spatial % cols
    row_start, col_start = q_row - local_range // 2, q_col - local_range // 2
    return ((k_row[None] >= row_start[:, None]) & (k_row[None] <= row_start[:, None] + local_range - 1)
            & (k_col[None] >= col_start[:, None]) & (k_col[None] <= col_start[:, None] + local_range - 1))


def stream_block_mask(q_windows, k_windows, grid, local_range):
    """[B, H, Q, K] bool: the official stream draft mask. Each query window's pooled query against the pooled keys
    (scaled, float32), softmax over its local candidates, then per causal block of the chunk the top-k probabilities
    (k = 2.5 x spatial windows^2 - 1; the official strict threshold, the (k+1)-th value, kept); a row left empty
    takes its first candidate."""
    batch, heads, query_blocks, _, head_dim = q_windows.shape
    key_blocks = k_windows.shape[2]
    temporal, rows, cols = grid
    candidates = _local_candidates(query_blocks, key_blocks, rows, cols, local_range, q_windows.device)
    candidates = candidates.view(1, 1, query_blocks, key_blocks).expand(batch, heads, -1, -1)
    scores = torch.einsum("bhqd,bhkd->bhqk", q_windows.mean(dim=3, dtype=torch.float32),
                          k_windows.mean(dim=3, dtype=torch.float32)) / math.sqrt(head_dim)
    scores.masked_fill_(~candidates, -torch.inf)
    scores.sub_(torch.logsumexp(scores, dim=-1, keepdim=True)).exp_()
    groups = temporal // config.CAUSAL_BLOCK_WINDOWS
    spatial = rows * cols
    topk = int(spatial * spatial * config.TOPK_RATIO) - 1
    grouped = scores.reshape(batch, heads, groups, -1)
    count = min(grouped.shape[-1] - 1, max(topk, 0))
    threshold = grouped.topk(count + 1, dim=-1).values[..., -1:]
    mask = (grouped > threshold).reshape(batch, heads, query_blocks, key_blocks) & candidates
    empty = ~mask.any(dim=-1, keepdim=True)
    first = candidates.to(torch.int32).argmax(dim=-1, keepdim=True)
    return torch.where(empty, torch.zeros_like(mask).scatter_(-1, first, True), mask)


def sdpa_block_sparse(q_windows, k_windows, v_windows, block_mask):
    """The masked attention with PyTorch SDPA: the block mask expanded to tokens. [B, H, Q, 128, D]."""
    batch, heads, query_blocks, block, dim = q_windows.shape
    key_blocks = k_windows.shape[2]
    mask = block_mask.repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)
    out = F.scaled_dot_product_attention(q_windows.reshape(batch, heads, query_blocks * block, dim),
                                         k_windows.reshape(batch, heads, key_blocks * block, dim),
                                         v_windows.reshape(batch, heads, key_blocks * block, dim), attn_mask=mask)
    return out.view(batch, heads, query_blocks, block, dim)


def block_sparse(q_windows, k_windows, v_windows, block_mask):
    """The masked attention on the kernel of the device: Triton on CUDA in half precision, else SDPA."""
    if q_windows.is_cuda and q_windows.dtype in (torch.float16, torch.bfloat16):
        from .triton_attention import stream_block_sparse_attention

        return stream_block_sparse_attention(q_windows, k_windows, v_windows, block_mask)
    return sdpa_block_sparse(q_windows, k_windows, v_windows, block_mask)


def kernel_name(device, dtype):
    """The name of the kernel block_sparse runs on `device` / `dtype`, for the log."""
    return "triton block-sparse" if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16) else "sdpa"


class SelfAttention(torch.nn.Module):
    """One layer's stream self-attention. `sliding`: turbo's local layer (3-window range, one cached window)."""

    def __init__(self, dim, heads, eps, sliding, operations, dtype=None, device=None):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.local_range = config.SLIDING_LOCAL_RANGE if sliding else config.LOCAL_RANGE
        self.cache_windows = config.SLIDING_CACHE_TEMPORAL_WINDOWS if sliding else config.CACHE_TEMPORAL_WINDOWS
        self.q = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.k = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.v = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.o = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.norm_q = RMSNorm(dim, eps, operations, dtype=dtype, device=device)
        self.norm_k = RMSNorm(dim, eps, operations, dtype=dtype, device=device)

    def _heads(self, x):
        return x.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, shape, rope, cache, write_cache):
        """x [B, tokens, dim] of a chunk's (frames, height, width) token grid, `rope` its tables, `cache` this layer's
        (K, V) windows from the chunks before (None on the first). Returns (output, the next cache or None)."""
        grid = tuple(size // window for size, window in zip(shape, config.WINDOW))
        q = partition(apply_rope(self._heads(self.norm_q(self.q(x))), rope), shape)
        k = partition(apply_rope(self._heads(self.norm_k(self.k(x))), rope), shape)
        v = partition(self._heads(self.v(x)), shape)
        if cache is not None:
            k = torch.cat((cache[0].to(device=k.device, dtype=k.dtype, non_blocking=True), k), dim=2)
            v = torch.cat((cache[1].to(device=v.device, dtype=v.dtype, non_blocking=True), v), dim=2)
        mask = stream_block_mask(q, k, grid, self.local_range)
        out = unpartition(block_sparse(q, k, v, mask), shape)
        next_cache = None
        if write_cache:
            keep = min(self.cache_windows * grid[1] * grid[2], k.shape[2])
            next_cache = (k[:, :, -keep:].contiguous(), v[:, :, -keep:].contiguous())
        return self.o(out.transpose(1, 2).reshape(x.shape)), next_cache


class CrossAttention(torch.nn.Module):
    def __init__(self, dim, heads, eps, operations, dtype=None, device=None):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.q = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.k = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.v = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.o = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.norm_q = RMSNorm(dim, eps, operations, dtype=dtype, device=device)
        self.norm_k = RMSNorm(dim, eps, operations, dtype=dtype, device=device)

    def context_kv(self, context):
        """The context's (K, V) [B, H, tokens, D]: the same every chunk, so computed once per run."""
        batch = context.shape[0]
        k = self.norm_k(self.k(context)).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(context).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(self, x, context_kv):
        batch, tokens, dim = x.shape
        q = self.norm_q(self.q(x)).view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, *context_kv)
        return self.o(out.transpose(1, 2).reshape(batch, tokens, dim))
