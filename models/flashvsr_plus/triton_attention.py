# Vendored from OpenImagingLab/FlashVSR_Plus (commit b515ffc): operators/flashvsr_attn/flashvsr_attn/triton_kernel.py
# and layout.py (block_mask_to_packed), Apache-2.0 (models/flashvsr_plus/LICENSE-APACHE).
# Modified: ported onto this pack's layers (one module; the empty-row guard and the input checks dropped: the
# mask builder (attention.stream_block_mask) never leaves a row empty and the caller's shapes are fixed).
"""FlashVSR+'s Triton block-sparse attention for the stream: 128-token blocks, head_dim 128, an online softmax
over the key blocks a packed row list selects. triton is imported on the first call (CUDA only): the kernel is a
plain function here, its triton.language names resolved when _kernel() compiles it (string annotations, so the
module imports without triton)."""
from __future__ import annotations

import functools
import math
from typing import Any

import torch

tl: Any = None  # triton.language, bound by _kernel()

BLOCK_TOKENS = 128


def block_mask_to_packed(block_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack selected key indices to a fixed-width tensor without ``nonzero``.

    Returns ``row_counts`` with shape ``[B*H, Q_blocks]`` and ``col_idx`` with
    shape ``[B*H, Q_blocks, K_blocks]``.  Only the first ``row_counts[..., q]``
    entries of each row are valid.  The fixed-width representation avoids a
    CUDA host synchronization and global CSR offset construction on every
    dynamic stream step; its extra int32 storage is small for FlashVSR's
    bounded cache.
    """
    batch, heads, query_blocks, key_blocks = block_mask.shape

    flat = block_mask.reshape(batch * heads, query_blocks, key_blocks)
    row_counts = flat.sum(dim=-1, dtype=torch.int32)
    rank = flat.to(torch.int32).cumsum(dim=-1) - 1
    positions = rank.clamp_min(0)
    key_numbers = torch.arange(
        key_blocks, device=flat.device, dtype=torch.int32
    ).view(1, 1, key_blocks)
    key_numbers = key_numbers.expand_as(flat)
    sentinel = torch.full_like(key_numbers, key_blocks)
    values = torch.where(flat, key_numbers, sentinel)
    packed = torch.full_like(key_numbers, key_blocks)
    packed.scatter_reduce_(
        2, positions, values, reduce="amin", include_self=True
    )
    return row_counts.contiguous(), packed.contiguous()


def _stream_block_sparse_fwd(
    q_ptr,
    k_ptr,
    v_ptr,
    row_counts,
    col_idx,
    out_ptr,
    stride_q_bh,
    stride_q_block,
    stride_q_token,
    stride_q_dim,
    stride_k_bh,
    stride_k_block,
    stride_k_token,
    stride_k_dim,
    stride_v_bh,
    stride_v_block,
    stride_v_token,
    stride_v_dim,
    stride_o_bh,
    stride_o_block,
    stride_o_token,
    stride_o_dim,
    q_blocks,
    key_blocks,
    row_stride,
    col_stride,
    softmax_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program computes one BLOCK_M-row tile of one query block/head.

    When BLOCK_M=64, two programs cover a 128-token query block; production
    uses BLOCK_M=128 so the selected K/V blocks are loaded only once. Online
    state is kept per query row while selected key blocks are streamed through
    shared/register tiles.
    """
    pid = tl.program_id(0)
    # Keep the stream contract literal inside the JIT function.  Triton does
    # not allow ordinary Python globals to be referenced from a kernel.
    tiles_per_query = 128 // BLOCK_M
    q_block = pid % q_blocks
    tile = (pid // q_blocks) % tiles_per_query
    bh = pid // (q_blocks * tiles_per_query)

    # These dimensions are fixed by the stream contract.  Supplying the
    # alignment facts lets Triton select vectorized loads and tensor-core
    # layouts without changing any values or operation ordering.
    offs_m = tl.max_contiguous(tl.arange(0, BLOCK_M), BLOCK_M)
    offs_m = tile * BLOCK_M + offs_m
    offs_d = tl.max_contiguous(tl.arange(0, HEAD_DIM), HEAD_DIM)
    tl.multiple_of(offs_d, 16)

    q_base = q_ptr + bh * stride_q_bh + q_block * stride_q_block
    q_ptrs = q_base + offs_m[:, None] * stride_q_token + offs_d[None, :] * stride_q_dim
    q = tl.load(q_ptrs)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    count = tl.load(row_counts + bh * row_stride + q_block)
    col_base = col_idx + bh * q_blocks * col_stride + q_block * col_stride

    # The dynamic packed-row length is small for the stream model.  Triton emits
    # a predicated loop here; no dense Q/K score matrix is materialized.
    for selected in tl.range(0, count):
        k_block = tl.load(col_base + selected)
        k_base = k_ptr + bh * stride_k_bh + k_block * stride_k_block
        v_base = v_ptr + bh * stride_v_bh + k_block * stride_v_block

        # Process one 64-token tile at a time to keep register pressure bounded
        # while still loading a complete 128-token sparse block per iteration.
        for n_start in tl.static_range(0, 128, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            k_ptrs = (
                k_base
                + offs_n[:, None] * stride_k_token
                + offs_d[None, :] * stride_k_dim
            )
            v_ptrs = (
                v_base
                + offs_n[:, None] * stride_v_token
                + offs_d[None, :] * stride_v_dim
            )
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)

            qk = tl.dot(q, tl.trans(k)) * softmax_scale
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            # Keep the tensor-core operands in the input dtype (BF16/FP16),
            # while retaining the online-softmax accumulator in FP32.
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_new

    out = acc / l_i[:, None]
    o_base = out_ptr + bh * stride_o_bh + q_block * stride_o_block
    o_ptrs = o_base + offs_m[:, None] * stride_o_token + offs_d[None, :] * stride_o_dim
    tl.store(o_ptrs, out)


@functools.cache
def _kernel():
    global tl
    import triton  # its package imports triton.language

    tl = triton.language
    return triton.jit(_stream_block_sparse_fwd)


def stream_block_sparse_attention(q_windows, k_windows, v_windows, block_mask):
    """The stream block-sparse attention: q [B, H, Q, 128, 128], k / v [B, H, K, 128, 128] in fp16 or bf16 on CUDA,
    block_mask [B, H, Q, K] bool with no empty row; [B, H, Q, 128, 128]. The official stream settings: BLOCK_M and
    BLOCK_N 128, 8 warps, 2 stages."""
    batch, heads, query_blocks, _, head_dim = q_windows.shape
    key_blocks = k_windows.shape[2]
    q = q_windows.contiguous().reshape(batch * heads, query_blocks, BLOCK_TOKENS, head_dim)
    k = k_windows.contiguous().reshape(batch * heads, key_blocks, BLOCK_TOKENS, head_dim)
    v = v_windows.contiguous().reshape(batch * heads, key_blocks, BLOCK_TOKENS, head_dim)
    row_counts, col_idx = block_mask_to_packed(block_mask)
    out = torch.empty_like(q)
    _kernel()[(batch * heads * query_blocks,)](
        q, k, v, row_counts, col_idx, out, *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        query_blocks, key_blocks, query_blocks, key_blocks, 1.0 / math.sqrt(head_dim),
        HEAD_DIM=head_dim, BLOCK_M=128, BLOCK_N=128, num_warps=8, num_stages=2)
    return out.reshape(batch, heads, query_blocks, BLOCK_TOKENS, head_dim)
