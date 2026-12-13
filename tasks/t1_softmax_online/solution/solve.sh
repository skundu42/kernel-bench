#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_small_kernel(
    x_ptr,
    y_ptr,
    stride_xm,
    stride_xn,
    stride_ym,
    N,
    BLOCK_N: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    if IS_CONTIG:
        x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=-float("inf")).to(tl.float32)
    else:
        x = tl.load(x_ptr + row * stride_xm + cols * stride_xn, mask=mask, other=-float("inf")).to(tl.float32)
    x_max = tl.max(x, axis=0)
    log2e = 1.4426950408889634
    num = tl.math.exp2((x - x_max) * log2e)
    num = tl.where(mask, num, 0.0)
    inv_denom = 1.0 / tl.sum(num, axis=0)
    y = num * inv_denom
    tl.store(y_ptr + row * stride_ym + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_splitk_stats_kernel(
    x_ptr,
    part_m_ptr,
    part_l_ptr,
    stride_xm,
    stride_xn,
    N,
    chunk_size,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    start_col = split_id * chunk_size
    end_col = tl.minimum(start_col + chunk_size, N)
    x_row = x_ptr + row * stride_xm

    log2e = 1.4426950408889634
    m_i = -float("inf")
    l_i = 0.0
    col_off = tl.arange(0, BLOCK_N)
    for base in range(start_col, end_col, BLOCK_N):
        cols = base + col_off
        mask = cols < end_col
        if IS_CONTIG:
            x = tl.load(x_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
        else:
            x = tl.load(x_row + cols * stride_xn, mask=mask, other=-float("inf")).to(tl.float32)
        bm = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, bm)
        scale = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2((m_i - new_m) * log2e))
        p = tl.where(mask, tl.math.exp2((x - new_m) * log2e), 0.0)
        l_i = l_i * scale + tl.sum(p, axis=0)
        m_i = new_m

    tl.store(part_m_ptr + row * SPLIT_K + split_id, m_i)
    tl.store(part_l_ptr + row * SPLIT_K + split_id, l_i)


@triton.jit
def _softmax_splitk_norm_kernel(
    x_ptr,
    part_m_ptr,
    part_l_ptr,
    y_ptr,
    stride_xm,
    stride_xn,
    stride_ym,
    N,
    chunk_size,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    start_col = split_id * chunk_size
    end_col = tl.minimum(start_col + chunk_size, N)

    log2e = 1.4426950408889634
    k_offs = tl.arange(0, SPLIT_K)
    pm = tl.load(part_m_ptr + row * SPLIT_K + k_offs)
    pl = tl.load(part_l_ptr + row * SPLIT_K + k_offs)
    m_global = tl.max(pm, axis=0)
    scales = tl.where(pm == -float("inf"), 0.0, tl.math.exp2((pm - m_global) * log2e))
    l_global = tl.sum(pl * scales, axis=0)
    inv_l = 1.0 / l_global

    x_row = x_ptr + row * stride_xm
    y_row = y_ptr + row * stride_ym
    col_off = tl.arange(0, BLOCK_N)
    for base in range(start_col, end_col, BLOCK_N):
        cols = base + col_off
        mask = cols < end_col
        if IS_CONTIG:
            x = tl.load(x_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
        else:
            x = tl.load(x_row + cols * stride_xn, mask=mask, other=-float("inf")).to(tl.float32)
        y = tl.math.exp2((x - m_global) * log2e) * inv_l
        tl.store(y_row + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def run(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2
    M, N = x.shape
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    is_contig = x.stride(1) == 1

    if N <= 4096:
        block = max(64, triton.next_power_of_2(N))
        num_warps = 4 if block <= 1024 else 8
        _softmax_small_kernel[(M,)](
            x,
            y,
            x.stride(0),
            x.stride(1),
            y.stride(0),
            N,
            BLOCK_N=block,
            IS_CONTIG=is_contig,
            num_warps=num_warps,
        )
    else:
        split_k = 8
        chunk_size = ((triton.cdiv(N, split_k) + 15) // 16) * 16
        part_m = torch.empty((M, split_k), dtype=torch.float32, device=x.device)
        part_l = torch.empty((M, split_k), dtype=torch.float32, device=x.device)
        block_n = 2048
        grid = (M, split_k)
        _softmax_splitk_stats_kernel[grid](
            x,
            part_m,
            part_l,
            x.stride(0),
            x.stride(1),
            N,
            chunk_size,
            SPLIT_K=split_k,
            BLOCK_N=block_n,
            IS_CONTIG=is_contig,
            num_warps=8,
        )
        _softmax_splitk_norm_kernel[grid](
            x,
            part_m,
            part_l,
            y,
            x.stride(0),
            x.stride(1),
            y.stride(0),
            N,
            chunk_size,
            SPLIT_K=split_k,
            BLOCK_N=block_n,
            IS_CONTIG=is_contig,
            num_warps=8,
        )
    return y
EOF
