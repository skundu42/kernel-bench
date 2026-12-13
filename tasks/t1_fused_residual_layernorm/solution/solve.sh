#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_res_ln_single_pass_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    norm_ptr,
    res_out_ptr,
    stride_xm,
    stride_xn,
    stride_rm,
    stride_rn,
    stride_w,
    stride_b,
    stride_nm,
    stride_rom,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    if IS_CONTIG:
        x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(x_ptr + row * stride_xm + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * stride_rm + cols * stride_rn, mask=mask, other=0.0).to(tl.float32)

    # Match spec: residual_out = (x.float() + residual.float()).to(x.dtype)
    h_raw = (x + r).to(res_out_ptr.dtype.element_ty)
    tl.store(res_out_ptr + row * stride_rom + cols, h_raw, mask=mask)

    h = h_raw.to(tl.float32)
    mean = tl.sum(tl.where(mask, h, 0.0), axis=0) / N
    diff = tl.where(mask, h - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = tl.math.rsqrt(var + eps)

    # Defer weight and bias loads until after mean/var reductions to avoid register pressure
    if IS_CONTIG:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols * stride_b, mask=mask, other=0.0).to(tl.float32)

    normed = (diff * rstd) * w + b
    tl.store(norm_ptr + row * stride_nm + cols, normed.to(norm_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_res_ln_tiled_welford_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    norm_ptr,
    res_out_ptr,
    stride_xm,
    stride_xn,
    stride_rm,
    stride_rn,
    stride_w,
    stride_b,
    stride_nm,
    stride_rom,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_xm
    r_row = res_ptr + row * stride_rm
    ro_row = res_out_ptr + row * stride_rom
    n_row = norm_ptr + row * stride_nm

    # Pass 1: fuse residual add, store residual_out, and accumulate Welford (count, mean, m2)
    n_acc = 0.0
    mean_acc = 0.0
    m2_acc = 0.0
    col_off = tl.arange(0, BLOCK_N)
    for start in range(0, N, BLOCK_N):
        cols = start + col_off
        mask = cols < N
        if IS_CONTIG:
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(r_row + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(x_row + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(r_row + cols * stride_rn, mask=mask, other=0.0).to(tl.float32)

        h_raw = (x + r).to(res_out_ptr.dtype.element_ty)
        tl.store(ro_row + cols, h_raw, mask=mask)

        h = h_raw.to(tl.float32)
        n_blk = tl.sum(mask.to(tl.float32), axis=0)
        mean_blk = tl.sum(tl.where(mask, h, 0.0), axis=0) / n_blk
        diff_blk = tl.where(mask, h - mean_blk, 0.0)
        m2_blk = tl.sum(diff_blk * diff_blk, axis=0)

        n_new = n_acc + n_blk
        delta = mean_blk - mean_acc
        mean_acc = mean_acc + delta * (n_blk / n_new)
        m2_acc = m2_acc + m2_blk + delta * delta * (n_acc * n_blk / n_new)
        n_acc = n_new

    rstd = tl.math.rsqrt(m2_acc / N + eps)

    # Pass 2: read contiguous residual_out (L2-warm) and normalize with deferred w/b loads
    for start in range(0, N, BLOCK_N):
        cols = start + col_off
        mask = cols < N
        h = tl.load(ro_row + cols, mask=mask, other=0.0).to(tl.float32)
        if IS_CONTIG:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + cols * stride_b, mask=mask, other=0.0).to(tl.float32)
        normed = ((h - mean_acc) * rstd) * w + b
        tl.store(n_row + cols, normed.to(norm_ptr.dtype.element_ty), mask=mask)


def run(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.ndim == 2 and residual.shape == x.shape
    assert weight.shape == (x.shape[1],) and bias.shape == (x.shape[1],)
    M, N = x.shape
    normed = torch.empty((M, N), dtype=x.dtype, device=x.device)
    res_out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    is_contig = (
        x.stride(1) == 1
        and residual.stride(1) == 1
        and weight.stride(0) == 1
        and bias.stride(0) == 1
    )

    block = max(64, triton.next_power_of_2(N))
    if block <= 8192:
        num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
        _fused_res_ln_single_pass_kernel[(M,)](
            x,
            residual,
            weight,
            bias,
            normed,
            res_out,
            x.stride(0),
            x.stride(1),
            residual.stride(0),
            residual.stride(1),
            weight.stride(0),
            bias.stride(0),
            normed.stride(0),
            res_out.stride(0),
            N,
            eps,
            BLOCK_N=block,
            IS_CONTIG=is_contig,
            num_warps=num_warps,
        )
    else:
        _fused_res_ln_tiled_welford_kernel[(M,)](
            x,
            residual,
            weight,
            bias,
            normed,
            res_out,
            x.stride(0),
            x.stride(1),
            residual.stride(0),
            residual.stride(1),
            weight.stride(0),
            bias.stride(0),
            normed.stride(0),
            res_out.stride(0),
            N,
            eps,
            BLOCK_N=4096,
            IS_CONTIG=is_contig,
            num_warps=8,
        )
    return normed, res_out
EOF
