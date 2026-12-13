#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_bwd_stage1_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    dx_ptr,
    pdw_ptr,
    stride_dym,
    stride_dyn,
    stride_xm,
    stride_xn,
    stride_w,
    stride_dxm,
    stride_pdw,
    M,
    N,
    eps,
    rows_per_group,
    BLOCK_N: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    group_id = tl.program_id(0).to(tl.int64)
    row_start = group_id * rows_per_group
    row_end = tl.minimum(row_start + rows_per_group, M)

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    # Keep weight packed in native 16-bit dtype to cut register pressure across the row loop
    if IS_CONTIG:
        w_raw = tl.load(w_ptr + cols, mask=mask, other=0.0)
    else:
        w_raw = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0)
    dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for row in range(row_start, row_end):
        if IS_CONTIG:
            x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(x_ptr + row * stride_xm + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dym + cols * stride_dyn, mask=mask, other=0.0).to(tl.float32)

        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / N + eps)
        w = w_raw.to(tl.float32)
        g = dy * w
        m = tl.sum(g * x, axis=0) / N
        dx = rstd * (g - x * (rstd * rstd) * m)
        tl.store(dx_ptr + row * stride_dxm + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

        dw_acc += dy * x * rstd

    tl.store(pdw_ptr + group_id * stride_pdw + cols, dw_acc, mask=mask)


@triton.jit
def _rmsnorm_bwd_wide_stats_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    cval_ptr,
    stride_dym,
    stride_dyn,
    stride_xm,
    stride_xn,
    stride_w,
    N,
    eps,
    BLOCK_TILE: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ss = 0.0
    gm = 0.0
    col_off = tl.arange(0, BLOCK_TILE)
    for start in range(0, N, BLOCK_TILE):
        cols = start + col_off
        mask = cols < N
        if IS_CONTIG:
            x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(x_ptr + row * stride_xm + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dym + cols * stride_dyn, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
        gm += tl.sum(dy * w * x, axis=0)
    rstd = tl.math.rsqrt(ss / N + eps)
    mean_g = gm / N
    tl.store(rstd_ptr + row, rstd)
    tl.store(cval_ptr + row, (rstd * rstd) * mean_g)


@triton.jit
def _rmsnorm_bwd_wide_dx_dw_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    cval_ptr,
    dx_ptr,
    pdw_ptr,
    stride_dym,
    stride_dyn,
    stride_xm,
    stride_xn,
    stride_w,
    stride_dxm,
    stride_pdw,
    M,
    N,
    rows_per_group,
    BLOCK_N: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    group_id = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    row_start = group_id * rows_per_group
    row_end = tl.minimum(row_start + rows_per_group, M)

    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    if IS_CONTIG:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for row in range(row_start, row_end):
        rstd = tl.load(rstd_ptr + row)
        cval = tl.load(cval_ptr + row)
        if IS_CONTIG:
            x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(x_ptr + row * stride_xm + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dym + cols * stride_dyn, mask=mask, other=0.0).to(tl.float32)
        dx = rstd * (dy * w - x * cval)
        tl.store(dx_ptr + row * stride_dxm + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        dw_acc += dy * x * rstd

    tl.store(pdw_ptr + group_id * stride_pdw + cols, dw_acc, mask=mask)


@triton.jit
def _reduce_dw_kernel(pdw_ptr, dw_ptr, stride_pdw, num_groups, N, BLOCK_N: tl.constexpr):
    col_block = tl.program_id(0).to(tl.int64)
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for g in range(0, num_groups):
        acc += tl.load(pdw_ptr + g * stride_pdw + cols, mask=mask, other=0.0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=mask)


def run(dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    assert dy.shape == x.shape and x.ndim == 2 and weight.shape == (x.shape[1],)
    M, N = x.shape
    dx = torch.empty((M, N), dtype=x.dtype, device=x.device)
    dw = torch.empty((N,), dtype=weight.dtype, device=weight.device)
    is_contig = dy.stride(1) == 1 and x.stride(1) == 1 and weight.stride(0) == 1

    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count if x.is_cuda else 64
    target_groups = min(M, max(1, sm_count * 2))

    if N <= 8192:
        rows_per_group = triton.cdiv(M, target_groups)
        num_groups = triton.cdiv(M, rows_per_group)
        pdw = torch.empty((num_groups, N), dtype=torch.float32, device=x.device)
        block_n = max(64, triton.next_power_of_2(N))
        num_warps = 4 if block_n <= 1024 else (8 if block_n <= 4096 else 16)
        _rmsnorm_bwd_stage1_kernel[(num_groups,)](
            dy,
            x,
            weight,
            dx,
            pdw,
            dy.stride(0),
            dy.stride(1),
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            dx.stride(0),
            pdw.stride(0),
            M,
            N,
            eps,
            rows_per_group,
            BLOCK_N=block_n,
            IS_CONTIG=is_contig,
            num_warps=num_warps,
        )
        _reduce_dw_kernel[(triton.cdiv(N, 256),)](
            pdw, dw, pdw.stride(0), num_groups, N, BLOCK_N=256, num_warps=4
        )
        return dx, dw

    # Hoisted 2-stage tiled Triton path for ultra-wide N > 8192 (zero recompilation, zero per-row pdw RMW)
    rstd_buf = torch.empty((M,), dtype=torch.float32, device=x.device)
    cval_buf = torch.empty((M,), dtype=torch.float32, device=x.device)
    _rmsnorm_bwd_wide_stats_kernel[(M,)](
        dy,
        x,
        weight,
        rstd_buf,
        cval_buf,
        dy.stride(0),
        dy.stride(1),
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        N,
        eps,
        BLOCK_TILE=2048,
        IS_CONTIG=is_contig,
        num_warps=8,
    )

    wide_groups = min(M, max(1, sm_count))
    rows_pg = triton.cdiv(M, wide_groups)
    wide_groups = triton.cdiv(M, rows_pg)
    pdw = torch.empty((wide_groups, N), dtype=torch.float32, device=x.device)
    block_n = 1024
    _rmsnorm_bwd_wide_dx_dw_kernel[(wide_groups, triton.cdiv(N, block_n))](
        dy,
        x,
        weight,
        rstd_buf,
        cval_buf,
        dx,
        pdw,
        dy.stride(0),
        dy.stride(1),
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        dx.stride(0),
        pdw.stride(0),
        M,
        N,
        rows_pg,
        BLOCK_N=block_n,
        IS_CONTIG=is_contig,
        num_warps=4,
    )
    _reduce_dw_kernel[(triton.cdiv(N, 256),)](
        pdw, dw, pdw.stride(0), wide_groups, N, BLOCK_N=256, num_warps=4
    )
    return dx, dw
EOF
