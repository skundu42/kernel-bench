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
    stride_dy,
    stride_x,
    stride_dx,
    stride_pdw,
    M,
    N,
    eps,
    rows_per_group,
    BLOCK_N: tl.constexpr,
):
    group_id = tl.program_id(0)
    row_start = group_id * rows_per_group
    row_end = tl.minimum(row_start + rows_per_group, M)

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for row in range(row_start, row_end):
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)

        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / N + eps)
        g = dy * w
        m = tl.sum(g * x, axis=0) / N
        dx = rstd * (g - x * (rstd * rstd) * m)
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

        dw_acc += dy * x * rstd

    tl.store(pdw_ptr + group_id * stride_pdw + cols, dw_acc, mask=mask)


@triton.jit
def _reduce_dw_kernel(pdw_ptr, dw_ptr, stride_pdw, num_groups, N, BLOCK_N: tl.constexpr):
    col_block = tl.program_id(0)
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for g in range(0, num_groups):
        acc += tl.load(pdw_ptr + g * stride_pdw + cols, mask=mask, other=0.0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=mask)


def run(dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    assert dy.shape == x.shape and x.ndim == 2 and weight.shape == (x.shape[1],)
    dy_c = dy.contiguous() if dy.stride(-1) != 1 else dy
    x_c = x.contiguous() if x.stride(-1) != 1 else x
    w_c = weight.contiguous()
    M, N = x_c.shape

    dx = torch.empty_like(x_c)
    dw = torch.empty_like(w_c)

    if N <= 8192:
        num_groups = min(M, 128)
        rows_per_group = triton.cdiv(M, num_groups)
        num_groups = triton.cdiv(M, rows_per_group)
        pdw = torch.empty((num_groups, N), dtype=torch.float32, device=x.device)
        block_n = max(64, triton.next_power_of_2(N))
        num_warps = 4 if block_n <= 1024 else (8 if block_n <= 4096 else 16)
        _rmsnorm_bwd_stage1_kernel[(num_groups,)](
            dy_c,
            x_c,
            w_c,
            dx,
            pdw,
            dy_c.stride(0),
            x_c.stride(0),
            dx.stride(0),
            pdw.stride(0),
            M,
            N,
            eps,
            rows_per_group,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        _reduce_dw_kernel[(triton.cdiv(N, 256),)](
            pdw, dw, pdw.stride(0), num_groups, N, BLOCK_N=256, num_warps=4
        )
        return dx, dw

    # Fallback tiled Triton path for ultra-wide N > 8192
    @triton.jit
    def _wide_stats_and_dx_kernel(
        dy_ptr, x_ptr, w_ptr, dx_ptr, pdw_ptr,
        stride_dy, stride_x, stride_dx, stride_pdw,
        M_val, N_val, eps_val, rows_pg, BLOCK_TILE: tl.constexpr
    ):
        gid = tl.program_id(0)
        r0 = gid * rows_pg
        r1 = tl.minimum(r0 + rows_pg, M_val)
        for r in range(r0, r1):
            ss = 0.0
            gm = 0.0
            for s in range(0, N_val, BLOCK_TILE):
                c = s + tl.arange(0, BLOCK_TILE)
                m = c < N_val
                xv = tl.load(x_ptr + r * stride_x + c, mask=m, other=0.0).to(tl.float32)
                dyv = tl.load(dy_ptr + r * stride_dy + c, mask=m, other=0.0).to(tl.float32)
                wv = tl.load(w_ptr + c, mask=m, other=0.0).to(tl.float32)
                ss += tl.sum(xv * xv, axis=0)
                gm += tl.sum(dyv * wv * xv, axis=0)
            rstd = tl.math.rsqrt(ss / N_val + eps_val)
            mean_g = gm / N_val
            for s in range(0, N_val, BLOCK_TILE):
                c = s + tl.arange(0, BLOCK_TILE)
                m = c < N_val
                xv = tl.load(x_ptr + r * stride_x + c, mask=m, other=0.0).to(tl.float32)
                dyv = tl.load(dy_ptr + r * stride_dy + c, mask=m, other=0.0).to(tl.float32)
                wv = tl.load(w_ptr + c, mask=m, other=0.0).to(tl.float32)
                dxv = rstd * (dyv * wv - xv * (rstd * rstd) * mean_g)
                tl.store(dx_ptr + r * stride_dx + c, dxv.to(dx_ptr.dtype.element_ty), mask=m)
                prev = tl.load(pdw_ptr + gid * stride_pdw + c, mask=m, other=0.0)
                tl.store(pdw_ptr + gid * stride_pdw + c, prev + dyv * xv * rstd, mask=m)

    num_groups = min(M, 64)
    rows_pg = triton.cdiv(M, num_groups)
    num_groups = triton.cdiv(M, rows_pg)
    pdw = torch.zeros((num_groups, N), dtype=torch.float32, device=x.device)
    _wide_stats_and_dx_kernel[(num_groups,)](
        dy_c, x_c, w_c, dx, pdw,
        dy_c.stride(0), x_c.stride(0), dx.stride(0), pdw.stride(0),
        M, N, eps, rows_pg, BLOCK_TILE=2048, num_warps=8
    )
    _reduce_dw_kernel[(triton.cdiv(N, 256),)](
        pdw, dw, pdw.stride(0), num_groups, N, BLOCK_N=256, num_warps=4
    )
    return dx, dw
EOF
