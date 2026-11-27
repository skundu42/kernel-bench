#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.math.rsqrt(mean_sq + eps)
    y = (x * rstd) * w
    tl.store(y_row + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_fwd_tiled_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    rstd = tl.math.rsqrt(tl.sum(acc, axis=0) / N + eps)

    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x * rstd) * w
        tl.store(y_row + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def run(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert x.ndim == 2 and weight.shape == (x.shape[1],)
    x_c = x.contiguous() if x.stride(-1) != 1 else x
    w_c = weight.contiguous()
    M, N = x_c.shape
    y = torch.empty_like(x_c)
    block = triton.next_power_of_2(N)
    if block <= 16384:
        num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
        _rmsnorm_fwd_kernel[(M,)](
            x_c, w_c, y, x_c.stride(0), y.stride(0), N, eps, BLOCK_N=block, num_warps=num_warps
        )
    else:
        _rmsnorm_fwd_tiled_kernel[(M,)](
            x_c, w_c, y, x_c.stride(0), y.stride(0), N, eps, BLOCK_N=4096, num_warps=8
        )
    return y
EOF
