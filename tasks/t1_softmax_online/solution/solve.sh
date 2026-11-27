#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_small_kernel(x_ptr, y_ptr, stride_x, stride_y, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=-float("inf")).to(tl.float32)
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    num = tl.where(mask, num, 0.0)
    denom = tl.sum(num, axis=0)
    y = num / denom
    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_online_tiled_kernel(x_ptr, y_ptr, stride_x, stride_y, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y

    m_i = -float("inf")
    l_i = 0.0
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
        block_max = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, block_max)
        # Guard -inf - (-inf) when all elements in a block are masked
        scale = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
        p = tl.where(mask, tl.exp(x - new_m), 0.0)
        l_i = l_i * scale + tl.sum(p, axis=0)
        m_i = new_m

    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
        y = tl.exp(x - m_i) / l_i
        tl.store(y_row + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def run(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2
    x_c = x.contiguous() if x.stride(-1) != 1 else x
    M, N = x_c.shape
    y = torch.empty_like(x_c)
    if N <= 4096:
        block = max(64, triton.next_power_of_2(N))
        num_warps = 4 if block <= 1024 else 8
        _softmax_small_kernel[(M,)](x_c, y, x_c.stride(0), y.stride(0), N, BLOCK_N=block, num_warps=num_warps)
    else:
        _softmax_online_tiled_kernel[(M,)](x_c, y, x_c.stride(0), y.stride(0), N, BLOCK_N=2048, num_warps=8)
    return y
EOF
