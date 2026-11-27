#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_gelu_bias_residual_kernel(
    x_ptr,
    bias_ptr,
    res_ptr,
    out_ptr,
    stride_xm,
    stride_rm,
    stride_om,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)

    u = x + b
    k_sqrt_2_over_pi = 0.7978845608028654
    inner = k_sqrt_2_over_pi * (u + 0.044715 * u * u * u)
    # Numerically stable tanh(z) = 2 * sigmoid(2z) - 1
    tanh_val = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    gelu = 0.5 * u * (1.0 + tanh_val)
    out = r + gelu

    tl.store(out_ptr + row * stride_om + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def run(x: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and residual.shape == x.shape and bias.shape == (x.shape[1],)
    x_c = x.contiguous() if x.stride(-1) != 1 else x
    r_c = residual.contiguous() if residual.stride(-1) != 1 else residual
    b_c = bias.contiguous()
    B, N = x_c.shape
    out = torch.empty_like(x_c)
    BLOCK_N = 1024
    grid = (B, triton.cdiv(N, BLOCK_N))
    _fused_gelu_bias_residual_kernel[grid](
        x_c,
        b_c,
        r_c,
        out,
        x_c.stride(0),
        r_c.stride(0),
        out.stride(0),
        N=N,
        BLOCK_N=BLOCK_N,
        num_warps=8,
    )
    return out
EOF
