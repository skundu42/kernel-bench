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
    B,
    N,
    stride_xm,
    stride_xn,
    stride_b,
    stride_rm,
    stride_rn,
    stride_om,
    stride_on,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row_block = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    row_start = row_block * ROWS_PER_CTA
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N

    if IS_CONTIG:
        b = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    else:
        b = tl.load(bias_ptr + cols * stride_b, mask=col_mask, other=0.0).to(tl.float32)

    k_sqrt_2_over_pi = 0.7978845608028654
    for r_off in range(ROWS_PER_CTA):
        row = row_start + r_off
        if row < B:
            if IS_CONTIG:
                x = tl.load(x_ptr + row * stride_xm + cols, mask=col_mask, other=0.0).to(tl.float32)
                r = tl.load(res_ptr + row * stride_rm + cols, mask=col_mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(
                    x_ptr + row * stride_xm + cols * stride_xn, mask=col_mask, other=0.0
                ).to(tl.float32)
                r = tl.load(
                    res_ptr + row * stride_rm + cols * stride_rn, mask=col_mask, other=0.0
                ).to(tl.float32)

            u = x + b
            inner = k_sqrt_2_over_pi * (u + 0.044715 * u * u * u)
            inner_clamped = tl.minimum(tl.maximum(inner, -20.0), 20.0)
            tanh_val = tl.inline_asm_elementwise(
                asm="tanh.approx.f32 $0, $1;",
                constraints="=f,f",
                args=[inner_clamped],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            gelu = 0.5 * u * (1.0 + tanh_val)
            out = r + gelu

            if IS_CONTIG:
                tl.store(
                    out_ptr + row * stride_om + cols,
                    out.to(out_ptr.dtype.element_ty),
                    mask=col_mask,
                )
            else:
                tl.store(
                    out_ptr + row * stride_om + cols * stride_on,
                    out.to(out_ptr.dtype.element_ty),
                    mask=col_mask,
                )


def run(x: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and residual.shape == x.shape and bias.shape == (x.shape[1],)
    B, N = x.shape
    out = torch.empty((B, N), dtype=x.dtype, device=x.device)
    is_contig = x.stride(1) == 1 and residual.stride(1) == 1 and bias.stride(0) == 1

    if N <= 256:
        block_n = max(64, triton.next_power_of_2(N))
        rows_per_cta = 8 if B >= 64 else 1
        num_warps = 4
    else:
        block_n = 1024
        rows_per_cta = 8 if B >= 512 else (4 if B >= 32 else 1)
        num_warps = 4

    grid = (triton.cdiv(B, rows_per_cta), triton.cdiv(N, block_n))
    _fused_gelu_bias_residual_kernel[grid](
        x,
        bias,
        residual,
        out,
        B,
        N,
        x.stride(0),
        x.stride(1),
        bias.stride(0),
        residual.stride(0),
        residual.stride(1),
        out.stride(0),
        out.stride(1),
        ROWS_PER_CTA=rows_per_cta,
        BLOCK_N=block_n,
        IS_CONTIG=is_contig,
        num_warps=num_warps,
    )
    return out
EOF
