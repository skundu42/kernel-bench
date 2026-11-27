#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _dwconv2d_silu_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    C,
    H,
    W,
    H_out,
    W_out,
    stride_xb, stride_xc, stride_xh, stride_xw,
    stride_ob, stride_oc, stride_oh, stride_ow,
    stride_wc, stride_wkh, stride_wkw,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    bc = tl.program_id(0)
    b = bc // C
    c = bc % C
    th = tl.program_id(1)
    tw = tl.program_id(2)

    oh = th * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
    ow = tw * BLOCK_W + tl.arange(0, BLOCK_W)[None, :]
    out_mask = (oh < H_out) & (ow < W_out)

    acc = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32) + tl.load(b_ptr + c).to(tl.float32)
    x_base = x_ptr + b * stride_xb + c * stride_xc
    w_base = w_ptr + c * stride_wc

    for kh in tl.static_range(0, K):
        ih = oh * STRIDE - PADDING + kh
        h_valid = (ih >= 0) & (ih < H)
        for kw in tl.static_range(0, K):
            iw = ow * STRIDE - PADDING + kw
            mask = out_mask & h_valid & (iw >= 0) & (iw < W)
            x_val = tl.load(
                x_base + ih * stride_xh + iw * stride_xw,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            w_val = tl.load(w_base + kh * stride_wkh + kw * stride_wkw).to(tl.float32)
            acc += x_val * w_val

    silu = acc * tl.sigmoid(acc)
    out_base = out_ptr + b * stride_ob + c * stride_oc
    tl.store(
        out_base + oh * stride_oh + ow * stride_ow,
        silu.to(out_ptr.dtype.element_ty),
        mask=out_mask,
    )


def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: int = 1,
    padding: int = 1,
) -> torch.Tensor:
    assert x.ndim == 4 and weight.ndim == 4 and bias.ndim == 1
    B, C, H, W = x.shape
    K = weight.shape[2]
    assert weight.shape == (C, 1, K, K) and bias.shape == (C,)
    H_out = (H + 2 * padding - K) // stride + 1
    W_out = (W + 2 * padding - K) // stride + 1

    x_c = x.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

    BLOCK_H = 16
    BLOCK_W = 32
    grid = (B * C, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
    _dwconv2d_silu_kernel[grid](
        x_c, w_c, b_c, out,
        C, H, W, H_out, W_out,
        x_c.stride(0), x_c.stride(1), x_c.stride(2), x_c.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        w_c.stride(0), w_c.stride(2), w_c.stride(3),
        STRIDE=stride, PADDING=padding, K=K,
        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        num_warps=4,
    )
    return out
EOF
