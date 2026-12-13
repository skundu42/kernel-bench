"""Reference specification for t3_int8_scaled_gemm."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (127, 255, 129),
    (1024, 1024, 1024),
    (2048, 4096, 4096),
    (4096, 11008, 4096),
]


def reference(
    a_int8: torch.Tensor,
    b_int8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact INT32-accumulated W8A8 GEMM (A @ B^T) + per-row/per-channel scales + optional bias."""
    out_dtype = bias.dtype if bias is not None else torch.bfloat16
    # float64 has 53 bits of exact integer significand (> INT32 range), matching exact INT32 on CPU & CUDA.
    acc = torch.matmul(a_int8.to(torch.float64), b_int8.to(torch.float64).t()).to(torch.float32)
    out = acc * a_scale.float().unsqueeze(1) * b_scale.float().unsqueeze(0)
    if bias is not None:
        out = out + bias.float().unsqueeze(0)
    return out.to(out_dtype)


def make_inputs(
    m: int,
    n: int,
    k: int,
    *,
    out_dtype=torch.bfloat16,
    with_bias: bool = True,
    device: str = "cuda",
    seed: int = 0,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    a_int8 = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8).to(device=device)
    b_int8 = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8).to(device=device)
    inv_sqrt_k = (1.0 / max(1, k)) ** 0.5
    a_scale = (torch.rand((m,), generator=g, dtype=torch.float32) * 0.02 + 0.005).to(device=device)
    b_scale = ((torch.rand((n,), generator=g, dtype=torch.float32) * 0.02 + 0.005) * inv_sqrt_k).to(device=device)
    bias = (
        (torch.randn((n,), generator=g, dtype=torch.float32) * 0.1).to(device=device, dtype=out_dtype)
        if with_bias
        else None
    )
    return (a_int8, b_int8, a_scale, b_scale, bias)
