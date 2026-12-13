"""Reference specification for t1_fused_residual_layernorm."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (256, 768),
    (1024, 4096),
    (2048, 4096),
    (4096, 8192),
]


def reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual_out = (x.float() + residual.float()).to(x.dtype)
    h = residual_out.float()
    mean = h.mean(dim=-1, keepdim=True)
    var = (h - mean).pow(2).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    normed = ((h - mean) * rstd * weight.float() + bias.float()).to(x.dtype)
    return normed, residual_out


def make_inputs(
    m: int,
    n: int,
    *,
    dtype=torch.bfloat16,
    device: str = "cuda",
    seed: int = 0,
    eps: float = 1e-5,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    residual = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    weight = torch.randn((n,), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    bias = torch.randn((n,), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return (x, residual, weight, bias, eps)
