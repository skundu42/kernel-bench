"""Reference specification for t1_rmsnorm."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (256, 768),
    (1024, 4096),
    (2048, 8192),
    (4096, 12288),
]


def reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(x.dtype)


def make_inputs(m: int, n: int, *, dtype=torch.bfloat16, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    weight = torch.randn((n,), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return (x, weight, 1e-6)
