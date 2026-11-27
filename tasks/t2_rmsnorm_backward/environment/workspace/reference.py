"""Reference specification for t2_rmsnorm_backward."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (256, 768),
    (1024, 4096),
    (4096, 4096),
    (4096, 8192),
]


def reference(
    dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    dyf = dy.float()
    wf = weight.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    g = dyf * wf
    m = (g * xf).mean(dim=-1, keepdim=True)
    dx = rstd * (g - xf * (rstd * rstd) * m)
    dw = (dyf * xf * rstd).sum(dim=0)
    return dx.to(x.dtype), dw.to(weight.dtype)


def make_inputs(m: int, n: int, *, dtype=torch.bfloat16, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    dy = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    x = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    w = torch.randn((n,), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return (dy, x, w, 1e-6)
