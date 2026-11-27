"""Reference specification for t1_fused_gelu_bias."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

SAMPLE_SHAPES = [
    (256, 768),
    (1024, 3072),
    (2048, 4096),
    (4096, 14336),
]


def reference(x: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    u = x.float() + bias.float()
    inner = math.sqrt(2.0 / math.pi) * (u + 0.044715 * u * u * u)
    gelu = 0.5 * u * (1.0 + torch.tanh(inner))
    return (residual.float() + gelu).to(x.dtype)


def make_inputs(b: int, n: int, *, dtype=torch.bfloat16, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((b, n), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    bias = torch.randn((n,), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    residual = torch.randn((b, n), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return (x, bias, residual)
