"""Reference specification for t1_softmax_online."""

from __future__ import annotations

import torch
import torch.nn.functional as F

SAMPLE_SHAPES = [
    (256, 1023),
    (1024, 4096),
    (512, 32000),
    (256, 65536),
]


def reference(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x.float(), dim=-1).to(x.dtype)


def make_inputs(m: int, n: int, *, dtype=torch.bfloat16, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return (x,)
