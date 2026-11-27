"""Reference specification for t3_depthwise_conv2d."""

from __future__ import annotations

import torch
import torch.nn.functional as F

SAMPLE_SHAPES = [
    (8, 256, 56, 56, 3, 1, 1),
    (16, 512, 64, 64, 5, 1, 2),
    (16, 1024, 56, 56, 7, 2, 3),
]


def reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: int = 1,
    padding: int = 1,
) -> torch.Tensor:
    c = x.shape[1]
    y = F.conv2d(x.float(), weight.float(), bias.float(), stride=stride, padding=padding, groups=c)
    return F.silu(y).to(x.dtype)


def make_inputs(
    b: int, c: int, h: int, w: int, k: int, stride: int, padding: int,
    *, dtype=torch.bfloat16, device: str = "cuda", seed: int = 0
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((b, c, h, w), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    weight = (torch.randn((c, 1, k, k), generator=g, dtype=torch.float32) * (1.0 / k)).to(
        device=device, dtype=dtype
    )
    bias = torch.randn((c,), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return (x, weight, bias, stride, padding)
