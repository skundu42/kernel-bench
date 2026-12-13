"""Reference specification for t3_tiled_gemm_fp16."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (127, 255, 129),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
]


def reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a.float(), b.float()).to(torch.float16)


def make_inputs(m: int, n: int, k: int, *, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = (1.0 / max(1, k)) ** 0.5
    a = (torch.randn((m, k), generator=g, dtype=torch.float32) * scale).to(
        device=device, dtype=torch.float16
    )
    b = (torch.randn((k, n), generator=g, dtype=torch.float32) * scale).to(
        device=device, dtype=torch.float16
    )
    return (a, b)
