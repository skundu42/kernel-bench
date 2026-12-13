"""Reference specification for t2_batched_topk_vocab."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (16, 1009, 8),
    (32, 32000, 32),
    (64, 32000, 32),
    (32, 128256, 16),
]


def reference(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    values, indices = torch.topk(logits, k, dim=-1, largest=True, sorted=True)
    return values.to(logits.dtype), indices.to(torch.int64)


def make_inputs(
    b: int,
    v: int,
    k: int,
    *,
    dtype=torch.bfloat16,
    device: str = "cuda",
    seed: int = 0,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn((b, v), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return (logits, k)
