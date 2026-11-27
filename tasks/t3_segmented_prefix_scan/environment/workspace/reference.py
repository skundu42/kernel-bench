"""Reference specification for t3_segmented_prefix_scan."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (4096, 64),
    (100_000, 128),
    (2_000_000, 64),
]


def reference(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    n = values.numel()
    if n == 0:
        return torch.empty_like(values)
    out = torch.empty_like(values)
    offs = offsets.tolist()
    for s in range(len(offs) - 1):
        a, b = offs[s], offs[s + 1]
        if b > a:
            out[a:b] = torch.cumsum(values[a:b], dim=0)
    return out


def make_inputs(n: int, num_segments: int, *, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    values = (torch.randn((n,), generator=g, dtype=torch.float32) * 0.1).to(device=device)
    if n == 0:
        offsets = torch.zeros((num_segments + 1,), dtype=torch.int64, device=device)
        return (values, offsets)
    cuts = torch.randint(0, n + 1, (max(0, num_segments - 1),), generator=g, dtype=torch.int64)
    cuts, _ = torch.sort(cuts)
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.int64), cuts, torch.tensor([n], dtype=torch.int64)]
    ).to(device=device)
    return (values, offsets)
