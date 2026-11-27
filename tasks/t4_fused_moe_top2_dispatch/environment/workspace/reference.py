"""Reference specification for t4_fused_moe_top2_dispatch."""

from __future__ import annotations

import torch
import torch.nn.functional as F

SAMPLE_SHAPES = [
    (64, 512, 1024, 8),
    (512, 1024, 2048, 8),
    (2048, 1024, 2048, 16),
]


def reference(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    T, D = x.shape
    E, two_h, _ = w1.shape
    H = two_h // 2

    topk_vals, topk_idx = torch.topk(router_logits.float(), k=2, dim=-1)
    weights = F.softmax(topk_vals, dim=-1)

    xf = x.float()
    w1f = w1.float()
    w2f = w2.float()
    out = torch.zeros((T, D), dtype=torch.float32, device=x.device)

    for e in range(E):
        for slot in range(2):
            mask = topk_idx[:, slot] == e
            if not mask.any():
                continue
            xe = xf[mask]
            gate = xe @ w1f[e, :H, :].t()
            up = xe @ w1f[e, H:, :].t()
            inter = F.silu(gate) * up
            ye = inter @ w2f[e].t()
            out[mask] += ye * weights[mask, slot].unsqueeze(-1)
    return out.to(x.dtype)


def make_inputs(t: int, d: int, h: int, e: int, *, dtype=torch.bfloat16, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale_d = (1.0 / max(1, d)) ** 0.5
    scale_h = (1.0 / max(1, h)) ** 0.5
    x = torch.randn((t, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    router_logits = torch.randn((t, e), generator=g, dtype=torch.float32).to(device=device)
    w1 = (torch.randn((e, 2 * h, d), generator=g, dtype=torch.float32) * scale_d).to(device=device, dtype=dtype)
    w2 = (torch.randn((e, d, h), generator=g, dtype=torch.float32) * scale_h).to(device=device, dtype=dtype)
    return (x, router_logits, w1, w2)
