"""Reference specification for t2_rope_fused_qk."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (2, 512, 16, 4, 64),
    (4, 1024, 32, 8, 128),
    (8, 2048, 32, 8, 128),
]


def reference(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = q.shape[-1] // 2
    c = cos[position_ids].unsqueeze(2).float()
    s = sin[position_ids].unsqueeze(2).float()

    qf = q.float()
    q1, q2 = qf[..., :half], qf[..., half:]
    q_out = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1).to(q.dtype)

    kf = k.float()
    k1, k2 = kf[..., :half], kf[..., half:]
    k_out = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1).to(k.dtype)
    return q_out, k_out


def make_inputs(
    b: int, s: int, hq: int, hkv: int, d: int, *, dtype=torch.bfloat16, device: str = "cuda", seed: int = 0
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    max_pos = max(4096, s * 2)
    q = torch.randn((b, s, hq, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    k = torch.randn((b, s, hkv, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    pos = torch.arange(max_pos, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    cos = torch.cos(angles).to(device=device, dtype=dtype)
    sin = torch.sin(angles).to(device=device, dtype=dtype)
    position_ids = torch.randint(0, max_pos, (b, s), generator=g, dtype=torch.int64).to(device=device)
    return (q, k, cos, sin, position_ids)
