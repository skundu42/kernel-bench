"""Reference specification for t4_flash_attention2_causal_prefill."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

SAMPLE_SHAPES = [
    (2, 16, 4, 513, 64),
    (4, 32, 8, 2048, 128),
    (2, 32, 8, 4096, 128),
]


def reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact chunked FP32 causal GQA attention reference."""
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    gqa = H_q // H_kv
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if gqa > 1:
        kf = kf.repeat_interleave(gqa, dim=1)
        vf = vf.repeat_interleave(gqa, dim=1)
    out = torch.empty_like(qf)
    chunk = 256
    k_idx = torch.arange(S, device=q.device)
    for start in range(0, S, chunk):
        end = min(S, start + chunk)
        q_blk = qf[:, :, start:end, :]
        scores = torch.matmul(q_blk, kf[:, :, :end, :].transpose(-2, -1)) * sc
        q_idx = torch.arange(start, end, device=q.device)
        causal_mask = k_idx[:end].unsqueeze(0) <= q_idx.unsqueeze(1)
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out[:, :, start:end, :] = torch.matmul(probs, vf[:, :, :end, :])
    return out.to(q.dtype)


def make_inputs(
    b: int,
    hq: int,
    hkv: int,
    s: int,
    d: int,
    *,
    dtype=torch.bfloat16,
    scale: float | None = None,
    device: str = "cuda",
    seed: int = 0,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((b, hq, s, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    k = torch.randn((b, hkv, s, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    v = torch.randn((b, hkv, s, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    return (q, k, v, scale)
