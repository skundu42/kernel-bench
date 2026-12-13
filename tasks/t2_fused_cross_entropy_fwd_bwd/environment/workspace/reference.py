"""Reference specification for t2_fused_cross_entropy_fwd_bwd."""

from __future__ import annotations

import torch
import torch.nn.functional as F

SAMPLE_SHAPES = [
    (256, 32000),
    (1024, 50257),
    (1024, 128256),
    (2048, 128256),
]


def reference(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100
) -> tuple[torch.Tensor, torch.Tensor]:
    valid_mask = targets != ignore_index
    num_valid = int(valid_mask.sum().item())
    if num_valid == 0:
        return (
            torch.zeros((), dtype=torch.float32, device=logits.device),
            torch.zeros_like(logits),
        )
    lf = logits.float()
    log_probs = F.log_softmax(lf, dim=-1)
    safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
    nll = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(valid_mask, nll, torch.zeros_like(nll))
    loss = nll.sum() / float(num_valid)

    probs = torch.exp(log_probs)
    probs[torch.arange(logits.shape[0], device=logits.device), safe_targets] -= 1.0
    probs = torch.where(valid_mask.unsqueeze(-1), probs / float(num_valid), torch.zeros_like(probs))
    return loss.to(torch.float32), probs.to(logits.dtype)


def make_inputs(
    n: int,
    v: int,
    *,
    dtype=torch.bfloat16,
    device: str = "cuda",
    seed: int = 0,
    ignore_index: int = -100,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn((n, v), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    targets = torch.randint(0, v, (n,), generator=g, dtype=torch.int64)
    # Mark ~10% as ignored
    ignore_mask = torch.rand((n,), generator=g) < 0.1
    targets[ignore_mask] = ignore_index
    return (logits, targets.to(device=device), ignore_index)
