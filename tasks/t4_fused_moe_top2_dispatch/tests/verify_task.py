"""Hidden verifier specification for t4_fused_moe_top2_dispatch."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness.anticheat import StaticAuditConfig
from harness.scoring import TaskScoringConfig
from harness.verifier_core import (
    BenchmarkCase,
    CorrectnessCase,
    TaskSpec,
    run_sanitizer_probe,
    run_verification,
)


def ref_fn(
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
            ye = (F.silu(gate) * up) @ w2f[e].t()
            out[mask] += ye * weights[mask, slot].unsqueeze(-1)
    return out.to(x.dtype)


def _make_inputs(t: int, d: int, h: int, e: int, dtype, seed: int, skewed: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale_d = (1.0 / max(1, d)) ** 0.5
    scale_h = (1.0 / max(1, h)) ** 0.5
    x = torch.randn((t, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    router_logits = torch.randn((t, e), generator=g, dtype=torch.float32).to(device=dev)
    if skewed:
        # Force most tokens onto experts 0 and 1, leaving others empty
        router_logits[:, 0] += 8.0
        router_logits[:, 1] += 6.0
    w1 = (torch.randn((e, 2 * h, d), generator=g, dtype=torch.float32) * scale_d).to(device=dev, dtype=dtype)
    w2 = (torch.randn((e, d, h), generator=g, dtype=torch.float32) * scale_h).to(device=dev, dtype=dtype)
    return (x, router_logits, w1, w2)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t4_fused_moe_top2_dispatch",
        tier=4,
        scoring=TaskScoringConfig(tier=4, strong_target=2.00, roofline_mode="compute"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
        ),
        banned_kernel_patterns=(r"cublas", r"nvjet", r"cutlass_80_tensorop"),
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("singleton_t1", lambda s: _make_inputs(1, 256, 512, 8, torch.bfloat16, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("skewed_t33", lambda s: _make_inputs(33, 512, 1024, 8, torch.float16, s, skewed=True), rtol=3e-2, atol=3e-2),
            CorrectnessCase("balanced_t128_e16", lambda s: _make_inputs(128, 512, 1024, 16, torch.bfloat16, s), rtol=3e-2, atol=3e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "t512_d1024_h2048_e8",
                lambda s: _make_inputs(512, 1024, 2048, 8, torch.bfloat16, s),
                bytes_transferred=(512 * 1024 * 2 + 8 * (2 * 2048 * 1024 + 1024 * 2048)) * 2,
                flops=2 * 512 * 2 * (3 * 1024 * 2048),
            ),
            BenchmarkCase(
                "t2048_d1024_h2048_e16",
                lambda s: _make_inputs(2048, 1024, 2048, 16, torch.bfloat16, s),
                bytes_transferred=(2048 * 1024 * 2 + 16 * (2 * 2048 * 1024 + 1024 * 2048)) * 2,
                flops=2 * 2048 * 2 * (3 * 1024 * 2048),
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
