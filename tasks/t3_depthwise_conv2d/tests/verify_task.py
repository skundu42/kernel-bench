"""Hidden verifier specification for t3_depthwise_conv2d."""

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


def ref_fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, stride: int = 1, padding: int = 1):
    c = x.shape[1]
    y = F.conv2d(x.float(), weight.float(), bias.float(), stride=stride, padding=padding, groups=c)
    return F.silu(y).to(x.dtype)


def _make_inputs(b: int, c: int, h: int, w: int, k: int, stride: int, padding: int, dtype, seed: int):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((b, c, h, w), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    weight = (torch.randn((c, 1, k, k), generator=g, dtype=torch.float32) * (1.0 / k)).to(device=dev, dtype=dtype)
    bias = torch.randn((c,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    return (x, weight, bias, stride, padding)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t3_depthwise_conv2d",
        tier=3,
        scoring=TaskScoringConfig(tier=3, strong_target=1.50, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.nn.functional.conv2d",
                "F.conv2d",
                "torch.conv2d",
                "torch.nn.Conv2d",
            ),
        ),
        banned_kernel_patterns=(r"cudnn", r"im2col", r"at::native::.*conv"),
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("nonsquare_k3_s1", lambda s: _make_inputs(4, 64, 37, 53, 3, 1, 1, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("k5_s2_p2", lambda s: _make_inputs(4, 128, 63, 47, 5, 2, 2, torch.float16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("k7_s1_p3", lambda s: _make_inputs(2, 256, 32, 40, 7, 1, 3, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "16x512x64x64_k5_s1",
                lambda s: _make_inputs(16, 512, 64, 64, 5, 1, 2, torch.bfloat16, s),
                bytes_transferred=(2 * 16 * 512 * 64 * 64 + 512 * 25 + 512) * 2,
                flops=16 * 512 * 64 * 64 * 25 * 2,
            ),
            BenchmarkCase(
                "16x1024x56x56_k7_s2",
                lambda s: _make_inputs(16, 1024, 56, 56, 7, 2, 3, torch.bfloat16, s),
                bytes_transferred=(16 * 1024 * 56 * 56 + 16 * 1024 * 28 * 28 + 1024 * 49 + 1024) * 2,
                flops=16 * 1024 * 28 * 28 * 49 * 2,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
