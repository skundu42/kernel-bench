"""Hidden verifier specification for t1_rmsnorm."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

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


def ref_fn(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(x.dtype)


def _make_inputs(m: int, n: int, dtype, seed: int, scale: float = 1.0, non_contig: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig:
        x = (torch.randn((m, n * 2), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)[:, ::2]
    else:
        x = (torch.randn((m, n), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)
    w = torch.randn((n,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    return (x, w, 1e-6)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t1_rmsnorm",
        tier=1,
        scoring=TaskScoringConfig(tier=1, strong_target=1.15, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.nn.functional.rms_norm",
                "F.rms_norm",
                "torch.nn.RMSNorm",
            ),
        ),
        banned_kernel_patterns=(r"RMSNormCUDA", r"at::native::.*rms_norm"),
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("prime_bf16_127", lambda s: _make_inputs(31, 127, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("large_scale_fp16", lambda s: _make_inputs(64, 768, torch.float16, s, scale=50.0), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_pow2_3073", lambda s: _make_inputs(128, 3073, torch.float16, s), rtol=1e-2, atol=1e-2),
            CorrectnessCase("wide_12288_bf16", lambda s: _make_inputs(64, 12288, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_contiguous", lambda s: _make_inputs(64, 513, torch.float16, s, non_contig=True), rtol=1e-2, atol=1e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "2048x4096_bf16",
                lambda s: _make_inputs(2048, 4096, torch.bfloat16, s),
                bytes_transferred=(2 * 2048 * 4096 + 4096) * 2,
                flops=2048 * 4096 * 4,
            ),
            BenchmarkCase(
                "4096x12288_bf16",
                lambda s: _make_inputs(4096, 12288, torch.bfloat16, s),
                bytes_transferred=(2 * 4096 * 12288 + 12288) * 2,
                flops=4096 * 12288 * 4,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
