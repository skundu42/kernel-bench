"""Hidden verifier specification for t1_fused_gelu_bias."""

from __future__ import annotations

import math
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


def ref_fn(x: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    u = x.float() + bias.float()
    inner = math.sqrt(2.0 / math.pi) * (u + 0.044715 * u * u * u)
    gelu = 0.5 * u * (1.0 + torch.tanh(inner))
    return (residual.float() + gelu).to(x.dtype)


def _make_inputs(b: int, n: int, dtype, seed: int, non_contig: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig:
        x_full = torch.randn((b, n * 2), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        r_full = torch.randn((b, n * 2), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        x = x_full[:, ::2]
        r = r_full[:, ::2]
    else:
        x = torch.randn((b, n), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        r = torch.randn((b, n), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    bias = torch.randn((n,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    return (x, bias, r)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t1_fused_gelu_bias",
        tier=1,
        scoring=TaskScoringConfig(tier=1, strong_target=1.15, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.nn.functional.gelu",
                "F.gelu",
                "torch.nn.GELU",
            ),
        ),
        banned_kernel_patterns=(r"GeluCUDAKernel", r"at::native::.*gelu"),
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("prime_bf16_127", lambda s: _make_inputs(19, 127, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("singleton_n1", lambda s: _make_inputs(64, 1, torch.float16, s), rtol=1e-2, atol=1e-2),
            CorrectnessCase("non_pow2_3071", lambda s: _make_inputs(128, 3071, torch.float16, s), rtol=1e-2, atol=1e-2),
            CorrectnessCase("wide_14336_bf16", lambda s: _make_inputs(32, 14336, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_contiguous", lambda s: _make_inputs(64, 513, torch.float16, s, non_contig=True), rtol=1e-2, atol=1e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "2048x4096_bf16",
                lambda s: _make_inputs(2048, 4096, torch.bfloat16, s),
                bytes_transferred=(3 * 2048 * 4096 + 4096) * 2,
                flops=2048 * 4096 * 12,
            ),
            BenchmarkCase(
                "4096x14336_bf16",
                lambda s: _make_inputs(4096, 14336, torch.bfloat16, s),
                bytes_transferred=(3 * 4096 * 14336 + 14336) * 2,
                flops=4096 * 14336 * 12,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
