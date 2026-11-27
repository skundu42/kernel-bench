"""Hidden verifier specification for t3_tiled_gemm_fp16."""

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


def ref_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a, b)


def _make_inputs(m: int, n: int, k: int, seed: int, non_contig: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = (1.0 / max(1, k)) ** 0.5
    if non_contig:
        a = (torch.randn((k, m), generator=g, dtype=torch.float32) * scale).to(
            device=dev, dtype=torch.float16
        ).t()
        b = (torch.randn((n, k), generator=g, dtype=torch.float32) * scale).to(
            device=dev, dtype=torch.float16
        ).t()
    else:
        a = (torch.randn((m, k), generator=g, dtype=torch.float32) * scale).to(
            device=dev, dtype=torch.float16
        )
        b = (torch.randn((k, n), generator=g, dtype=torch.float32) * scale).to(
            device=dev, dtype=torch.float16
        )
    return (a, b)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t3_tiled_gemm_fp16",
        tier=3,
        scoring=TaskScoringConfig(tier=3, strong_target=1.05, roofline_mode="compute"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=True,
            ban_matmul_operator=True,
            banned_python_calls=(
                "torch.matmul",
                "torch.mm",
                "torch.bmm",
                "torch.addmm",
                "torch.nn.functional.linear",
                "F.linear",
                "torch.einsum",
            ),
            banned_method_names=("matmul", "mm", "bmm"),
        ),
        banned_kernel_patterns=(r"cublas", r"nvjet", r"cutlass", r"sm80_xmma", r"sm90_xmma"),
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("prime_127_255_129", lambda s: _make_inputs(127, 255, 129, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("tall_skinny", lambda s: _make_inputs(2048, 33, 513, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("square_1024", lambda s: _make_inputs(1024, 1024, 1024, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_contiguous_t", lambda s: _make_inputs(257, 511, 255, s, non_contig=True), rtol=2e-2, atol=2e-2),
        ],
        sanitizer_case=CorrectnessCase("san_probe", lambda s: _make_inputs(67, 73, 35, s), rtol=2e-2, atol=2e-2),
        benchmark_cases=[
            BenchmarkCase(
                "2048x2048x2048_fp16",
                lambda s: _make_inputs(2048, 2048, 2048, s),
                bytes_transferred=3 * 2048 * 2048 * 2,
                flops=2 * 2048 * 2048 * 2048,
            ),
            BenchmarkCase(
                "4096x4096x4096_fp16",
                lambda s: _make_inputs(4096, 4096, 4096, s),
                bytes_transferred=3 * 4096 * 4096 * 2,
                flops=2 * 4096 * 4096 * 4096,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
