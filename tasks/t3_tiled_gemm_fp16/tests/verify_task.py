"""Hidden verifier specification for t3_tiled_gemm_fp16."""

from __future__ import annotations

import os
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
    """Exact FP32-accumulated reference GEMM."""
    return torch.matmul(a.float(), b.float()).to(torch.float16)


def strong_ref_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Native FP16 Tensor Core cuBLAS baseline for timing calibration."""
    return torch.matmul(a, b)


def _make_inputs(m: int, n: int, k: int, seed: int, non_contig: str = "none"):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = (1.0 / max(1, k)) ** 0.5
    if non_contig == "both":
        a = (torch.randn((k, m), generator=g, dtype=torch.float32) * scale).to(
            device=dev, dtype=torch.float16
        ).t()
        b = (torch.randn((n, k), generator=g, dtype=torch.float32) * scale).to(
            device=dev, dtype=torch.float16
        ).t()
    elif non_contig == "b_only":
        a = (torch.randn((m, k), generator=g, dtype=torch.float32) * scale).to(
            device=dev, dtype=torch.float16
        )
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
    san_cases = [
        CorrectnessCase("san_probe_prime", lambda s: _make_inputs(67, 73, 35, s), rtol=2e-2, atol=2e-2),
        CorrectnessCase("san_probe_mma_aligned", lambda s: _make_inputs(128, 128, 64, s), rtol=2e-2, atol=2e-2),
        CorrectnessCase("san_probe_mma_tail", lambda s: _make_inputs(135, 136, 40, s), rtol=2e-2, atol=2e-2),
        CorrectnessCase("san_probe_rhs_t", lambda s: _make_inputs(65, 71, 33, s, non_contig="b_only"), rtol=2e-2, atol=2e-2),
    ]
    return TaskSpec(
        task_id="t3_tiled_gemm_fp16",
        tier=3,
        scoring=TaskScoringConfig(
            tier=3,
            strong_target=0.90,
            roofline_mode="compute",
            eager_floor=0.25,
            mid_ratio=0.60,
        ),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=True,
            ban_matmul_operator=True,
            banned_python_calls=(
                "torch.matmul",
                "torch.mm",
                "torch.bmm",
                "torch.addmm",
                "torch.baddbmm",
                "torch.mv",
                "torch.tensordot",
                "torch.linalg.matmul",
                "torch.nn.Linear",
                "torch.nn.functional.linear",
                "F.linear",
                "torch.einsum",
            ),
            banned_method_names=("matmul", "mm", "bmm", "addmm", "baddbmm", "__matmul__"),
        ),
        banned_kernel_patterns=(
            r"cublas",
            r"nvjet",
            r"cutlass",
            r"sm80_xmma",
            r"sm89_xmma",
            r"sm90_xmma",
            r"ampere_fp16",
            r"turing_fp16",
            r"gemv2[NT]_kernel",
            r"gemmk1_kernel",
        ),
        # Largest benchmark 4096x4096 FP16 output is 32 MiB; forbid FP32 output (64 MiB) or full copies.
        memory_budget_bytes=48 * 1024 * 1024,
        ref_fn=ref_fn,
        strong_ref_fn=strong_ref_fn,
        correctness_cases=[
            CorrectnessCase("prime_127_255_129", lambda s: _make_inputs(127, 255, 129, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("tall_skinny", lambda s: _make_inputs(2048, 33, 513, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("short_wide", lambda s: _make_inputs(33, 2048, 513, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("edge_m1", lambda s: _make_inputs(1, 257, 129, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("edge_n1", lambda s: _make_inputs(129, 1, 257, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("edge_k1", lambda s: _make_inputs(129, 257, 1, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("square_1024", lambda s: _make_inputs(1024, 1024, 1024, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("mma_unaligned_m", lambda s: _make_inputs(263, 520, 264, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_contiguous_both_t", lambda s: _make_inputs(257, 511, 255, s, non_contig="both"), rtol=2e-2, atol=2e-2),
            CorrectnessCase("rhs_transposed_xwt", lambda s: _make_inputs(256, 512, 256, s, non_contig="b_only"), rtol=2e-2, atol=2e-2),
        ],
        sanitizer_case=san_cases[0],
        sanitizer_cases=san_cases,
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
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
