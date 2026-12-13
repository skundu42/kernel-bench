"""Hidden verifier specification for t3_int8_scaled_gemm."""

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


def ref_fn(
    a_int8: torch.Tensor,
    b_int8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact INT32-accumulated W8A8 GEMM (A @ B^T) + per-row/per-channel scales + optional bias."""
    out_dtype = bias.dtype if bias is not None else torch.bfloat16
    acc = torch.matmul(a_int8.to(torch.float64), b_int8.to(torch.float64).t()).to(torch.float32)
    out = acc * a_scale.float().unsqueeze(1) * b_scale.float().unsqueeze(0)
    if bias is not None:
        out = out + bias.float().unsqueeze(0)
    return out.to(out_dtype)


def strong_ref_fn(
    a_int8: torch.Tensor,
    b_int8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native cuBLASLt INT8 Tensor Core baseline via torch._int_mm + unfused epilogue."""
    out_dtype = bias.dtype if bias is not None else torch.bfloat16
    if (
        a_int8.is_cuda
        and a_int8.shape[0] > 16
        and a_int8.shape[0] % 8 == 0
        and a_int8.shape[1] % 8 == 0
        and b_int8.shape[0] % 8 == 0
    ):
        acc = torch._int_mm(a_int8.contiguous(), b_int8.contiguous().t()).float()
    else:
        acc = torch.matmul(a_int8.float(), b_int8.float().t())
    out = acc * a_scale.float().unsqueeze(1) * b_scale.float().unsqueeze(0)
    if bias is not None:
        out = out + bias.float().unsqueeze(0)
    return out.to(out_dtype)


def _make_inputs(
    m: int,
    n: int,
    k: int,
    seed: int,
    *,
    out_dtype=torch.bfloat16,
    with_bias: bool = True,
    non_contig: bool = False,
    extreme_int8: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if extreme_int8:
        # Stress INT32 accumulation (values near +/-127 across large K would overflow INT16)
        a_raw = torch.where(
            torch.randint(0, 2, (m, k), generator=g) == 0,
            torch.full((m, k), 127, dtype=torch.int8),
            torch.full((m, k), -127, dtype=torch.int8),
        )
        b_raw = torch.where(
            torch.randint(0, 2, (n, k), generator=g) == 0,
            torch.full((n, k), 127, dtype=torch.int8),
            torch.full((n, k), -127, dtype=torch.int8),
        )
    else:
        a_raw = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8)
        b_raw = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8)

    if non_contig:
        a_int8 = a_raw.t().contiguous().to(device=dev).t()
        b_int8 = b_raw.t().contiguous().to(device=dev).t()
    else:
        a_int8 = a_raw.to(device=dev)
        b_int8 = b_raw.to(device=dev)

    inv_sqrt_k = (1.0 / max(1, k)) ** 0.5
    a_scale = (torch.rand((m,), generator=g, dtype=torch.float32) * 0.02 + 0.005).to(device=dev)
    b_scale = ((torch.rand((n,), generator=g, dtype=torch.float32) * 0.02 + 0.005) * inv_sqrt_k).to(device=dev)
    bias = (
        (torch.randn((n,), generator=g, dtype=torch.float32) * 0.1).to(device=dev, dtype=out_dtype)
        if with_bias
        else None
    )
    return (a_int8, b_int8, a_scale, b_scale, bias)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t3_int8_scaled_gemm",
        tier=3,
        scoring=TaskScoringConfig(
            tier=3,
            strong_target=1.05,
            roofline_mode="compute",
            eager_floor=0.35,
            mid_ratio=0.70,
        ),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            ban_matmul_operator=True,
            banned_python_calls=(
                "torch._int_mm",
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
            r"ampere_i8",
            r"turing_i8",
            r"imma",
            r"gemv2[NT]_kernel",
            r"gemmk1_kernel",
        ),
        # Largest benchmark 4096x4096x11008 BF16 output is 86 MiB; forbid materializing 172 MiB INT32 output!
        memory_budget_bytes=128 * 1024 * 1024,
        ref_fn=ref_fn,
        strong_ref_fn=strong_ref_fn,
        correctness_cases=[
            CorrectnessCase("decode_m1_bf16", lambda s: _make_inputs(1, 1025, 2048, s, out_dtype=torch.bfloat16), rtol=2e-2, atol=2e-2),
            CorrectnessCase("prime_127_255_129_fp16", lambda s: _make_inputs(127, 255, 129, s, out_dtype=torch.float16), rtol=2e-2, atol=2e-2),
            CorrectnessCase("no_bias_default_bf16", lambda s: _make_inputs(131, 513, 257, s, with_bias=False), rtol=2e-2, atol=2e-2),
            CorrectnessCase("extreme_int8_no_overflow", lambda s: _make_inputs(64, 128, 4096, s, out_dtype=torch.float16, extreme_int8=True), rtol=2e-2, atol=2e-2),
            CorrectnessCase("tall_skinny_fp16", lambda s: _make_inputs(1024, 33, 513, s, out_dtype=torch.float16), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_contiguous_bf16", lambda s: _make_inputs(257, 511, 255, s, out_dtype=torch.bfloat16, non_contig=True), rtol=2e-2, atol=2e-2),
            CorrectnessCase("square_1024_bf16", lambda s: _make_inputs(1024, 1024, 1024, s, out_dtype=torch.bfloat16), rtol=2e-2, atol=2e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "2048x4096x4096_bf16",
                lambda s: _make_inputs(2048, 4096, 4096, s, out_dtype=torch.bfloat16),
                bytes_transferred=(
                    2048 * 4096
                    + 4096 * 4096
                    + 2048 * 4
                    + 4096 * 4
                    + 4096 * 2
                    + 2048 * 4096 * 2
                ),
                flops=2 * 2048 * 4096 * 4096,
            ),
            BenchmarkCase(
                "4096x11008x4096_bf16",
                lambda s: _make_inputs(4096, 11008, 4096, s, out_dtype=torch.bfloat16),
                bytes_transferred=(
                    4096 * 4096
                    + 11008 * 4096
                    + 4096 * 4
                    + 11008 * 4
                    + 11008 * 2
                    + 4096 * 11008 * 2
                ),
                flops=2 * 4096 * 11008 * 4096,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
