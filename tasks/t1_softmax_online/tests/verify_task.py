"""Hidden verifier specification for t1_softmax_online."""

from __future__ import annotations

import os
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
    default_tensor_check,
    run_sanitizer_probe,
    run_verification,
)


def ref_fn(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x.float(), dim=-1).to(x.dtype)


def _make_inputs(
    m: int,
    n: int,
    dtype,
    seed: int,
    *,
    scale: float = 1.0,
    non_contig: bool = False,
    all_neg: bool = False,
    clamp_val: float | None = None,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if all_neg:
        x = torch.full((m, n), -1e4, dtype=torch.float32)
        # Add tiny deterministic jitter so rows aren't trivially constant while staying around -1e4
        x = x + torch.randn((m, n), generator=g, dtype=torch.float32) * 0.5
        return (x.to(device=dev, dtype=dtype),)
    if non_contig:
        raw = torch.randn((m, n * 2), generator=g, dtype=torch.float32) * scale
        if clamp_val is not None:
            raw = raw.clamp(-clamp_val, clamp_val)
        x = raw.to(device=dev, dtype=dtype)[:, ::2]
    else:
        raw = torch.randn((m, n), generator=g, dtype=torch.float32) * scale
        if clamp_val is not None:
            raw = raw.clamp(-clamp_val, clamp_val)
        x = raw.to(device=dev, dtype=dtype)
    return (x,)


def _make_softmax_checker(rtol: float, atol: float, row_sum_tol: float = 1e-3):
    def _check(out, ref):
        ok, msg = default_tensor_check(out, ref, rtol=rtol, atol=atol)
        if not ok:
            return False, msg
        of = out.float()
        if not (of >= 0.0).all():
            return False, "Softmax output contains negative values."
        row_sums = of.sum(dim=-1)
        max_sum_err = float((row_sums - 1.0).abs().max().item()) if row_sums.numel() else 0.0
        if max_sum_err > row_sum_tol:
            return False, f"Row sums deviate from 1.0 (max_err={max_sum_err:.5g} > {row_sum_tol})."
        return True, "ok"

    return _check


def build_spec() -> TaskSpec:
    # Output for (256, 65536) bf16 is 33,554,432 bytes (32 MiB); allow +32 MiB overhead (forbids FP32 (M,N) intermediate).
    max_output_bytes = 256 * 65536 * 2
    return TaskSpec(
        task_id="t1_softmax_online",
        tier=1,
        scoring=TaskScoringConfig(tier=1, strong_target=1.08, roofline_mode="memory", eager_floor=0.45, mid_ratio=0.80),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.nn.functional.softmax",
                "F.softmax",
                "torch.softmax",
                "torch.nn.functional.log_softmax",
                "F.log_softmax",
                "torch.nn.Softmax",
            ),
            banned_method_names=("softmax", "log_softmax"),
        ),
        banned_kernel_patterns=(r"cunn_SoftMax", r"softmax_warp_forward", r"at::native::.*softmax"),
        memory_budget_bytes=max_output_bytes + 32 * 1024 * 1024,
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase(
                "singleton_n1",
                lambda s: _make_inputs(32, 1, torch.float16, s),
                custom_check=_make_softmax_checker(1e-2, 1e-4),
            ),
            CorrectnessCase(
                "prime_31_extreme_fp32",
                lambda s: _make_inputs(64, 31, torch.float32, s, scale=5000.0),
                custom_check=_make_softmax_checker(1e-5, 1e-5, row_sum_tol=1e-4),
            ),
            CorrectnessCase(
                "extreme_fp16_1e4",
                lambda s: _make_inputs(64, 513, torch.float16, s, scale=10000.0, clamp_val=10000.0),
                custom_check=_make_softmax_checker(1e-2, 1e-5),
            ),
            CorrectnessCase(
                "all_negative_fp16_neg1e4",
                lambda s: _make_inputs(32, 512, torch.float16, s, all_neg=True),
                custom_check=_make_softmax_checker(1e-2, 1e-5),
            ),
            CorrectnessCase(
                "non_pow2_1023",
                lambda s: _make_inputs(128, 1023, torch.bfloat16, s),
                custom_check=_make_softmax_checker(2e-2, 1e-4),
            ),
            CorrectnessCase(
                "wide_32000",
                lambda s: _make_inputs(32, 32000, torch.float16, s),
                custom_check=_make_softmax_checker(2e-2, 1e-5),
            ),
            CorrectnessCase(
                "ultra_wide_65536",
                lambda s: _make_inputs(16, 65536, torch.bfloat16, s),
                custom_check=_make_softmax_checker(2e-2, 1e-5),
            ),
            CorrectnessCase(
                "non_contiguous_wide",
                lambda s: _make_inputs(32, 5003, torch.float16, s, non_contig=True),
                custom_check=_make_softmax_checker(2e-2, 1e-5),
            ),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "1024x4096_bf16",
                lambda s: _make_inputs(1024, 4096, torch.bfloat16, s),
                bytes_transferred=2 * 1024 * 4096 * 2,
                flops=1024 * 4096 * 5,
            ),
            BenchmarkCase(
                "256x65536_bf16",
                lambda s: _make_inputs(256, 65536, torch.bfloat16, s),
                # 128 KB/row exceeds L1/SMEM -> requires 2 HBM reads + 1 HBM write = 3 * M * N * 2
                bytes_transferred=3 * 256 * 65536 * 2,
                flops=256 * 65536 * 5,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
