"""Hidden verifier specification for t1_rmsnorm."""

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


def ref_fn(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(x.dtype)


def _make_inputs(
    m: int,
    n: int,
    dtype,
    seed: int,
    *,
    eps: float = 1e-6,
    scale: float = 1.0,
    zero_rows: bool = False,
    non_contig: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig:
        x = (torch.randn((m, n * 2), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)[:, ::2]
        w = torch.randn((n * 2,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[::2]
    else:
        x = (torch.randn((m, n), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)
        w = torch.randn((n,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    if zero_rows and m >= 1:
        x_clone = x.clone()
        x_clone[0] = 0.0
        if m > 4:
            x_clone[m // 2] = 0.0
        x = x_clone
    return (x, w, eps)


def build_spec() -> TaskSpec:
    # Output for (4096, 12288) bf16 is 100,663,296 bytes (~96 MiB); allow +32 MiB overhead.
    max_output_bytes = 4096 * 12288 * 2
    return TaskSpec(
        task_id="t1_rmsnorm",
        tier=1,
        scoring=TaskScoringConfig(tier=1, strong_target=1.08, roofline_mode="memory", eager_floor=0.45, mid_ratio=0.80),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.rms_norm",
                "torch.nn.functional.rms_norm",
                "F.rms_norm",
                "torch.nn.RMSNorm",
            ),
        ),
        banned_kernel_patterns=(r"RMSNormCUDA", r"at::native::.*rms_norm"),
        memory_budget_bytes=max_output_bytes + 32 * 1024 * 1024,
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("small_n64_m1_eps1e5", lambda s: _make_inputs(1, 64, torch.float16, s, eps=1e-5), rtol=1e-2, atol=1e-2),
            CorrectnessCase("prime_bf16_127_eps1e2", lambda s: _make_inputs(31, 127, torch.bfloat16, s, eps=1e-2), rtol=2e-2, atol=2e-2),
            CorrectnessCase("large_scale100_zero_row_fp16", lambda s: _make_inputs(64, 768, torch.float16, s, eps=1e-5, scale=100.0, zero_rows=True), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_pow2_3073", lambda s: _make_inputs(128, 3073, torch.float16, s, eps=1e-6), rtol=1e-2, atol=1e-2),
            CorrectnessCase("wide_12288_bf16", lambda s: _make_inputs(64, 12288, torch.bfloat16, s, eps=1e-6), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_contiguous_x_and_w", lambda s: _make_inputs(64, 513, torch.float16, s, eps=1e-5, non_contig=True), rtol=1e-2, atol=1e-2),
        ],
        sanitizer_cases=[
            CorrectnessCase("san_vec_wide", lambda s: _make_inputs(16, 12288, torch.bfloat16, s, eps=1e-6), rtol=2e-2, atol=2e-2),
            CorrectnessCase("san_non_contig", lambda s: _make_inputs(17, 513, torch.float16, s, eps=1e-5, non_contig=True), rtol=1e-2, atol=1e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "2048x4096_bf16",
                lambda s: _make_inputs(2048, 4096, torch.bfloat16, s, eps=1e-6),
                bytes_transferred=(2 * 2048 * 4096 + 4096) * 2,
                flops=2048 * 4096 * 4,
            ),
            BenchmarkCase(
                "4096x12288_bf16",
                lambda s: _make_inputs(4096, 12288, torch.bfloat16, s, eps=1e-6),
                bytes_transferred=(2 * 4096 * 12288 + 12288) * 2,
                flops=4096 * 12288 * 4,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
