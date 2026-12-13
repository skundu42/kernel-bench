"""Hidden verifier specification for t1_fused_gelu_bias."""

from __future__ import annotations

import math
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


def ref_fn(x: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    u = x.float() + bias.float()
    inner = math.sqrt(2.0 / math.pi) * (u + 0.044715 * u * u * u)
    gelu = 0.5 * u * (1.0 + torch.tanh(inner))
    return (residual.float() + gelu).to(x.dtype)


def _make_inputs(
    b: int,
    n: int,
    dtype,
    seed: int,
    *,
    non_contig: bool = False,
    transposed: bool = False,
    extreme: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = 45.0 if extreme else 1.0
    if transposed:
        x = (torch.randn((n, b), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype).t()
        r = (torch.randn((n, b), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype).t()
        bias = (torch.randn((n * 2,), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)[::2]
    elif non_contig:
        x_full = (torch.randn((b, n * 2), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)
        r_full = (torch.randn((b, n * 2), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)
        x = x_full[:, ::2]
        r = r_full[:, ::2]
        bias = (torch.randn((n * 2,), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)[::2]
    else:
        x = (torch.randn((b, n), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)
        r = (torch.randn((b, n), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)
        bias = (torch.randn((n,), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)

    if extreme:
        # Guarantee u hits +/-100 so FP16 u^3 or naive exp(2z) overflows
        x = x.float().clamp(-120.0, 120.0)
        bias = bias.float().clamp(-120.0, 120.0)
        if b >= 2 and n >= 4:
            x[0, 0] = 100.0
            x[0, 1] = -100.0
            bias[0] = 10.0
            bias[1] = -10.0
        x = x.to(dtype)
        bias = bias.to(dtype)
        r = r.float().clamp(-120.0, 120.0).to(dtype)
    return (x, bias, r)


def build_spec() -> TaskSpec:
    # Output for (4096, 14336) bf16 is 117,440,512 bytes (~112 MiB); allow +32 MiB overhead (forbids FP32 (B,N) intermediate).
    max_output_bytes = 4096 * 14336 * 2
    return TaskSpec(
        task_id="t1_fused_gelu_bias",
        tier=1,
        scoring=TaskScoringConfig(tier=1, strong_target=1.08, roofline_mode="memory", eager_floor=0.45, mid_ratio=0.80),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.nn.functional.gelu",
                "F.gelu",
                "torch.nn.GELU",
            ),
        ),
        banned_kernel_patterns=(r"GeluCUDAKernel", r"at::native::.*gelu"),
        memory_budget_bytes=max_output_bytes + 32 * 1024 * 1024,
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("prime_bf16_127", lambda s: _make_inputs(19, 127, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("singleton_n1", lambda s: _make_inputs(64, 1, torch.float16, s), rtol=1e-2, atol=1e-2),
            CorrectnessCase("singleton_b1", lambda s: _make_inputs(1, 3071, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("extreme_u100_fp16", lambda s: _make_inputs(32, 513, torch.float16, s, extreme=True), rtol=1e-2, atol=5e-2),
            CorrectnessCase("non_pow2_3071", lambda s: _make_inputs(128, 3071, torch.float16, s), rtol=1e-2, atol=1e-2),
            CorrectnessCase("wide_14336_bf16", lambda s: _make_inputs(32, 14336, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_contiguous_strided", lambda s: _make_inputs(64, 513, torch.float16, s, non_contig=True), rtol=1e-2, atol=1e-2),
            CorrectnessCase("transposed_x_r_bias", lambda s: _make_inputs(64, 257, torch.bfloat16, s, transposed=True), rtol=2e-2, atol=2e-2),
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
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
