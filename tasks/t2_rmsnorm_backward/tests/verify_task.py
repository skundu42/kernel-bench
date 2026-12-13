"""Hidden verifier specification for t2_rmsnorm_backward."""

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
    default_tensor_check,
    run_sanitizer_probe,
    run_verification,
)


def ref_fn(dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    xf = x.float()
    dyf = dy.float()
    wf = weight.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    g = dyf * wf
    m = (g * xf).mean(dim=-1, keepdim=True)
    dx = rstd * (g - xf * (rstd * rstd) * m)
    dw = (dyf * xf * rstd).sum(dim=0)
    return dx.to(x.dtype), dw.to(weight.dtype)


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
        dy = torch.randn((m, n * 2), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[:, ::2]
        x = (torch.randn((m, n * 2), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)[:, ::2]
        w = torch.randn((n * 2,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[::2]
    else:
        dy = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        x = (torch.randn((m, n), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)
        w = torch.randn((n,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    if zero_rows and m >= 1:
        x_c = x.clone()
        x_c[0] = 0.0
        if m > 4:
            x_c[m // 2] = 0.0
        x = x_c
    return (dy, x, w, eps)


def _check_bwd(out, ref):
    if not isinstance(out, tuple) or len(out) != 2:
        return False, "Expected tuple (dx, dweight)"
    ok_dx, msg_dx = default_tensor_check(out[0], ref[0], rtol=2e-2, atol=2e-2)
    if not ok_dx:
        return False, f"dx: {msg_dx}"
    ok_dw, msg_dw = default_tensor_check(out[1], ref[1], rtol=3e-2, atol=5e-2)
    if not ok_dw:
        return False, f"dweight: {msg_dw}"
    return True, "ok"


def build_spec() -> TaskSpec:
    # Output dx for (4096, 8192) bf16 is 67,108,864 bytes (64 MiB); allow +32 MiB overhead (forbids [M, N] FP32 dw materialization).
    max_output_bytes = 4096 * 8192 * 2 + 8192 * 2
    return TaskSpec(
        task_id="t2_rmsnorm_backward",
        tier=2,
        scoring=TaskScoringConfig(tier=2, strong_target=1.50, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.autograd.grad",
                "torch.autograd.backward",
                "torch.rms_norm",
                "torch.nn.functional.rms_norm",
                "F.rms_norm",
            ),
            banned_method_names=("backward",),
        ),
        banned_kernel_patterns=(r"RMSNormCUDA", r"at::native::.*rms_norm"),
        memory_budget_bytes=max_output_bytes + 32 * 1024 * 1024,
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("singleton_m1_eps1e5", lambda s: _make_inputs(1, 513, torch.bfloat16, s, eps=1e-5), custom_check=_check_bwd),
            CorrectnessCase("prime_127_bf16_eps1e2", lambda s: _make_inputs(64, 127, torch.bfloat16, s, eps=1e-2), custom_check=_check_bwd),
            CorrectnessCase("large_scale100_zero_row_fp16", lambda s: _make_inputs(64, 768, torch.float16, s, eps=1e-5, scale=100.0, zero_rows=True), custom_check=_check_bwd),
            CorrectnessCase("non_pow2_3073_fp16", lambda s: _make_inputs(256, 3073, torch.float16, s, eps=1e-6), custom_check=_check_bwd),
            CorrectnessCase("wide_8192_bf16", lambda s: _make_inputs(512, 8192, torch.bfloat16, s, eps=1e-6), custom_check=_check_bwd),
            CorrectnessCase("ultra_wide_12288_bf16", lambda s: _make_inputs(64, 12288, torch.bfloat16, s, eps=1e-5), custom_check=_check_bwd),
            CorrectnessCase("non_contiguous_all", lambda s: _make_inputs(128, 769, torch.float16, s, eps=1e-6, non_contig=True), custom_check=_check_bwd),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "2048x4096_bf16",
                lambda s: _make_inputs(2048, 4096, torch.bfloat16, s, eps=1e-6),
                bytes_transferred=(3 * 2048 * 4096 + 2 * 4096) * 2,
                flops=2048 * 4096 * 11,
            ),
            BenchmarkCase(
                "4096x8192_bf16",
                lambda s: _make_inputs(4096, 8192, torch.bfloat16, s, eps=1e-6),
                bytes_transferred=(3 * 4096 * 8192 + 2 * 8192) * 2,
                flops=4096 * 8192 * 11,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
