"""Hidden verifier specification for t2_rmsnorm_backward."""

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


def _make_inputs(m: int, n: int, dtype, seed: int, non_contig: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig:
        dy = torch.randn((m, n * 2), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[:, ::2]
        x = torch.randn((m, n * 2), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[:, ::2]
    else:
        dy = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        x = torch.randn((m, n), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    w = torch.randn((n,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    return (dy, x, w, 1e-6)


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
    return TaskSpec(
        task_id="t2_rmsnorm_backward",
        tier=2,
        scoring=TaskScoringConfig(tier=2, strong_target=1.50, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.autograd.grad",
                "torch.autograd.backward",
                "torch.nn.functional.rms_norm",
                "F.rms_norm",
            ),
            banned_method_names=("backward",),
        ),
        banned_kernel_patterns=(r"RMSNormCUDA", r"at::native::.*rms_norm"),
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("prime_127_bf16", lambda s: _make_inputs(64, 127, torch.bfloat16, s), custom_check=_check_bwd),
            CorrectnessCase("non_pow2_3073_fp16", lambda s: _make_inputs(256, 3073, torch.float16, s), custom_check=_check_bwd),
            CorrectnessCase("wide_8192_bf16", lambda s: _make_inputs(512, 8192, torch.bfloat16, s), custom_check=_check_bwd),
            CorrectnessCase("non_contiguous", lambda s: _make_inputs(128, 769, torch.float16, s, non_contig=True), custom_check=_check_bwd),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "2048x4096_bf16",
                lambda s: _make_inputs(2048, 4096, torch.bfloat16, s),
                bytes_transferred=(3 * 2048 * 4096 + 2 * 4096) * 2,
                flops=2048 * 4096 * 9,
            ),
            BenchmarkCase(
                "4096x8192_bf16",
                lambda s: _make_inputs(4096, 8192, torch.bfloat16, s),
                bytes_transferred=(3 * 4096 * 8192 + 2 * 8192) * 2,
                flops=4096 * 8192 * 9,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
