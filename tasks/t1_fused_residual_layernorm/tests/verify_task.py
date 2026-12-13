"""Hidden verifier specification for t1_fused_residual_layernorm."""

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


def ref_fn(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual_out = (x.float() + residual.float()).to(x.dtype)
    h = residual_out.float()
    mean = h.mean(dim=-1, keepdim=True)
    var = (h - mean).pow(2).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    normed = ((h - mean) * rstd * weight.float() + bias.float()).to(x.dtype)
    return normed, residual_out


def _make_inputs(
    m: int,
    n: int,
    dtype,
    seed: int,
    *,
    eps: float = 1e-5,
    mean_shift: float = 0.0,
    std: float = 1.0,
    const_rows: bool = False,
    non_contig: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig:
        x = (torch.randn((m, n * 2), generator=g, dtype=torch.float32) * std + mean_shift * 0.5).to(device=dev, dtype=dtype)[:, ::2]
        r = (torch.randn((m, n * 2), generator=g, dtype=torch.float32) * std + mean_shift * 0.5).to(device=dev, dtype=dtype)[:, ::2]
        w = torch.randn((n * 2,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[::2]
        b = torch.randn((n * 2,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[::2]
    else:
        x = (torch.randn((m, n), generator=g, dtype=torch.float32) * std + mean_shift * 0.5).to(device=dev, dtype=dtype)
        r = (torch.randn((m, n), generator=g, dtype=torch.float32) * std + mean_shift * 0.5).to(device=dev, dtype=dtype)
        w = torch.randn((n,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        b = torch.randn((n,), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    if const_rows and m >= 1:
        x_c = x.clone()
        r_c = r.clone()
        x_c[0] = 3.5
        r_c[0] = -1.5
        if m > 3:
            x_c[m // 2] = 0.0
            r_c[m // 2] = 0.0
        x, r = x_c, r_c
    return (x, r, w, b, eps)


def _make_ln_checker(rtol: float, atol: float):
    def _check(out, ref):
        if not isinstance(out, tuple) or len(out) != 2:
            return False, "Expected tuple (normed, residual_out)"
        ok_n, msg_n = default_tensor_check(out[0], ref[0], rtol=rtol, atol=atol)
        if not ok_n:
            return False, f"normed: {msg_n}"
        ok_r, msg_r = default_tensor_check(out[1], ref[1], rtol=rtol, atol=atol)
        if not ok_r:
            return False, f"residual_out: {msg_r}"
        return True, "ok"

    return _check


def build_spec() -> TaskSpec:
    # Two outputs for (4096, 8192) bf16 = 2 * 4096 * 8192 * 2 = 134,217,728 bytes (128 MiB); allow +32 MiB overhead.
    max_output_bytes = 2 * 4096 * 8192 * 2
    return TaskSpec(
        task_id="t1_fused_residual_layernorm",
        tier=1,
        scoring=TaskScoringConfig(tier=1, strong_target=1.08, roofline_mode="memory", eager_floor=0.45, mid_ratio=0.80),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.nn.functional.layer_norm",
                "F.layer_norm",
                "torch.layer_norm",
                "torch.nn.LayerNorm",
            ),
        ),
        banned_kernel_patterns=(r"LayerNormCUDA", r"at::native::.*layer_norm", r"vectorized_layer_norm"),
        memory_budget_bytes=max_output_bytes + 32 * 1024 * 1024,
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase(
                "singleton_m1_prime_127",
                lambda s: _make_inputs(1, 127, torch.bfloat16, s, eps=1e-5),
                custom_check=_make_ln_checker(2e-2, 2e-2),
            ),
            CorrectnessCase(
                "shifted_mean500_fp16",
                lambda s: _make_inputs(64, 1024, torch.float16, s, eps=1e-5, mean_shift=500.0, std=1.0),
                custom_check=_make_ln_checker(2e-2, 2e-2),
            ),
            CorrectnessCase(
                "shifted_mean2048_fp16",
                lambda s: _make_inputs(32, 4096, torch.float16, s, eps=1e-5, mean_shift=2048.0, std=4.0),
                custom_check=_make_ln_checker(2e-2, 2e-2),
            ),
            CorrectnessCase(
                "all_equal_const_row_eps1e2",
                lambda s: _make_inputs(32, 768, torch.float16, s, eps=1e-2, const_rows=True),
                custom_check=_make_ln_checker(1e-2, 1e-2),
            ),
            CorrectnessCase(
                "non_pow2_3073_eps1e6",
                lambda s: _make_inputs(64, 3073, torch.bfloat16, s, eps=1e-6),
                custom_check=_make_ln_checker(2e-2, 2e-2),
            ),
            CorrectnessCase(
                "wide_12288_bf16",
                lambda s: _make_inputs(32, 12288, torch.bfloat16, s, eps=1e-5),
                custom_check=_make_ln_checker(2e-2, 2e-2),
            ),
            CorrectnessCase(
                "non_contiguous_all",
                lambda s: _make_inputs(64, 513, torch.float16, s, eps=1e-5, non_contig=True),
                custom_check=_make_ln_checker(1e-2, 1e-2),
            ),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "2048x4096_bf16",
                lambda s: _make_inputs(2048, 4096, torch.bfloat16, s, eps=1e-5),
                bytes_transferred=(4 * 2048 * 4096 + 2 * 4096) * 2,
                flops=2048 * 4096 * 9,
            ),
            BenchmarkCase(
                "4096x8192_bf16",
                lambda s: _make_inputs(4096, 8192, torch.bfloat16, s, eps=1e-5),
                bytes_transferred=(4 * 4096 * 8192 + 2 * 8192) * 2,
                flops=4096 * 8192 * 9,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
