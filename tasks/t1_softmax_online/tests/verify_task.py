"""Hidden verifier specification for t1_softmax_online."""

from __future__ import annotations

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
    run_sanitizer_probe,
    run_verification,
)


def ref_fn(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x.float(), dim=-1).to(x.dtype)


def _make_inputs(m: int, n: int, dtype, seed: int, scale: float = 1.0, non_contig: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig:
        x = (torch.randn((m, n * 2), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)[:, ::2]
    else:
        x = (torch.randn((m, n), generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)
    return (x,)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t1_softmax_online",
        tier=1,
        scoring=TaskScoringConfig(tier=1, strong_target=1.15, roofline_mode="memory"),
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
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("singleton_n1", lambda s: _make_inputs(32, 1, torch.float16, s), rtol=1e-2, atol=1e-2),
            CorrectnessCase("prime_31_extreme", lambda s: _make_inputs(64, 31, torch.float32, s, scale=5000.0), rtol=1e-5, atol=1e-5),
            CorrectnessCase("non_pow2_1023", lambda s: _make_inputs(128, 1023, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("wide_32000", lambda s: _make_inputs(32, 32000, torch.float16, s), rtol=1e-2, atol=1e-3),
            CorrectnessCase("ultra_wide_65536", lambda s: _make_inputs(16, 65536, torch.bfloat16, s), rtol=2e-2, atol=1e-3),
            CorrectnessCase("non_contiguous", lambda s: _make_inputs(64, 777, torch.float16, s, non_contig=True), rtol=1e-2, atol=1e-2),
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
                bytes_transferred=2 * 256 * 65536 * 2,
                flops=256 * 65536 * 5,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
