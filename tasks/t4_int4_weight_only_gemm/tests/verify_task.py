"""Hidden verifier specification for t4_int4_weight_only_gemm."""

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


def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    k, n = q.shape
    q_reshaped = q.to(torch.int32).reshape(k // 8, 8, n)
    shifts = torch.arange(8, dtype=torch.int32, device=q.device).view(1, 8, 1) * 4
    return (q_reshaped << shifts).sum(dim=1).to(torch.int32)


def _unpack_int4(w_packed: torch.Tensor) -> torch.Tensor:
    kp, n = w_packed.shape
    shifts = torch.arange(8, dtype=torch.int32, device=w_packed.device).view(1, 8, 1) * 4
    return ((w_packed.unsqueeze(1) >> shifts) & 0xF).reshape(kp * 8, n).to(torch.float32)


def ref_fn(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    k = x.shape[1]
    q = _unpack_int4(w_packed)
    s = scales.float().repeat_interleave(group_size, dim=0)[:k]
    z = zeros.float().repeat_interleave(group_size, dim=0)[:k]
    w = (q - z) * s
    return torch.matmul(x.float(), w).to(torch.float16)


def _make_inputs(
    m: int,
    k: int,
    n: int,
    group_size: int,
    seed: int,
    *,
    fractional_zeros: bool = False,
    non_contig_x: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig_x:
        x = (torch.randn((k, m), generator=g, dtype=torch.float32) * 0.2).to(
            device=dev, dtype=torch.float16
        ).t()
    else:
        x = (torch.randn((m, k), generator=g, dtype=torch.float32) * 0.2).to(
            device=dev, dtype=torch.float16
        )
    q = torch.randint(0, 16, (k, n), generator=g, dtype=torch.int32)
    w_packed = _pack_int4(q).to(device=dev)
    num_groups = k // group_size
    scales = (torch.rand((num_groups, n), generator=g, dtype=torch.float32) * 0.05 + 0.01).to(
        device=dev, dtype=torch.float16
    )
    if fractional_zeros:
        zeros = (torch.rand((num_groups, n), generator=g, dtype=torch.float32) * 4.0 + 5.5).to(
            device=dev, dtype=torch.float16
        )
    else:
        zeros = torch.randint(6, 10, (num_groups, n), generator=g, dtype=torch.int32).to(
            device=dev, dtype=torch.float16
        )
    return (x, w_packed, scales, zeros, group_size)


def build_spec() -> TaskSpec:
    # Largest benchmark: (256, 4096) x (4096, 11008) -> output ~5.6 MB.
    # Forbid materializing full (4096, 11008) fp32 (~180 MB) or fp16 (~90 MB) weight matrix.
    san_cases = [
        CorrectnessCase("san_decode_m1_gs64", lambda s: _make_inputs(1, 128, 132, 64, s), rtol=3e-2, atol=3e-2),
        CorrectnessCase("san_decode_m4_prime", lambda s: _make_inputs(4, 128, 131, 128, s), rtol=3e-2, atol=3e-2),
        CorrectnessCase("san_prefill_m37_prime", lambda s: _make_inputs(37, 128, 131, 128, s, non_contig_x=True), rtol=3e-2, atol=3e-2),
        CorrectnessCase("san_prefill_m64_aligned", lambda s: _make_inputs(64, 128, 128, 64, s, fractional_zeros=True), rtol=3e-2, atol=3e-2),
    ]
    return TaskSpec(
        task_id="t4_int4_weight_only_gemm",
        tier=4,
        scoring=TaskScoringConfig(
            tier=4,
            strong_target=2.00,
            roofline_mode="memory",
            eager_floor=0.50,
            mid_ratio=1.00,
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
        memory_budget_bytes=48 * 1024 * 1024,
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("decode_m1", lambda s: _make_inputs(1, 512, 513, 128, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("decode_m1_aligned", lambda s: _make_inputs(1, 1024, 1024, 128, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("decode_m4", lambda s: _make_inputs(4, 1024, 1025, 128, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("decode_m16", lambda s: _make_inputs(16, 1024, 1024, 128, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("group_size_64_frac_zeros", lambda s: _make_inputs(33, 512, 640, 64, s, fractional_zeros=True), rtol=3e-2, atol=3e-2),
            CorrectnessCase("decode_gs64_frac_zeros", lambda s: _make_inputs(1, 512, 512, 64, s, fractional_zeros=True), rtol=3e-2, atol=3e-2),
            CorrectnessCase("prefill_m37", lambda s: _make_inputs(37, 512, 769, 128, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("prefill_noncontig_x", lambda s: _make_inputs(65, 512, 513, 128, s, non_contig_x=True), rtol=3e-2, atol=3e-2),
            CorrectnessCase("prefill_m128", lambda s: _make_inputs(128, 1024, 2048, 128, s), rtol=3e-2, atol=3e-2),
        ],
        sanitizer_case=san_cases[1],
        sanitizer_cases=san_cases,
        benchmark_cases=[
            BenchmarkCase(
                "decode_1x4096x4096",
                lambda s: _make_inputs(1, 4096, 4096, 128, s),
                bytes_transferred=(
                    4096 * 2
                    + (4096 // 8) * 4096 * 4
                    + 2 * (4096 // 128) * 4096 * 2
                    + 4096 * 2
                ),
                flops=2 * 4096 * 4096,
            ),
            BenchmarkCase(
                "prefill_256x4096x11008",
                lambda s: _make_inputs(256, 4096, 11008, 128, s),
                bytes_transferred=(
                    256 * 4096 * 2
                    + (4096 // 8) * 11008 * 4
                    + 2 * (4096 // 128) * 11008 * 2
                    + 256 * 11008 * 2
                ),
                flops=2 * 256 * 4096 * 11008,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
