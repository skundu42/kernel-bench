"""Hidden verifier specification for t2_rope_fused_qk."""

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


def ref_fn(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor):
    half = q.shape[-1] // 2
    c = cos[position_ids].unsqueeze(2).float()
    s = sin[position_ids].unsqueeze(2).float()
    qf = q.float()
    q1, q2 = qf[..., :half], qf[..., half:]
    q_out = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1).to(q.dtype)
    kf = k.float()
    k1, k2 = kf[..., :half], kf[..., half:]
    k_out = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1).to(k.dtype)
    return q_out, k_out


def _make_inputs(b: int, s: int, hq: int, hkv: int, d: int, dtype, seed: int, non_contig: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    max_pos = max(4096, s * 2)
    if non_contig:
        q = torch.randn((b, s, hq * 2, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[:, :, ::2, :]
        k = torch.randn((b, s, hkv * 2, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[:, :, ::2, :]
    else:
        q = torch.randn((b, s, hq, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        k = torch.randn((b, s, hkv, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    pos = torch.arange(max_pos, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    cos = torch.cos(angles).to(device=dev, dtype=dtype)
    sin = torch.sin(angles).to(device=dev, dtype=dtype)
    position_ids = torch.randint(0, max_pos, (b, s), generator=g, dtype=torch.int64).to(device=dev)
    return (q, k, cos, sin, position_ids)


def _check_qk(out, ref):
    if not isinstance(out, tuple) or len(out) != 2:
        return False, "Expected tuple (q_out, k_out)"
    ok_q, msg_q = default_tensor_check(out[0], ref[0], rtol=2e-2, atol=2e-2)
    if not ok_q:
        return False, f"q_out: {msg_q}"
    ok_k, msg_k = default_tensor_check(out[1], ref[1], rtol=2e-2, atol=2e-2)
    if not ok_k:
        return False, f"k_out: {msg_k}"
    return True, "ok"


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t2_rope_fused_qk",
        tier=2,
        scoring=TaskScoringConfig(tier=2, strong_target=1.50, roofline_mode="memory"),
        anticheat=StaticAuditConfig(require_cuda_cpp=False),
        banned_kernel_patterns=(),
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("gqa_8to1_d64", lambda s: _make_inputs(2, 129, 32, 4, 64, torch.bfloat16, s), custom_check=_check_qk),
            CorrectnessCase("gqa_4to1_d128", lambda s: _make_inputs(3, 513, 32, 8, 128, torch.float16, s), custom_check=_check_qk),
            CorrectnessCase("d256_bf16", lambda s: _make_inputs(2, 257, 16, 4, 256, torch.bfloat16, s), custom_check=_check_qk),
            CorrectnessCase("non_contiguous", lambda s: _make_inputs(2, 128, 16, 4, 128, torch.float16, s, non_contig=True), custom_check=_check_qk),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "4x1024_gqa_32_8_128",
                lambda s: _make_inputs(4, 1024, 32, 8, 128, torch.bfloat16, s),
                bytes_transferred=(2 * 4 * 1024 * (32 + 8) * 128 + 2 * 4 * 1024 * 64) * 2,
                flops=4 * 1024 * (32 + 8) * 128 * 3,
            ),
            BenchmarkCase(
                "8x2048_gqa_32_8_128",
                lambda s: _make_inputs(8, 2048, 32, 8, 128, torch.bfloat16, s),
                bytes_transferred=(2 * 8 * 2048 * (32 + 8) * 128 + 2 * 8 * 2048 * 64) * 2,
                flops=8 * 2048 * (32 + 8) * 128 * 3,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
