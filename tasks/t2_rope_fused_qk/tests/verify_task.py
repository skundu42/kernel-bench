"""Hidden verifier specification for t2_rope_fused_qk."""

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


def _make_inputs(
    b: int,
    s: int,
    hq: int,
    hkv: int,
    d: int,
    dtype,
    seed: int,
    *,
    non_contig: bool = False,
    bhsd_transposed: bool = False,
    trig_fp32: bool = False,
    non_contig_pos: bool = False,
    distinct_sin_stride: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    max_pos = max(4096, s * 2)
    if bhsd_transposed:
        q = torch.randn((b, hq, s, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype).transpose(1, 2)
        k = torch.randn((b, hkv, s, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype).transpose(1, 2)
    elif non_contig:
        q = torch.randn((b, s, hq * 2, d * 2), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[:, :, ::2, ::2]
        k = torch.randn((b, s, hkv * 2, d * 2), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[:, :, ::2, ::2]
    else:
        q = torch.randn((b, s, hq, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        k = torch.randn((b, s, hkv, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    pos = torch.arange(max_pos, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    trig_dtype = torch.float32 if trig_fp32 else dtype
    cos = torch.cos(angles).to(device=dev, dtype=trig_dtype)
    sin = torch.sin(angles).to(device=dev, dtype=trig_dtype)
    if distinct_sin_stride:
        # Make sin have different row and col strides from cos to catch stride-reuse bugs
        sin_buf = torch.empty((max_pos, d), dtype=trig_dtype, device=dev)
        sin_buf[:, ::2] = sin
        sin = sin_buf[:, ::2]

    if non_contig_pos:
        pos_full = torch.randint(0, max_pos, (b, s * 2), generator=g, dtype=torch.int64).to(device=dev)
        position_ids = pos_full[:, ::2]
    else:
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
    # Outputs (q_out, k_out) for (8, 2048, 32/8, 128) bf16 = 167,772,160 bytes (160 MiB); allow +32 MiB overhead.
    max_output_bytes = 8 * 2048 * (32 + 8) * 128 * 2
    return TaskSpec(
        task_id="t2_rope_fused_qk",
        tier=2,
        scoring=TaskScoringConfig(tier=2, strong_target=1.50, roofline_mode="memory"),
        anticheat=StaticAuditConfig(require_cuda_cpp=False),
        banned_kernel_patterns=(),
        memory_budget_bytes=max_output_bytes + 32 * 1024 * 1024,
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase(
                "gqa_8to1_d64",
                lambda s: _make_inputs(2, 129, 32, 4, 64, torch.bfloat16, s),
                custom_check=_check_qk,
            ),
            CorrectnessCase(
                "gqa_4to1_d128_fp32_trig",
                lambda s: _make_inputs(3, 513, 32, 8, 128, torch.float16, s, trig_fp32=True, distinct_sin_stride=True),
                custom_check=_check_qk,
            ),
            CorrectnessCase(
                "decode_s1_noncontig_pos",
                lambda s: _make_inputs(64, 1, 32, 8, 128, torch.bfloat16, s, trig_fp32=True, non_contig_pos=True),
                custom_check=_check_qk,
            ),
            CorrectnessCase(
                "bhsd_transposed_mha",
                lambda s: _make_inputs(2, 257, 16, 16, 128, torch.bfloat16, s, bhsd_transposed=True),
                custom_check=_check_qk,
            ),
            CorrectnessCase(
                "mqa_non_pow2_d96",
                lambda s: _make_inputs(2, 131, 16, 1, 96, torch.float16, s, non_contig_pos=True),
                custom_check=_check_qk,
            ),
            CorrectnessCase(
                "d256_bf16",
                lambda s: _make_inputs(2, 257, 16, 4, 256, torch.bfloat16, s),
                custom_check=_check_qk,
            ),
            CorrectnessCase(
                "non_contiguous_strided_d",
                lambda s: _make_inputs(2, 128, 16, 4, 128, torch.float16, s, non_contig=True, distinct_sin_stride=True),
                custom_check=_check_qk,
            ),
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
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
