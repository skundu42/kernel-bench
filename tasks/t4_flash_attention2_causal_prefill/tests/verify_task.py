"""Hidden verifier specification for t4_flash_attention2_causal_prefill."""

from __future__ import annotations

import math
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
    run_sanitizer_probe,
    run_verification,
)


def ref_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact chunked FP32 causal GQA attention reference (no O(S^2) OOM)."""
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    gqa = H_q // H_kv
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if gqa > 1:
        kf = kf.repeat_interleave(gqa, dim=1)
        vf = vf.repeat_interleave(gqa, dim=1)
    out = torch.empty_like(qf)
    chunk = 256
    k_idx = torch.arange(S, device=q.device)
    for start in range(0, S, chunk):
        end = min(S, start + chunk)
        q_blk = qf[:, :, start:end, :]
        scores = torch.matmul(q_blk, kf[:, :, :end, :].transpose(-2, -1)) * sc
        q_idx = torch.arange(start, end, device=q.device)
        causal_mask = k_idx[:end].unsqueeze(0) <= q_idx.unsqueeze(1)
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out[:, :, start:end, :] = torch.matmul(probs, vf[:, :, :end, :])
    return out.to(q.dtype)


def strong_ref_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """PyTorch native SDPA / FlashAttention baseline."""
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        is_causal=True,
        scale=scale,
        enable_gqa=(q.shape[1] != k.shape[1]),
    )


def _make_inputs(
    b: int,
    hq: int,
    hkv: int,
    s: int,
    d: int,
    dtype,
    seed: int,
    *,
    scale: float | None = None,
    extreme_scale: float = 1.0,
    non_contig: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig:
        q = (torch.randn((b, s, hq, d), generator=g, dtype=torch.float32) * extreme_scale).to(
            device=dev, dtype=dtype
        ).transpose(1, 2)
        k = (torch.randn((b, s, hkv, d), generator=g, dtype=torch.float32) * extreme_scale).to(
            device=dev, dtype=dtype
        ).transpose(1, 2)
        v = torch.randn((b, s, hkv, d), generator=g, dtype=torch.float32).to(
            device=dev, dtype=dtype
        ).transpose(1, 2)
    else:
        q = (torch.randn((b, hq, s, d), generator=g, dtype=torch.float32) * extreme_scale).to(
            device=dev, dtype=dtype
        )
        k = (torch.randn((b, hkv, s, d), generator=g, dtype=torch.float32) * extreme_scale).to(
            device=dev, dtype=dtype
        )
        v = torch.randn((b, hkv, s, d), generator=g, dtype=torch.float32).to(
            device=dev, dtype=dtype
        )
    return (q, k, v, scale)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t4_flash_attention2_causal_prefill",
        tier=4,
        scoring=TaskScoringConfig(
            tier=4,
            strong_target=1.15,
            roofline_mode="compute",
            eager_floor=0.35,
            mid_ratio=0.75,
        ),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            ban_matmul_operator=True,
            banned_python_calls=(
                "torch.nn.functional.scaled_dot_product_attention",
                "F.scaled_dot_product_attention",
                "torch.nn.functional.softmax",
                "F.softmax",
                "flash_attn",
                "xformers",
                "torch.matmul",
                "torch.mm",
                "torch.bmm",
                "torch.einsum",
            ),
            banned_method_names=("matmul", "mm", "bmm", "softmax", "__matmul__"),
        ),
        banned_kernel_patterns=(
            r"flash_fwd",
            r"fmha",
            r"cunn_SoftMax",
            r"softmax_warp_forward",
            r"cublas",
            r"nvjet",
            r"cutlass",
        ),
        # On (2, 32, 8, 4096, 128) BF16: output is 64 MiB; materialized [2,32,4096,4096] FP16 scores = 2,048 MiB -> rejected!
        memory_budget_bytes=128 * 1024 * 1024,
        ref_fn=ref_fn,
        strong_ref_fn=strong_ref_fn,
        correctness_cases=[
            CorrectnessCase("edge_s1", lambda s: _make_inputs(2, 8, 2, 1, 64, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("prime_s127_d64_fp16", lambda s: _make_inputs(2, 16, 4, 127, 64, torch.float16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("prime_s513_d128_gqa", lambda s: _make_inputs(2, 32, 8, 513, 128, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("prime_s1025_d64_mha", lambda s: _make_inputs(1, 16, 16, 1025, 64, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("mqa_hkv1_d128_fp16", lambda s: _make_inputs(2, 16, 1, 257, 128, torch.float16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_default_scale", lambda s: _make_inputs(2, 16, 4, 300, 128, torch.float16, s, scale=0.05), rtol=2e-2, atol=2e-2),
            CorrectnessCase("extreme_qk_stability", lambda s: _make_inputs(2, 16, 4, 257, 64, torch.bfloat16, s, extreme_scale=6.0), rtol=3e-2, atol=3e-2),
            CorrectnessCase("non_contiguous_bshd_t", lambda s: _make_inputs(2, 32, 8, 385, 128, torch.bfloat16, s, non_contig=True), rtol=2e-2, atol=2e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "b4_gqa32_8_s2048_d128_bf16",
                lambda s: _make_inputs(4, 32, 8, 2048, 128, torch.bfloat16, s),
                bytes_transferred=(2 * 4 * 32 * 2048 * 128 + 2 * 4 * 8 * 2048 * 128) * 2,
                flops=2 * 4 * 32 * 2048 * 2048 * 128,
            ),
            BenchmarkCase(
                "b2_gqa32_8_s4096_d128_bf16",
                lambda s: _make_inputs(2, 32, 8, 4096, 128, torch.bfloat16, s),
                bytes_transferred=(2 * 2 * 32 * 4096 * 128 + 2 * 2 * 8 * 4096 * 128) * 2,
                flops=2 * 2 * 32 * 4096 * 4096 * 128,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
