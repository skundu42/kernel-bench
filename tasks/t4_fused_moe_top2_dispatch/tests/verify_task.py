"""Hidden verifier specification for t4_fused_moe_top2_dispatch."""

from __future__ import annotations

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
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32-accumulated reference MoE Top-2 routing + SwiGLU FFN."""
    T, D = x.shape
    E, two_h, _ = w1.shape
    H = two_h // 2
    topk_vals, topk_idx = torch.topk(router_logits.float(), k=2, dim=-1)
    weights = F.softmax(topk_vals, dim=-1)
    xf = x.float()
    w1f = w1.float()
    w2f = w2.float()
    out = torch.zeros((T, D), dtype=torch.float32, device=x.device)
    for e in range(E):
        for slot in range(2):
            mask = topk_idx[:, slot] == e
            if not mask.any():
                continue
            xe = xf[mask]
            gate = xe @ w1f[e, :H, :].t()
            up = xe @ w1f[e, H:, :].t()
            ye = (F.silu(gate) * up) @ w2f[e].t()
            out[mask] += ye * weights[mask, slot].unsqueeze(-1)
    return out.to(x.dtype)


def strong_ref_fn(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Native-dtype BF16/FP16 Tensor Core PyTorch baseline (fused gate+up projection)."""
    T, D = x.shape
    E, two_h, _ = w1.shape
    H = two_h // 2
    topk_vals, topk_idx = torch.topk(router_logits.float(), k=2, dim=-1)
    weights = F.softmax(topk_vals, dim=-1).to(x.dtype)
    out = torch.zeros((T, D), dtype=x.dtype, device=x.device)
    flat_tok = torch.arange(T, device=x.device).repeat_interleave(2)
    flat_exp = topk_idx.reshape(-1)
    flat_w = weights.reshape(-1)
    for e in range(E):
        idx = (flat_exp == e).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        toks = flat_tok[idx]
        xe = x.index_select(0, toks)
        proj = F.linear(xe, w1[e])
        gate, up = proj.split(H, dim=-1)
        ye = F.linear(F.silu(gate) * up, w2[e])
        out.index_add_(0, toks, ye * flat_w[idx].unsqueeze(-1))
    return out


def _make_inputs(
    t: int,
    d: int,
    h: int,
    e: int,
    dtype,
    seed: int,
    *,
    skewed: bool = False,
    logits_match_x_dtype: bool = False,
    non_contig: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale_d = (1.0 / max(1, d)) ** 0.5
    scale_h = (1.0 / max(1, h)) ** 0.5
    if non_contig:
        x = torch.randn((d, t), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype).t()
    else:
        x = torch.randn((t, d), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    logits_dtype = dtype if logits_match_x_dtype else torch.float32
    if non_contig:
        router_logits = torch.randn((e, t), generator=g, dtype=torch.float32).to(
            device=dev, dtype=logits_dtype
        ).t()
    else:
        router_logits = torch.randn((t, e), generator=g, dtype=torch.float32).to(
            device=dev, dtype=logits_dtype
        )
    if skewed:
        router_logits = router_logits.clone()
        router_logits[:, 0] += 8.0
        router_logits[:, 1] += 6.0
    w1 = (torch.randn((e, 2 * h, d), generator=g, dtype=torch.float32) * scale_d).to(device=dev, dtype=dtype)
    w2 = (torch.randn((e, d, h), generator=g, dtype=torch.float32) * scale_h).to(device=dev, dtype=dtype)
    return (x, router_logits, w1, w2)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t4_fused_moe_top2_dispatch",
        tier=4,
        scoring=TaskScoringConfig(
            tier=4,
            strong_target=1.60,
            roofline_mode="compute",
            eager_floor=0.50,
            mid_ratio=1.00,
        ),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            ban_matmul_operator=True,
            banned_python_calls=(
                "torch.matmul",
                "torch.mm",
                "torch.bmm",
                "torch.addmm",
                "torch.baddbmm",
                "torch.nn.Linear",
                "torch.nn.functional.linear",
                "F.linear",
                "torch.einsum",
            ),
            banned_method_names=("matmul", "mm", "bmm", "addmm", "baddbmm", "__matmul__"),
            min_custom_kernel_ratio=0.80,
        ),
        banned_kernel_patterns=(
            r"cublas",
            r"nvjet",
            r"cutlass",
            r"sm80_xmma",
            r"sm89_xmma",
            r"sm90_xmma",
            r"ampere_fp16",
            r"ampere_bf16",
            r"turing_fp16",
            r"gemv2[NT]_kernel",
            r"gemmk1_kernel",
        ),
        # Largest benchmark T=2048, D=1024, H=2048, E=16: optimal workspace ~29 MiB; forbid FP32 weight casts (>384 MiB).
        memory_budget_bytes=96 * 1024 * 1024,
        ref_fn=ref_fn,
        strong_ref_fn=strong_ref_fn,
        correctness_cases=[
            CorrectnessCase("singleton_t1", lambda s: _make_inputs(1, 256, 512, 8, torch.bfloat16, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("skewed_t33", lambda s: _make_inputs(33, 512, 1024, 8, torch.float16, s, skewed=True), rtol=3e-2, atol=3e-2),
            CorrectnessCase("balanced_t128_e16", lambda s: _make_inputs(128, 512, 1024, 16, torch.bfloat16, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("logits_bf16_match_x", lambda s: _make_inputs(64, 512, 1024, 8, torch.bfloat16, s, logits_match_x_dtype=True), rtol=3e-2, atol=3e-2),
            CorrectnessCase("logits_fp16_match_x", lambda s: _make_inputs(48, 256, 512, 8, torch.float16, s, logits_match_x_dtype=True), rtol=3e-2, atol=3e-2),
            CorrectnessCase("nonpow2_d384_h768", lambda s: _make_inputs(67, 384, 768, 8, torch.bfloat16, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("edge_e2", lambda s: _make_inputs(65, 256, 512, 2, torch.float16, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("sparse_e64", lambda s: _make_inputs(64, 256, 512, 64, torch.bfloat16, s), rtol=3e-2, atol=3e-2),
            CorrectnessCase("non_contiguous_inputs", lambda s: _make_inputs(71, 512, 1024, 8, torch.bfloat16, s, non_contig=True), rtol=3e-2, atol=3e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "t512_d1024_h2048_e8",
                lambda s: _make_inputs(512, 1024, 2048, 8, torch.bfloat16, s),
                bytes_transferred=(512 * 1024 * 2 + 8 * (2 * 2048 * 1024 + 1024 * 2048)) * 2,
                flops=2 * 512 * 2 * (3 * 1024 * 2048),
            ),
            BenchmarkCase(
                "t2048_d1024_h2048_e16",
                lambda s: _make_inputs(2048, 1024, 2048, 16, torch.bfloat16, s),
                bytes_transferred=(2048 * 1024 * 2 + 16 * (2 * 2048 * 1024 + 1024 * 2048)) * 2,
                flops=2 * 2048 * 2 * (3 * 1024 * 2048),
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
