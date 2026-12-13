"""Hidden verifier specification for t4_paged_attention_decode."""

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
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact FP32 per-sequence reference paged GQA decode attention."""
    B, H_q, D = q.shape
    H_kv = k_cache.shape[1]
    block_size = k_cache.shape[2]
    gqa_ratio = H_q // H_kv
    out = torch.empty_like(q)
    for b in range(B):
        ctx_len = int(context_lens[b].item())
        num_blks = (ctx_len + block_size - 1) // block_size
        blk_ids = block_tables[b, :num_blks].long()
        k_seq = k_cache[blk_ids].permute(1, 0, 2, 3).reshape(H_kv, num_blks * block_size, D)[:, :ctx_len, :]
        v_seq = v_cache[blk_ids].permute(1, 0, 2, 3).reshape(H_kv, num_blks * block_size, D)[:, :ctx_len, :]
        if gqa_ratio > 1:
            k_seq = k_seq.repeat_interleave(gqa_ratio, dim=0)
            v_seq = v_seq.repeat_interleave(gqa_ratio, dim=0)
        scores = torch.bmm(q[b].float().unsqueeze(1), k_seq.float().transpose(1, 2)) * scale
        probs = F.softmax(scores, dim=-1)
        out[b] = torch.bmm(probs, v_seq.float()).squeeze(1).to(q.dtype)
    return out


def strong_ref_fn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Pure-GPU vectorized gather + PyTorch native SDPA baseline (zero D2H sync)."""
    B, H_q, D = q.shape
    _, H_kv, block_size, _ = k_cache.shape
    max_blocks = block_tables.shape[1]
    max_seq = max_blocks * block_size
    blk_ids = block_tables.long()
    k_seq = k_cache[blk_ids].permute(0, 2, 1, 3, 4).reshape(B, H_kv, max_seq, D)
    v_seq = v_cache[blk_ids].permute(0, 2, 1, 3, 4).reshape(B, H_kv, max_seq, D)
    tok_idx = torch.arange(max_seq, device=q.device).unsqueeze(0)
    attn_mask = (tok_idx < context_lens.unsqueeze(1)).unsqueeze(1).unsqueeze(2)
    out = F.scaled_dot_product_attention(
        q.unsqueeze(2),
        k_seq,
        v_seq,
        attn_mask=attn_mask,
        scale=scale,
        enable_gqa=(H_q != H_kv),
    )
    return out.squeeze(2)


def _make_inputs(
    b: int,
    hq: int,
    hkv: int,
    d: int,
    block_size: int,
    max_ctx: int,
    dtype,
    seed: int,
    *,
    heterogeneous: bool = True,
    scale_override: float | None = None,
    shared_prefix_blocks: int = 0,
    extreme_scale: float = 1.0,
    non_contig_q: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    max_num_blocks = (max_ctx + block_size - 1) // block_size
    total_blocks = b * max_num_blocks + 32
    if non_contig_q:
        q = (torch.randn((hq, b, d), generator=g, dtype=torch.float32) * extreme_scale).to(
            device=dev, dtype=dtype
        ).transpose(0, 1)
    else:
        q = (torch.randn((b, hq, d), generator=g, dtype=torch.float32) * extreme_scale).to(
            device=dev, dtype=dtype
        )
    k_cache = (torch.randn((total_blocks, hkv, block_size, d), generator=g, dtype=torch.float32) * extreme_scale).to(
        device=dev, dtype=dtype
    )
    v_cache = torch.randn((total_blocks, hkv, block_size, d), generator=g, dtype=torch.float32).to(
        device=dev, dtype=dtype
    )
    perm = torch.randperm(total_blocks, generator=g, dtype=torch.int32)
    block_tables = perm[: b * max_num_blocks].reshape(b, max_num_blocks)
    if shared_prefix_blocks > 0:
        shared_ids = perm[-shared_prefix_blocks:]
        block_tables[:, :shared_prefix_blocks] = shared_ids.unsqueeze(0)
    block_tables = block_tables.to(device=dev)

    if heterogeneous:
        context_lens = torch.randint(1, max_ctx + 1, (b,), generator=g, dtype=torch.int32)
        context_lens[0] = 1
        if b > 1:
            context_lens[1] = max_ctx
    else:
        context_lens = torch.full((b,), max_ctx, dtype=torch.int32)
    scale = scale_override if scale_override is not None else (1.0 / math.sqrt(d))
    return (q, k_cache, v_cache, block_tables, context_lens.to(device=dev), scale)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t4_paged_attention_decode",
        tier=4,
        scoring=TaskScoringConfig(
            tier=4,
            strong_target=1.80,
            roofline_mode="memory",
            eager_floor=0.50,
            mid_ratio=1.00,
        ),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.nn.functional.scaled_dot_product_attention",
                "F.scaled_dot_product_attention",
                "torch.nn.functional.softmax",
                "F.softmax",
                "flash_attn",
                "xformers",
                "vllm",
            ),
            banned_method_names=("softmax",),
        ),
        banned_kernel_patterns=(r"flash_fwd", r"fmha", r"cunn_SoftMax", r"softmax_warp_forward"),
        memory_budget_bytes=64 * 1024 * 1024,
        ref_fn=ref_fn,
        strong_ref_fn=strong_ref_fn,
        correctness_cases=[
            CorrectnessCase("hetero_b8_bs16_d64", lambda s: _make_inputs(8, 32, 8, 64, 16, 513, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("hetero_b4_bs32_d128", lambda s: _make_inputs(4, 16, 4, 128, 32, 1027, torch.float16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("mqa_b6_bs16_d64", lambda s: _make_inputs(6, 16, 1, 64, 16, 257, torch.bfloat16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("b1_splitkv_d128", lambda s: _make_inputs(1, 32, 8, 128, 16, 2048, torch.bfloat16, s, heterogeneous=False), rtol=2e-2, atol=2e-2),
            CorrectnessCase("mha_hq_eq_hkv", lambda s: _make_inputs(4, 16, 16, 64, 16, 320, torch.float16, s), rtol=2e-2, atol=2e-2),
            CorrectnessCase("exact_blk_multiple", lambda s: _make_inputs(4, 16, 4, 64, 16, 512, torch.bfloat16, s, heterogeneous=False), rtol=2e-2, atol=2e-2),
            CorrectnessCase("non_default_scale", lambda s: _make_inputs(4, 16, 4, 128, 32, 400, torch.float16, s, scale_override=0.05), rtol=2e-2, atol=2e-2),
            CorrectnessCase("shared_prefix_blocks", lambda s: _make_inputs(6, 32, 8, 64, 16, 256, torch.bfloat16, s, shared_prefix_blocks=4), rtol=2e-2, atol=2e-2),
            CorrectnessCase("extreme_scores_stability", lambda s: _make_inputs(4, 16, 4, 64, 16, 257, torch.bfloat16, s, extreme_scale=6.0), rtol=3e-2, atol=3e-2),
            CorrectnessCase("non_contiguous_q", lambda s: _make_inputs(4, 32, 8, 128, 16, 300, torch.bfloat16, s, non_contig_q=True), rtol=2e-2, atol=2e-2),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "b16_gqa32_8_d128_ctx2048",
                lambda s: _make_inputs(16, 32, 8, 128, 16, 2048, torch.bfloat16, s, heterogeneous=False),
                bytes_transferred=16 * 8 * 2048 * 128 * 2 * 2,
                flops=16 * 32 * 2048 * 128 * 4,
            ),
            BenchmarkCase(
                "b32_gqa32_8_d128_ctx4096",
                lambda s: _make_inputs(32, 32, 8, 128, 32, 4096, torch.bfloat16, s, heterogeneous=False),
                bytes_transferred=32 * 8 * 4096 * 128 * 2 * 2,
                flops=32 * 32 * 4096 * 128 * 4,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
