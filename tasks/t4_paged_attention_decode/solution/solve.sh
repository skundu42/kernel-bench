#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _paged_attn_gqa_single_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    context_lens_ptr,
    out_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_btb, stride_btm,
    stride_ob, stride_oh, stride_od,
    scale_log2e,
    GQA_GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    hq_base = hkv * GQA_GROUP_SIZE

    ctx_len = tl.load(context_lens_ptr + b)
    g_idx = tl.arange(0, BLOCK_G)
    g_mask = g_idx < GQA_GROUP_SIZE
    d_idx = tl.arange(0, BLOCK_D)
    d_mask = d_idx < D

    q_tile = tl.load(
        q_ptr + b * stride_qb + (hq_base + g_idx[:, None]) * stride_qh + d_idx[None, :] * stride_qd,
        mask=g_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    num_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
    t_idx = tl.arange(0, BLOCK_SIZE)

    for blk_idx in range(0, num_blocks):
        phys_blk = tl.load(block_tables_ptr + b * stride_btb + blk_idx * stride_btm)
        tok_global = blk_idx * BLOCK_SIZE + t_idx
        tok_mask = tok_global < ctx_len
        kv_mask = tok_mask[:, None] & d_mask[None, :]

        k_tile = tl.load(
            k_cache_ptr + phys_blk * stride_kb + hkv * stride_kh + t_idx[:, None] * stride_kt + d_idx[None, :] * stride_kd,
            mask=kv_mask,
            other=0.0,
        )
        v_tile = tl.load(
            v_cache_ptr + phys_blk * stride_vb + hkv * stride_vh + t_idx[:, None] * stride_vt + d_idx[None, :] * stride_vd,
            mask=kv_mask,
            other=0.0,
        )

        # Tensor Core QK^T: [BLOCK_G, BLOCK_D] x [BLOCK_D, BLOCK_SIZE] -> [BLOCK_G, BLOCK_SIZE]
        scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * scale_log2e
        scores = tl.where(tok_mask[None, :], scores, -float("inf"))

        m_blk = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(tok_mask[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
        m_i = m_new

    out_tile = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    tl.store(
        out_ptr + b * stride_ob + (hq_base + g_idx[:, None]) * stride_oh + d_idx[None, :] * stride_od,
        out_tile.to(out_ptr.dtype.element_ty),
        mask=g_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def _paged_attn_gqa_splitkv_stage1(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    context_lens_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_btb, stride_btm,
    stride_mb, stride_mh, stride_ms, stride_md,
    stride_lb, stride_lh, stride_ls,
    scale_log2e,
    NUM_SPLITS: tl.constexpr,
    GQA_GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    split_id = tl.program_id(2)
    hq_base = hkv * GQA_GROUP_SIZE

    ctx_len = tl.load(context_lens_ptr + b)
    num_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
    blks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    blk_start = split_id * blks_per_split
    blk_end = tl.minimum(num_blocks, blk_start + blks_per_split)

    g_idx = tl.arange(0, BLOCK_G)
    g_mask = g_idx < GQA_GROUP_SIZE
    d_idx = tl.arange(0, BLOCK_D)
    d_mask = d_idx < D

    if blk_start >= blk_end:
        tl.store(
            mid_lse_ptr + b * stride_lb + (hq_base + g_idx) * stride_lh + split_id * stride_ls,
            tl.full([BLOCK_G], -float("inf"), dtype=tl.float32),
            mask=g_mask,
        )
        tl.store(
            mid_out_ptr + b * stride_mb + (hq_base + g_idx[:, None]) * stride_mh + split_id * stride_ms + d_idx[None, :] * stride_md,
            tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32),
            mask=g_mask[:, None] & d_mask[None, :],
        )
        return

    q_tile = tl.load(
        q_ptr + b * stride_qb + (hq_base + g_idx[:, None]) * stride_qh + d_idx[None, :] * stride_qd,
        mask=g_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)
    t_idx = tl.arange(0, BLOCK_SIZE)

    for blk_idx in range(blk_start, blk_end):
        phys_blk = tl.load(block_tables_ptr + b * stride_btb + blk_idx * stride_btm)
        tok_global = blk_idx * BLOCK_SIZE + t_idx
        tok_mask = tok_global < ctx_len
        kv_mask = tok_mask[:, None] & d_mask[None, :]

        k_tile = tl.load(
            k_cache_ptr + phys_blk * stride_kb + hkv * stride_kh + t_idx[:, None] * stride_kt + d_idx[None, :] * stride_kd,
            mask=kv_mask,
            other=0.0,
        )
        v_tile = tl.load(
            v_cache_ptr + phys_blk * stride_vb + hkv * stride_vh + t_idx[:, None] * stride_vt + d_idx[None, :] * stride_vd,
            mask=kv_mask,
            other=0.0,
        )

        scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * scale_log2e
        scores = tl.where(tok_mask[None, :], scores, -float("inf"))

        m_blk = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(tok_mask[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
        m_i = m_new

    out_tile = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
    tl.store(
        mid_lse_ptr + b * stride_lb + (hq_base + g_idx) * stride_lh + split_id * stride_ls,
        lse,
        mask=g_mask,
    )
    tl.store(
        mid_out_ptr + b * stride_mb + (hq_base + g_idx[:, None]) * stride_mh + split_id * stride_ms + d_idx[None, :] * stride_md,
        out_tile,
        mask=g_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def _paged_attn_splitkv_reduce(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    stride_mb, stride_mh, stride_ms, stride_md,
    stride_lb, stride_lh, stride_ls,
    stride_ob, stride_oh, stride_od,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    d_idx = tl.arange(0, BLOCK_D)
    d_mask = d_idx < D

    m_max = -float("inf")
    l_sum = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(mid_lse_ptr + b * stride_lb + hq * stride_lh + s * stride_ls)
        is_valid = lse_s > -float("inf")
        m_new = tl.where(is_valid, tl.maximum(m_max, lse_s), m_max)
        alpha = tl.where(m_max == -float("inf"), 0.0, tl.math.exp2(m_max - m_new))
        beta = tl.where(is_valid, tl.math.exp2(lse_s - m_new), 0.0)
        v_s = tl.load(
            mid_out_ptr + b * stride_mb + hq * stride_mh + s * stride_ms + d_idx * stride_md,
            mask=d_mask,
            other=0.0,
        )
        acc = acc * alpha + v_s * beta
        l_sum = l_sum * alpha + beta
        m_max = m_new

    out_vec = tl.where(l_sum > 0.0, acc / l_sum, 0.0)
    tl.store(
        out_ptr + b * stride_ob + hq * stride_oh + d_idx * stride_od,
        out_vec.to(out_ptr.dtype.element_ty),
        mask=d_mask,
    )


def run(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    B, H_q, D = q.shape
    _, H_kv, block_size, _ = k_cache.shape
    assert H_q % H_kv == 0
    gqa_group = H_q // H_kv
    out = torch.empty((B, H_q, D), dtype=q.dtype, device=q.device)
    block_d = max(32, triton.next_power_of_2(D))
    block_g = max(16, triton.next_power_of_2(gqa_group))
    scale_log2e = float(scale) * _LOG2E

    # Choose FlashDecoding Split-KV count to saturate SMs when B * H_kv is small
    total_kv_heads = B * H_kv
    max_blocks = block_tables.shape[1]
    if total_kv_heads < 128 and max_blocks >= 8:
        num_splits = 16 if total_kv_heads <= 16 else (8 if total_kv_heads <= 32 else 4)
    elif total_kv_heads == 128 and max_blocks >= 64:
        num_splits = 2
    else:
        num_splits = 1

    if num_splits == 1:
        grid = (B, H_kv)
        _paged_attn_gqa_single_kernel[grid](
            q, k_cache, v_cache, block_tables, context_lens, out,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            block_tables.stride(0), block_tables.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            scale_log2e,
            GQA_GROUP_SIZE=gqa_group,
            BLOCK_G=block_g,
            D=D,
            BLOCK_D=block_d,
            BLOCK_SIZE=block_size,
            num_warps=4,
            num_stages=2,
        )
        return out

    mid_out = torch.empty((B, H_q, num_splits, D), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((B, H_q, num_splits), dtype=torch.float32, device=q.device)

    _paged_attn_gqa_splitkv_stage1[(B, H_kv, num_splits)](
        q, k_cache, v_cache, block_tables, context_lens, mid_out, mid_lse,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        scale_log2e,
        NUM_SPLITS=num_splits,
        GQA_GROUP_SIZE=gqa_group,
        BLOCK_G=block_g,
        D=D,
        BLOCK_D=block_d,
        BLOCK_SIZE=block_size,
        num_warps=4,
        num_stages=2,
    )
    _paged_attn_splitkv_reduce[(B, H_q)](
        mid_out, mid_lse, out,
        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        NUM_SPLITS=num_splits,
        D=D,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out
EOF
