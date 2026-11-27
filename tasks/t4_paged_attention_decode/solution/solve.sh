#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn_decode_kernel(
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
    scale,
    GQA_GROUP_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // GQA_GROUP_SIZE

    ctx_len = tl.load(context_lens_ptr + b)
    d_idx = tl.arange(0, BLOCK_D)
    d_mask = d_idx < D

    q_vec = tl.load(q_ptr + b * stride_qb + hq * stride_qh + d_idx * stride_qd, mask=d_mask, other=0.0).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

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
        ).to(tl.float32)
        v_tile = tl.load(
            v_cache_ptr + phys_blk * stride_vb + hkv * stride_vh + t_idx[:, None] * stride_vt + d_idx[None, :] * stride_vd,
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)

        scores = tl.sum(q_vec[None, :] * k_tile, axis=1) * scale
        scores = tl.where(tok_mask, scores, -float("inf"))

        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
        p = tl.where(tok_mask, tl.exp(scores - m_new), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_new

    out_vec = tl.where(l_i > 0.0, acc / l_i, 0.0)
    tl.store(out_ptr + b * stride_ob + hq * stride_oh + d_idx * stride_od, out_vec.to(out_ptr.dtype.element_ty), mask=d_mask)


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
    out = torch.empty_like(q)
    block_d = max(32, triton.next_power_of_2(D))
    grid = (B, H_q)
    _paged_attn_decode_kernel[grid](
        q, k_cache, v_cache, block_tables, context_lens, out,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        scale,
        GQA_GROUP_SIZE=gqa_group,
        D=D,
        BLOCK_D=block_d,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out
EOF
