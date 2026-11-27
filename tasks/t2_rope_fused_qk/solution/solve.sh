#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_fused_qk_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    qo_ptr,
    ko_ptr,
    stride_qb, stride_qs, stride_qh, stride_qd,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_qob, stride_qos, stride_qoh, stride_qod,
    stride_kob, stride_kos, stride_koh, stride_kod,
    stride_cp, stride_cd,
    stride_pb, stride_ps,
    S,
    H_q,
    H_kv,
    HALF_D,
    BLOCK_D: tl.constexpr,
):
    bs_id = tl.program_id(0)
    head_id = tl.program_id(1)
    b = bs_id // S
    s = bs_id % S

    pos = tl.load(pos_ptr + b * stride_pb + s * stride_ps)
    d_idx = tl.arange(0, BLOCK_D)
    d_mask = d_idx < HALF_D

    c = tl.load(cos_ptr + pos * stride_cp + d_idx * stride_cd, mask=d_mask, other=0.0).to(tl.float32)
    sv = tl.load(sin_ptr + pos * stride_cp + d_idx * stride_cd, mask=d_mask, other=0.0).to(tl.float32)

    q_base = q_ptr + b * stride_qb + s * stride_qs + head_id * stride_qh
    qo_base = qo_ptr + b * stride_qob + s * stride_qos + head_id * stride_qoh
    q1 = tl.load(q_base + d_idx * stride_qd, mask=d_mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_base + (HALF_D + d_idx) * stride_qd, mask=d_mask, other=0.0).to(tl.float32)
    tl.store(qo_base + d_idx * stride_qod, (q1 * c - q2 * sv).to(qo_ptr.dtype.element_ty), mask=d_mask)
    tl.store(qo_base + (HALF_D + d_idx) * stride_qod, (q2 * c + q1 * sv).to(qo_ptr.dtype.element_ty), mask=d_mask)

    if head_id < H_kv:
        k_base = k_ptr + b * stride_kb + s * stride_ks + head_id * stride_kh
        ko_base = ko_ptr + b * stride_kob + s * stride_kos + head_id * stride_koh
        k1 = tl.load(k_base + d_idx * stride_kd, mask=d_mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_base + (HALF_D + d_idx) * stride_kd, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(ko_base + d_idx * stride_kod, (k1 * c - k2 * sv).to(ko_ptr.dtype.element_ty), mask=d_mask)
        tl.store(ko_base + (HALF_D + d_idx) * stride_kod, (k2 * c + k1 * sv).to(ko_ptr.dtype.element_ty), mask=d_mask)


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
):
    B, S, H_q, D = q.shape
    _, _, H_kv, _ = k.shape
    half_d = D // 2
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    block_d = max(32, triton.next_power_of_2(half_d))
    grid = (B * S, H_q)
    _rope_fused_qk_kernel[grid](
        q, k, cos, sin, position_ids, q_out, k_out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        q_out.stride(0), q_out.stride(1), q_out.stride(2), q_out.stride(3),
        k_out.stride(0), k_out.stride(1), k_out.stride(2), k_out.stride(3),
        cos.stride(0), cos.stride(1),
        position_ids.stride(0), position_ids.stride(1),
        S, H_q, H_kv, half_d,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return q_out, k_out
EOF
