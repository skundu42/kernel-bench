#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_fused_qk_token_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    qo_ptr,
    ko_ptr,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_qob,
    stride_qos,
    stride_qoh,
    stride_kob,
    stride_kos,
    stride_koh,
    stride_cp,
    stride_cd,
    stride_sp,
    stride_sd,
    stride_pb,
    stride_ps,
    S,
    H_q,
    H_kv,
    HALF_D,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_D_CONTIG: tl.constexpr,
):
    # One CTA per token (b, s): loads pos, cos[pos], sin[pos] ONCE and applies to all Q and K heads
    bs_id = tl.program_id(0).to(tl.int64)
    b = bs_id // S
    s = bs_id % S

    pos = tl.load(pos_ptr + b * stride_pb + s * stride_ps).to(tl.int64)
    d_idx = tl.arange(0, BLOCK_D)
    d_mask = d_idx < HALF_D

    if IS_D_CONTIG:
        c = tl.load(cos_ptr + pos * stride_cp + d_idx, mask=d_mask, other=0.0).to(tl.float32)
        sv = tl.load(sin_ptr + pos * stride_sp + d_idx, mask=d_mask, other=0.0).to(tl.float32)
    else:
        c = tl.load(cos_ptr + pos * stride_cp + d_idx * stride_cd, mask=d_mask, other=0.0).to(tl.float32)
        sv = tl.load(sin_ptr + pos * stride_sp + d_idx * stride_sd, mask=d_mask, other=0.0).to(tl.float32)

    c_2d = c[None, :]
    s_2d = sv[None, :]
    h_off = tl.arange(0, BLOCK_H)

    q_tok = q_ptr + b * stride_qb + s * stride_qs
    qo_tok = qo_ptr + b * stride_qob + s * stride_qos
    for h0 in range(0, H_q, BLOCK_H):
        hs = (h0 + h_off).to(tl.int64)
        h_mask = hs < H_q
        mask_2d = h_mask[:, None] & d_mask[None, :]
        if IS_D_CONTIG:
            q1 = tl.load(q_tok + hs[:, None] * stride_qh + d_idx[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            q2 = tl.load(
                q_tok + hs[:, None] * stride_qh + (HALF_D + d_idx[None, :]), mask=mask_2d, other=0.0
            ).to(tl.float32)
        else:
            q1 = tl.load(
                q_tok + hs[:, None] * stride_qh + d_idx[None, :] * stride_qd, mask=mask_2d, other=0.0
            ).to(tl.float32)
            q2 = tl.load(
                q_tok + hs[:, None] * stride_qh + (HALF_D + d_idx[None, :]) * stride_qd, mask=mask_2d, other=0.0
            ).to(tl.float32)
        y1 = q1 * c_2d - q2 * s_2d
        y2 = q2 * c_2d + q1 * s_2d
        tl.store(qo_tok + hs[:, None] * stride_qoh + d_idx[None, :], y1.to(qo_ptr.dtype.element_ty), mask=mask_2d)
        tl.store(
            qo_tok + hs[:, None] * stride_qoh + (HALF_D + d_idx[None, :]),
            y2.to(qo_ptr.dtype.element_ty),
            mask=mask_2d,
        )

    k_tok = k_ptr + b * stride_kb + s * stride_ks
    ko_tok = ko_ptr + b * stride_kob + s * stride_kos
    for h0 in range(0, H_kv, BLOCK_H):
        hs = (h0 + h_off).to(tl.int64)
        h_mask = hs < H_kv
        mask_2d = h_mask[:, None] & d_mask[None, :]
        if IS_D_CONTIG:
            k1 = tl.load(k_tok + hs[:, None] * stride_kh + d_idx[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            k2 = tl.load(
                k_tok + hs[:, None] * stride_kh + (HALF_D + d_idx[None, :]), mask=mask_2d, other=0.0
            ).to(tl.float32)
        else:
            k1 = tl.load(
                k_tok + hs[:, None] * stride_kh + d_idx[None, :] * stride_kd, mask=mask_2d, other=0.0
            ).to(tl.float32)
            k2 = tl.load(
                k_tok + hs[:, None] * stride_kh + (HALF_D + d_idx[None, :]) * stride_kd, mask=mask_2d, other=0.0
            ).to(tl.float32)
        y1 = k1 * c_2d - k2 * s_2d
        y2 = k2 * c_2d + k1 * s_2d
        tl.store(ko_tok + hs[:, None] * stride_koh + d_idx[None, :], y1.to(ko_ptr.dtype.element_ty), mask=mask_2d)
        tl.store(
            ko_tok + hs[:, None] * stride_koh + (HALF_D + d_idx[None, :]),
            y2.to(ko_ptr.dtype.element_ty),
            mask=mask_2d,
        )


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
    q_out = torch.empty((B, S, H_q, D), dtype=q.dtype, device=q.device)
    k_out = torch.empty((B, S, H_kv, D), dtype=k.dtype, device=k.device)

    block_d = max(32, triton.next_power_of_2(half_d))
    block_h = 8 if block_d <= 64 else (4 if block_d <= 128 else 2)
    is_d_contig = q.stride(3) == 1 and k.stride(3) == 1 and cos.stride(1) == 1 and sin.stride(1) == 1

    grid = (B * S,)
    _rope_fused_qk_token_kernel[grid](
        q,
        k,
        cos,
        sin,
        position_ids,
        q_out,
        k_out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        cos.stride(0),
        cos.stride(1),
        sin.stride(0),
        sin.stride(1),
        position_ids.stride(0),
        position_ids.stride(1),
        S,
        H_q,
        H_kv,
        half_d,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        IS_D_CONTIG=is_d_contig,
        num_warps=4,
    )
    return q_out, k_out
EOF
