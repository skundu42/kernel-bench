#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _build_moe_tiles_kernel(
    counts_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_end_ptr,
    E,
    BLOCK_M: tl.constexpr,
):
    cursor = 0
    tile_idx = 0
    for e in range(0, E):
        cnt = tl.load(counts_ptr + e)
        num_e_tiles = (cnt + BLOCK_M - 1) // BLOCK_M
        for t in range(0, num_e_tiles):
            off = t * BLOCK_M
            end = tl.minimum(cnt, off + BLOCK_M)
            tl.store(tile_expert_ptr + tile_idx, e)
            tl.store(tile_start_ptr + tile_idx, cursor + off)
            tl.store(tile_end_ptr + tile_idx, cursor + end)
            tile_idx += 1
        cursor += cnt


@triton.jit
def _moe_gate_up_swiglu_kernel(
    x_ptr,
    w1_ptr,
    inter_ptr,
    sorted_tok_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_end_ptr,
    stride_xt, stride_xd,
    stride_w1e, stride_w1h, stride_w1d,
    stride_im, stride_ih,
    D, H,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tile_id = tl.program_id(0)
    h_block = tl.program_id(1)

    expert = tl.load(tile_expert_ptr + tile_id)
    if expert < 0:
        return
    m_start = tl.load(tile_start_ptr + tile_id)
    m_end = tl.load(tile_end_ptr + tile_id)

    m_idx = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_idx < m_end
    tok_ids = tl.load(sorted_tok_ptr + m_idx, mask=m_mask, other=0)

    h_idx = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_idx < H

    acc_gate = tl.zeros([BLOCK_M, BLOCK_H], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_M, BLOCK_H], dtype=tl.float32)
    w1_base = w1_ptr + expert * stride_w1e

    for d0 in range(0, D, BLOCK_D):
        d_idx = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_idx < D

        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * stride_xt + d_idx[None, :] * stride_xd,
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        w_gate = tl.load(
            w1_base + h_idx[None, :] * stride_w1h + d_idx[:, None] * stride_w1d,
            mask=d_mask[:, None] & h_mask[None, :],
            other=0.0,
        )
        w_up = tl.load(
            w1_base + (H + h_idx[None, :]) * stride_w1h + d_idx[:, None] * stride_w1d,
            mask=d_mask[:, None] & h_mask[None, :],
            other=0.0,
        )
        acc_gate += tl.dot(x_tile, w_gate, out_dtype=tl.float32)
        acc_up += tl.dot(x_tile, w_up, out_dtype=tl.float32)

    silu_gate = acc_gate * tl.sigmoid(acc_gate)
    inter = silu_gate * acc_up
    tl.store(
        inter_ptr + m_idx[:, None] * stride_im + h_idx[None, :] * stride_ih,
        inter.to(inter_ptr.dtype.element_ty),
        mask=m_mask[:, None] & h_mask[None, :],
    )


@triton.jit
def _moe_down_kernel(
    inter_ptr,
    w2_ptr,
    out_sorted_ptr,
    sorted_weight_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_end_ptr,
    stride_im, stride_ih,
    stride_w2e, stride_w2d, stride_w2h,
    stride_om, stride_od,
    D, H,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tile_id = tl.program_id(0)
    d_block = tl.program_id(1)

    expert = tl.load(tile_expert_ptr + tile_id)
    if expert < 0:
        return
    m_start = tl.load(tile_start_ptr + tile_id)
    m_end = tl.load(tile_end_ptr + tile_id)

    m_idx = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_idx < m_end
    d_idx = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_idx < D

    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    w2_base = w2_ptr + expert * stride_w2e

    for h0 in range(0, H, BLOCK_H):
        h_idx = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_idx < H

        i_tile = tl.load(
            inter_ptr + m_idx[:, None] * stride_im + h_idx[None, :] * stride_ih,
            mask=m_mask[:, None] & h_mask[None, :],
            other=0.0,
        )
        w2_tile = tl.load(
            w2_base + d_idx[None, :] * stride_w2d + h_idx[:, None] * stride_w2h,
            mask=h_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(i_tile, w2_tile, out_dtype=tl.float32)

    w_row = tl.load(sorted_weight_ptr + m_idx, mask=m_mask, other=0.0).to(tl.float32)
    weighted = acc * w_row[:, None]
    tl.store(
        out_sorted_ptr + m_idx[:, None] * stride_om + d_idx[None, :] * stride_od,
        weighted.to(out_sorted_ptr.dtype.element_ty),
        mask=m_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def _moe_combine_kernel(
    out_sorted_ptr,
    inv_order_ptr,
    out_ptr,
    stride_om, stride_od,
    stride_yt, stride_yd,
    D,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0)
    d_block = tl.program_id(1)
    d_idx = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_idx < D

    slot0 = tl.load(inv_order_ptr + 2 * t)
    slot1 = tl.load(inv_order_ptr + 2 * t + 1)

    v0 = tl.load(out_sorted_ptr + slot0 * stride_om + d_idx * stride_od, mask=d_mask, other=0.0).to(tl.float32)
    v1 = tl.load(out_sorted_ptr + slot1 * stride_om + d_idx * stride_od, mask=d_mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + t * stride_yt + d_idx * stride_yd,
        (v0 + v1).to(out_ptr.dtype.element_ty),
        mask=d_mask,
    )


def run(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    T, D = x.shape
    E, two_h, _ = w1.shape
    H = two_h // 2

    topk_vals, topk_idx = torch.topk(router_logits.float(), k=2, dim=-1)
    weights = torch.softmax(topk_vals, dim=-1)

    flat_expert = topk_idx.reshape(-1)
    flat_weights = weights.reshape(-1)
    order = torch.argsort(flat_expert, stable=True)
    sorted_experts = flat_expert[order]
    sorted_tok = (order // 2).to(torch.int32)
    sorted_weights = flat_weights[order].contiguous()

    inv_order = torch.empty((2 * T,), dtype=torch.int32, device=x.device)
    inv_order[order] = torch.arange(2 * T, dtype=torch.int32, device=x.device)

    # Pure-GPU tile scheduling (ZERO .tolist() D2H sync, ZERO CPU loops)
    BLOCK_M = 64 if T >= 64 else 16
    max_tiles = (2 * T) // BLOCK_M + E
    counts = torch.bincount(sorted_experts, minlength=E).to(torch.int32)
    tile_expert_t = torch.full((max_tiles,), -1, dtype=torch.int32, device=x.device)
    tile_start_t = torch.zeros((max_tiles,), dtype=torch.int32, device=x.device)
    tile_end_t = torch.zeros((max_tiles,), dtype=torch.int32, device=x.device)

    _build_moe_tiles_kernel[(1,)](
        counts, tile_expert_t, tile_start_t, tile_end_t,
        E,
        BLOCK_M=BLOCK_M,
        num_warps=1,
    )

    inter = torch.empty((2 * T, H), dtype=x.dtype, device=x.device)
    out_sorted = torch.empty((2 * T, D), dtype=x.dtype, device=x.device)
    out = torch.empty((T, D), dtype=x.dtype, device=x.device)

    BLOCK_H = 64
    BLOCK_D = 64
    BLOCK_K = 32
    _moe_gate_up_swiglu_kernel[(max_tiles, triton.cdiv(H, BLOCK_H))](
        x, w1, inter, sorted_tok, tile_expert_t, tile_start_t, tile_end_t,
        x.stride(0), x.stride(1),
        w1.stride(0), w1.stride(1), w1.stride(2),
        inter.stride(0), inter.stride(1),
        D, H,
        BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )

    _moe_down_kernel[(max_tiles, triton.cdiv(D, BLOCK_D))](
        inter, w2, out_sorted, sorted_weights, tile_expert_t, tile_start_t, tile_end_t,
        inter.stride(0), inter.stride(1),
        w2.stride(0), w2.stride(1), w2.stride(2),
        out_sorted.stride(0), out_sorted.stride(1),
        D, H,
        BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, BLOCK_H=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )

    _moe_combine_kernel[(T, triton.cdiv(D, 256))](
        out_sorted, inv_order, out,
        out_sorted.stride(0), out_sorted.stride(1),
        out.stride(0), out.stride(1),
        D,
        BLOCK_D=256,
        num_warps=4,
    )
    return out
EOF
