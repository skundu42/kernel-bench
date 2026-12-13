#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import math
import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _flash_attn2_causal_prefill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_ob, stride_oh, stride_os, stride_od,
    H_q,
    S,
    scale_log2e,
    GQA_GROUP_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    num_m_blocks = tl.cdiv(S, BLOCK_M)
    # Reverse M-block launch order so longest causal rows start first (eliminates wave tail)
    pid_m = (num_m_blocks - 1) - tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H_q
    hq = bh % H_q
    hkv = hq // GQA_GROUP_SIZE

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < S
    d_mask = offs_d < D

    q_base = q_ptr + b * stride_qb + hq * stride_qh
    k_base = k_ptr + b * stride_kb + hkv * stride_kh
    v_base = v_ptr + b * stride_vb + hkv * stride_vh
    o_base = o_ptr + b * stride_ob + hq * stride_oh

    q_tile = tl.load(
        q_base + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)

    # Phase 1: Fully unmasked lower-triangle KV blocks [0, start_m)
    # Guaranteed k_idx < start_m <= q_idx and k_idx < S (zero causal/bounds masking overhead)
    hi_full = start_m
    for start_n in range(0, hi_full, BLOCK_N):
        offs_n = start_n + offs_n_base
        k_tile = tl.load(
            k_base + offs_n[None, :] * stride_ks + offs_d[:, None] * stride_kd,
            mask=d_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q_tile, k_tile, out_dtype=tl.float32) * scale_log2e

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
            mask=d_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc=acc, out_dtype=tl.float32)
        m_i = m_ij

    # Phase 2: Causal diagonal block(s) [start_m, min(S, start_m + BLOCK_M))
    hi_diag = tl.minimum(S, start_m + BLOCK_M)
    for start_n in range(start_m, hi_diag, BLOCK_N):
        offs_n = start_n + offs_n_base
        n_mask = offs_n < S
        k_tile = tl.load(
            k_base + offs_n[None, :] * stride_ks + offs_d[:, None] * stride_kd,
            mask=n_mask[None, :] & d_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q_tile, k_tile, out_dtype=tl.float32) * scale_log2e
        causal_mask = (offs_n[None, :] <= offs_m[:, None]) & n_mask[None, :]
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(causal_mask, tl.math.exp2(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc=acc, out_dtype=tl.float32)
        m_i = m_ij

    out_tile = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    tl.store(
        o_base + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
        out_tile.to(o_ptr.dtype.element_ty),
        mask=m_mask[:, None] & d_mask[None, :],
    )


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    B, H_q, S, D = q.shape
    _, H_kv, S_k, D_k = k.shape
    assert S == S_k and D == D_k and H_q % H_kv == 0
    gqa_group = H_q // H_kv
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    scale_log2e = sc * _LOG2E

    out = torch.empty((B, H_q, S, D), dtype=q.dtype, device=q.device)
    if B == 0 or H_q == 0 or S == 0:
        return out

    block_d = max(32, triton.next_power_of_2(D))
    if S < 128:
        BLOCK_M = 64
        BLOCK_N = 64
        num_warps = 4
        num_stages = 2
    elif D <= 64:
        BLOCK_M = 128
        BLOCK_N = 64
        num_warps = 4
        num_stages = 3
    else:
        BLOCK_M = 128
        BLOCK_N = 64
        num_warps = 8
        num_stages = 2

    grid = (triton.cdiv(S, BLOCK_M), B * H_q)
    _flash_attn2_causal_prefill_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H_q,
        S,
        scale_log2e,
        GQA_GROUP_SIZE=gqa_group,
        D=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
EOF
