#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _ce_fwd_lse_kernel(
    logits_ptr,
    targets_ptr,
    losses_ptr,
    valid_ptr,
    lse_ptr,
    stride_ln,
    stride_lv,
    stride_t,
    V,
    ignore_index,
    BLOCK_V: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    t = tl.load(targets_ptr + row * stride_t)
    if t == ignore_index:
        tl.store(losses_ptr + row, 0.0)
        tl.store(valid_ptr + row, 0.0)
        tl.store(lse_ptr + row, 0.0)
        return

    row_ptr = logits_ptr + row * stride_ln
    log2e = 1.4426950408889634
    m_i = -float("inf")
    l_i = 0.0
    col_off = tl.arange(0, BLOCK_V)
    for start in range(0, V, BLOCK_V):
        cols = start + col_off
        mask = cols < V
        if IS_CONTIG:
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        else:
            x = tl.load(row_ptr + cols * stride_lv, mask=mask, other=-float("inf")).to(tl.float32)
        bm = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, bm)
        scale = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2((m_i - new_m) * log2e))
        p = tl.where(mask, tl.math.exp2((x - new_m) * log2e), 0.0)
        l_i = l_i * scale + tl.sum(p, axis=0)
        m_i = new_m

    lse = m_i + tl.log(l_i)
    if IS_CONTIG:
        target_logit = tl.load(row_ptr + t).to(tl.float32)
    else:
        target_logit = tl.load(row_ptr + t * stride_lv).to(tl.float32)
    tl.store(lse_ptr + row, lse)
    tl.store(losses_ptr + row, lse - target_logit)
    tl.store(valid_ptr + row, 1.0)


@triton.jit
def _ce_finalize_loss_kernel(
    losses_ptr,
    valid_ptr,
    loss_out_ptr,
    inv_valid_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    total_loss = 0.0
    total_valid = 0.0
    offs = tl.arange(0, BLOCK_N)
    for start in range(0, N, BLOCK_N):
        idx = start + offs
        mask = idx < N
        total_loss += tl.sum(tl.load(losses_ptr + idx, mask=mask, other=0.0), axis=0)
        total_valid += tl.sum(tl.load(valid_ptr + idx, mask=mask, other=0.0), axis=0)
    inv_v = tl.where(total_valid > 0.0, 1.0 / tl.maximum(total_valid, 1.0), 0.0)
    mean_loss = tl.where(total_valid > 0.0, total_loss * inv_v, 0.0)
    tl.store(loss_out_ptr, mean_loss)
    tl.store(inv_valid_ptr, inv_v)


@triton.jit
def _ce_bwd_chunk_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    inv_valid_ptr,
    dlogits_ptr,
    stride_ln,
    stride_lv,
    stride_t,
    stride_dn,
    V,
    ignore_index,
    BLOCK_V: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < V

    t = tl.load(targets_ptr + row * stride_t)
    dl_ptr = dlogits_ptr + row * stride_dn + cols
    if t == ignore_index:
        tl.store(dl_ptr, tl.zeros([BLOCK_V], dtype=dlogits_ptr.dtype.element_ty), mask=mask)
        return
    inv_valid = tl.load(inv_valid_ptr)
    if inv_valid == 0.0:
        tl.store(dl_ptr, tl.zeros([BLOCK_V], dtype=dlogits_ptr.dtype.element_ty), mask=mask)
        return

    lse = tl.load(lse_ptr + row)
    if IS_CONTIG:
        x = tl.load(logits_ptr + row * stride_ln + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(logits_ptr + row * stride_ln + cols * stride_lv, mask=mask, other=0.0).to(tl.float32)
    log2e = 1.4426950408889634
    prob = tl.math.exp2((x - lse) * log2e)
    grad = tl.where(cols == t, prob - 1.0, prob) * inv_valid
    tl.store(dl_ptr, grad.to(dlogits_ptr.dtype.element_ty), mask=mask)


def run(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100):
    assert logits.ndim == 2 and targets.ndim == 1 and logits.shape[0] == targets.shape[0]
    N, V = logits.shape
    is_contig = logits.stride(1) == 1

    dlogits = torch.empty((N, V), dtype=logits.dtype, device=logits.device)
    losses = torch.empty((N,), dtype=torch.float32, device=logits.device)
    valid_flags = torch.empty((N,), dtype=torch.float32, device=logits.device)
    lse = torch.empty((N,), dtype=torch.float32, device=logits.device)
    loss_out = torch.empty((), dtype=torch.float32, device=logits.device)
    inv_valid_buf = torch.empty((), dtype=torch.float32, device=logits.device)

    _ce_fwd_lse_kernel[(N,)](
        logits,
        targets,
        losses,
        valid_flags,
        lse,
        logits.stride(0),
        logits.stride(1),
        targets.stride(0),
        V,
        ignore_index,
        BLOCK_V=4096,
        IS_CONTIG=is_contig,
        num_warps=8,
    )
    _ce_finalize_loss_kernel[(1,)](
        losses,
        valid_flags,
        loss_out,
        inv_valid_buf,
        N,
        BLOCK_N=1024,
        num_warps=4,
    )
    grid_bwd = (N, triton.cdiv(V, 2048))
    _ce_bwd_chunk_kernel[grid_bwd](
        logits,
        targets,
        lse,
        inv_valid_buf,
        dlogits,
        logits.stride(0),
        logits.stride(1),
        targets.stride(0),
        dlogits.stride(0),
        V,
        ignore_index,
        BLOCK_V=2048,
        IS_CONTIG=is_contig,
        num_warps=8,
    )
    return loss_out, dlogits
EOF
