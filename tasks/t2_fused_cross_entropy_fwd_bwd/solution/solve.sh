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
    lse_ptr,
    stride_ln,
    V,
    ignore_index,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    t = tl.load(targets_ptr + row)
    if t == ignore_index:
        tl.store(losses_ptr + row, 0.0)
        tl.store(lse_ptr + row, 0.0)
        return

    row_ptr = logits_ptr + row * stride_ln
    m_i = -float("inf")
    l_i = 0.0
    for start in range(0, V, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        bm = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, bm)
        scale = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
        p = tl.where(mask, tl.exp(x - new_m), 0.0)
        l_i = l_i * scale + tl.sum(p, axis=0)
        m_i = new_m

    lse = m_i + tl.log(l_i)
    target_logit = tl.load(row_ptr + t).to(tl.float32)
    tl.store(lse_ptr + row, lse)
    tl.store(losses_ptr + row, lse - target_logit)


@triton.jit
def _ce_bwd_chunk_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    dlogits_ptr,
    stride_ln,
    stride_dn,
    V,
    ignore_index,
    inv_valid,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < V

    t = tl.load(targets_ptr + row)
    dl_ptr = dlogits_ptr + row * stride_dn + cols
    if t == ignore_index:
        tl.store(dl_ptr, tl.zeros([BLOCK_V], dtype=dlogits_ptr.dtype.element_ty), mask=mask)
        return

    lse = tl.load(lse_ptr + row)
    x = tl.load(logits_ptr + row * stride_ln + cols, mask=mask, other=0.0).to(tl.float32)
    prob = tl.exp(x - lse)
    grad = tl.where(cols == t, prob - 1.0, prob) * inv_valid
    tl.store(dl_ptr, grad.to(dlogits_ptr.dtype.element_ty), mask=mask)


def run(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100):
    assert logits.ndim == 2 and targets.ndim == 1 and logits.shape[0] == targets.shape[0]
    logits_c = logits.contiguous() if logits.stride(-1) != 1 else logits
    targets_c = targets.contiguous()
    N, V = logits_c.shape

    dlogits = torch.empty_like(logits_c)
    valid_count = int((targets_c != ignore_index).sum().item())
    if valid_count == 0:
        dlogits.zero_()
        return torch.zeros((), dtype=torch.float32, device=logits.device), dlogits

    losses = torch.empty((N,), dtype=torch.float32, device=logits.device)
    lse = torch.empty((N,), dtype=torch.float32, device=logits.device)

    _ce_fwd_lse_kernel[(N,)](
        logits_c, targets_c, losses, lse, logits_c.stride(0), V, ignore_index,
        BLOCK_V=4096, num_warps=8
    )
    loss = (losses.sum() / float(valid_count)).to(torch.float32)
    inv_valid = 1.0 / float(valid_count)

    grid_bwd = (N, triton.cdiv(V, 2048))
    _ce_bwd_chunk_kernel[grid_bwd](
        logits_c, targets_c, lse, dlogits,
        logits_c.stride(0), dlogits.stride(0),
        V, ignore_index, inv_valid,
        BLOCK_V=2048, num_warps=8
    )
    return loss, dlogits
EOF
