#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/kernel.py
import torch
import triton
import triton.language as tl


@triton.jit
def _int8_scaled_gemm_kernel(
    a_ptr,
    b_ptr,
    a_scale_ptr,
    b_scale_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_as,
    stride_bs,
    stride_bias,
    stride_cm, stride_cn,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    m_idx = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_idx = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_idx < M
    n_mask = n_idx < N

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)

    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_idx < K

        a_tile = tl.load(
            a_ptr + m_idx[:, None] * stride_am + k_idx[None, :] * stride_ak,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0,
        )
        # B is (N, K); load transposed [BLOCK_K, BLOCK_N] for A @ B^T
        b_tile = tl.load(
            b_ptr + n_idx[None, :] * stride_bn + k_idx[:, None] * stride_bk,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0,
        )
        acc = tl.dot(a_tile, b_tile, acc=acc, out_dtype=tl.int32)

    a_sc = tl.load(a_scale_ptr + m_idx * stride_as, mask=m_mask, other=0.0).to(tl.float32)
    b_sc = tl.load(b_scale_ptr + n_idx * stride_bs, mask=n_mask, other=0.0).to(tl.float32)
    out = acc.to(tl.float32) * (a_sc[:, None] * b_sc[None, :])
    if HAS_BIAS:
        bias_v = tl.load(bias_ptr + n_idx * stride_bias, mask=n_mask, other=0.0).to(tl.float32)
        out = out + bias_v[None, :]

    tl.store(
        c_ptr + m_idx[:, None] * stride_cm + n_idx[None, :] * stride_cn,
        out.to(c_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def run(
    a_int8: torch.Tensor,
    b_int8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert a_int8.ndim == 2 and b_int8.ndim == 2
    assert a_int8.dtype == torch.int8 and b_int8.dtype == torch.int8
    M, K = a_int8.shape
    N, K_b = b_int8.shape
    assert K == K_b

    out_dtype = bias.dtype if bias is not None else torch.bfloat16
    c = torch.empty((M, N), dtype=out_dtype, device=a_int8.device)
    if M == 0 or N == 0:
        return c

    if M <= 16:
        BLOCK_M, BLOCK_N, BLOCK_K = 16, 64, 128
        GROUP_SIZE_M = 1
        num_warps = 4
        num_stages = 3
    elif M >= 128 and N >= 128:
        BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 64
        GROUP_SIZE_M = 8
        num_warps = 8
        num_stages = 3
    else:
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64
        GROUP_SIZE_M = 4
        num_warps = 4
        num_stages = 3

    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    bias_ptr = bias if bias is not None else b_scale
    stride_bias = bias.stride(0) if bias is not None else 0

    _int8_scaled_gemm_kernel[grid](
        a_int8, b_int8, a_scale, b_scale, bias_ptr, c,
        M, N, K,
        a_int8.stride(0), a_int8.stride(1),
        b_int8.stride(0), b_int8.stride(1),
        a_scale.stride(0),
        b_scale.stride(0),
        stride_bias,
        c.stride(0), c.stride(1),
        HAS_BIAS=(bias is not None),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return c
EOF
