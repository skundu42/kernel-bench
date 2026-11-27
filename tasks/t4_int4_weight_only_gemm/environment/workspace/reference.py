"""Reference specification for t4_int4_weight_only_gemm."""

from __future__ import annotations

import torch

SAMPLE_SHAPES = [
    (1, 4096, 4096, 128),
    (16, 4096, 4096, 128),
    (256, 4096, 11008, 128),
]


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack (K, N) uint8 tensor with values in [0, 15] into (K // 8, N) int32."""
    k, n = q.shape
    assert k % 8 == 0
    q_reshaped = q.to(torch.int32).reshape(k // 8, 8, n)
    shifts = torch.arange(8, dtype=torch.int32, device=q.device).view(1, 8, 1) * 4
    return (q_reshaped << shifts).sum(dim=1).to(torch.int32)


def unpack_int4(w_packed: torch.Tensor) -> torch.Tensor:
    """Unpack (K // 8, N) int32 into (K, N) float32."""
    kp, n = w_packed.shape
    shifts = torch.arange(8, dtype=torch.int32, device=w_packed.device).view(1, 8, 1) * 4
    unpacked = (w_packed.unsqueeze(1) >> shifts) & 0xF
    return unpacked.reshape(kp * 8, n).to(torch.float32)


def reference(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    k = x.shape[1]
    q = unpack_int4(w_packed)
    s = scales.float().repeat_interleave(group_size, dim=0)[:k]
    z = zeros.float().repeat_interleave(group_size, dim=0)[:k]
    w = (q - z) * s
    return torch.matmul(x.float(), w).to(torch.float16)


def make_inputs(m: int, k: int, n: int, group_size: int = 128, *, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((m, k), generator=g, dtype=torch.float32) * 0.2).to(
        device=device, dtype=torch.float16
    )
    q = torch.randint(0, 16, (k, n), generator=g, dtype=torch.int32)
    w_packed = pack_int4(q).to(device=device)
    num_groups = k // group_size
    scales = (torch.rand((num_groups, n), generator=g, dtype=torch.float32) * 0.05 + 0.01).to(
        device=device, dtype=torch.float16
    )
    zeros = torch.randint(6, 10, (num_groups, n), generator=g, dtype=torch.int32).to(
        device=device, dtype=torch.float16
    )
    return (x, w_packed, scales, zeros, group_size)
