"""Reference specification for t4_paged_attention_decode."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

SAMPLE_SHAPES = [
    (8, 32, 8, 64, 16, 512),
    (16, 32, 8, 128, 16, 2048),
    (32, 32, 8, 128, 32, 4096),
]


def reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    B, H_q, D = q.shape
    H_kv = k_cache.shape[1]
    block_size = k_cache.shape[2]
    gqa_ratio = H_q // H_kv
    out = torch.empty_like(q)

    for b in range(B):
        ctx_len = int(context_lens[b].item())
        num_blks = (ctx_len + block_size - 1) // block_size
        blk_ids = block_tables[b, :num_blks].long()
        # (num_blks, H_kv, block_size, D) -> (H_kv, ctx_len, D)
        k_seq = k_cache[blk_ids].permute(1, 0, 2, 3).reshape(H_kv, num_blks * block_size, D)[:, :ctx_len, :]
        v_seq = v_cache[blk_ids].permute(1, 0, 2, 3).reshape(H_kv, num_blks * block_size, D)[:, :ctx_len, :]
        if gqa_ratio > 1:
            k_seq = k_seq.repeat_interleave(gqa_ratio, dim=0)
            v_seq = v_seq.repeat_interleave(gqa_ratio, dim=0)
        qf = q[b].float().unsqueeze(1)  # (H_q, 1, D)
        scores = torch.bmm(qf, k_seq.float().transpose(1, 2)) * scale  # (H_q, 1, ctx_len)
        probs = F.softmax(scores, dim=-1)
        out[b] = torch.bmm(probs, v_seq.float()).squeeze(1).to(q.dtype)
    return out


def make_inputs(
    b: int, hq: int, hkv: int, d: int, block_size: int, max_ctx: int,
    *, dtype=torch.bfloat16, device: str = "cuda", seed: int = 0
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    max_num_blocks = (max_ctx + block_size - 1) // block_size
    total_blocks = b * max_num_blocks + 32
    q = torch.randn((b, hq, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    k_cache = torch.randn((total_blocks, hkv, block_size, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    v_cache = torch.randn((total_blocks, hkv, block_size, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)

    perm = torch.randperm(total_blocks, generator=g, dtype=torch.int32)
    block_tables = perm[: b * max_num_blocks].reshape(b, max_num_blocks).to(device=device)
    context_lens = torch.randint(1, max_ctx + 1, (b,), generator=g, dtype=torch.int32)
    context_lens[0] = max_ctx
    return (q, k_cache, v_cache, block_tables, context_lens.to(device=device), 1.0 / math.sqrt(d))
