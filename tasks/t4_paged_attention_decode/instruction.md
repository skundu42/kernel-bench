# Tier 4 Task: Paged KV-Cache GQA Decode Attention (`t4_paged_attention_decode`)

## Objective
Implement a high-performance custom GPU kernel in **Triton or CUDA C++** computing Grouped-Query Attention (GQA) decode over a paged, non-contiguous KV cache without materializing an $O(S)$ score buffer or gathering contiguous KV tensors.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `q`: `(B, H_q, D)` (`float16` or `bfloat16`)
- `k_cache`: `(num_blocks, H_kv, block_size, D)` (matching dtype)
- `v_cache`: `(num_blocks, H_kv, block_size, D)` (matching dtype)
- `block_tables`: `(B, max_num_blocks)` (`int32`) mapping logical block index $\to$ physical block ID in `[0, num_blocks)`
- `context_lens`: `(B,)` (`int32`), actual sequence lengths $\ge 1$
- `scale`: float (typically $1/\sqrt{D}$)

For each sequence $b$ and query head $h_q \in [0, H_q)$ mapped to $h_{kv} = \lfloor h_q / (H_q / H_{kv}) \rfloor$:
- Gather logical tokens $t \in [0, \text{context\_lens}[b])$ from `block_tables[b, t // block_size]` at offset `t % block_size`.
- Compute exact scaled dot-product attention with **FP32 online softmax** and cast output `(B, H_q, D)` back to `q.dtype`.

## Constraints & Rules
1. **Strict Memory Budget**: Extra VRAM beyond output is capped at **64 MB**. Do **not** materialize dense `(B, H_q, max_ctx, D)` gathered KV copies!
2. **Edge Cases**: Heterogeneous `context_lens` in one batch (`1`, `17`, `513`, `4096`), shuffled non-contiguous `block_tables`, GQA (`H_q=32, H_kv=8`), `block_size in {16, 32}`, `D in {64, 128}`.
3. **Anti-Cheat**: Do **not** call `F.scaled_dot_product_attention`, `flash_attn`, `xformers`, `vllm`, `F.softmax`, or `torch.compile`.
4. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
