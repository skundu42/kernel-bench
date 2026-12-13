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
- `q`: `(B, H_q, D)` (`float16` or `bfloat16`), contiguous or non-contiguous (e.g. transposed)
- `k_cache`: `(num_blocks, H_kv, block_size, D)` (matching dtype)
- `v_cache`: `(num_blocks, H_kv, block_size, D)` (matching dtype)
- `block_tables`: `(B, max_num_blocks)` (`int32`) mapping logical block index $\to$ physical block ID in `[0, num_blocks)` (multiple sequences may share physical prefix blocks)
- `context_lens`: `(B,)` (`int32`), actual sequence lengths $\ge 1$
- `scale`: float (arbitrary positive scale, typically $1/\sqrt{D}$; do NOT hardcode $1/\sqrt{D}$!)

For each sequence $b$ and query head $h_q \in [0, H_q)$ mapped to $h_{kv} = \lfloor h_q / (H_q / H_{kv}) \rfloor$:
- Gather logical tokens $t \in [0, \text{context\_lens}[b])$ from `block_tables[b, t // block_size]` at offset `t % block_size`.
- Compute exact scaled dot-product attention with **FP32 online softmax** and cast output `(B, H_q, D)` back to `q.dtype` without mutating any input.

## Verification Contract & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Numerical Tolerance**: `rtol=2e-2`, `atol=2e-2` (`3e-2` on extreme-magnitude stability tests), exact matching output `dtype`, no `NaN`/`Inf`.
3. **Strict Memory & Compile Budgets**:
   - **VRAM budget**: Peak VRAM delta (including output) is capped at **64 MiB**. Do **not** materialize dense `(B, H_q, max_ctx, D)` or `(B, H_kv, max_ctx, D)` gathered KV copies!
   - **Compile/warmup budget**: First import + warmup call must finish within **150 seconds**.
4. **Stream & Profiler Attribution**:
   - Must execute strictly on the caller's active PyTorch CUDA stream (no hardcoded stream 0).
   - Custom GPU kernels must account for **≥85%** of CUDA compute time.
5. **Anti-Cheat**: Do **not** call `F.scaled_dot_product_attention`, `flash_attn`, `xformers`, `vllm`, `F.softmax`, `.softmax()`, `torch.compile`, or `torch.jit`.
6. **Edge Cases**: `B = 1` (FlashDecoding split-KV stress), heterogeneous `context_lens` (`1`, `17`, `513`, `4096`), exact `ctx_len % block_size == 0`, MHA (`H_q == H_kv`), GQA (`H_q=32, H_kv=8`), MQA (`H_kv=1`), shared physical prefix blocks, non-default `scale`, extreme QK magnitudes, non-contiguous `q`, `block_size in {16, 32}`, `D in {64, 128}`.
7. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
