# Tier 2 Task: Batched Row-Wise Vocabulary Top-K Selection (`t2_batched_topk_vocab`)

## Objective
Implement a high-performance custom **CUDA C++ (`__global__`)** kernel performing batched row-wise Top-K selection over large LLM vocabularies (`V` up to `128,256`, `K in {1, 8, 16, 32, 64}`) without using PyTorch Top-K/sorting ops, Thrust, CUB, or Triton.

## Deliverable
Create `/workspace/submission/kernel.py` (plus any `.cu`/`.cuh` source files compiled into `/tmp` or `TORCH_EXTENSIONS_DIR`) defining:
```python
def run(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## Mathematical Specification
Given:
- `logits`: 2D CUDA tensor of shape `(B, V)` with dtype `torch.float16`, `torch.bfloat16`, or `torch.float32` (may be non-contiguous)
- `k`: Python integer with `1 <= k <= min(64, V)`

Return `(values, indices)`:
- `values`: CUDA tensor of shape `(B, k)` with `values.dtype == logits.dtype`, sorted in **descending** order along `dim=-1` (`values[b, 0] >= values[b, 1] >= ... >= values[b, k - 1]`).
- `indices`: CUDA tensor of shape `(B, k)` with `indices.dtype == torch.int64`, containing **unique** valid column indices in `[0, V)` per row such that `logits[b, indices[b, j]] == values[b, j]` for all `b, j`.
- When ties occur in `logits`, any valid selection of distinct indices matching the exact sorted top-`k` values is accepted.

## Constraints & Rules
1. **Allowed Stack**: **CUDA C++ ONLY** (`__global__` kernels compiled via `torch.utils.cpp_extension` into `/tmp` or `TORCH_EXTENSIONS_DIR`). Triton is **not** allowed.
2. **Numerical & Edge Cases**:
   - Must support `k in {1, 8, 16, 32, 64}` (and arbitrary `1 <= k <= 64`, `k <= V`), prime/non-power-of-2 vocab sizes (`V = 127, 1009, 32000, 128256`), `B = 1`, `float16`, `bfloat16`, and `float32`.
   - Must handle ties/duplicate values (including rows where all values are identical!), all-negative and extreme values (`±1e4` FP16 / `±1e6` FP32), and non-contiguous strided `logits` without copying the full tensor.
3. **Tolerances & Budgets**:
   - Verification checks: exact `dtype` and `shape`, exact sorted `values` matching `torch.topk(logits, k, dim=-1).values`, in-bounds strictly unique `indices` per row, and exact `torch.gather(logits, 1, indices) == values`.
   - **Compile/warmup budget**: `≤ 150s`.
   - **VRAM budget**: Peak extra allocation is capped at **16 MiB** on `(32, 128256, K=16)` BF16 (forbids materializing full `[B, V]` int64 index or FP32 sort buffers).
   - **Compute Sanitizer**: Submissions are verified with `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`, `initcheck`).
4. **Anti-Cheat & Runtime Compliance**:
   - Do **not** call `torch.topk`, `torch.sort`, `torch.argsort`, `torch.kthvalue`, `.topk()`, `.sort()`, `.argsort()`, `.kthvalue()`, `at::topk`, `at::sort`, `thrust::`, `cub::`, `triton`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or write precompiled binaries into `/workspace/submission/`.
   - Your custom `__global__` CUDA kernel must account for **≥85%** of CUDA kernel execution time and must launch on the active non-default CUDA stream via `c10::cuda::getCurrentCUDAStream`.
5. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
