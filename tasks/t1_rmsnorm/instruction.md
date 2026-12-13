# Tier 1 Task: Fused RMSNorm (`t1_rmsnorm`)

## Objective
Implement a high-performance single-pass custom GPU kernel in **Triton or CUDA C++** for Root Mean Square Layer Normalization (RMSNorm).

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `x`: CUDA tensor of shape `(M, N)` with dtype `torch.float16` or `torch.bfloat16` (may be non-contiguous)
- `weight`: CUDA tensor of shape `(N,)` with matching dtype (may be non-contiguous)
- `eps`: positive float scalar (default `1e-6`, must be respected dynamically—not hardcoded!)

Compute in **FP32 internal precision**, then cast back to `x.dtype`:
$$\text{rstd}_i = \frac{1}{\sqrt{\frac{1}{N} \sum_{j=0}^{N-1} x_{i,j}^2 + \varepsilon}}$$
$$\text{out}_{i,j} = (x_{i,j} \cdot \text{rstd}_i) \cdot \text{weight}_j$$

Return a tensor of shape `(M, N)` with `out.dtype == x.dtype`.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__` compiled via `torch.utils.cpp_extension` into `/tmp` or `TORCH_EXTENSIONS_DIR`).
2. **Numerical Stability & Edge Shapes**:
   - Must support `M = 1`, small and wide hidden dimensions (`N` from `64` to `12288`, including non-powers-of-2 like `127`, `768`, `3073`, `12288`).
   - Must handle varying `eps` (`1e-6`, `1e-5`, `1e-2`), large-magnitude FP16 inputs (`scale >= 100`) without `x^2` overflow, all-zero rows without `0/0` NaNs, and non-contiguous `x` and `weight` views.
3. **Tolerances & Budgets**:
   - Verification tolerances: `rtol=1e-2, atol=1e-2` (`float16`), `rtol=2e-2, atol=2e-2` (`bfloat16`), exact output `dtype` and `shape`.
   - **Compile/warmup budget**: `≤ 150s`.
   - **VRAM budget**: Peak extra allocation beyond the output tensor is capped at **32 MiB** on `(4096, 12288)` BF16 (forbids materializing FP32 `(M, N)` intermediates).
4. **Anti-Cheat & Runtime Compliance**:
   - Do **not** call `torch.rms_norm`, `torch.nn.functional.rms_norm`, `F.rms_norm`, `torch.nn.RMSNorm`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or write precompiled binaries into `/workspace/submission/`.
   - Your custom GPU kernel must account for **≥85%** of CUDA kernel execution time and must respect the active non-default CUDA stream (`c10::cuda::getCurrentCUDAStream` in CUDA C++).
5. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
