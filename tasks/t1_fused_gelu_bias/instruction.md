# Tier 1 Task: Fused Bias + Tanh-GELU + Residual (`t1_fused_gelu_bias`)

## Objective
Implement a high-performance custom GPU kernel in **Triton or CUDA C++** that fuses bias addition, tanh-approximated GELU activation, and residual addition in a single memory pass.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(x: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `x`: CUDA tensor of shape `(B, N)` with dtype `torch.float16` or `torch.bfloat16`
- `bias`: CUDA tensor of shape `(N,)` with matching dtype
- `residual`: CUDA tensor of shape `(B, N)` with matching dtype

Compute in **FP32 internal precision**, then cast back to `x.dtype`:
$$u = x + \text{bias}$$
$$\text{GELU}(u) = 0.5 \cdot u \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \cdot \left(u + 0.044715 \cdot u^3\right)\right)\right)$$
$$\text{out} = \text{residual} + \text{GELU}(u)$$

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__` compiled via `torch.utils.cpp_extension` into `/tmp` build dir).
2. **Edge Shapes**: Must support non-power-of-2 widths `N` (e.g., `1`, `17`, `127`, `3071`, `14336`), arbitrary `B`, and non-contiguous views.
3. **Anti-Cheat**:
   - Do **not** call `torch.nn.functional.gelu`, `torch.nn.GELU`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or write precompiled `.so`/`.cubin` artifacts into `/workspace/submission/`.
   - Your custom GPU kernel must account for ≥85% of CUDA kernel execution time and comply with non-default CUDA streams.
4. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py` to test your submission locally.
