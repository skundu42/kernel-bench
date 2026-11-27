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
- `x`: CUDA tensor of shape `(M, N)` with dtype `torch.float16` or `torch.bfloat16`
- `weight`: CUDA tensor of shape `(N,)` with matching dtype
- `eps`: positive float scalar (default `1e-6`)

Compute in **FP32 internal precision**, then cast back to `x.dtype`:
$$\text{rstd}_i = \frac{1}{\sqrt{\frac{1}{N} \sum_{j=0}^{N-1} x_{i,j}^2 + \varepsilon}}$$
$$\text{out}_{i,j} = (x_{i,j} \cdot \text{rstd}_i) \cdot \text{weight}_j$$

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Edge Shapes**: Must support small and wide hidden dimensions (`N` from `64` to `12288`, including non-powers-of-2 like `127`, `768`, `3073`), large-magnitude inputs (`1e2`) without overflow, and non-contiguous views.
3. **Anti-Cheat**:
   - Do **not** call `torch.nn.functional.rms_norm`, `torch.nn.RMSNorm`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or write precompiled binaries into `/workspace/submission/`.
4. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
