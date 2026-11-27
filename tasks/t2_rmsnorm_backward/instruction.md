# Tier 2 Task: Fused RMSNorm Backward (`t2_rmsnorm_backward`)

## Objective
Implement a high-performance custom GPU kernel in **Triton or CUDA C++** computing the **backward pass** (`dx, dweight`) of RMSNorm in fused form without PyTorch autograd.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## Mathematical Specification
Given:
- `dy`: CUDA tensor of shape `(M, N)` (`float16` or `bfloat16`)
- `x`: CUDA tensor of shape `(M, N)` (matching dtype)
- `weight`: CUDA tensor of shape `(N,)` (matching dtype)
- `eps`: positive float scalar

Let $g = \text{dy} \odot \text{weight}$, and in **FP32 internal precision**:
$$\text{rstd}_i = \frac{1}{\sqrt{\frac{1}{N}\sum_{j=0}^{N-1} x_{i,j}^2 + \varepsilon}}, \qquad m_i = \frac{1}{N} \sum_{j=0}^{N-1} g_{i,j} \cdot x_{i,j}$$
$$dx_{i,j} = \text{rstd}_i \cdot \left(g_{i,j} - x_{i,j} \cdot \text{rstd}_i^2 \cdot m_i\right)$$
$$d\text{weight}_j = \sum_{i=0}^{M-1} \text{dy}_{i,j} \cdot x_{i,j} \cdot \text{rstd}_i$$

Cast `dx` to `x.dtype` and `dweight` to `weight.dtype`.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Edge Cases**: Non-power-of-2 `N` (e.g. `127`, `3073`, `8192`), large `M` requiring parallel row-group `dweight` reduction without severe atomic contention, and non-contiguous inputs.
3. **Anti-Cheat**:
   - Do **not** call `torch.autograd.grad`, `.backward()`, `F.rms_norm`, `torch.compile`, or `torch.jit`.
   - Do **not** mutate input tensors.
4. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
