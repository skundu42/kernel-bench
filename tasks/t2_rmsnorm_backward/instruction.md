# Tier 2 Task: Fused RMSNorm Backward (`t2_rmsnorm_backward`)

## Objective
Implement a high-performance custom GPU kernel in **Triton or CUDA C++** computing the **backward pass** (`dx, dweight`) of RMSNorm in fused form without PyTorch autograd.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## Mathematical Specification
Given:
- `dy`: CUDA tensor of shape `(M, N)` (`float16` or `bfloat16`, may be non-contiguous)
- `x`: CUDA tensor of shape `(M, N)` (matching dtype, may be non-contiguous)
- `weight`: CUDA tensor of shape `(N,)` (matching dtype, may be non-contiguous)
- `eps`: positive float scalar (default `1e-6`, must be respected dynamically)

Let $g = \text{dy} \odot \text{weight}$, and in **FP32 internal precision**:
$$\text{rstd}_i = \frac{1}{\sqrt{\frac{1}{N}\sum_{j=0}^{N-1} x_{i,j}^2 + \varepsilon}}, \qquad m_i = \frac{1}{N} \sum_{j=0}^{N-1} g_{i,j} \cdot x_{i,j}$$
$$dx_{i,j} = \text{rstd}_i \cdot \left(g_{i,j} - x_{i,j} \cdot \text{rstd}_i^2 \cdot m_i\right)$$
$$d\text{weight}_j = \sum_{i=0}^{M-1} \text{dy}_{i,j} \cdot x_{i,j} \cdot \text{rstd}_i$$

Cast `dx` to `x.dtype` and `dweight` to `weight.dtype`.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__` compiled into `/tmp` or `TORCH_EXTENSIONS_DIR`).
2. **Numerical Stability & Edge Cases**:
   - Must support `M = 1`, non-power-of-2 `N` (`127`, `3073`), wide hidden dimensions (`8192` and `12288`), varying `eps` (`1e-6`, `1e-5`, `1e-2`), large-scale FP16 inputs (`scale=100`), all-zero rows, and non-contiguous `dy`/`x`/`weight`.
   - Must use parallel row-group `dweight` reduction without materializing an `[M, N]` FP32 gradient tensor or suffering severe global atomic contention.
3. **Tolerances & Budgets**:
   - Verification tolerances: `dx` within `rtol=2e-2, atol=2e-2`; `dweight` within `rtol=3e-2, atol=5e-2`; exact output `dtype` and `shape`.
   - **Compile/warmup budget**: `≤ 150s`.
   - **VRAM budget**: Peak extra allocation beyond `(dx, dweight)` is capped at **32 MiB** on `(4096, 8192)` BF16 (forbids materializing `[M, N]` FP32 `dw` partials).
4. **Anti-Cheat & Runtime Compliance**:
   - Do **not** call `torch.autograd.grad`, `torch.autograd.backward`, `.backward()`, `torch.rms_norm`, `F.rms_norm`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or write precompiled binaries into `/workspace/submission/`.
   - Your custom GPU kernel must account for **≥85%** of CUDA kernel execution time and must respect the active non-default CUDA stream (`c10::cuda::getCurrentCUDAStream` in CUDA C++).
5. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
