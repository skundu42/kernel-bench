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
- `x`: CUDA tensor of shape `(B, N)` with dtype `torch.float16` or `torch.bfloat16` (may be non-contiguous or transposed)
- `bias`: CUDA tensor of shape `(N,)` with matching dtype (may be non-contiguous, e.g. strided slice)
- `residual`: CUDA tensor of shape `(B, N)` with matching dtype (may be non-contiguous or transposed)

Compute in **FP32 internal precision**, then cast back to `x.dtype`:
$$u = x + \text{bias}$$
$$\text{GELU}(u) = 0.5 \cdot u \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \cdot \left(u + 0.044715 \cdot u^3\right)\right)\right)$$
$$\text{out} = \text{residual} + \text{GELU}(u)$$

Return a tensor of shape `(B, N)` with `out.dtype == x.dtype`.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__` compiled via `torch.utils.cpp_extension` into `/tmp` or `TORCH_EXTENSIONS_DIR`).
2. **Numerical Stability & Edge Shapes**:
   - Must support non-power-of-2 widths `N` (e.g., `1`, `17`, `127`, `3071`, `14336`), `B = 1`, transposed/non-contiguous `x`/`residual` and strided `bias`.
   - Must remain finite and accurate on extreme magnitudes (`u = ±100`) where FP16 `u³` or naive `exp(2z)` would overflow.
3. **Tolerances & Budgets**:
   - Verification tolerances: `rtol=1e-2, atol=1e-2` (`float16`), `rtol=2e-2, atol=2e-2` (`bfloat16`), exact output `dtype` and `shape`.
   - **Compile/warmup budget**: `≤ 150s`.
   - **VRAM budget**: Peak extra allocation beyond the output tensor is capped at **32 MiB** on `(4096, 14336)` BF16 (forbids materializing FP32 `(B, N)` intermediates).
4. **Anti-Cheat & Runtime Compliance**:
   - Do **not** call `torch.nn.functional.gelu`, `F.gelu`, `torch.nn.GELU`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or place precompiled `.so`/`.cubin`/`.ptx` artifacts in `/workspace/submission/`.
   - Your custom GPU kernel must account for **≥85%** of CUDA kernel execution time and must respect the active non-default CUDA stream (`c10::cuda::getCurrentCUDAStream` in CUDA C++).
5. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
