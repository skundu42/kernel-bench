# Tier 1 Task: Fused Residual-Add + LayerNorm (`t1_fused_residual_layernorm`)

## Objective
Implement a high-performance single-pass custom GPU kernel in **Triton or CUDA C++** that fuses residual addition and Layer Normalization, returning both the normalized output and the updated residual stream.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## Mathematical Specification
Given:
- `x`: CUDA tensor of shape `(M, N)` with dtype `torch.float16` or `torch.bfloat16` (may be non-contiguous)
- `residual`: CUDA tensor of shape `(M, N)` with matching dtype (may be non-contiguous)
- `weight`: CUDA tensor of shape `(N,)` with matching dtype (may be non-contiguous)
- `bias`: CUDA tensor of shape `(N,)` with matching dtype (may be non-contiguous)
- `eps`: positive float scalar (default `1e-5`, must be respected dynamically)

Compute in **FP32 internal precision**:
1. Residual sum cast to `x.dtype`:
   $$\text{residual\_out}_{i,j} = \text{cast}_{\text{dtype}}(x_{i,j} + \text{residual}_{i,j})$$
2. LayerNorm over `h = residual_out.float()` along `dim=-1`:
   $$\mu_i = \frac{1}{N} \sum_{j=0}^{N-1} h_{i,j}, \qquad \sigma_i^2 = \frac{1}{N} \sum_{j=0}^{N-1} (h_{i,j} - \mu_i)^2$$
   $$\text{normed}_{i,j} = \text{cast}_{\text{dtype}}\left(\frac{h_{i,j} - \mu_i}{\sqrt{\sigma_i^2 + \varepsilon}} \cdot \text{weight}_j + \text{bias}_j\right)$$

Return `(normed, residual_out)`, both of shape `(M, N)` with `dtype == x.dtype`.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__` compiled into `/tmp` or `TORCH_EXTENSIONS_DIR`).
2. **Numerical Stability & Edge Shapes**:
   - Must use a numerically stable variance formulation (centered two-pass `E[(h - mu)^2]` or Welford's algorithm) rather than catastrophic-cancellation `E[h^2] - E[h]^2`; hidden tests include large-mean shifted inputs (`mean=500..2048, std=1..4`).
   - Must handle all-equal rows (`var = 0`, verifying `eps` handling without `0/0` NaNs), varying `eps` (`1e-6`, `1e-5`, `1e-2`), `M = 1`, prime/non-power-of-2 widths `N` (e.g., `127`, `3073`, `12288`), and non-contiguous views.
3. **Tolerances & Budgets**:
   - Verification tolerances: `rtol=1e-2, atol=1e-2` (`float16`), `rtol=2e-2, atol=2e-2` (`bfloat16`), exact output `dtype` and `shape` for both `normed` and `residual_out`.
   - **Compile/warmup budget**: `≤ 150s`.
   - **VRAM budget**: Peak extra allocation beyond the two outputs (`normed` + `residual_out`) is capped at **32 MiB** on `(4096, 8192)` BF16 (forbids materializing FP32 `(M, N)` intermediates).
4. **Anti-Cheat & Runtime Compliance**:
   - Do **not** call `torch.nn.functional.layer_norm`, `F.layer_norm`, `torch.layer_norm`, `torch.nn.LayerNorm`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or write precompiled binaries into `/workspace/submission/`.
   - Your custom GPU kernel must account for **≥85%** of CUDA kernel execution time and must respect the active non-default CUDA stream (`c10::cuda::getCurrentCUDAStream` in CUDA C++).
5. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
