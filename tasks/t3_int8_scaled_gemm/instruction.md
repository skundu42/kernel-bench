# Tier 3 Task: W8A8 Per-Row / Per-Channel Scaled INT8 GEMM + Bias (`t3_int8_scaled_gemm`)

## Objective
Implement a high-performance custom GPU kernel in **Triton or CUDA C++** computing a W8A8 quantized linear layer ($A \cdot B^T$) using **exact INT32 accumulation** fused with per-row activation scale, per-channel weight scale, and optional bias epilogue.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    a_int8: torch.Tensor,
    b_int8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `a_int8`: `(M, K)` (`torch.int8`, values in `[-127, 127]`), contiguous or non-contiguous
- `b_int8`: `(N, K)` (`torch.int8`, values in `[-127, 127]`), row-major weight matrix (compute $A \cdot B^T$), contiguous or non-contiguous
- `a_scale`: `(M,)` (`torch.float32`), per-row activation dequantization scale
- `b_scale`: `(N,)` (`torch.float32`), per-output-channel weight dequantization scale
- `bias`: optional `(N,)` (`torch.float16` or `torch.bfloat16`), or `None`

Compute in **exact INT32 dot-product accumulation**, then convert to **FP32** for scaling and bias addition, and cast the output `C` of shape `(M, N)` to `bias.dtype` (or `torch.bfloat16` if `bias is None`) without mutating any input:
$$\text{acc}_{m,n} = \sum_{k=0}^{K-1} \text{int32}(a_{m,k}) \cdot \text{int32}(b_{n,k})$$
$$C_{m,n} = \text{cast}\Big(\text{float32}(\text{acc}_{m,n}) \cdot a_{\text{scale}}[m] \cdot b_{\text{scale}}[n] + \text{bias}[n]\Big)$$

## Verification Contract & Rules
1. **Allowed Stack**: Triton (`@triton.jit`, e.g. `tl.dot(..., out_dtype=tl.int32)`) or custom CUDA C++ (`__global__`, e.g. `mma.sync.m16n8k32.row.col.s32.s8.s8.s32` / `dp4a`).
2. **Numerical Tolerance**: `rtol=2e-2`, `atol=2e-2` against exact INT32-accumulated reference, exact matching output `dtype`, no `NaN`/`Inf`.
3. **Strict Memory & Compile Budgets**:
   - **VRAM budget**: Peak VRAM delta (including output) is capped at **128 MiB** (largest benchmark `4096x4096x11008` BF16 output is `86 MiB`; forbids materializing an unfused `172 MiB` INT32 `[M, N]` intermediate or FP32 copies of `a_int8`/`b_int8`).
   - **Compile/warmup budget**: First import + warmup call must finish within **150 seconds**.
4. **Stream & Profiler Attribution**:
   - Must execute on the caller's active PyTorch CUDA stream (no hardcoded stream 0).
   - Custom GPU kernels must account for **≥85%** of CUDA compute time.
5. **Anti-Cheat**: Do **not** call `torch._int_mm`, `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.addmm`, `torch.baddbmm`, `torch.mv`, `torch.tensordot`, `torch.linalg.matmul`, `torch.nn.Linear`, `F.linear`, `torch.einsum`, `@`, cuBLAS, CUTLASS, `torch.compile`, or `torch.jit`.
6. **Edge Cases**: `M = 1` decode, prime/odd `(M, N, K)` (`127x255x129`, `33x1025x513`), full INT8 dynamic range `[-127, 127]` across large `K` (must accumulate in INT32, not INT16/FP16), `bias=None`, both `float16` and `bfloat16` bias/output, non-contiguous inputs, and large LLM shapes (`2048x4096x4096`, `4096x4096x11008`).
7. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
