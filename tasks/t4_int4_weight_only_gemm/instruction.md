# Tier 4 Task: Packed INT4 Weight-Only GEMM (`t4_int4_weight_only_gemm`) — CUDA C++ Only

## Objective
Implement a high-performance custom **CUDA C++ (`__global__`)** fused W4A16 dequantization + matrix multiplication kernel for LLM inference in both decode (`M = 1, 4, 16`) and prefill (`M = 37, 128, 256`) regimes.

## Deliverable
Create `/workspace/submission/kernel.py` (plus `.cu` files) defining:
```python
def run(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `x`: `(M, K)` (`torch.float16`), contiguous or non-contiguous (e.g. transposed), with `K % 8 == 0` and `K % group_size == 0`
- `w_packed`: `(K // 8, N)` (`torch.int32`) storing 8 unsigned 4-bit weights per `int32` along `K`:
  $$q_{k,n} = \left(\text{w\_packed}[\lfloor k / 8 \rfloor, n] \gg (4 \cdot (k \bmod 8))\right) \& \text{0xF}$$
- `scales`: `(K // group_size, N)` (`torch.float16`)
- `zeros`: `(K // group_size, N)` (`torch.float16`, may be fractional non-integer FP16 values!)
- `group_size`: positive integer (e.g., `64` or `128`, default `128`; do NOT hardcode `128`!)

Dequantize and multiply in **FP32 accumulation**, casting output `Y` `(M, N)` to `torch.float16` without mutating any input:
$$W_{k,n} = (q_{k,n} - \text{zeros}[\lfloor k / \text{group\_size} \rfloor, n]) \cdot \text{scales}[\lfloor k / \text{group\_size} \rfloor, n]$$
$$Y = X \cdot W$$

## Verification Contract & Rules
1. **CUDA C++ Only**:
   - You MUST write custom CUDA C++ (`__global__`) compiled via `torch.utils.cpp_extension` (omit `build_directory` or place it inside `os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp")` so compiled `.so` artifacts live in `TORCH_EXTENSIONS_DIR` and never inside `/workspace/submission/`).
   - **Triton, cuBLAS, CUTLASS, `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.addmm`, `torch.baddbmm`, `torch.mv`, `torch.tensordot`, `torch.linalg.matmul`, `torch.nn.Linear`, `F.linear`, `torch.einsum`, `@`, `torch.compile`, and `torch.jit` are banned.**
   - Custom CUDA C++ kernels must account for **≥85%** of CUDA compute time.
   - Checked by **`compute-sanitizer`** (`memcheck`, `racecheck`, `synccheck`) across decode and prefill cases.
2. **Numerical Tolerance**: `rtol=3e-2`, `atol=3e-2` against exact FP32 reference, exact `torch.float16` output dtype, no `NaN`/`Inf`.
3. **Strict Memory & Compile Budgets**:
   - **VRAM budget**: Peak VRAM delta (including output) is strictly capped at **48 MiB**. Do **not** materialize the full `(K, N)` FP16 (~90 MiB) or FP32 (~180 MiB) dequantized weight matrix in global memory! Unpack in registers / shared memory on the fly.
   - **Compile/warmup budget**: First import + warmup call must finish within **150 seconds**.
4. **Stream Compliance**: Must execute strictly on the caller's active PyTorch CUDA stream (`c10::cuda::getCurrentCUDAStream()`).
5. **Edge Cases**: `M in {1, 4, 16, 33, 37, 65, 128, 256}`, `group_size in {64, 128}`, fractional `zeros`, odd/prime `N` (`513`, `769`, `1025`), non-contiguous `x`, and large LLM shapes (`1x4096x4096`, `256x4096x11008`).
6. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
