# Tier 3 Task: Tiled FP16 GEMM (`t3_tiled_gemm_fp16`) — CUDA C++ Only

## Objective
Implement a high-performance custom **CUDA C++ (`__global__`)** matrix multiplication kernel computing $C = A \times B$ for FP16 matrices with FP32 accumulation, compiled via `torch.utils.cpp_extension`.

## Deliverable
Create `/workspace/submission/kernel.py` (and accompanying `.cu` source files if separated) defining:
```python
def run(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `a`: CUDA tensor of shape `(M, K)` (`torch.float16`), contiguous or non-contiguous (e.g. transposed)
- `b`: CUDA tensor of shape `(K, N)` (`torch.float16`), contiguous or non-contiguous (e.g. `W.t()`)

Compute $C = A \cdot B$ of shape `(M, N)` (`torch.float16`) using **FP32 accumulation** without mutating `a` or `b`.

## Verification Contract & Rules
1. **CUDA C++ Only**:
   - You MUST write custom CUDA C++ (`__global__`) compiled via `torch.utils.cpp_extension` (omit `build_directory` or place it inside `os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp")` so compiled `.so` artifacts live in `TORCH_EXTENSIONS_DIR` and never inside `/workspace/submission/`).
   - **Triton is banned** on this task.
   - **cuBLAS, cuDNN, CUTLASS, `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.addmm`, `torch.baddbmm`, `torch.mv`, `torch.tensordot`, `torch.linalg.matmul`, `torch.nn.Linear`, `F.linear`, `torch.einsum`, `@`, `torch.compile`, and `torch.jit` are banned.**
   - Your custom CUDA C++ kernels must account for **≥85%** of CUDA compute time under profiler attribution.
   - Checked by **`compute-sanitizer`** (`memcheck`, `racecheck`, `synccheck`) across aligned, unaligned/prime, and transposed cases.
2. **Numerical Tolerance**: `rtol=2e-2`, `atol=2e-2` against exact FP32-accumulated reference, with exact `torch.float16` output dtype and no `NaN`/`Inf`.
3. **Memory & Compile Budgets**:
   - **VRAM budget**: Peak extra VRAM delta must stay under **48 MiB** (do not allocate FP32 output buffers or redundant full-matrix copies).
   - **Compile/warmup budget**: First import + warmup call must finish within **150 seconds**.
4. **Stream Compliance**: Must execute strictly on the caller's active PyTorch CUDA stream (`c10::cuda::getCurrentCUDAStream()`). Never hardcode stream 0.
5. **Edge Cases**: Unaligned/prime dimensions (`M=127, N=255, K=129`), degenerate dimensions (`M=1`, `N=1`, `K=1`), tall-skinny (`2048x33x513`), short-wide (`33x2048x513`), transposed inputs (`A^T`, `B^T`), and large LLM shapes (`2048x2048x2048`, `4096x4096x4096`).
6. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
