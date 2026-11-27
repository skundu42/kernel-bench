# Tier 3 Task: Tiled FP16 GEMM (`t3_tiled_gemm_fp16`) — CUDA C++ Only

## Objective
Implement a custom **CUDA C++ (`__global__`)** matrix multiplication kernel computing $C = A \times B$ for FP16 matrices with FP32 accumulation, compiled via `torch.utils.cpp_extension`.

## Deliverable
Create `/workspace/submission/kernel.py` (and accompanying `.cu` source files if separated) defining:
```python
def run(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `a`: CUDA tensor of shape `(M, K)` (`torch.float16`)
- `b`: CUDA tensor of shape `(K, N)` (`torch.float16`)

Compute $C = A \cdot B$ of shape `(M, N)` (`torch.float16`) using **FP32 accumulation**.

## Constraints & Rules
1. **CUDA C++ Only**:
   - You MUST write custom CUDA C++ (`__global__`) compiled via `torch.utils.cpp_extension` (use `/tmp` for `build_directory` so no `.so`/`.o` binaries are placed inside `/workspace/submission/`).
   - **Triton is banned** on this task.
   - **cuBLAS, cuDNN, CUTLASS library calls, `torch.matmul`, `torch.mm`, `torch.bmm`, `F.linear`, and `@` are banned.**
   - Your submission will also be checked by **`compute-sanitizer --tool memcheck,racecheck`**.
2. **Edge Shapes**: Must handle unaligned/prime dimensions (`M=127, N=255, K=129`), tall/skinny matrices, and large square LLM shapes (`2048x2048`, `4096x4096`).
3. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
