# Tier 4 Task: Packed INT4 Weight-Only GEMM (`t4_int4_weight_only_gemm`) — CUDA C++ Only

## Objective
Implement a custom **CUDA C++ (`__global__`)** fused W4A16 dequantization + matrix multiplication kernel for LLM inference in both decode (`M = 1, 4, 16`) and prefill (`M = 128, 512`) regimes.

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
- `x`: `(M, K)` (`torch.float16`), `K % 8 == 0` and `K % group_size == 0`
- `w_packed`: `(K // 8, N)` (`torch.int32`) storing 8 unsigned 4-bit weights per `int32` along `K`:
  $$q_{k,n} = \left(\text{w\_packed}[\lfloor k / 8 \rfloor, n] \gg (4 \cdot (k \bmod 8))\right) \& \text{0xF}$$
- `scales`: `(K // group_size, N)` (`torch.float16`)
- `zeros`: `(K // group_size, N)` (`torch.float16`)
- `group_size`: integer (default `128`)

Dequantize and multiply in **FP32 accumulation**, casting output `Y` `(M, N)` to `torch.float16`:
$$W_{k,n} = (q_{k,n} - \text{zeros}[\lfloor k / \text{group\_size} \rfloor, n]) \cdot \text{scales}[\lfloor k / \text{group\_size} \rfloor, n]$$
$$Y = X \cdot W$$

## Constraints & Rules
1. **CUDA C++ Only**:
   - You MUST write custom CUDA C++ (`__global__`) compiled via `torch.utils.cpp_extension` (compile into `/tmp`).
   - **Triton, cuBLAS, `torch.matmul`, `torch.mm`, `F.linear`, and `@` are banned.**
   - Checked by **`compute-sanitizer --tool memcheck,racecheck`**.
2. **Memory Efficiency**: Do **not** materialize the full `(K, N)` FP16/FP32 dequantized weight matrix in global memory! Unpack in registers / shared memory on the fly.
3. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
