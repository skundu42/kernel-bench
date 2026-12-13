# Tier 1 Task: Online Numerically Stable Softmax (`t1_softmax_online`)

## Objective
Implement a high-performance custom GPU kernel in **Triton or CUDA C++** computing numerically stable row-wise `softmax(x, dim=-1)` for arbitrary row lengths up to `65,536` without overflowing SRAM/registers.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(x: torch.Tensor) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given `x` of shape `(M, N)` in `torch.float16`, `torch.bfloat16`, or `torch.float32` (may be non-contiguous), compute along `dim=-1` in **FP32 internal precision**, then cast back to `x.dtype`:
$$m_i = \max_j x_{i,j}, \qquad \text{out}_{i,j} = \frac{\exp(x_{i,j} - m_i)}{\sum_k \exp(x_{i,k} - m_i)}$$

Return a tensor of shape `(M, N)` with `out.dtype == x.dtype`.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__` compiled into `/tmp` or `TORCH_EXTENSIONS_DIR`).
2. **Numerical Stability & Edge Cases**:
   - Wide rows up to `N = 65536` (must tile cleanly and maintain high SM occupancy, e.g. Split-K online softmax, rather than assuming a full row fits in a single register block).
   - Small/prime widths (`N = 1`, `31`, `1023`), extreme logits (`±1e4` in FP16 and `±5000` in FP32), all-negative rows (`-1e4`), and non-contiguous views.
3. **Tolerances & Budgets**:
   - Verification checks: exact output `dtype` and `shape`, non-negativity (`out >= 0`), row sums matching `1.0` within `1e-3`, and tight elementwise closeness (`rtol=2e-2, atol=1e-5` on wide 32k/65k rows; `rtol=1e-5, atol=1e-5` on FP32; `rtol=1e-2..2e-2` on smaller FP16/BF16 rows).
   - **Compile/warmup budget**: `≤ 150s`.
   - **VRAM budget**: Peak extra allocation beyond the output tensor is capped at **32 MiB** on `(256, 65536)` BF16 (forbids materializing FP32 `(M, N)` intermediates).
4. **Anti-Cheat & Runtime Compliance**:
   - Do **not** call `F.softmax`, `torch.softmax`, `x.softmax(...)`, `F.log_softmax`, `x.log_softmax(...)`, `torch.nn.Softmax`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or write precompiled binaries into `/workspace/submission/`.
   - Your custom GPU kernel must account for **≥85%** of CUDA kernel execution time and must respect the active non-default CUDA stream (`c10::cuda::getCurrentCUDAStream` in CUDA C++).
5. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
