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
Given `x` of shape `(M, N)` in `torch.float16`, `torch.bfloat16`, or `torch.float32`, compute along `dim=-1` in **FP32 internal precision**, then cast back to `x.dtype`:
$$m_i = \max_j x_{i,j}, \qquad \text{out}_{i,j} = \frac{\exp(x_{i,j} - m_i)}{\sum_k \exp(x_{i,k} - m_i)}$$

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Edge Cases**:
   - Wide rows up to `N = 65536` (must tile cleanly rather than assuming the full row fits in a single register block!)
   - Small/prime widths (`N = 1`, `31`, `1023`), extreme logits (`±1e4`), and non-contiguous inputs.
3. **Anti-Cheat**:
   - Do **not** call `F.softmax`, `torch.softmax`, `x.softmax(...)`, `F.log_softmax`, `torch.compile`, or `torch.jit`.
   - Do **not** mutate input tensors.
4. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
