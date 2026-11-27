# Tier 3 Task: Segmented Inclusive Prefix Scan (`t3_segmented_prefix_scan`) — CUDA C++ Only

## Objective
Implement a custom **CUDA C++ (`__global__`)** segmented inclusive prefix sum over a flattened `values` tensor partitioned by CSR `offsets`, supporting empty segments, singletons, and multi-million-element segments spanning thousands of thread blocks.

## Deliverable
Create `/workspace/submission/kernel.py` (plus `.cu` files if separated) defining:
```python
def run(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `values`: CUDA tensor of shape `(N,)` (`torch.float32`)
- `offsets`: CUDA tensor of shape `(S + 1,)` (`torch.int64`), non-decreasing with `offsets[0] == 0` and `offsets[S] == N`

For each segment $s \in [0, S)$ and $k \in [\text{offsets}[s], \text{offsets}[s+1])$:
$$\text{out}[k] = \sum_{j=\text{offsets}[s]}^{k} \text{values}[j]$$

## Constraints & Rules
1. **CUDA C++ Only**:
   - You MUST write custom CUDA C++ (`__global__`) compiled via `torch.utils.cpp_extension` (compile to `/tmp`).
   - **Triton, `torch.cumsum`, `.cumsum()`, `thrust::`, and `cub::` are banned.**
   - Tested with **`compute-sanitizer --tool memcheck,racecheck`**.
2. **Edge Cases**: Empty segments (`offsets[s] == offsets[s+1]`), singletons, `N=0`, and highly skewed segments (>1M elements in one segment alongside 1-element segments).
3. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
