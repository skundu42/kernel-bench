# Tier 3 Task: Segmented Inclusive Prefix Scan (`t3_segmented_prefix_scan`) — CUDA C++ Only

## Objective
Implement a high-performance custom **CUDA C++ (`__global__`)** segmented inclusive prefix sum over a flattened `values` tensor partitioned by CSR `offsets`, supporting `N=0`, empty segments, singletons, non-contiguous slices, and multi-million-element segments spanning thousands of thread blocks.

## Deliverable
Create `/workspace/submission/kernel.py` (plus `.cu` files if separated) defining:
```python
def run(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `values`: 1D CUDA tensor of shape `(N,)` (`torch.float32`), contiguous or strided (e.g. `values[::2]`)
- `offsets`: 1D CUDA tensor of shape `(S + 1,)` (`torch.int64`), non-decreasing with `offsets[0] == 0` and `offsets[S] == N`

For each segment $s \in [0, S)$ and $k \in [\text{offsets}[s], \text{offsets}[s+1])$:
$$\text{out}[k] = \sum_{j=\text{offsets}[s]}^{k} \text{values}[j]$$

When `N == 0`, return an empty `(0,)` `torch.float32` CUDA tensor without launching 0-grid kernels. Do not mutate `values` or `offsets`.

## Verification Contract & Rules
1. **CUDA C++ Only**:
   - You MUST write custom CUDA C++ (`__global__`) compiled via `torch.utils.cpp_extension` (omit `build_directory` or place it inside `os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp")` so compiled `.so` artifacts live in `TORCH_EXTENSIONS_DIR` and never inside `/workspace/submission/`).
   - **Triton, `torch.cumsum`, `.cumsum()`, `thrust::`, `cub::`, `torch.compile`, and `torch.jit` are banned.**
   - Custom CUDA C++ kernels must account for **≥85%** of CUDA compute time.
   - Checked by **`compute-sanitizer`** (`memcheck`, `racecheck`, `synccheck`) across skewed, empty (`N=0`), and non-contiguous cases.
2. **Numerical Tolerance**: `rtol=1e-3, atol=1e-3` (and `2e-3` on multi-block 150k inputs, `1e-4` on singletons/empty), exact `torch.float32` output dtype, no `NaN`/`Inf`.
3. **Memory & Compile Budgets**:
   - **VRAM budget**: Peak VRAM delta (including output) must stay under **24 MiB** (avoid materializing full `int64 seg_ids[N]` arrays or redundant copies).
   - **Compile/warmup budget**: First import + warmup call must finish within **150 seconds**.
4. **Stream Compliance**: Must execute strictly on the caller's active PyTorch CUDA stream (`c10::cuda::getCurrentCUDAStream()`).
5. **Edge Cases**: `N = 0`, all-empty segments, leading/middle/trailing empty segments (`offsets[s] == offsets[s+1]`), single segment (`S = 1`), singletons, non-contiguous `values`, and highly skewed segments (>1.5M elements in one segment alongside 1-element segments).
6. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
