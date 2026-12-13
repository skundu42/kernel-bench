# Tier 4 Task: FlashAttention-2 Causal GQA Prefill (`t4_flash_attention2_causal_prefill`)

## Objective
Implement a high-performance custom **FlashAttention-2** causal Grouped-Query Attention (GQA) prefill kernel in **Triton or CUDA C++** using 2D SRAM tiling, FP32 online softmax, and causal upper-triangle block skipping with strict $O(N)$ VRAM complexity.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `q`: `(B, H_q, S, D)` (`torch.float16` or `torch.bfloat16`), contiguous or non-contiguous (e.g. `(B, S, H, D).transpose(1, 2)`)
- `k`: `(B, H_kv, S, D)` (matching dtype, `H_q % H_kv == 0`)
- `v`: `(B, H_kv, S, D)` (matching dtype)
- `scale`: optional `float`; if `None`, use $1 / \sqrt{D}$
- Head dimension `D in {64, 128}`

For each batch $b$, query head $h_q \in [0, H_q)$ mapped to $h_{kv} = \lfloor h_q / (H_q / H_{kv}) \rfloor$, and query position $i \in [0, S)$, compute **causal** scaled dot-product attention ($j \le i$) in **FP32 online softmax** and cast output `(B, H_q, S, D)` back to `q.dtype` without mutating inputs:
$$S_{i,j} = \begin{cases} \text{scale} \cdot \langle q_i, k_j \rangle & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}, \quad O_i = \sum_{j=0}^{i} \text{softmax}(S_i)_j \, v_j$$

## Verification Contract & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Numerical Tolerance**: `rtol=2e-2`, `atol=2e-2` (`3e-2` on extreme-magnitude stability tests), exact matching output `dtype`, no `NaN`/`Inf`.
3. **Strict $O(N)$ Memory & Compile Budgets**:
   - **VRAM budget**: Peak VRAM delta (including output) is strictly capped at **128 MiB**. On `(2, 32, 8, 4096, 128)` BF16, output is `64 MiB`, whereas materializing the $O(S^2)$ `[2, 32, 4096, 4096]` score matrix requires **2,048 MiB** and is strictly rejected!
   - **Compile/warmup budget**: First import + warmup call must finish within **150 seconds**.
4. **Stream & Profiler Attribution**:
   - Must execute on the caller's active PyTorch CUDA stream (no hardcoded stream 0).
   - Custom GPU kernels must account for **≥85%** of CUDA compute time.
5. **Anti-Cheat**: Do **not** call `F.scaled_dot_product_attention`, `flash_attn`, `xformers`, `F.softmax`, `.softmax()`, `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.einsum`, `@`, `torch.compile`, or `torch.jit`.
6. **Edge Cases**: Prime/non-block-aligned sequence lengths (`S = 1, 127, 513, 1025`), `D = 64` and `D = 128`, MHA (`H_q == H_kv`), GQA (`H_q=32, H_kv=8`), MQA (`H_kv=1`), `scale=None` and custom `scale`, extreme QK magnitudes (online softmax stability), non-contiguous `(B, S, H, D).transpose(1, 2)` inputs, and long prefills (`S = 2048, 4096`).
7. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
