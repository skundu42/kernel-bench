# Tier 2 Task: Fused NeoX RoPE for GQA Q & K (`t2_rope_fused_qk`)

## Objective
Implement a fused custom GPU kernel in **Triton or CUDA C++** that applies NeoX-style (half-split) Rotary Position Embeddings concurrently to Query (`q`) and Key (`k`) tensors under Grouped-Query Attention (`H_q >= H_kv`) with arbitrary `position_ids`.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## Mathematical Specification
Given:
- `q`: `(B, S, H_q, D)` (`float16` or `bfloat16`, may be non-contiguous, e.g. `(B, H, S, D).transpose(1, 2)` or strided slices)
- `k`: `(B, S, H_kv, D)` (matching dtype, `D` even, may be non-contiguous)
- `cos`: `(max_pos, D // 2)` (matching dtype **or `float32`**, may be non-contiguous)
- `sin`: `(max_pos, D // 2)` (matching dtype **or `float32`**, may have different strides from `cos`)
- `position_ids`: `(B, S)` (`int64`, non-negative indices `< max_pos`, may be non-contiguous)

For each `(b, s, h)` and `d in [0, D//2)` with `pos = position_ids[b, s]`, compute in **FP32 internal precision**:
$$x_1 = t[b, s, h, d], \qquad x_2 = t[b, s, h, d + D/2]$$
$$c = \cos[\text{pos}, d], \qquad s_{\text{val}} = \sin[\text{pos}, d]$$
$$y_1 = x_1 \cdot c - x_2 \cdot s_{\text{val}}, \qquad y_2 = x_2 \cdot c + x_1 \cdot s_{\text{val}}$$

Cast `q_out` to `q.dtype` and `k_out` to `k.dtype`. Do **not** mutate `q` or `k` in-place.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__` compiled into `/tmp` or `TORCH_EXTENSIONS_DIR`).
2. **Edge Cases**:
   - GQA (`H_q=32, H_kv=8`), MHA (`H_q == H_kv`), MQA (`H_kv == 1`), decode (`S = 1`), and non-power-of-2 even head dim (`D = 96` in addition to `64, 128, 256`).
   - FP32 `cos`/`sin` tables paired with BF16/FP16 `q`/`k`.
   - Non-contiguous `position_ids`, `(B, H, S, D).transpose(1, 2)` views, non-unit last-dim strides, and distinct `cos`/`sin` strides.
3. **Tolerances & Budgets**:
   - Verification tolerances: `rtol=2e-2, atol=2e-2` for both `q_out` and `k_out`, exact output `dtype` and `shape`.
   - **Compile/warmup budget**: `≤ 150s`.
   - **VRAM budget**: Peak extra allocation beyond `(q_out, k_out)` is capped at **32 MiB** on `(8, 2048, 32/8, 128)` BF16 (forbids materializing FP32 `(B, S, H, D)` intermediates).
4. **Anti-Cheat & Runtime Compliance**:
   - Do **not** mutate inputs, do **not** call `torch.compile`, `torch._inductor`, or `torch.jit`, and do **not** write precompiled binaries into `/workspace/submission/`.
   - Your custom GPU kernel must account for **≥85%** of CUDA kernel execution time and must respect the active non-default CUDA stream (`c10::cuda::getCurrentCUDAStream` in CUDA C++).
5. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
