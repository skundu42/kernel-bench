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
- `q`: `(B, S, H_q, D)` (`float16` or `bfloat16`)
- `k`: `(B, S, H_kv, D)` (matching dtype, `D` even)
- `cos`: `(max_pos, D // 2)` (matching dtype or `float32`)
- `sin`: `(max_pos, D // 2)` (matching dtype or `float32`)
- `position_ids`: `(B, S)` (`int64`, non-negative indices `< max_pos`)

For each `(b, s, h)` and `d in [0, D//2)` with `pos = position_ids[b, s]`, compute in **FP32 internal precision**:
$$x_1 = t[b, s, h, d], \qquad x_2 = t[b, s, h, d + D/2]$$
$$c = \cos[\text{pos}, d], \qquad s_{\text{val}} = \sin[\text{pos}, d]$$
$$y_1 = x_1 \cdot c - x_2 \cdot s_{\text{val}}, \qquad y_2 = x_2 \cdot c + x_1 \cdot s_{\text{val}}$$

Cast `q_out` to `q.dtype` and `k_out` to `k.dtype`. Do **not** mutate `q` or `k` in-place.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Edge Cases**: GQA ratios (`H_q=32, H_kv=8`), non-contiguous `position_ids` (e.g. decode or KV-cache offsets), `D in {64, 128, 256}`, non-contiguous `q`/`k` slices.
3. **Anti-Cheat**: Do not mutate inputs, do not call `torch.compile`/`torch.jit`.
4. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
