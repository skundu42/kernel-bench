# Tier 4 Task: Fused MoE Top-2 Routing + SwiGLU FFN (`t4_fused_moe_top2_dispatch`)

## Objective
Implement a high-performance custom GPU kernel suite in **Triton or CUDA C++** for Mixture-of-Experts (MoE) Top-2 routing, grouped SwiGLU expert MLP evaluation, and weighted token recombination without naive Python loops over tokens or empty-expert overhead.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `x`: `(T, D)` (`float16` or `bfloat16`)
- `router_logits`: `(T, E)` (`float32` or matching dtype)
- `w1`: `(E, 2 * H, D)` (`[gate_proj; up_proj]` along axis 1)
- `w2`: `(E, D, H)`

For each token $t \in [0, T)$:
1. Select top-2 experts: `(vals, idx) = torch.topk(router_logits[t].float(), k=2, dim=-1)`
2. Normalize weights: `weights = softmax(vals, dim=-1)` (FP32)
3. For each selected expert $e \in \text{idx}$:
   $$\text{gate} = x_t W_{1,\text{gate}}[e]^T, \quad \text{up} = x_t W_{1,\text{up}}[e]^T$$
   $$\text{ffn}(x_t, e) = (\text{SiLU}(\text{gate}) \odot \text{up}) W_2[e]^T$$
4. Combine: $\text{out}_t = \sum_{r=0}^1 \text{weights}_r \cdot \text{ffn}(x_t, \text{idx}_r)$, cast to `x.dtype`.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Edge Cases**: Skewed routing (all tokens hitting 1–2 experts while other experts receive 0 tokens), `T = 1` and `T = 2048`, `E in {8, 16}`, non-aligned `T = 33`.
3. **Anti-Cheat**: Do **not** call `torch.compile` or `torch.jit`, and your custom GPU kernels must perform >=85% of CUDA compute time (no delegating the entire MoE to per-token PyTorch `torch.matmul` loops).
4. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
