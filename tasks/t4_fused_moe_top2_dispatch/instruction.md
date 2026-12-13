# Tier 4 Task: Fused MoE Top-2 Routing + SwiGLU FFN (`t4_fused_moe_top2_dispatch`)

## Objective
Implement a high-performance custom GPU kernel suite in **Triton or CUDA C++** for Mixture-of-Experts (MoE) Top-2 routing, grouped SwiGLU expert MLP evaluation, and weighted token recombination without naive Python loops over experts/tokens or empty-expert overhead.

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
- `x`: `(T, D)` (`float16` or `bfloat16`), contiguous or non-contiguous
- `router_logits`: `(T, E)` (`float32`, `float16`, or `bfloat16`; contiguous or non-contiguous; `E >= 2`)
- `w1`: `(E, 2 * H, D)` (matching `x.dtype`, `[gate_proj; up_proj]` along axis 1)
- `w2`: `(E, D, H)` (matching `x.dtype`)

For each token $t \in [0, T)$, without mutating any input:
1. Select top-2 experts: `(vals, idx) = torch.topk(router_logits[t].float(), k=2, dim=-1)`
2. Normalize weights: `weights = softmax(vals, dim=-1)` (FP32)
3. For each selected expert $e \in \text{idx}$:
   $$\text{gate} = x_t W_{1,\text{gate}}[e]^T, \quad \text{up} = x_t W_{1,\text{up}}[e]^T$$
   $$\text{ffn}(x_t, e) = (\text{SiLU}(\text{gate}) \odot \text{up}) W_2[e]^T$$
4. Combine: $\text{out}_t = \sum_{r=0}^1 \text{weights}_r \cdot \text{ffn}(x_t, \text{idx}_r)$, cast to `x.dtype`.

## Verification Contract & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Numerical Tolerance**: `rtol=3e-2`, `atol=3e-2` against exact FP32 reference, exact matching `x.dtype`, no `NaN`/`Inf`.
3. **Memory & Compile Budgets**:
   - **VRAM budget**: Peak VRAM delta (including output) is capped at **96 MiB** (forbids upcasting expert weights to FP32 or expanding tokens densely across all `E` experts).
   - **Compile/warmup budget**: First import + warmup call must finish within **150 seconds**.
4. **Stream & Profiler Attribution**:
   - Must execute on the caller's active PyTorch CUDA stream (no hardcoded stream 0).
   - Custom GPU kernels must account for **≥80%** of CUDA compute time (small routing ops like `topk`/`argsort`/`bincount` are allowed, but the expert GEMMs and SwiGLU/combine MUST be custom kernels).
5. **Anti-Cheat**: Do **not** call `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.addmm`, `torch.baddbmm`, `F.linear`, `torch.nn.Linear`, `torch.einsum`, `@`, `torch.compile`, or `torch.jit`.
6. **Edge Cases**: `T = 1`, `T = 33`, `T = 2048`, `E in {2, 8, 16, 64}`, non-power-of-2 `D`/`H` (`D=384, H=768`), skewed routing (all tokens hitting 2 experts while others receive 0), `router_logits` in `fp16`/`bf16`/`fp32`, and non-contiguous inputs.
7. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
