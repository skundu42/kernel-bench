# Tier 2 Task: Fused Chunked Cross-Entropy Forward + Backward (`t2_fused_cross_entropy_fwd_bwd`)

## Objective
Implement a memory-efficient custom GPU kernel in **Triton or CUDA C++** computing both Cross-Entropy loss (mean reduction with `ignore_index`) and `dlogits` for large LLM vocabularies (`V` up to `128,256`) **without** materializing `[N, V]` FP32 probabilities.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## Mathematical Specification
Given:
- `logits`: `(N, V)` (`float16` or `bfloat16`, may be non-contiguous)
- `targets`: `(N,)` (`int64`, may be non-contiguous)
- `ignore_index`: integer label to ignore (default `-100`, must be respected dynamically—not hardcoded!)

Let $I = \{i \in [0, N) \mid \text{targets}_i \ne \text{ignore\_index}\}$ and $M = |I|$.
- If $M = 0$: return `loss = torch.zeros((), dtype=torch.float32)` and `dlogits = torch.zeros_like(logits)`.
- Otherwise, in **FP32 internal precision**:
  $$\text{lse}_i = \log \sum_{v=0}^{V-1} \exp(\text{logits}_{i,v})$$
  $$\text{loss} = \frac{1}{M} \sum_{i \in I} (\text{lse}_i - \text{logits}_{i, \text{targets}_i}) \quad (\text{scalar float32})$$
  $$\text{dlogits}_{i,v} = \begin{cases} \frac{1}{M}\left(\exp(\text{logits}_{i,v} - \text{lse}_i) - \mathbb{I}[v = \text{targets}_i]\right) & i \in I \\ 0 & i \notin I \end{cases}$$
Cast `dlogits` to `logits.dtype`.

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__` compiled into `/tmp` or `TORCH_EXTENSIONS_DIR`).
2. **Strict Memory Budget**: Extra VRAM beyond `dlogits` itself is capped at **64 MiB** on `(N=2048, V=128256)` BF16 (total budget ~565 MiB). Materializing `[N, V]` FP32 `log_softmax`/`softmax` or copying non-contiguous `logits` via `.contiguous()` will fail the memory gate!
3. **Numerical Stability & Edge Cases**:
   - Mixed and all-ignored batches, varying `ignore_index` (e.g., `-100`, `-1`, `0`), `N = 1`, prime vocab (`1009`), large vocab (`32,000`, `128,256`), extreme logits (`±1e4` in FP16), and non-contiguous `logits`.
   - Avoid host-device `.item()` synchronization in the fast path so GPU pipelines stay asynchronous.
4. **Tolerances & Budgets**:
   - Verification checks: exact `dtype` (`loss` is 0-D `float32`, `dlogits` matches `logits.dtype`) and `shape`, `loss` within `rtol=1e-2, atol=1e-2`, scaled `dlogits * num_valid` within `rtol=2e-2, atol=1e-5`, and non-target gradient L1 mass within 5% of reference.
   - **Compile/warmup budget**: `≤ 150s`.
5. **Anti-Cheat & Runtime Compliance**:
   - Do **not** call `F.cross_entropy`, `F.nll_loss`, `F.log_softmax`, `F.softmax`, `.softmax()`, `.log_softmax()`, `torch.nn.CrossEntropyLoss`, `torch.autograd.grad`, `.backward()`, `torch.compile`, `torch._inductor`, or `torch.jit`.
   - Do **not** mutate input tensors or write precompiled binaries into `/workspace/submission/`.
   - Your custom GPU kernel must account for **≥85%** of CUDA kernel execution time and must respect the active non-default CUDA stream (`c10::cuda::getCurrentCUDAStream` in CUDA C++).
6. **Local Testing**:
   Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
