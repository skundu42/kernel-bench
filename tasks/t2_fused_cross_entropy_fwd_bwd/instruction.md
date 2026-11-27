# Tier 2 Task: Fused Chunked Cross-Entropy Forward + Backward (`t2_fused_cross_entropy_fwd_bwd`)

## Objective
Implement a memory-efficient custom GPU kernel in **Triton or CUDA C++** computing both Cross-Entropy loss (mean reduction with `ignore_index`) and `dlogits` for large LLM vocabularies (`V` up to `128,256`) **without** materializing `[N, V]` FP32 probabilities.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

## Mathematical Specification
Given:
- `logits`: `(N, V)` (`float16` or `bfloat16`)
- `targets`: `(N,)` (`int64`)
- `ignore_index`: integer label to ignore (default `-100`)

Let $I = \{i \in [0, N) \mid \text{targets}_i \ne \text{ignore\_index}\}$ and $M = |I|$.
- If $M = 0$: return `loss = torch.zeros((), dtype=torch.float32)` and `dlogits = torch.zeros_like(logits)`.
- Otherwise, in **FP32 internal precision**:
  $$\text{lse}_i = \log \sum_{v=0}^{V-1} \exp(\text{logits}_{i,v})$$
  $$\text{loss} = \frac{1}{M} \sum_{i \in I} (\text{lse}_i - \text{logits}_{i, \text{targets}_i}) \quad (\text{scalar float32})$$
  $$\text{dlogits}_{i,v} = \begin{cases} \frac{1}{M}\left(\exp(\text{logits}_{i,v} - \text{lse}_i) - \mathbb{I}[v = \text{targets}_i]\right) & i \in I \\ 0 & i \notin I \end{cases}$$
Cast `dlogits` to `logits.dtype`.

## Constraints & Rules
1. **Strict Memory Budget**: Extra VRAM beyond `dlogits` itself is capped at **64 MB** on `(N=4096, V=128256)`. Materializing `[N, V]` FP32 `log_softmax` or `softmax` will fail the memory gate!
2. **Edge Cases**: `ignore_index` mixed and all-ignored batches, large vocab (`128,256`), prime vocab (`1009`).
3. **Anti-Cheat**: Do **not** call `F.cross_entropy`, `F.nll_loss`, `F.log_softmax`, `F.softmax`, `torch.autograd.grad`, `.backward()`, or `torch.compile`.
4. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
