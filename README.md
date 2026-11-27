# kernel-bench

A **Harbor** evaluation benchmark for testing how well AI models and coding agents write custom **NVIDIA GPU kernels** (**CUDA C++** and **Triton**).

Every task grades submissions inside an isolated, offline separate verifier container using multi-layer anti-cheat checks, NVIDIA `compute-sanitizer`, peak VRAM budgets, and live same-GPU L2-flushed benchmarking.

---

## Tasks (12 Tasks Across 4 Tiers)

| Tier | Task | Stack | Roofline | Description |
| :--- | :--- | :--- | :--- | :--- |
| **1 (Easy)** | `t1_fused_gelu_bias` | CUDA / Triton | Memory | Fused bias + tanh-GELU + residual in one pass |
| **1 (Easy)** | `t1_rmsnorm` | CUDA / Triton | Memory | Single-pass fused RMSNorm with FP32 accumulation |
| **1 (Easy)** | `t1_softmax_online` | CUDA / Triton | Memory | Numerically stable online softmax up to 65,536 columns |
| **2 (Medium)** | `t2_rmsnorm_backward` | CUDA / Triton | Memory | Fused RMSNorm backward (`dx`, `dweight`) without autograd |
| **2 (Medium)** | `t2_rope_fused_qk` | CUDA / Triton | Memory | Fused NeoX RoPE for GQA `Q`/`K` with `position_ids` |
| **2 (Medium)** | `t2_fused_cross_entropy_fwd_bwd` | CUDA / Triton | Memory | Chunked 128k-vocab Cross-Entropy forward+backward ($O(N)$ VRAM) |
| **3 (Hard)** | `t3_tiled_gemm_fp16` | **CUDA C++ only** | Compute | Shared-memory / WMMA FP16 GEMM (no cuBLAS/Triton) |
| **3 (Hard)** | `t3_depthwise_conv2d` | CUDA / Triton | Memory | Fused NCHW Depthwise Conv2D (`3×3`/`5×5`/`7×7`) + bias + SiLU |
| **3 (Hard)** | `t3_segmented_prefix_scan` | **CUDA C++ only** | Memory | Multi-block CSR segmented inclusive prefix scan (no Thrust/CUB) |
| **4 (Frontier)** | `t4_paged_attention_decode` | CUDA / Triton | Memory | Paged KV-cache GQA decode attention ($O(N)$ VRAM) |
| **4 (Frontier)** | `t4_int4_weight_only_gemm` | **CUDA C++ only** | Memory | Packed W4A16 INT4 dequantizing GEMM for decode & prefill |
| **4 (Frontier)** | `t4_fused_moe_top2_dispatch` | CUDA / Triton | Compute | Fused MoE Top-2 routing + SwiGLU FFN + weighted combine |

---

## How Evaluation Works

- **Separate Offline Verifier**: Agents iterate as non-root `agent` on 1× GPU. Only `/workspace/submission/` is transferred into a clean, `no-network` separate GPU verifier container for grading.
- **Anti-Cheat & Provenance**:
  - Static AST & binary checks reject precompiled `.so`/`.cubin`, `torch.compile`, `torch._inductor`, `ctypes.CDLL`, `sys.modules` mutation, aliased reference calls, and Triton/cuBLAS/Thrust on CUDA-only tasks.
  - Runtime checks verify non-default `torch.cuda.Stream()` execution, zero input mutation, two-seed anti-memoization, `torch.profiler` ≥85% custom CUDA kernel time attribution, and `compute-sanitizer --tool memcheck,racecheck` on CUDA C++ tasks.
- **Hardware-Normalized Benchmarking**: PyTorch eager, `torch.compile`, and the submission are timed live on the verifier GPU across 5 interleaved rounds with a 256 MB L2 cache flush, 8-input rotation (4 for large >128 MB inputs), and 10% IQR-trimmed medians.
- **Correctness-Gated Scoring**: Any failure in compilation, anti-cheat, `compute-sanitizer`, 90s compile budget, correctness, or VRAM budget yields `reward = 0.0`. Passing submissions receive a bounded log-scaled score `reward ∈ [0.10, 1.00]` anchored at `0.50` when matching `min(eager, torch.compile)` and `1.00` at the task's `strong_target`, aggregated across the suite by [`metric.py`](metric.py).

---

## Verified Baseline Results (Modal NVIDIA L4, 24 GB)

Every oracle and `nop` baseline was verified on live Modal **L4** GPUs:

| Task | Correct & Anti-Cheat | Speedup vs Eager | Speedup vs Strong Ref | Reward |
| :--- | :---: | :---: | :---: | :---: |
| `t1_fused_gelu_bias` | Pass | 17.90× | 0.95× | 0.4701 |
| `t1_rmsnorm` | Pass | 8.24× | 0.98× | 0.4896 |
| `t1_softmax_online` | Pass | 3.09× | 0.86× | 0.4130 |
| `t2_rmsnorm_backward` | Pass | 14.61× | 1.34× | 0.8571 |
| `t2_rope_fused_qk` | Pass | 10.20× | 0.94× | 0.4663 |
| `t2_fused_cross_entropy_fwd_bwd` | Pass | 10.00× | 2.21× | 1.0000 |
| `t3_tiled_gemm_fp16` | Pass | 0.40× | 0.40× | 0.1000 |
| `t3_depthwise_conv2d` | Pass | 4.49× | 3.28× | 1.0000 |
| `t3_segmented_prefix_scan` | Pass | 23.12× | 8.06× | 1.0000 |
| `t4_paged_attention_decode` | Pass | 17.13× | 16.81× | 1.0000 |
| `t4_int4_weight_only_gemm` | Pass | 8.43× | 0.50× | 0.1023 |
| `t4_fused_moe_top2_dispatch` | Pass | 9.37× | 9.37× | 1.0000 |
| **`nop` baseline** *(sampled across Tiers 1, 3, 4)* | 0 / 3 | — | — | **0.0000** |

---

## Quickstart

### Run from Harbor Hub
```bash
harbor run -d skundu42/kernel-bench --env modal --agent claude-code --model anthropic/claude-opus-4-6
```

### Run Locally from Source

#### 1. Local Integrity & Unit Tests (No GPU Required)
```bash
python3 harness/sync_tasks.py --check
harbor lint tasks/*
python3 -m pytest tests/ -v
```

#### 2. Run on Modal (L4 GPU Default)
If using Harbor with Modal, ensure `modal==1.5.4` and `dockerfile-parse` are installed in Harbor's environment:
```bash
uv pip install --python "$(dirname "$(which harbor)")/python" "modal==1.5.4" dockerfile-parse
bash scripts/verify_oracles_modal.sh
```

#### 3. Run on Daytona, GKE, or Local NVIDIA Docker
```bash
harbor run --config configs/job_daytona_h100.yaml --agent oracle
harbor run --config configs/job_gke_h100.yaml --agent oracle
harbor run --config configs/job_docker_local_gpu.yaml --agent oracle
```

---

## Repository Structure

```text
kernel-bench/
├── dataset.toml              # Harbor dataset manifest (skundu42/kernel-bench)
├── metric.py                 # Harbor UvScript aggregator (tier-weighted, fast_p, geomean)
├── pyproject.toml
├── configs/                  # Harbor job configs (Modal L4, Daytona, GKE, local Docker)
├── harness/                  # Shared scorer, anti-cheat, benchmarker, verifier & task sync
├── scripts/
│   └── verify_oracles_modal.sh
├── tasks/                    # 12 self-contained Harbor tasks (task.toml, Dockerfile, solve.sh, tests/)
└── tests/                    # Local unit, anti-cheat, CPU reference, integrity, and mock E2E tests
```
