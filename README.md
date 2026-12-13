# kernel-bench

A **Harbor** evaluation benchmark for testing how well AI models and coding agents write custom **NVIDIA GPU kernels** (**CUDA C++** and **Triton**).

Every task grades submissions inside an isolated, offline (`no-network`) separate verifier container using unprivileged process-isolated execution, multi-layer static/binary/symbol/profiler anti-cheat enforcement, deterministic non-default CUDA stream verification, NVIDIA `compute-sanitizer`, peak VRAM budgets, ridge-point roofline accounting, and live same-GPU L2-flushed benchmarking.

---

## Tasks (16 Tasks Across 4 Tiers)

| Tier | Task | Stack | Roofline | Description |
| :--- | :--- | :--- | :--- | :--- |
| **1 (Easy)** | `t1_fused_gelu_bias` | CUDA / Triton | Memory | Fused bias + tanh-GELU + residual in one pass |
| **1 (Easy)** | `t1_fused_residual_layernorm` | CUDA / Triton | Memory | Fused residual-add + numerically stable LayerNorm `(normed, residual_out)` |
| **1 (Easy)** | `t1_rmsnorm` | CUDA / Triton | Memory | Single-pass fused RMSNorm with FP32 accumulation |
| **1 (Easy)** | `t1_softmax_online` | CUDA / Triton | Memory | Numerically stable online softmax up to 65,536 columns |
| **2 (Medium)** | `t2_batched_topk_vocab` | **CUDA C++ only** | Memory | Batched row-wise Top-K (`K ∈ {1..64}`) over up to 128k vocab (no Thrust/CUB) |
| **2 (Medium)** | `t2_fused_cross_entropy_fwd_bwd` | CUDA / Triton | Memory | Chunked 128k-vocab Cross-Entropy forward+backward ($O(N)$ VRAM) |
| **2 (Medium)** | `t2_rmsnorm_backward` | CUDA / Triton | Memory | Fused RMSNorm backward (`dx`, `dweight`) without autograd |
| **2 (Medium)** | `t2_rope_fused_qk` | CUDA / Triton | Memory | Fused NeoX RoPE for GQA/MHA/MQA `Q`/`K` with `position_ids` |
| **3 (Hard)** | `t3_depthwise_conv2d` | CUDA / Triton | Memory | Fused NCHW Depthwise Conv2D (`3×3`/`5×5`/`7×7`) + bias + SiLU |
| **3 (Hard)** | `t3_int8_scaled_gemm` | CUDA / Triton | Compute | Per-row/per-channel scaled W8A8 INT8 GEMM (`INT32` accum) + bias epilogue |
| **3 (Hard)** | `t3_segmented_prefix_scan` | **CUDA C++ only** | Memory | Multi-block CSR segmented inclusive prefix scan incl. `N=0`/empty segments (no Thrust/CUB) |
| **3 (Hard)** | `t3_tiled_gemm_fp16` | **CUDA C++ only** | Compute | Tensor Core / shared-memory FP16 GEMM with FP32 accumulation (no cuBLAS/Triton) |
| **4 (Frontier)** | `t4_flash_attention2_causal_prefill` | CUDA / Triton | Compute | FlashAttention-2 causal GQA/MHA/MQA prefill ($O(N)$ VRAM, no SDPA) |
| **4 (Frontier)** | `t4_fused_moe_top2_dispatch` | CUDA / Triton | Compute | Fused MoE Top-2 routing + SwiGLU FFN + weighted combine |
| **4 (Frontier)** | `t4_int4_weight_only_gemm` | **CUDA C++ only** | Mixed | Packed W4A16 INT4 dequantizing GEMM for decode & prefill (48 MiB VRAM cap) |
| **4 (Frontier)** | `t4_paged_attention_decode` | CUDA / Triton | Memory | Paged KV-cache GQA decode attention ($O(N)$ VRAM) |

---

## How Evaluation Works

- **Separate Offline Verifier & Process Isolation**:
  - Agents iterate as non-root `agent` on 1× GPU. Only `/workspace/submission/` is transferred into a clean, `no-network` separate GPU verifier container.
  - Inside the verifier, the trusted coordinator (`root`) keeps `/tests` and `/logs/verifier` `0700`, stages `/workspace/submission` read-only, and runs untrusted submission code in an isolated unprivileged `runner` subprocess (`PR_SET_NO_NEW_PRIVS`, scrubbed env, `PYTHONDONTWRITEBYTECODE=1`) paused via `SIGSTOP`/`SIGCONT` during reference rounds so submissions cannot tamper with `sys.modules`, hidden references, or baseline timings.
- **Multi-Layer Anti-Cheat & Provenance**:
  - **Static & Binary Inspection**: Rejects symlinks, `__pycache__`/`.pyc`, `.ptx`, and binary magic bytes (`ELF`, CUDA fatbin, `ar`, `ZIP`, Mach-O) regardless of filename; full Python AST alias-tracking & attribute auditing; string-literal-aware C++/CUDA preprocessor-normalized token scanning; and post-compile `.so` symbol/device auditing via `nm -D -u -C` + `cuobjdump --dump-elf-symbols` / `--dump-ptx`.
  - **Runtime, Stream & Sanitizer Gates**: Deterministic non-default CUDA stream compliance (`torch.cuda._sleep` + NaN-poisoned input buffers + `done_evt.synchronize()` only), input immutability checks, two-seed anti-memoization, allowlist-anchored `torch.profiler` custom CUDA kernel attribution (separating `aten_builtin` and vendor `banned_compute` from submission kernels, plus profiler-vs-benchmark latency consistency), and NVIDIA `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`) on all CUDA C++ submissions with correctness verification inside the sanitized run.
- **Hardware-Normalized Benchmarking & Roofline Accounting**:
  - Live same-GPU benchmarking against eager and `torch.compile` (or native cuBLAS / SDPA / `torch._int_mm` strong references) across 6 balanced Latin-square interleaved rounds (+3 adaptive rounds when `CV > 5%`) on a dedicated non-default `bench_stream`, with `>= max(2.5×L2, 128 MB)` L2 cache flush, GPU boost-clock warmup, Tukey IQR outlier filtering, synced wall-clock consistency checks, and scale-preserving in-place `data_ptr()`-preserving anti-cache verification.
  - True ridge-point roofline utilization (`max(t_mem, t_compute) / t_actual`) reported alongside an empirical STREAM + FP16 GEMM calibration probe on the verifier GPU.
- **Correctness-Gated Scoring**:
  - Any failure in static/runtime anti-cheat, compilation, 150s hard compile budget, `compute-sanitizer`, hidden correctness, or peak VRAM budget yields `reward = 0.0` (with downstream skipped gates strictly `0`).
  - Passing submissions receive a bounded piecewise log-scaled score `reward ∈ [0.10, 1.00]` anchored at `(eager_floor, mid_ratio, strong_target)` and aggregated across the suite by [`metric.py`](metric.py).

---

## Verified Baseline Results (Modal NVIDIA L4, 24 GB)

Every oracle (`16 / 16` pass rate, `mean_reward = 0.8202`, `difficulty_weighted_reward = 0.8476`, geomean `4.63×` vs eager / `1.31×` vs strong ref, mean timing CV `4.57%`) and `nop` baseline (`0 / 4` across Tiers 1–4, `0.0000`) was verified live on Modal **NVIDIA L4** GPUs:

| Task | Correct & Anti-Cheat | Speedup vs Eager | Speedup vs Strong Ref | Roofline (Empirical) | Timing CV | Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `t1_fused_gelu_bias` | Pass | 17.28× | 0.91× | 69% (89%) | 1.30% | 0.7210 |
| `t1_fused_residual_layernorm` | Pass | 9.74× | 1.02× | 74% (96%) | 2.00% | 0.9001 |
| `t1_rmsnorm` | Pass | 8.15× | 0.99× | 76% (99%) | 1.48% | 0.8596 |
| `t1_softmax_online` | Pass | 3.04× | 0.87× | 77% (99%) | 2.44% | 0.6365 |
| `t2_batched_topk_vocab` | Pass | 0.96× | 0.96× | 14% (18%) | 0.96% | 0.4781 |
| `t2_fused_cross_entropy_fwd_bwd` | Pass | 7.33× | 2.23× | 87% (100%) | 0.65% | 1.0000 |
| `t2_rmsnorm_backward` | Pass | 14.95× | 1.37× | 67% (87%) | 1.44% | 0.8908 |
| `t2_rope_fused_qk` | Pass | 10.27× | 0.94× | 73% (94%) | 0.96% | 0.4665 |
| `t3_depthwise_conv2d` | Pass | 2.80× | 2.23× | 53% (68%) | 4.90% | 1.0000 |
| `t3_int8_scaled_gemm` | Pass | 2.11× | 0.86× | 75% (100%) | 9.78% | 0.7597 |
| `t3_segmented_prefix_scan` | Pass | 4.65× | 1.28× | 46% (60%) | 6.16% | 0.8067 |
| `t3_tiled_gemm_fp16` | Pass | 0.90× | 0.90× | 43% (70%) | 15.68% | 1.0000 |
| `t4_flash_attention2_causal_prefill` | Pass | 0.89× | 0.89× | 41% (67%) | 4.71% | 0.6984 |
| `t4_fused_moe_top2_dispatch` | Pass | 2.78× | 2.78× | 36% (46%) | 0.98% | 1.0000 |
| `t4_int4_weight_only_gemm` | Pass | 29.35× | 1.76× | 35% (49%) | 19.35% | 0.9060 |
| `t4_paged_attention_decode` | Pass | 5.51× | 3.66× | 74% (93%) | 0.38% | 1.0000 |
| **`nop` baseline** *(sampled across Tiers 1–4)* | 0 / 4 | — | — | — | — | **0.0000** |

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
├── .github/workflows/ci.yml  # Automated lint, sync, and pytest CI
├── dataset.toml              # Harbor dataset manifest (skundu42/kernel-bench, 16 tasks)
├── metric.py                 # Harbor UvScript aggregator (tier-weighted, fast_p, strong fast_p, CV)
├── pyproject.toml
├── configs/                  # Harbor job configs (Modal L4, Daytona H100, GKE H100, local Docker)
├── harness/                  # Shared anti-cheat, isolated worker, benchmarker, scoring, templates & sync
├── scripts/
│   └── verify_oracles_modal.sh
├── tasks/                    # 16 self-contained Harbor tasks (4 per tier: task.toml, Dockerfile, solve.sh, tests/)
└── tests/                    # Local unit, anti-cheat, benchmarker, CPU reference parity, integrity & mock E2E tests
```
