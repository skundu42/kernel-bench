"""Hidden verifier specification for t2_batched_topk_vocab."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness.anticheat import StaticAuditConfig
from harness.scoring import TaskScoringConfig
from harness.verifier_core import (
    BenchmarkCase,
    CorrectnessCase,
    TaskSpec,
    run_sanitizer_probe,
    run_verification,
)


def ref_fn(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    values, indices = torch.topk(logits, k, dim=-1, largest=True, sorted=True)
    return values.to(logits.dtype), indices.to(torch.int64)


def _make_inputs(
    b: int,
    v: int,
    k: int,
    dtype,
    seed: int,
    *,
    ties: bool = False,
    extreme_neg: bool = False,
    non_contig: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if ties:
        # Heavy duplicates + constant row 0 to stress tie handling and index uniqueness
        raw = torch.randint(-8, 8, (b, v), generator=g, dtype=torch.int32).float() * 0.5
        if b >= 1:
            raw[0] = -3.25
        logits = raw.to(device=dev, dtype=dtype)
    elif extreme_neg:
        scale = 10000.0 if dtype in (torch.float16, torch.bfloat16) else 1e6
        raw = -torch.abs(torch.randn((b, v), generator=g, dtype=torch.float32) * scale)
        if dtype == torch.float16:
            raw = raw.clamp(-65000.0, -1.0)
        logits = raw.to(device=dev, dtype=dtype)
    elif non_contig:
        logits = torch.randn((b, v * 2), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)[:, ::2]
    else:
        logits = torch.randn((b, v), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    return (logits, k)


def _make_topk_case(
    name: str,
    b: int,
    v: int,
    k: int,
    dtype,
    *,
    ties: bool = False,
    extreme_neg: bool = False,
    non_contig: bool = False,
) -> CorrectnessCase:
    last_logits: list[torch.Tensor] = []

    def _factory(seed: int):
        inputs = _make_inputs(
            b, v, k, dtype, seed, ties=ties, extreme_neg=extreme_neg, non_contig=non_contig
        )
        last_logits.clear()
        last_logits.append(inputs[0])
        return inputs

    def _check(out, ref):
        if not isinstance(out, tuple) or len(out) != 2:
            return False, "Expected tuple (values, indices)"
        out_vals, out_idx = out
        ref_vals, ref_idx = ref

        if type(out_vals) is not torch.Tensor or type(out_idx) is not torch.Tensor:
            return False, "Both outputs must be torch.Tensor"
        if out_vals.shape != ref_vals.shape:
            return False, f"values shape {tuple(out_vals.shape)} != expected {tuple(ref_vals.shape)}"
        if out_vals.dtype != ref_vals.dtype:
            return False, f"values dtype {out_vals.dtype} != expected {ref_vals.dtype}"
        if out_idx.shape != ref_idx.shape:
            return False, f"indices shape {tuple(out_idx.shape)} != expected {tuple(ref_idx.shape)}"
        if out_idx.dtype != torch.int64:
            return False, f"indices dtype {out_idx.dtype} != expected torch.int64"
        if not torch.isfinite(out_vals).all():
            return False, "values contains non-finite entries"

        # Exact value match in descending order (Top-K is pure selection, zero arithmetic error)
        if not torch.equal(out_vals, ref_vals):
            max_abs = float((out_vals.float() - ref_vals.float()).abs().max().item()) if out_vals.numel() else 0.0
            return False, f"values do not match exact sorted top-k reference (max_abs={max_abs:.5g})"

        # Indices must be in-bounds [0, V) and strictly unique per row
        if out_idx.numel() > 0:
            min_i = int(out_idx.min().item())
            max_i = int(out_idx.max().item())
            if min_i < 0 or max_i >= v:
                return False, f"indices out of bounds: min={min_i}, max={max_i}, V={v}"
            if k > 1:
                sorted_idx, _ = torch.sort(out_idx, dim=-1)
                if not bool((sorted_idx[:, 1:] > sorted_idx[:, :-1]).all().item()):
                    return False, "duplicate indices found within a row"

            # Verify logits[row, indices] == values
            if last_logits and last_logits[0].shape == (b, v):
                gathered = torch.gather(last_logits[0], 1, out_idx)
                if not torch.equal(gathered, out_vals):
                    return False, "logits[row, indices] != returned values"
        return True, "ok"

    return CorrectnessCase(name=name, input_factory=_factory, custom_check=_check)


def build_spec() -> TaskSpec:
    # Outputs for (32, 128256, K=16) are tiny (~5 KiB); cap total peak delta at 16 MiB
    # to forbid materializing full [B, V] int64 index or FP32 sort buffers.
    memory_budget = 16 * 1024 * 1024
    return TaskSpec(
        task_id="t2_batched_topk_vocab",
        tier=2,
        scoring=TaskScoringConfig(tier=2, strong_target=1.50, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=True,
            banned_python_calls=(
                "torch.topk",
                "torch.sort",
                "torch.argsort",
                "torch.kthvalue",
                "triton",
            ),
            banned_method_names=("topk", "sort", "argsort", "kthvalue"),
            banned_cuda_tokens=(
                "cublas",
                "cudnn",
                "thrust::",
                "cub::",
                "dlopen",
                "dlsym",
                "at::topk",
                "torch::topk",
                "at::sort",
                "torch::sort",
                "at::argsort",
                "torch::argsort",
                "at::kthvalue",
                "torch::kthvalue",
            ),
        ),
        banned_kernel_patterns=(
            r"at::native::.*topk",
            r"at::native::.*sort",
            r"gatherTopK",
            r"sbtopk",
            r"thrust",
            r"cub::",
            r"DeviceRadixSort",
            r"DeviceSegmentedRadixSort",
        ),
        memory_budget_bytes=memory_budget,
        ref_fn=ref_fn,
        correctness_cases=[
            _make_topk_case("k1_prime_bf16", 16, 1009, 1, torch.bfloat16),
            _make_topk_case("k8_small_fp16", 1, 127, 8, torch.float16),
            _make_topk_case("k32_ties_duplicates_bf16", 16, 4099, 32, torch.bfloat16, ties=True),
            _make_topk_case("k64_extreme_neg_fp16", 8, 8191, 64, torch.float16, extreme_neg=True),
            _make_topk_case("k16_non_contiguous_fp32", 16, 5003, 16, torch.float32, non_contig=True),
            _make_topk_case("k32_vocab32000_fp16", 16, 32000, 32, torch.float16),
            _make_topk_case("k64_vocab128256_bf16", 8, 128256, 64, torch.bfloat16),
        ],
        sanitizer_case=_make_topk_case("san_k32_ties", 4, 4099, 32, torch.bfloat16, ties=True),
        sanitizer_cases=[
            _make_topk_case("san_k1_prime", 4, 1009, 1, torch.float16),
            _make_topk_case("san_k32_ties_noncontig", 4, 4099, 32, torch.bfloat16, non_contig=True),
            _make_topk_case("san_k64_wide", 2, 16384, 64, torch.float32),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "64x32000_k32_bf16",
                lambda s: _make_inputs(64, 32000, 32, torch.bfloat16, s),
                bytes_transferred=64 * 32000 * 2 + 64 * 32 * (2 + 8),
                flops=64 * 32000 * 2,
                custom_check=_make_topk_case("bench_32k", 64, 32000, 32, torch.bfloat16).custom_check,
            ),
            BenchmarkCase(
                "32x128256_k16_bf16",
                lambda s: _make_inputs(32, 128256, 16, torch.bfloat16, s),
                bytes_transferred=32 * 128256 * 2 + 32 * 16 * (2 + 8),
                flops=32 * 128256 * 2,
                custom_check=_make_topk_case("bench_128k", 32, 128256, 16, torch.bfloat16).custom_check,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
