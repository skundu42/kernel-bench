"""Hidden verifier specification for t3_segmented_prefix_scan."""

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


def ref_fn(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Exact per-segment reference inclusive prefix scan."""
    n = values.numel()
    if n == 0:
        return torch.empty_like(values)
    out = torch.empty_like(values)
    offs = offsets.tolist()
    for s in range(len(offs) - 1):
        a, b = offs[s], offs[s + 1]
        if b > a:
            out[a:b] = torch.cumsum(values[a:b], dim=0)
    return out


def strong_ref_fn(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Vectorized pure-GPU segmented inclusive prefix scan (zero D2H sync)."""
    n = values.numel()
    if n == 0:
        return torch.empty_like(values)
    global_cs = torch.cumsum(values, dim=0)
    idx = torch.arange(n, device=values.device, dtype=offsets.dtype)
    seg_ids = torch.searchsorted(offsets[1:], idx, right=True)
    seg_starts = offsets[seg_ids]
    prev_idx = (seg_starts - 1).clamp_min(0)
    carry = torch.where(seg_starts > 0, global_cs[prev_idx], torch.zeros_like(global_cs))
    return global_cs - carry


def _make_inputs(
    n: int,
    num_segments: int,
    seed: int,
    mode: str = "random",
    non_contig: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig and n > 0:
        values = (torch.randn((n * 2,), generator=g, dtype=torch.float32) * 0.1).to(device=dev)[::2]
    else:
        values = (torch.randn((n,), generator=g, dtype=torch.float32) * 0.1).to(device=dev)

    if n == 0:
        offsets = torch.zeros((num_segments + 1,), dtype=torch.int64, device=dev)
        return (values, offsets)

    if mode == "skewed":
        giant = int(n * 0.85)
        cuts = [0, 0, 1, 2, 2, 2 + giant]
        while len(cuts) < num_segments:
            cuts.append(min(n, cuts[-1] + 7))
        offsets = torch.tensor(cuts[:num_segments] + [n], dtype=torch.int64, device=dev)
        return (values, offsets)

    if mode == "trailing_empties":
        # Non-empty segments followed by multiple trailing empty segments at offsets == n
        cuts = [0, 0, n // 3, n // 3, n, n, n, n]
        offsets = torch.tensor(cuts, dtype=torch.int64, device=dev)
        return (values, offsets)

    if mode == "single":
        offsets = torch.tensor([0, n], dtype=torch.int64, device=dev)
        return (values, offsets)

    cuts = torch.randint(0, n + 1, (max(0, num_segments - 1),), generator=g, dtype=torch.int64)
    cuts, _ = torch.sort(cuts)
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.int64), cuts, torch.tensor([n], dtype=torch.int64)]
    ).to(device=dev)
    return (values, offsets)


def build_spec() -> TaskSpec:
    san_cases = [
        CorrectnessCase("san_probe_skewed", lambda s: _make_inputs(2051, 16, s, mode="skewed"), rtol=1e-3, atol=1e-3),
        CorrectnessCase("san_probe_empty", lambda s: _make_inputs(0, 8, s), rtol=1e-4, atol=1e-4),
        CorrectnessCase("san_probe_noncontig", lambda s: _make_inputs(1031, 12, s, non_contig=True), rtol=1e-3, atol=1e-3),
    ]
    return TaskSpec(
        task_id="t3_segmented_prefix_scan",
        tier=3,
        scoring=TaskScoringConfig(
            tier=3,
            strong_target=1.50,
            roofline_mode="memory",
            eager_floor=0.50,
            mid_ratio=1.00,
        ),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=True,
            banned_python_calls=("torch.cumsum",),
            banned_method_names=("cumsum",),
        ),
        banned_kernel_patterns=(r"thrust", r"DeviceScan", r"at::native::.*cumsum"),
        # Largest benchmark N=2M FP32 output is 8 MiB; cap at 24 MiB to forbid bloated int64 seg_ids[N] + multi-pass buffers.
        memory_budget_bytes=24 * 1024 * 1024,
        ref_fn=ref_fn,
        strong_ref_fn=strong_ref_fn,
        correctness_cases=[
            CorrectnessCase("empty_n0", lambda s: _make_inputs(0, 4, s), rtol=1e-4, atol=1e-4),
            CorrectnessCase("all_empty_segments", lambda s: _make_inputs(0, 16, s), rtol=1e-4, atol=1e-4),
            CorrectnessCase("trailing_empties", lambda s: _make_inputs(2053, 7, s, mode="trailing_empties"), rtol=1e-3, atol=1e-3),
            CorrectnessCase("single_segment_s1", lambda s: _make_inputs(5003, 1, s, mode="single"), rtol=1e-3, atol=1e-3),
            CorrectnessCase("random_segs_4099", lambda s: _make_inputs(4099, 64, s), rtol=1e-3, atol=1e-3),
            CorrectnessCase("skewed_with_empties", lambda s: _make_inputs(20000, 32, s, mode="skewed"), rtol=1e-3, atol=1e-3),
            CorrectnessCase("singletons_513", lambda s: _make_inputs(513, 513, s), rtol=1e-4, atol=1e-4),
            CorrectnessCase("non_contiguous_slice", lambda s: _make_inputs(4097, 32, s, non_contig=True), rtol=1e-3, atol=1e-3),
            CorrectnessCase("multi_block_150000", lambda s: _make_inputs(150_000, 25, s), rtol=2e-3, atol=2e-3),
        ],
        sanitizer_case=san_cases[0],
        sanitizer_cases=san_cases,
        benchmark_cases=[
            BenchmarkCase(
                "500k_128segs",
                lambda s: _make_inputs(500_000, 128, s),
                bytes_transferred=500_000 * 4 * 2,
                flops=500_000,
            ),
            BenchmarkCase(
                "2m_skewed_32segs",
                lambda s: _make_inputs(2_000_000, 32, s, mode="skewed"),
                bytes_transferred=2_000_000 * 4 * 2,
                flops=2_000_000,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
