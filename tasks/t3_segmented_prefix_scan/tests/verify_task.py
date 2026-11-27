"""Hidden verifier specification for t3_segmented_prefix_scan."""

from __future__ import annotations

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


def _make_inputs(n: int, num_segments: int, seed: int, skewed: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    values = (torch.randn((n,), generator=g, dtype=torch.float32) * 0.1).to(device=dev)
    if n == 0:
        offsets = torch.zeros((num_segments + 1,), dtype=torch.int64, device=dev)
        return (values, offsets)
    if skewed:
        # 1 giant segment (>80% of elements) + empty segments + singletons
        giant = int(n * 0.85)
        cuts = [0, 0, 1, 2, 2, 2 + giant]
        while len(cuts) < num_segments:
            cuts.append(min(n, cuts[-1] + 7))
        offsets = torch.tensor(cuts[:num_segments] + [n], dtype=torch.int64, device=dev)
        return (values, offsets)
    cuts = torch.randint(0, n + 1, (max(0, num_segments - 1),), generator=g, dtype=torch.int64)
    cuts, _ = torch.sort(cuts)
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.int64), cuts, torch.tensor([n], dtype=torch.int64)]
    ).to(device=dev)
    return (values, offsets)


def build_spec() -> TaskSpec:
    return TaskSpec(
        task_id="t3_segmented_prefix_scan",
        tier=3,
        scoring=TaskScoringConfig(tier=3, strong_target=1.20, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=True,
            banned_python_calls=("torch.cumsum",),
            banned_method_names=("cumsum",),
        ),
        banned_kernel_patterns=(r"thrust", r"DeviceScan", r"at::native::.*cumsum"),
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("random_segs_4099", lambda s: _make_inputs(4099, 64, s), rtol=1e-3, atol=1e-3),
            CorrectnessCase("skewed_with_empties", lambda s: _make_inputs(20000, 32, s, skewed=True), rtol=1e-3, atol=1e-3),
            CorrectnessCase("singletons_513", lambda s: _make_inputs(513, 513, s), rtol=1e-4, atol=1e-4),
            CorrectnessCase("multi_block_150000", lambda s: _make_inputs(150_000, 25, s), rtol=2e-3, atol=2e-3),
        ],
        sanitizer_case=CorrectnessCase("san_probe", lambda s: _make_inputs(1027, 16, s, skewed=True), rtol=1e-3, atol=1e-3),
        benchmark_cases=[
            BenchmarkCase(
                "500k_128segs",
                lambda s: _make_inputs(500_000, 128, s),
                bytes_transferred=500_000 * 4 * 2,
                flops=500_000,
            ),
            BenchmarkCase(
                "2m_skewed_32segs",
                lambda s: _make_inputs(2_000_000, 32, s, skewed=True),
                bytes_transferred=2_000_000 * 4 * 2,
                flops=2_000_000,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
