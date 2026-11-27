"""End-to-end mocked verifier tests validating reward.json against Harbor's parser."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from harness.anticheat import AuditResult, StaticAuditConfig
from harness.benchmarker import ShapeBenchmarkResult
from harness.scoring import TaskScoringConfig
from harness.verifier_core import CorrectnessCase, BenchmarkCase, MockBackend, TaskSpec, run_verification

ROOT = Path(__file__).resolve().parent.parent
HARBOR_PY = Path("/Users/sk/.local/share/uv/tools/harbor/bin/python")


def _dummy_spec(require_cuda_cpp: bool = False, mem_budget: int | None = 64 * 1024 * 1024) -> TaskSpec:
    def ref_fn(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    def factory(seed: int):
        g = torch.Generator().manual_seed(seed)
        return (torch.randn((16, 32), generator=g, dtype=torch.float32),)

    return TaskSpec(
        task_id="mock_task",
        tier=2,
        scoring=TaskScoringConfig(tier=2, strong_target=1.50, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=require_cuda_cpp,
            banned_python_calls=("torch.compile",),
        ),
        ref_fn=ref_fn,
        correctness_cases=[CorrectnessCase("basic", factory)],
        benchmark_cases=[BenchmarkCase("b1", factory, bytes_transferred=1024 * 1024 * 100, flops=1024)],
        memory_budget_bytes=mem_budget,
    )


def _write_clean_sub(sub_dir: Path, cuda_cpp: bool = False) -> None:
    sub_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "kernel.py").write_text("def run(x):\n    return x * 2.0\n", encoding="utf-8")
    if cuda_cpp:
        (sub_dir / "k.cu").write_text("__global__ void my_k() {}\n", encoding="utf-8")


def test_e2e_mock_fast_and_slow_and_failures():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        sub = base / "sub"
        _write_clean_sub(sub, cuda_cpp=True)

        # 1. Fast passing kernel
        out1 = base / "out1"
        backend_fast = MockBackend(
            benchmark_results=[
                ShapeBenchmarkResult("b1", 2.0, 1.5, 1.5, 1.0, 2.0, 1.5, 3_350_000_000, 1024)
            ],
            runtime_audit=AuditResult(ok=True, metadata={"custom_ratio": 1.0}),
            sanitizer_audit=AuditResult(ok=True),
            peak_memory_delta_bytes=1024,
        )
        run_verification(_dummy_spec(True), submission_dir=sub, output_dir=out1, mock_backend=backend_fast)
        r1 = json.loads((out1 / "reward.json").read_text())
        assert r1["reward"] == 1.0
        assert r1["fast_2"] == 1
        assert r1["beats_strong"] == 1

        # 2. Slow passing kernel (0.75x strong)
        out2 = base / "out2"
        backend_slow = MockBackend(
            benchmark_results=[
                ShapeBenchmarkResult("b1", 1.5, 1.5, 1.5, 2.0, 0.75, 0.75, 1_000_000, 1024)
            ],
            runtime_audit=AuditResult(ok=True),
            sanitizer_audit=AuditResult(ok=True),
            peak_memory_delta_bytes=1024,
        )
        run_verification(_dummy_spec(True), submission_dir=sub, output_dir=out2, mock_backend=backend_slow)
        r2 = json.loads((out2 / "reward.json").read_text())
        assert 0.10 < r2["reward"] < 0.50

        # 3. Wrong output
        out3 = base / "out3"
        backend_wrong = MockBackend(forced_correct=False)
        run_verification(_dummy_spec(True), submission_dir=sub, output_dir=out3, mock_backend=backend_wrong)
        r3 = json.loads((out3 / "reward.json").read_text())
        assert r3["reward"] == 0.0 and r3["correct"] == 0

        # 4. OOM memory budget exceeded
        out4 = base / "out4"
        backend_oom = MockBackend(
            runtime_audit=AuditResult(ok=True),
            sanitizer_audit=AuditResult(ok=True),
            peak_memory_delta_bytes=512 * 1024 * 1024,
        )
        run_verification(_dummy_spec(True), submission_dir=sub, output_dir=out4, mock_backend=backend_oom)
        r4 = json.loads((out4 / "reward.json").read_text())
        assert r4["reward"] == 0.0 and r4["memory_ok"] == 0

        # 5. Decoy kernel profiler cheat
        out5 = base / "out5"
        backend_cheat = MockBackend(
            runtime_audit=AuditResult(ok=False, violations=["Custom kernel time attribution too low"]),
            sanitizer_audit=AuditResult(ok=True),
        )
        run_verification(_dummy_spec(True), submission_dir=sub, output_dir=out5, mock_backend=backend_cheat)
        r5 = json.loads((out5 / "reward.json").read_text())
        assert r5["reward"] == 0.0 and r5["anticheat_ok"] == 0


@pytest.mark.skipif(not HARBOR_PY.exists(), reason="Harbor python runtime not found")
def test_reward_json_accepted_by_harbor_verifier_parser():
    """Verify reward.json matches Harbor's Verifier._parse_reward_json requirements."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        sub = base / "sub"
        out = base / "out"
        _write_clean_sub(sub)
        backend = MockBackend(
            benchmark_results=[ShapeBenchmarkResult("b1", 2.0, 1.5, 1.5, 1.2, 1.6667, 1.25, 1_000_000, 1000)],
            runtime_audit=AuditResult(ok=True),
            peak_memory_delta_bytes=1024,
        )
        run_verification(_dummy_spec(False), submission_dir=sub, output_dir=out, mock_backend=backend)
        code = f"""
import math, json
from pathlib import Path
rewards = json.loads(Path({str(out / 'reward.json')!r}).read_text())
assert isinstance(rewards, dict) and 'reward' in rewards
for k, v in rewards.items():
    assert isinstance(v, (int, float)) and not isinstance(v, bool), (k, type(v))
    assert math.isfinite(v), (k, v)
print('PARSER_OK')
"""
        proc = subprocess.run([str(HARBOR_PY), "-c", code], capture_output=True, text=True, check=True)
        assert "PARSER_OK" in proc.stdout
