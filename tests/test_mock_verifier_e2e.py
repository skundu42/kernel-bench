"""End-to-end mocked verifier, isolated worker, and Harbor SDK parser tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from harness.anticheat import AuditResult, StaticAuditConfig
from harness.benchmarker import ShapeBenchmarkResult
from harness.scoring import TaskScoringConfig
from harness.verifier_core import (
    BenchmarkCase,
    CorrectnessCase,
    MockBackend,
    TaskSpec,
    run_sanitizer_probe,
    run_verification,
)
from harness.worker import SubmissionWorker

ROOT = Path(__file__).resolve().parent.parent


def _resolve_harbor_python() -> Path | None:
    env_py = os.environ.get("HARBOR_PYTHON")
    if env_py and Path(env_py).is_file():
        return Path(env_py)
    harbor_bin = shutil.which("harbor")
    if harbor_bin:
        cand = Path(harbor_bin).resolve().parent / "python"
        if cand.is_file():
            return cand
    return None


HARBOR_PY = _resolve_harbor_python()


def _dummy_spec(
    require_cuda_cpp: bool = False,
    mem_budget: int | None = 64 * 1024 * 1024,
    compile_budget_sec: float = 30.0,
) -> TaskSpec:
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
        strong_ref_fn=ref_fn,
        correctness_cases=[CorrectnessCase("basic", factory)],
        benchmark_cases=[
            BenchmarkCase("b1", factory, bytes_transferred=1024 * 1024 * 100, flops=1024)
        ],
        memory_budget_bytes=mem_budget,
        compile_budget_sec=compile_budget_sec,
    )


def _write_clean_sub(sub_dir: Path, cuda_cpp: bool = False) -> None:
    sub_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "kernel.py").write_text("def run(x):\n    return x * 2.0\n", encoding="utf-8")
    if cuda_cpp:
        (sub_dir / "k.cu").write_text("__global__ void my_k() {}\n", encoding="utf-8")


def test_e2e_mock_fast_slow_and_skipped_gates_stay_zero():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        sub = base / "sub"
        _write_clean_sub(sub, cuda_cpp=True)

        # 1. Fast passing kernel
        out1 = base / "out1"
        backend_fast = MockBackend(
            benchmark_results=[
                ShapeBenchmarkResult(
                    "b1", 2.0, 1.5, 1.5, 1.0, 2.0, 1.5, 3_350_000_000, 1024, cv=0.015, n_samples=48
                )
            ],
            runtime_audit=AuditResult(ok=True, metadata={"custom_ratio": 0.99}),
            sanitizer_audit=AuditResult(ok=True),
            peak_memory_delta_bytes=1024,
        )
        run_verification(
            _dummy_spec(True), submission_dir=sub, output_dir=out1, mock_backend=backend_fast
        )
        r1 = json.loads((out1 / "reward.json").read_text())
        assert r1["reward"] == 1.0
        assert r1["fast_2"] == 1
        assert r1["beats_strong"] == 1
        assert r1["fast_strong_1_5"] == 1
        assert r1["target_hit"] == 1
        assert r1["timing_cv"] == 0.015
        assert r1["custom_kernel_ratio"] == 0.99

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
        run_verification(
            _dummy_spec(True), submission_dir=sub, output_dir=out2, mock_backend=backend_slow
        )
        r2 = json.loads((out2 / "reward.json").read_text())
        assert 0.10 < r2["reward"] < 0.50

        # 3. Wrong output -> downstream skipped gates (sanitizer_ok, memory_ok) MUST be 0!
        out3 = base / "out3"
        backend_wrong = MockBackend(forced_correct=False)
        run_verification(
            _dummy_spec(True), submission_dir=sub, output_dir=out3, mock_backend=backend_wrong
        )
        r3 = json.loads((out3 / "reward.json").read_text())
        assert r3["reward"] == 0.0
        assert r3["correct"] == 0
        assert r3["sanitizer_ok"] == 0
        assert r3["memory_ok"] == 0

        # 4. OOM memory budget exceeded
        out4 = base / "out4"
        backend_oom = MockBackend(
            runtime_audit=AuditResult(ok=True),
            sanitizer_audit=AuditResult(ok=True),
            peak_memory_delta_bytes=512 * 1024 * 1024,
        )
        run_verification(
            _dummy_spec(True), submission_dir=sub, output_dir=out4, mock_backend=backend_oom
        )
        r4 = json.loads((out4 / "reward.json").read_text())
        assert r4["reward"] == 0.0
        assert r4["sanitizer_ok"] == 1
        assert r4["memory_ok"] == 0

        # 5. Decoy kernel profiler cheat -> downstream skipped gates MUST be 0!
        out5 = base / "out5"
        backend_cheat = MockBackend(
            runtime_audit=AuditResult(
                ok=False, violations=["Custom kernel time attribution too low"]
            ),
            sanitizer_audit=AuditResult(ok=True),
        )
        run_verification(
            _dummy_spec(True), submission_dir=sub, output_dir=out5, mock_backend=backend_cheat
        )
        r5 = json.loads((out5 / "reward.json").read_text())
        assert r5["reward"] == 0.0
        assert r5["anticheat_ok"] == 0
        assert r5["sanitizer_ok"] == 0
        assert r5["memory_ok"] == 0


def test_isolated_worker_execution_ro_staging_and_hard_timeout():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # 1. Clean submission runs in isolated child, preserves non-contiguous strides, cannot write into staging dir
        sub_ok = base / "sub_ok"
        sub_ok.mkdir()
        (sub_ok / "kernel.py").write_text(
            "import os\n"
            "from pathlib import Path\n"
            "def run(x):\n"
            "    # Staging directory must be read-only\n"
            "    try:\n"
            "        (Path(__file__).parent / 'pwn.txt').write_text('hacked')\n"
            "        raise RuntimeError('staging dir was writable!')\n"
            "    except PermissionError:\n"
            "        pass\n"
            "    assert not x.is_contiguous(), 'Expected non-contiguous stride preserved'\n"
            "    return x * 2.0\n",
            encoding="utf-8",
        )
        with SubmissionWorker(sub_ok) as worker:
            t_nc = torch.randn((8, 12), dtype=torch.float32).t()
            worker.init_and_warmup((t_nc,), timeout_sec=15.0)
            out = worker.call((t_nc,), timeout_sec=15.0, allow_cuda=False)
            assert torch.allclose(out, t_nc * 2.0)

        # 2. Hanging submission hits hard compile_budget_sec timeout and is killed cleanly
        sub_hang = base / "sub_hang"
        sub_hang.mkdir()
        (sub_hang / "kernel.py").write_text(
            "import time\n"
            "def run(x):\n"
            "    time.sleep(30)\n"
            "    return x\n",
            encoding="utf-8",
        )
        out_hang = base / "out_hang"
        spec_short = _dummy_spec(require_cuda_cpp=False, compile_budget_sec=1.5)
        run_verification(
            spec_short,
            submission_dir=sub_hang,
            output_dir=out_hang,
            mock_backend=None,
            use_isolated_worker=True,
        )
        r_hang = json.loads((out_hang / "reward.json").read_text())
        assert r_hang["reward"] == 0.0
        assert r_hang["compiled_ok"] == 0
        assert r_hang["compile_budget_ok"] == 0


def test_run_sanitizer_probe_verifies_correctness():
    spec = _dummy_spec(require_cuda_cpp=False)
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        sub_good = base / "good"
        _write_clean_sub(sub_good)
        assert run_sanitizer_probe(spec, sub_good) == 0

        sub_zero = base / "zero"
        sub_zero.mkdir()
        (sub_zero / "kernel.py").write_text(
            "import torch\ndef run(x): return torch.zeros_like(x)\n", encoding="utf-8"
        )
        assert run_sanitizer_probe(spec, sub_zero) == 1


@pytest.mark.skipif(HARBOR_PY is None, reason="Harbor python runtime not found")
def test_reward_json_accepted_by_real_harbor_verifier_parser_and_configs_valid():
    """Verify reward.json against Harbor's actual Verifier._parse_reward_json & validate configs/*.yaml."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        sub = base / "sub"
        out = base / "out"
        _write_clean_sub(sub)
        backend = MockBackend(
            benchmark_results=[
                ShapeBenchmarkResult("b1", 2.0, 1.5, 1.5, 1.2, 1.6667, 1.25, 1_000_000, 1000)
            ],
            runtime_audit=AuditResult(ok=True, metadata={"custom_ratio": 1.0}),
            peak_memory_delta_bytes=1024,
        )
        run_verification(
            _dummy_spec(False), submission_dir=sub, output_dir=out, mock_backend=backend
        )
        code = f"""
from pathlib import Path
from types import SimpleNamespace
import yaml
from harbor.models.job.config import JobConfig
from harbor.verifier.verifier import Verifier

v = object.__new__(Verifier)
v.trial_paths = SimpleNamespace(reward_json_path=Path({str(out / 'reward.json')!r}))
parsed = v._parse_reward_json()
assert isinstance(parsed, dict) and 'reward' in parsed
assert parsed['reward'] > 0.0
assert 'fast_strong_1_25' in parsed
assert 'compile_elapsed_sec' in parsed

for p in sorted(Path({str(ROOT / 'configs')!r}).glob('*.yaml')):
    JobConfig.model_validate(yaml.safe_load(p.read_text()))

print('HARBOR_PARSER_AND_CONFIGS_OK')
"""
        proc = subprocess.run(
            [str(HARBOR_PY), "-c", code], capture_output=True, text=True, check=True
        )
        assert "HARBOR_PARSER_AND_CONFIGS_OK" in proc.stdout
