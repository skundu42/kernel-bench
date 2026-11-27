"""Harbor 0.25.0 task, dataset, job config, and sync integrity tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from harness.sync_tasks import sync_all

ROOT = Path(__file__).resolve().parent.parent
HARBOR_PY = Path("/Users/sk/.local/share/uv/tools/harbor/bin/python")


def test_harness_sync_and_dataset_parity():
    assert sync_all(check=True) == 0


def test_harbor_cli_lint_all_tasks():
    task_dirs = sorted(str(p) for p in (ROOT / "tasks").iterdir() if p.is_dir())
    assert len(task_dirs) == 12
    proc = subprocess.run(
        ["harbor", "lint", *task_dirs],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"harbor lint failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.skipif(not HARBOR_PY.exists(), reason="Harbor python runtime not found")
def test_harbor_sdk_models_and_digests():
    """Validate all 12 TaskConfig, DatasetManifest, Packager digests, and 4 JobConfigs via Harbor SDK."""
    code = f"""
import tomllib, yaml
from pathlib import Path
from harbor.lint.task import lint_task
from harbor.models.dataset.manifest import DatasetManifest
from harbor.models.job.config import JobConfig
from harbor.models.task.config import TaskConfig
from harbor.publisher.packager import Packager

root = Path({str(ROOT)!r})
manifest = DatasetManifest.from_toml_file(root / "dataset.toml")
assert len(manifest.tasks) == 12, len(manifest.tasks)
assert len(manifest.files) == 1 and manifest.files[0].path == "metric.py"
assert manifest.files[0].digest == f"sha256:{{Packager.compute_file_hash(root / 'metric.py')}}"

by_name = {{t.name: t.digest for t in manifest.tasks}}
for task_dir in sorted((root / "tasks").iterdir()):
    findings = lint_task(task_dir)
    assert not findings, f"{{task_dir.name}} lint findings: {{findings}}"
    cfg = TaskConfig.model_validate_toml((task_dir / "task.toml").read_text())
    assert cfg.verifier.environment_mode.value == "separate"
    assert cfg.verifier.network_mode.value == "no-network"
    assert cfg.environment.gpus == 1
    expected_digest = f"sha256:{{Packager.compute_content_hash(task_dir)[0]}}"
    assert by_name[cfg.task.name] == expected_digest, f"Digest mismatch for {{cfg.task.name}}"

for yml in sorted((root / "configs").glob("*.yaml")):
    data = yaml.safe_load(yml.read_text())
    jc = JobConfig.model_validate(data)
    assert jc.metrics and jc.metrics[0].type.value == "uv-script"

print("HARBOR_SDK_OK")
"""
    proc = subprocess.run(
        [str(HARBOR_PY), "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Harbor SDK check failed:\n{proc.stdout}\n{proc.stderr}"
    assert "HARBOR_SDK_OK" in proc.stdout
