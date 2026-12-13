"""Sync shared harness and task test templates into each Harbor task and maintain dataset.toml."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
HARNESS_DIR = ROOT / "harness"
TEMPLATES_DIR = HARNESS_DIR / "task_templates"
TASKS_DIR = ROOT / "tasks"
DATASET_TOML = ROOT / "dataset.toml"
METRIC_PY = ROOT / "metric.py"

HARNESS_FILES = (
    "__init__.py",
    "scoring.py",
    "anticheat.py",
    "benchmarker.py",
    "verifier_core.py",
    "worker.py",
)

# Canonical template source (in harness/task_templates/) -> relative path under <task>/tests/
TASK_TEMPLATE_FILES: tuple[tuple[str, str, bool], ...] = (
    ("test.sh", "test.sh", True),
    ("test_outputs.py", "test_outputs.py", False),
    ("tests_Dockerfile", "Dockerfile", False),
)

# Mirrors Harbor Packager DEFAULT_IGNORES plus common local cache artifacts
_IGNORE_NAMES = {"__pycache__", ".DS_Store", ".pytest_cache", ".git"}
_IGNORE_SUFFIXES = {".pyc", ".pyo", ".swp", ".swo"}


def _compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_task_files(task_dir: Path) -> list[Path]:
    files: list[Path] = []
    for single in (
        task_dir / "task.toml",
        task_dir / "instruction.md",
        task_dir / "README.md",
        task_dir / "trajectory.json",
    ):
        if single.is_file():
            files.append(single)
    for sub in ("environment", "tests", "solution", "steps"):
        sub_dir = task_dir / sub
        if not sub_dir.is_dir():
            continue
        for p in sorted(sub_dir.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(task_dir).parts
            if any(part in _IGNORE_NAMES for part in rel_parts):
                continue
            if p.suffix in _IGNORE_SUFFIXES or p.name.endswith("~"):
                continue
            files.append(p)
    files.sort(key=lambda p: p.relative_to(task_dir).as_posix())
    return files


def compute_task_digest(task_dir: Path) -> str:
    outer = hashlib.sha256()
    for f in _collect_task_files(task_dir):
        rel = f.relative_to(task_dir).as_posix()
        file_hash = _compute_file_hash(f)
        outer.update(f"{rel}\0{file_hash}\n".encode())
    return f"sha256:{outer.hexdigest()}"


def _read_package_name(task_dir: Path) -> str:
    data = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    return data["task"]["name"]


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _load_existing_dataset_sections() -> tuple[dict[str, Any], dict[str, Any] | None]:
    default_dataset: dict[str, Any] = {
        "name": "skundu42/kernel-bench",
        "version": "0.1.0",
        "description": (
            "End-to-end Harbor evaluation benchmark for custom NVIDIA GPU kernels "
            "(CUDA C++ and Triton) across 4 difficulty tiers."
        ),
        "keywords": ["gpu", "cuda", "triton", "kernels", "performance", "systems"],
        "authors": [{"name": "Kernel Bench Contributors"}],
    }
    if not DATASET_TOML.is_file():
        return default_dataset, None
    try:
        parsed = tomllib.loads(DATASET_TOML.read_text(encoding="utf-8"))
        ds = parsed.get("dataset")
        meta = parsed.get("metadata")
        if isinstance(ds, dict) and "name" in ds:
            return ds, (meta if isinstance(meta, dict) and meta else None)
    except Exception:
        pass
    return default_dataset, None


def _render_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return f'"{_toml_escape(val)}"'
    if isinstance(val, list):
        inner = ", ".join(_render_toml_value(v) for v in val)
        return f"[{inner}]"
    raise TypeError(f"Unsupported TOML value type: {type(val).__name__}")


def build_expected_manifest(task_dirs: list[Path]) -> dict[str, Any]:
    """Build the canonical structured dataset.toml representation."""
    dataset_sec, metadata_sec = _load_existing_dataset_sections()
    tasks_list = [
        {
            "name": _read_package_name(task_dir),
            "digest": compute_task_digest(task_dir),
        }
        for task_dir in task_dirs
    ]
    files_list = [
        {
            "path": "metric.py",
            "digest": f"sha256:{_compute_file_hash(METRIC_PY)}",
        }
    ]
    manifest: dict[str, Any] = {
        "dataset": dataset_sec,
        "tasks": tasks_list,
        "files": files_list,
    }
    if metadata_sec:
        manifest["metadata"] = metadata_sec
    return manifest


def render_dataset_toml(task_dirs: list[Path]) -> str:
    """Render dataset.toml matching Harbor 0.25.0 DatasetManifest.to_toml() format (no schema_version)."""
    manifest = build_expected_manifest(task_dirs)
    ds = manifest["dataset"]
    lines: list[str] = ["[dataset]"]
    for key in ("name", "version", "description", "keywords"):
        if key in ds:
            lines.append(f"{key} = {_render_toml_value(ds[key])}")
    for key, val in ds.items():
        if key not in {"name", "version", "description", "keywords", "authors"} and not isinstance(
            val, (dict, list)
        ):
            lines.append(f"{key} = {_render_toml_value(val)}")
    for author in ds.get("authors", []):
        lines.append("[[dataset.authors]]")
        for ak, av in author.items():
            lines.append(f"{ak} = {_render_toml_value(av)}")
    lines.append("")

    for task in manifest["tasks"]:
        lines.extend(
            [
                "[[tasks]]",
                f'name = "{_toml_escape(task["name"])}"',
                f'digest = "{_toml_escape(task["digest"])}"',
                "",
            ]
        )

    for fentry in manifest["files"]:
        lines.extend(
            [
                "[[files]]",
                f'path = "{_toml_escape(fentry["path"])}"',
                f'digest = "{_toml_escape(fentry["digest"])}"',
                "",
            ]
        )

    if "metadata" in manifest:
        lines.append("[metadata]")
        for mk, mv in manifest["metadata"].items():
            lines.append(f"{mk} = {_render_toml_value(mv)}")
        lines.append("")

    return "\n".join(lines)


def _compare_manifests(actual: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Structurally compare parsed dataset.toml dictionaries (immune to TOML formatting whitespace)."""
    diffs: list[str] = []
    if actual.get("dataset") != expected.get("dataset"):
        diffs.append("dataset.toml [dataset] metadata is out of sync")

    actual_tasks = sorted(actual.get("tasks", []), key=lambda t: t.get("name", ""))
    expected_tasks = sorted(expected.get("tasks", []), key=lambda t: t.get("name", ""))
    if actual_tasks != expected_tasks:
        actual_map = {t.get("name"): t.get("digest") for t in actual_tasks}
        expected_map = {t.get("name"): t.get("digest") for t in expected_tasks}
        for name in sorted(set(actual_map) | set(expected_map)):
            if actual_map.get(name) != expected_map.get(name):
                diffs.append(f"dataset.toml task digest mismatch for '{name}'")

    actual_files = sorted(actual.get("files", []), key=lambda f: f.get("path", ""))
    expected_files = sorted(expected.get("files", []), key=lambda f: f.get("path", ""))
    if actual_files != expected_files:
        diffs.append("dataset.toml [[files]] digests are out of sync with metric.py")

    if actual.get("metadata") != expected.get("metadata"):
        diffs.append("dataset.toml [metadata] is out of sync")
    return diffs


def sync_all(*, check: bool = False) -> int:
    if not TASKS_DIR.is_dir():
        print(f"No tasks directory found at {TASKS_DIR}", file=sys.stderr)
        return 1

    task_dirs = sorted(
        p for p in TASKS_DIR.iterdir() if p.is_dir() and (p / "task.toml").is_file()
    )
    drift: list[str] = []

    for task_dir in task_dirs:
        dest_dir = task_dir / "tests" / "harness"
        if not check:
            dest_dir.mkdir(parents=True, exist_ok=True)
        for fname in HARNESS_FILES:
            src = HARNESS_DIR / fname
            dst = dest_dir / fname
            src_bytes = src.read_bytes()
            if check:
                if not dst.is_file() or dst.read_bytes() != src_bytes:
                    drift.append(f"Out-of-sync harness file: {dst.relative_to(ROOT)}")
            else:
                shutil.copyfile(src, dst)

        if TEMPLATES_DIR.is_dir():
            for tmpl_name, dst_rel, is_exec in TASK_TEMPLATE_FILES:
                src = TEMPLATES_DIR / tmpl_name
                if not src.is_file():
                    continue
                dst = task_dir / "tests" / dst_rel
                src_bytes = src.read_bytes()
                if check:
                    if not dst.is_file() or dst.read_bytes() != src_bytes:
                        drift.append(f"Out-of-sync template file: {dst.relative_to(ROOT)}")
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    if is_exec:
                        os.chmod(dst, 0o755)

    if check:
        if not DATASET_TOML.is_file():
            drift.append("Missing dataset.toml")
        else:
            try:
                actual_manifest = tomllib.loads(DATASET_TOML.read_text(encoding="utf-8"))
                expected_manifest = build_expected_manifest(task_dirs)
                drift.extend(_compare_manifests(actual_manifest, expected_manifest))
            except Exception as exc:
                drift.append(f"Failed to parse dataset.toml: {exc}")
    else:
        DATASET_TOML.write_text(render_dataset_toml(task_dirs), encoding="utf-8")

    if check:
        if drift:
            for item in drift:
                print(item, file=sys.stderr)
            return 1
        print(f"OK: {len(task_dirs)} tasks and dataset.toml are in sync.")
        return 0

    print(f"Synced harness & templates into {len(task_dirs)} tasks and updated dataset.toml.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync shared harness + task templates and update dataset.toml."
    )
    parser.add_argument("--check", action="store_true", help="Check parity without modifying files.")
    args = parser.parse_args()
    raise SystemExit(sync_all(check=args.check))


if __name__ == "__main__":
    main()
