"""Sync shared harness into each Harbor task and maintain dataset.toml SHA-256 digests."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS_DIR = ROOT / "harness"
TASKS_DIR = ROOT / "tasks"
DATASET_TOML = ROOT / "dataset.toml"
METRIC_PY = ROOT / "metric.py"

HARNESS_FILES = (
    "__init__.py",
    "scoring.py",
    "anticheat.py",
    "benchmarker.py",
    "verifier_core.py",
)

_IGNORE_NAMES = {"__pycache__", ".DS_Store"}
_IGNORE_SUFFIXES = {".pyc", ".swp", ".swo"}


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
            if p.suffix in _IGNORE_SUFFIXES:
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
    import tomllib

    data = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    return data["task"]["name"]


def render_dataset_toml(task_dirs: list[Path]) -> str:
    metric_digest = f"sha256:{_compute_file_hash(METRIC_PY)}"
    lines = [
        'schema_version = "1.0"',
        "",
        "[dataset]",
        'name = "skundu42/kernel-bench"',
        'version = "0.1.0"',
        'description = "End-to-end Harbor evaluation benchmark for custom NVIDIA GPU kernels (CUDA C++ and Triton) across 4 difficulty tiers."',
        'keywords = ["gpu", "cuda", "triton", "kernels", "performance", "systems"]',
        "",
        "[[dataset.authors]]",
        'name = "Kernel Bench Contributors"',
        "",
    ]
    for task_dir in task_dirs:
        pkg_name = _read_package_name(task_dir)
        digest = compute_task_digest(task_dir)
        lines.extend(
            [
                "[[tasks]]",
                f'name = "{pkg_name}"',
                f'digest = "{digest}"',
                "",
            ]
        )
    lines.extend(
        [
            "[[files]]",
            'path = "metric.py"',
            f'digest = "{metric_digest}"',
            "",
        ]
    )
    return "\n".join(lines)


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

    expected_toml = render_dataset_toml(task_dirs)
    if check:
        if not DATASET_TOML.is_file() or DATASET_TOML.read_text(encoding="utf-8") != expected_toml:
            drift.append("dataset.toml is out of sync with tasks/ or metric.py")
    else:
        DATASET_TOML.write_text(expected_toml, encoding="utf-8")

    if check:
        if drift:
            for item in drift:
                print(item, file=sys.stderr)
            return 1
        print(f"OK: {len(task_dirs)} tasks and dataset.toml are in sync.")
        return 0

    print(f"Synced harness into {len(task_dirs)} tasks and updated dataset.toml.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync shared harness and update dataset.toml.")
    parser.add_argument("--check", action="store_true", help="Check parity without modifying files.")
    args = parser.parse_args()
    raise SystemExit(sync_all(check=args.check))


if __name__ == "__main__":
    main()
