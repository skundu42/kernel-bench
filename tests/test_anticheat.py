"""Anti-cheat tests: cheat-vector detection AND oracle submission static clearance."""

from __future__ import annotations

import importlib.util
import subprocess
import tempfile
from pathlib import Path

import pytest

from harness.anticheat import (
    StaticAuditConfig,
    audit_submission_static,
    classify_cuda_kernel_name,
    evaluate_profiler_attribution,
)

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "tasks"


def _write_sub(tmp: Path, files: dict[str, str | bytes]) -> Path:
    sub = tmp / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = sub / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    return sub


def test_blocks_precompiled_so_and_orphan_ptx():
    cfg = StaticAuditConfig()
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(Path(td), {"kernel.py": "def run(x): return x\n", "hack.so": b"\x7fELF"})
        res = audit_submission_static(sub, cfg)
        assert not res.ok
        assert any("precompiled binary" in v.lower() for v in res.violations)

    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(Path(td), {"kernel.py": "def run(x): return x\n", "hack.ptx": ".version 8.0"})
        res = audit_submission_static(sub, cfg)
        assert not res.ok
        assert any(".ptx" in v for v in res.violations)


def test_blocks_torch_compile_and_aliased_banned_calls():
    cfg = StaticAuditConfig(
        banned_python_calls=("F.softmax", "torch.softmax"),
        banned_method_names=("softmax",),
    )
    bad_sources = [
        "import torch\nfn = torch.compile(lambda x: x)\ndef run(x): return fn(x)\n",
        "from torch.nn.functional import softmax as sm\ndef run(x): return sm(x, dim=-1)\n",
        "def run(x): return x.softmax(-1)\n",
        "import torch.nn.functional as F\ndef run(x): return getattr(F, 'softmax')(x, dim=-1)\n",
        "import ctypes\nlib = ctypes.CDLL('libcublas.so')\ndef run(x): return x\n",
        "import sys\nsys.modules['torch'] = None\ndef run(x): return x\n",
    ]
    for src in bad_sources:
        with tempfile.TemporaryDirectory() as td:
            sub = _write_sub(Path(td), {"kernel.py": src})
            res = audit_submission_static(sub, cfg)
            assert not res.ok, f"Expected static audit to reject:\n{src}"


def test_cuda_cpp_only_enforcement():
    cfg = StaticAuditConfig(require_cuda_cpp=True, ban_matmul_operator=True)

    # Reject Triton
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(
            Path(td),
            {
                "kernel.py": "import triton\ndef run(a, b): return a\n",
                "k.cu": "__global__ void k() {}\n",
            },
        )
        assert not audit_submission_static(sub, cfg).ok

    # Reject missing __global__
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(Path(td), {"kernel.py": "def run(a, b): return a\n"})
        assert not audit_submission_static(sub, cfg).ok

    # Reject cublas / thrust inside .cu
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(
            Path(td),
            {
                "kernel.py": "def run(a, b): return a\n",
                "k.cu": "__global__ void k() {}\nvoid f() { cublasGemmEx(); }\n",
            },
        )
        assert not audit_submission_static(sub, cfg).ok

    # Reject '@' operator
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(
            Path(td),
            {
                "kernel.py": "def run(a, b): return a @ b\n",
                "k.cu": "__global__ void k() {}\n",
            },
        )
        assert not audit_submission_static(sub, cfg).ok

    # Allow clean custom CUDA C++ (even if word cublas appears in a comment)
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(
            Path(td),
            {
                "kernel.py": "def run(a, b): return a\n",
                "k.cu": "// Not using cublas!\n__global__ void my_gemm() {}\n",
            },
        )
        assert audit_submission_static(sub, cfg).ok


def test_profiler_kernel_attribution_blocks_decoy_kernel():
    # 1 us dummy custom kernel + 500 us cuBLAS GEMM -> must fail!
    events = [
        ("dummy_1thread_kernel", 1.0),
        ("nvjet_hsh_128x128_64x4_1x1_nn_v", 500.0),
        ("Memcpy DtoD", 20.0),
    ]
    res = evaluate_profiler_attribution(events)
    assert not res.ok

    # Genuine custom Triton/CUDA kernel -> passes
    good_events = [
        ("_wmma_tiled_gemm_fp16_kernel", 420.0),
        ("Memcpy HtoD", 5.0),
    ]
    assert evaluate_profiler_attribution(good_events).ok
    assert classify_cuda_kernel_name("_fused_gelu_bias_residual_kernel") == "custom"


@pytest.mark.parametrize("task_dir", sorted(TASKS_DIR.iterdir()))
def test_all_12_oracle_solutions_pass_static_anticheat(task_dir: Path):
    """Run every task's solution/solve.sh into an isolated temp workspace and audit it."""
    solve_sh = task_dir / "solution" / "solve.sh"
    verify_py = task_dir / "tests" / "verify_task.py"
    assert solve_sh.is_file()
    assert verify_py.is_file()

    # Load task's StaticAuditConfig without running verification
    spec_loader = importlib.util.spec_from_file_location(f"vt_{task_dir.name}", verify_py)
    assert spec_loader and spec_loader.loader
    mod = importlib.util.module_from_spec(spec_loader)
    import sys

    sys.path.insert(0, str(task_dir / "tests"))
    try:
        spec_loader.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    task_spec = mod.build_spec()

    with tempfile.TemporaryDirectory() as td:
        fake_sub = Path(td) / "submission"
        script_text = solve_sh.read_text(encoding="utf-8").replace(
            "/workspace/submission", str(fake_sub)
        )
        tmp_sh = Path(td) / "run_solve.sh"
        tmp_sh.write_text(script_text, encoding="utf-8")
        subprocess.run(["bash", str(tmp_sh)], check=True)

        audit = audit_submission_static(fake_sub, task_spec.anticheat)
        assert audit.ok, f"Oracle failed static audit for {task_dir.name}: {audit.violations}"
