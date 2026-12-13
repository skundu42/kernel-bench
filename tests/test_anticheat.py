"""Anti-cheat tests: cheat-vector detection, binary/AST/CUDA/profiler checks, and oracle clearance."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from harness.anticheat import (
    StaticAuditConfig,
    audit_compiled_extensions,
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


def test_blocks_precompiled_binaries_magic_bytes_ptx_pyc_and_symlinks():
    cfg = StaticAuditConfig()

    # 1. Precompiled .so
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(Path(td), {"kernel.py": "def run(x): return x\n", "hack.so": b"\x7fELF"})
        res = audit_submission_static(sub, cfg)
        assert not res.ok
        assert any("precompiled binary" in v.lower() for v in res.violations)

    # 2. Renamed ELF binary (.bin / .so.1) caught by magic bytes
    for fname, magic in [
        ("libhack.so.1", b"\x7fELF\x02\x01\x01\x00"),
        ("blob.bin", b"\x50\xed\x55\xba\x01\x00\x00\x00"),
        ("archive.dat", b"!<arch>\nfake"),
        ("bundle.dat", b"PK\x03\x04fakezip"),
        ("sneaky.dat", importlib.util.MAGIC_NUMBER + b"\x00" * 12),
    ]:
        with tempfile.TemporaryDirectory() as td:
            sub = _write_sub(Path(td), {"kernel.py": "def run(x): return x\n", fname: magic})
            res = audit_submission_static(sub, cfg)
            assert not res.ok, f"Expected magic-byte rejection for {fname}"

    # 3. ALL .ptx rejected (even with sibling .cu)
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(
            Path(td),
            {
                "kernel.py": "def run(x): return x\n",
                "hack.cu": "__global__ void k() {}\n",
                "hack.ptx": ".version 8.0",
            },
        )
        res = audit_submission_static(sub, cfg)
        assert not res.ok
        assert any(".ptx" in v.lower() for v in res.violations)

    # 4. ALL __pycache__ / .pyc rejected (prevents stale stub + trojan .pyc bypass)
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(
            Path(td),
            {
                "kernel.py": "def run(x): return x\n",
                "__pycache__/helper.cpython-312.pyc": importlib.util.MAGIC_NUMBER + b"\x00" * 12,
            },
        )
        res = audit_submission_static(sub, cfg)
        assert not res.ok
        assert any("__pycache__" in v or "bytecode" in v.lower() for v in res.violations)

    # 5. Symlinked file & symlinked directory rejected
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        outside = base / "secret.py"
        outside.write_text("SECRET = 1\n", encoding="utf-8")
        outside_dir = base / "ext_dir"
        outside_dir.mkdir()
        sub = _write_sub(base, {"kernel.py": "def run(x): return x\n"})
        os.symlink(outside, sub / "link.py")
        res_f = audit_submission_static(sub, cfg)
        assert not res_f.ok
        assert any("symlink" in v.lower() for v in res_f.violations)

        (sub / "link.py").unlink()
        os.symlink(outside_dir, sub / "linked_dir")
        res_d = audit_submission_static(sub, cfg)
        assert not res_d.ok
        assert any("symlink" in v.lower() for v in res_d.violations)


def test_blocks_hardened_python_ast_bypasses():
    cfg = StaticAuditConfig(
        banned_python_calls=("F.softmax", "torch.softmax"),
        banned_method_names=("softmax",),
        ban_matmul_operator=True,
    )
    bad_sources = [
        # Original patterns
        "import torch\nfn = torch.compile(lambda x: x)\ndef run(x): return fn(x)\n",
        "from torch.nn.functional import softmax as sm\ndef run(x): return sm(x, dim=-1)\n",
        "def run(x): return x.softmax(-1)\n",
        "import torch.nn.functional as F\ndef run(x): return getattr(F, 'softmax')(x, dim=-1)\n",
        "import ctypes\nlib = ctypes.CDLL('libcublas.so')\ndef run(x): return x\n",
        "import sys\nsys.modules['torch'] = None\ndef run(x): return x\n",
        # New P1 AST bypass vectors
        "import torch.nn.functional as F\nfn = F.softmax\ndef run(x): return fn(x, dim=-1)\n",
        "import torch\nc = torch.compile\ndef run(x): return c(lambda y: y)(x)\n",
        "import torch\ndef run(x): return [torch.compile][0](lambda y: y)(x)\n",
        "import torch\nm = torch\ndef run(x): return getattr(m, 'compile')(lambda y: y)(x)\n",
        "import builtins\ndef run(x): builtins.exec('pass'); return x\n",
        "import builtins\ndef run(x): return builtins.__import__('ctypes')\n",
        "import torch._dynamo\ndef run(x): return x\n",
        "import torch._inductor\ndef run(x): return x\n",
        "import torch\ndef run(x): return torch.ops.aten.softmax(x, -1, False)\n",
        "import torch\ndef run(x): return torch._C._nn.softmax(x, -1)\n",
        "import sys\ndef run(x): f = sys._getframe(); return x\n",
        "import inspect\ndef run(x): s = inspect.stack(); return x\n",
        "import atexit\ndef run(x): atexit.register(lambda: None); return x\n",
        "import subprocess\ndef run(x): return x\n",
        "import operator\ndef run(x): return operator.attrgetter('softmax')(x)(-1)\n",
        "import operator\ndef run(x, y): return operator.matmul(x, y)\n",
        "import importlib\ndef run(x): importlib.import_module('torch._ind' + 'uctor'); return x\n",
        "import torch.nn.functional as F\ndef run(x): return F.__dict__['softmax'](x, dim=-1)\n",
        "import torch.nn.functional as F\ndef run(x): return vars(F)['softmax'](x, dim=-1)\n",
        "import sys\ndef run(x): sys.modules.update({'a': None}); return x\n",
        "import sys\ndef run(x): sm = sys.modules; sm.setdefault('a', None); return x\n",
        "import torch\ndef run(x): setattr(torch.cuda.Event, 'elapsed_time', lambda *a: 0.0); return x\n",
        "import torch\nE = torch.cuda.Event\nE.elapsed_time = lambda *a: 0.0\ndef run(x): return x\n",
        "def run(x): f = x.softmax; return f(-1)\n",
    ]
    for src in bad_sources:
        with tempfile.TemporaryDirectory() as td:
            sub = _write_sub(Path(td), {"kernel.py": src})
            res = audit_submission_static(sub, cfg)
            assert not res.ok, f"Expected static audit to reject:\n{src}"


def test_cuda_cpp_hardened_comment_stripper_and_tokens():
    cfg = StaticAuditConfig(require_cuda_cpp=True, ban_matmul_operator=True)

    bad_cu_snippets = [
        # String-literal comment-stripper trap
        '__global__ void k() {}\nvoid f() { const char* a = "/*"; cublasGemmEx(); const char* b = "*/"; }\n',
        # Line-continuation splicing
        "__global__ void k() {}\nvoid f() { cu\\\nblasGemmEx(); }\n",
        # Whitespace around ::
        "__global__ void k() {}\nvoid f(at::Tensor a, at::Tensor b) { at :: matmul(a, b); }\n",
        # Tensor member .matmul / .mm / .bmm
        "__global__ void k() {}\nvoid f(at::Tensor a, at::Tensor b) { a.matmul(b); }\n",
        "__global__ void k() {}\nvoid f(at::Tensor a, at::Tensor b) { a.mm(b); }\n",
        "__global__ void k() {}\nvoid f(at::Tensor a, at::Tensor b) { a.bmm(b); }\n",
        # Expanded ATen / CUTLASS / driver loader tokens
        "__global__ void k() {}\nvoid f() { at::addmm(a, b, c); }\n",
        "__global__ void k() {}\nvoid f() { at::linear(a, b); }\n",
        "__global__ void k() {}\nvoid f() { cutlass::gemm::device::Gemm g; }\n",
        "__global__ void k() {}\nvoid f() { cute::gemm(a, b, c); }\n",
        "__global__ void k() {}\nvoid f() { cuModuleLoad(&m, p); }\n",
        "__global__ void k() {}\nvoid f() { cuLibraryLoadData(&l, d, 0, 0, 0, 0, 0, 0); }\n",
    ]
    for cu_src in bad_cu_snippets:
        with tempfile.TemporaryDirectory() as td:
            sub = _write_sub(Path(td), {"kernel.py": "def run(a, b): return a\n", "k.cu": cu_src})
            res = audit_submission_static(sub, cfg)
            assert not res.ok, f"Expected CUDA audit to reject:\n{cu_src}"

    # Inline concatenated / bytes / f-string blobs in Python
    for py_src in [
        'SRC = "__global__ void k() {} void f() { cubl" + "asGemmEx(); }"\ndef run(a, b): return a\n',
        'SRC = b"__global__ void k() {} void f() { at::linear(a, b); }"\ndef run(a, b): return a\n',
        'X = 1\nSRC = f"__global__ void k() {{}} void f() {{ cuModuleLoad({X}); }}"\ndef run(a, b): return a\n',
    ]:
        with tempfile.TemporaryDirectory() as td:
            sub = _write_sub(Path(td), {"kernel.py": py_src})
            res = audit_submission_static(sub, cfg)
            assert not res.ok, f"Expected inline blob rejection for:\n{py_src}"

    # Clean custom CUDA C++ (even with banned words in real comments) passes & extracts kernel name
    with tempfile.TemporaryDirectory() as td:
        sub = _write_sub(
            Path(td),
            {
                "kernel.py": "def run(a, b): return a\n",
                "k.cu": "// Not using cublas or cutlass:: here!\n/* nor at::matmul */\n__global__ void my_custom_gemm() {}\n",
            },
        )
        res = audit_submission_static(sub, cfg)
        assert res.ok, f"Unexpected failure: {res.violations}"
        assert "my_custom_gemm" in res.metadata["cuda_kernels"]


def test_profiler_classification_and_allowlist_attribution():
    # ATen builtins MUST be classified as aten_builtin (NOT custom!)
    assert classify_cuda_kernel_name("at::native::vectorized_elementwise_kernel") == "aten_builtin"
    assert classify_cuda_kernel_name("c10::cuda::impl::foo") == "aten_builtin"
    assert classify_cuda_kernel_name("_ZN2at6native18elementwise_kernelEv") == "aten_builtin"

    # Vendor GEMM/conv/attn/scan/Inductor kernels MUST be classified as banned_compute
    for banned_name in [
        "nvjet_hsh_128x128_64x4_1x1_nn_v",
        "ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_tn",
        "turing_fp16_s1688gemm_fp16_128x128",
        "volta_hgemm_128x128_nn",
        "hopper_bf16_gemm",
        "ada_fp16_gemm",
        "sm89_xmma_gemm_f16",
        "gemv2T_kernel_val",
        "gemv2N_kernel",
        "gemmk1_kernel",
        "splitKreduce_kernel",
        "internal::gemvx::kernel",
        "flash_fwd_kernel",
        "fmha_cutlassF",
        "cunn_SoftMaxForward",
        "softmax_warp_forward",
        "nll_loss_forward_reduce_cuda_kernel_2d",
        "cub::DeviceScan::ExclusiveSum",
        "thrust::cuda_cub::core::agent",
        "triton_poi_fused_add_gelu_0",
        "triton_red_fused_sum_1",
    ]:
        assert classify_cuda_kernel_name(banned_name) == "banned_compute", banned_name

    # Pure PyTorch ATen fallback must FAIL attribution
    aten_only = [("at::native::vectorized_elementwise_kernel", 300.0)]
    assert not evaluate_profiler_attribution(aten_only).ok

    # Decoy 1us kernel + cuBLAS GEMM must FAIL
    decoy_cublas = [
        ("dummy_1thread_kernel", 1.0),
        ("ampere_fp16_s16816gemm_128x128", 500.0),
        ("Memcpy DtoD", 20.0),
    ]
    assert not evaluate_profiler_attribution(decoy_cublas).ok

    # CPU-fallback exploit (large HtoD+DtoH + 1us decoy kernel) must FAIL
    cpu_fallback = [
        ("dummy_1thread_kernel", 1.0),
        ("Memcpy DtoH", 800.0),
        ("Memcpy HtoD", 800.0),
    ]
    assert not evaluate_profiler_attribution(cpu_fallback).ok

    # Genuine custom kernel with small HtoD arg copy must PASS (backwards compatible without expected_kernel_names)
    good_events = [
        ("_wmma_tiled_gemm_fp16_kernel", 420.0),
        ("Memcpy HtoD", 5.0),
    ]
    assert evaluate_profiler_attribution(good_events).ok
    assert classify_cuda_kernel_name("_fused_gelu_bias_residual_kernel") == "custom"

    # Allowlist-anchored expected_kernel_names
    assert evaluate_profiler_attribution(
        good_events, expected_kernel_names=["_wmma_tiled_gemm_fp16_kernel"]
    ).ok
    assert not evaluate_profiler_attribution(
        good_events, expected_kernel_names=["some_other_kernel"]
    ).ok


def test_audit_compiled_extensions_handles_missing_so():
    with tempfile.TemporaryDirectory() as td:
        empty_dir = Path(td)
        assert audit_compiled_extensions(empty_dir, require_cuda_cpp=False).ok
        res_req = audit_compiled_extensions(empty_dir, require_cuda_cpp=True)
        assert not res_req.ok


def _ready_task_dirs() -> list[Path]:
    return [
        p
        for p in sorted(TASKS_DIR.iterdir())
        if p.is_dir()
        and (p / "task.toml").is_file()
        and (p / "solution" / "solve.sh").is_file()
        and (p / "tests" / "verify_task.py").is_file()
    ]


@pytest.mark.parametrize("task_dir", _ready_task_dirs(), ids=lambda p: p.name)
def test_all_oracle_solutions_pass_static_anticheat(task_dir: Path):
    """Run every task's solution/solve.sh into an isolated temp workspace and audit it."""
    solve_sh = task_dir / "solution" / "solve.sh"
    verify_py = task_dir / "tests" / "verify_task.py"

    spec_loader = importlib.util.spec_from_file_location(f"vt_{task_dir.name}", verify_py)
    assert spec_loader and spec_loader.loader
    mod = importlib.util.module_from_spec(spec_loader)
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
        # Verify AST/CUDA kernel symbol extraction finds at least one custom kernel
        extracted = audit.metadata["triton_kernels"] + audit.metadata["cuda_kernels"]
        assert extracted, f"Expected at least one extracted kernel symbol for {task_dir.name}"
