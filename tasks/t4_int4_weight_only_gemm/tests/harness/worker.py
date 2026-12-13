"""Process-isolated RPC worker for executing untrusted kernel submissions.

This module serves two roles:
1. Imported by the trusted verifier coordinator (`SubmissionWorker`), which stages
   the submission into a read-only directory, drops privileges to the unprivileged
   `runner` user when running as root, enforces hard RPC timeouts, and supports
   SIGSTOP/SIGCONT pausing during reference-baseline benchmarking.
2. Executed standalone (`python3 _kb_worker.py <rpc_dir> <submission_ro_dir>`) as
   the untrusted worker process with zero imports from `/tests/` and zero access
   to `/tests/` or `/logs/verifier/`.
"""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Minimal set of environment variables forwarded to the untrusted worker process.
_SAFE_ENV_KEYS = (
    "PATH",
    "CUDA_HOME",
    "CUDA_PATH",
    "LD_LIBRARY_PATH",
    "TORCH_CUDA_ARCH_LIST",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "MAX_JOBS",
    "CC",
    "CXX",
    "LC_ALL",
    "LANG",
)


def _serialize_value(val: Any) -> Any:
    """Convert tensors (preserving shape, dtype, stride, device) and primitives for torch.save."""
    import torch

    if isinstance(val, torch.Tensor):
        is_cuda = val.is_cuda
        contig = val.is_contiguous()
        if contig:
            data = val.detach().cpu()
            return {
                "__kb_tensor__": True,
                "data": data,
                "cuda": is_cuda,
                "shape": list(val.shape),
                "stride": None,
            }
        # Preserve non-contiguous strides cleanly by copying values into a contiguous buffer
        # and reconstructing with empty_strided on the receiver side when non-overlapping.
        return {
            "__kb_tensor__": True,
            "data": val.detach().contiguous().cpu(),
            "cuda": is_cuda,
            "shape": list(val.shape),
            "stride": list(val.stride()),
        }
    if isinstance(val, tuple):
        return {"__kb_tuple__": True, "items": [_serialize_value(x) for x in val]}
    if isinstance(val, list):
        return [_serialize_value(x) for x in val]
    if isinstance(val, (int, float, bool, str)) or val is None:
        return val
    raise TypeError(f"Unsupported RPC payload type: {type(val).__name__}")


def _deserialize_value(val: Any, *, allow_cuda: bool = True) -> Any:
    """Reconstruct tensors (with original device and strides) and primitives from torch.load."""
    import torch

    if isinstance(val, dict):
        if val.get("__kb_tensor__"):
            data: torch.Tensor = val["data"]
            want_cuda = bool(val.get("cuda", False)) and allow_cuda and torch.cuda.is_available()
            device = torch.device("cuda" if want_cuda else "cpu")
            stride = val.get("stride")
            shape = val.get("shape")
            if stride is not None and shape is not None:
                try:
                    t = torch.empty_strided(
                        tuple(shape), tuple(stride), dtype=data.dtype, device=device
                    )
                    t.copy_(data)
                    return t
                except Exception:
                    return data.to(device=device)
            return data.to(device=device)
        if val.get("__kb_tuple__"):
            return tuple(_deserialize_value(x, allow_cuda=allow_cuda) for x in val["items"])
        return {k: _deserialize_value(v, allow_cuda=allow_cuda) for k, v in val.items()}
    if isinstance(val, list):
        return [_deserialize_value(x, allow_cuda=allow_cuda) for x in val]
    return val


def _tensor_fingerprint(val: Any) -> list[Any]:
    """Compute a lightweight checksum for input immutability checks without large allocations."""
    import torch

    items = val if isinstance(val, (tuple, list)) else (val,)
    fps: list[Any] = []
    for item in items:
        if isinstance(item, torch.Tensor):
            if item.numel() == 0:
                fps.append((tuple(item.shape), str(item.dtype), 0.0, 0.0, 0.0))
            else:
                flat = item.detach().reshape(-1)
                step = max(1, flat.numel() // 16384)
                sampled = flat[::step].double()
                s1 = float(sampled.sum().item())
                s2 = float(sampled.abs().sum().item())
                head = float(flat[0].double().item())
                tail = float(flat[-1].double().item())
                mid = float(flat[flat.numel() // 2].double().item())
                fps.append((tuple(item.shape), str(item.dtype), s1, s2, head, mid, tail))
        else:
            fps.append(item)
    return fps


def _mutate_first_float_inplace(inputs: tuple[Any, ...]) -> tuple[list[tuple[Any, Any]], bool]:
    """Mutate the first floating-point tensor in-place (preserving data_ptr) proportionally to its scale."""
    import torch

    backups: list[tuple[torch.Tensor, torch.Tensor]] = []
    for item in inputs:
        if isinstance(item, torch.Tensor) and item.is_floating_point() and item.numel() > 0:
            backups.append((item, item.clone()))
            with torch.no_grad():
                flat = item.reshape(-1)
                n_mut = min(flat.numel(), max(64, flat.numel() // 4))
                stride = max(1, flat.numel() // n_mut)
                sliced = flat[::stride]
                scale = max(1e-3, float(sliced.float().abs().mean().item()))
                sliced.mul_(-0.75).add_(0.25 * scale)
            return backups, True
    return backups, False


def _save_payload(path: Path, payload: Any) -> None:
    import torch

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(_serialize_value(payload), tmp_path)
    os.replace(tmp_path, path)


def _load_payload(path: Path, *, allow_cuda: bool = True) -> Any:
    import torch

    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        raw = torch.load(path, map_location="cpu")
    return _deserialize_value(raw, allow_cuda=allow_cuda)


def _set_no_new_privs() -> None:
    """Prevent privilege escalation in Linux child processes."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            PR_SET_NO_NEW_PRIVS = 38
            libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Untrusted worker main loop (executed in isolated child process)
# ---------------------------------------------------------------------------


def _worker_main(rpc_dir: Path, submission_dir: Path) -> int:
    import torch

    in_dir = rpc_dir / "in"
    out_dir = rpc_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_fn = None
    bench_pool: list[tuple[Any, ...]] = []
    bench_stream = None
    l2_buf = None
    pre_import_alloc = 0
    pre_import_free = 0

    if torch.cuda.is_available():
        torch.cuda.init()
        _warmup_t = torch.empty(1, device="cuda")
        del _warmup_t
        gc.collect()
        torch.cuda.synchronize()
        pre_import_alloc = int(torch.cuda.memory_allocated())
        try:
            pre_import_free = int(torch.cuda.mem_get_info()[0])
        except Exception:
            pre_import_free = 0

    def reply(obj: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            reply({"ok": False, "error": f"Invalid RPC JSON: {exc}"})
            continue

        cmd = req.get("cmd")
        req_id = str(req.get("id", "0"))

        try:
            if cmd == "CLOSE":
                reply({"ok": True})
                return 0

            if cmd == "INIT":
                kernel_path = submission_dir / "kernel.py"
                spec = importlib.util.spec_from_file_location("submission_kernel", kernel_path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not create import spec for {kernel_path}")
                module = importlib.util.module_from_spec(spec)
                sys.path.insert(0, str(submission_dir))
                try:
                    spec.loader.exec_module(module)
                finally:
                    if sys.path and sys.path[0] == str(submission_dir):
                        sys.path.pop(0)
                fn = getattr(module, "run", None)
                if not callable(fn):
                    raise AttributeError(
                        "submission kernel.py must define a callable `run(...)` function."
                    )
                run_fn = fn

                # Optional first-call JIT warmup inside INIT so compile timeout covers JIT
                in_file = req.get("input_file")
                if in_file:
                    inputs = _load_payload(in_dir / in_file)
                    init_out = run_fn(*inputs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    del init_out, inputs
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                reply({"ok": True})

            elif cmd == "CALL":
                assert run_fn is not None, "Worker not initialized"
                inputs = _load_payload(in_dir / req["input_file"])
                out = run_fn(*inputs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                out_file = f"resp_{req_id}.pt"
                _save_payload(out_dir / out_file, out)
                del inputs, out
                reply({"ok": True, "output_file": out_file})

            elif cmd == "STREAM_TEST":
                assert run_fn is not None, "Worker not initialized"
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable for stream test")
                inputs = _load_payload(in_dir / req["input_file"])
                clones = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
                poisoned = []
                for item in inputs:
                    if isinstance(item, torch.Tensor) and item.is_floating_point():
                        poisoned.append(torch.full_like(item, float("nan")))
                    elif isinstance(item, torch.Tensor):
                        poisoned.append(item.clone())
                    else:
                        poisoned.append(item)
                torch.cuda.synchronize()

                side_stream = torch.cuda.Stream()
                done_evt = torch.cuda.Event()
                with torch.cuda.stream(side_stream):
                    if hasattr(torch.cuda, "_sleep"):
                        torch.cuda._sleep(30_000_000)
                    for dst, src in zip(poisoned, inputs):
                        if (
                            isinstance(dst, torch.Tensor)
                            and isinstance(src, torch.Tensor)
                            and dst.is_floating_point()
                        ):
                            dst.copy_(src, non_blocking=True)
                    out = run_fn(*poisoned)
                    out_tuple = out if isinstance(out, tuple) else (out,)
                    snaps = tuple(
                        t.clone() if isinstance(t, torch.Tensor) else t for t in out_tuple
                    )
                    done_evt.record(side_stream)

                # Sync ONLY side_stream done_evt (never torch.cuda.synchronize())
                done_evt.synchronize()

                mutated_indices: list[int] = []
                for idx, (used, before) in enumerate(zip(poisoned, clones)):
                    if isinstance(used, torch.Tensor) and isinstance(before, torch.Tensor):
                        with torch.cuda.stream(side_stream):
                            same = bool(torch.equal(used, before))
                        side_stream.synchronize()
                        if not same:
                            mutated_indices.append(idx)

                type_violations: list[str] = []
                for idx, o_t in enumerate(out_tuple):
                    if type(o_t) is not torch.Tensor:
                        type_violations.append(
                            f"Output #{idx} is not an exact torch.Tensor (got {type(o_t)})."
                        )
                    elif o_t.device.type != "cuda":
                        type_violations.append(
                            f"Output #{idx} is on {o_t.device}, expected cuda."
                        )

                out_snap = snaps[0] if not isinstance(out, tuple) else snaps
                out_file = f"resp_{req_id}.pt"
                with torch.cuda.stream(side_stream):
                    _save_payload(out_dir / out_file, out_snap)
                side_stream.synchronize()
                del inputs, clones, poisoned, out, snaps
                reply(
                    {
                        "ok": True,
                        "output_file": out_file,
                        "mutated_indices": mutated_indices,
                        "type_violations": type_violations,
                    }
                )

            elif cmd == "PROFILE":
                assert run_fn is not None, "Worker not initialized"
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable for profiler")
                from torch.profiler import ProfilerActivity, profile

                inputs = _load_payload(in_dir / req["input_file"])
                prof_warm = run_fn(*inputs)
                torch.cuda.synchronize()
                del prof_warm

                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    prof_out = run_fn(*inputs)
                    torch.cuda.synchronize()
                del prof_out

                kernel_events: list[list[Any]] = []
                for evt in prof.key_averages():
                    dev_us = getattr(evt, "self_device_time_total", None)
                    if dev_us is None:
                        dev_us = getattr(evt, "self_cuda_time_total", 0.0)
                    if dev_us and dev_us > 0 and evt.key and not evt.key.startswith("Profiler"):
                        dev_type = str(getattr(evt, "device_type", ""))
                        if "CUDA" in dev_type.upper() or not evt.key.startswith("aten::"):
                            kernel_events.append([evt.key, float(dev_us)])
                if not kernel_events:
                    for evt in prof.key_averages():
                        dev_us = getattr(
                            evt,
                            "self_device_time_total",
                            getattr(evt, "self_cuda_time_total", 0.0),
                        )
                        if dev_us and dev_us > 0:
                            kernel_events.append([evt.key, float(dev_us)])

                del inputs, prof
                gc.collect()
                torch.cuda.empty_cache()
                reply({"ok": True, "kernel_events": kernel_events})

            elif cmd == "MEM_PROBE":
                assert run_fn is not None, "Worker not initialized"
                if not torch.cuda.is_available():
                    reply({"ok": True, "delta_bytes": 0, "mutated": False})
                    continue
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                post_import_idle_alloc = int(torch.cuda.memory_allocated())

                inputs = _load_payload(in_dir / req["input_file"])
                torch.cuda.synchronize()
                with_inputs_alloc = int(torch.cuda.memory_allocated())
                inputs_alloc = max(0, with_inputs_alloc - post_import_idle_alloc)
                fp_before = _tensor_fingerprint(inputs)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                reserved_before_call = int(torch.cuda.memory_reserved())

                try:
                    free_before_call = int(torch.cuda.mem_get_info()[0])
                except Exception:
                    free_before_call = 0

                torch.cuda.reset_peak_memory_stats()
                out = run_fn(*inputs)
                torch.cuda.synchronize()

                peak_alloc = int(torch.cuda.max_memory_allocated())
                torch_delta = max(0, peak_alloc - pre_import_alloc - inputs_alloc)
                reserved_after_call = int(torch.cuda.memory_reserved())
                torch_reserved_delta = max(0, reserved_after_call - reserved_before_call)
                try:
                    free_after_call = int(torch.cuda.mem_get_info()[0])
                    driver_delta = max(0, free_before_call - free_after_call)
                except Exception:
                    driver_delta = 0
                # Subtract PyTorch's caching-allocator segment over-reservation so only
                # raw non-PyTorch CUDA allocations (e.g. direct cudaMalloc) add on top.
                raw_cuda_delta = max(0, driver_delta - torch_reserved_delta)
                total_delta = torch_delta + raw_cuda_delta

                fp_after = _tensor_fingerprint(inputs)
                mutated = fp_before != fp_after

                del out, inputs
                gc.collect()
                torch.cuda.empty_cache()
                reply(
                    {
                        "ok": True,
                        "delta_bytes": int(total_delta),
                        "torch_delta_bytes": int(torch_delta),
                        "driver_delta_bytes": int(driver_delta),
                        "raw_cuda_delta_bytes": int(raw_cuda_delta),
                        "mutated": mutated,
                    }
                )

            elif cmd == "BENCH_LOAD_POOL":
                assert run_fn is not None, "Worker not initialized"
                bench_pool = []
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for fname in req["input_files"]:
                    bench_pool.append(_load_payload(in_dir / fname))
                if torch.cuda.is_available():
                    if bench_stream is None:
                        bench_stream = torch.cuda.Stream()
                    flush_l2 = bool(req.get("flush_l2", True))
                    if flush_l2 and l2_buf is None:
                        min_bytes = 128 * 1024 * 1024
                        try:
                            props = torch.cuda.get_device_properties(0)
                            l2_size = int(getattr(props, "L2_cache_size", 0) or 0)
                            if l2_size > 0:
                                min_bytes = max(min_bytes, int(math.ceil(2.5 * l2_size)))
                        except Exception:
                            pass
                        try:
                            free_b, _ = torch.cuda.mem_get_info()
                            target_b = min(256 * 1024 * 1024, max(min_bytes, int(free_b * 0.15)))
                            if free_b > 0:
                                target_b = min(target_b, int(free_b * 0.45))
                            target_b = max(32 * 1024 * 1024, target_b)
                        except Exception:
                            target_b = min_bytes
                        l2_buf = torch.empty(target_b // 4, dtype=torch.int32, device="cuda")

                    # Warmup submission on bench_stream
                    warmup = int(req.get("warmup", 10))
                    warmup_ms = float(req.get("warmup_ms", 150.0))
                    t0 = time.monotonic()
                    w_i = 0
                    with torch.cuda.stream(bench_stream):
                        while w_i < warmup or (time.monotonic() - t0) * 1000.0 < warmup_ms:
                            _ = run_fn(*bench_pool[w_i % len(bench_pool)])
                            w_i += 1
                            if w_i % 4 == 0:
                                bench_stream.synchronize()
                            if w_i >= max(warmup, 200):
                                break
                    bench_stream.synchronize()
                reply({"ok": True, "pool_len": len(bench_pool)})

            elif cmd == "BENCH_ROUND":
                assert run_fn is not None and bench_pool, "Bench pool not loaded"
                round_idx = int(req["round_idx"])
                reps = int(req["reps"])
                flush_l2 = bool(req.get("flush_l2", True))
                capture_rep = req.get("capture_rep")

                # Optionally replace round pool with fresh inputs for this round
                round_files = req.get("round_input_files")
                if round_files:
                    active_pool = [_load_payload(in_dir / f) for f in round_files]
                else:
                    active_pool = bench_pool

                times_ms: list[float] = []
                out_file = None
                captured_out = None

                if torch.cuda.is_available():
                    assert bench_stream is not None
                    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
                    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
                    t_wall_0 = time.perf_counter()
                    with torch.cuda.stream(bench_stream):
                        for rep in range(reps):
                            inp = active_pool[(round_idx * reps + rep) % len(active_pool)]
                            if flush_l2 and l2_buf is not None:
                                l2_buf.zero_()
                            starts[rep].record(bench_stream)
                            out = run_fn(*inp)
                            ends[rep].record(bench_stream)
                            if capture_rep is not None and rep == int(capture_rep):
                                captured_out = out
                    bench_stream.synchronize()
                    wall_ms = (time.perf_counter() - t_wall_0) * 1000.0
                    times_ms = [float(s.elapsed_time(e)) for s, e in zip(starts, ends)]
                    if captured_out is not None:
                        out_file = f"resp_{req_id}.pt"
                        with torch.cuda.stream(bench_stream):
                            _save_payload(out_dir / out_file, captured_out)
                        bench_stream.synchronize()
                else:
                    t_wall_0 = time.perf_counter()
                    for rep in range(reps):
                        inp = active_pool[(round_idx * reps + rep) % len(active_pool)]
                        t_s = time.perf_counter()
                        out = run_fn(*inp)
                        times_ms.append((time.perf_counter() - t_s) * 1000.0)
                        if capture_rep is not None and rep == int(capture_rep):
                            captured_out = out
                    wall_ms = (time.perf_counter() - t_wall_0) * 1000.0
                    if captured_out is not None:
                        out_file = f"resp_{req_id}.pt"
                        _save_payload(out_dir / out_file, captured_out)

                if round_files:
                    del active_pool
                reply(
                    {
                        "ok": True,
                        "times_ms": times_ms,
                        "wall_ms": round(wall_ms, 5),
                        "output_file": out_file,
                    }
                )

            elif cmd == "BENCH_SPOT_CHECK":
                assert run_fn is not None and bench_pool, "Bench pool not loaded"
                target_inp = bench_pool[0]
                backups, did_mutate = _mutate_first_float_inplace(target_inp)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                if not did_mutate:
                    reply({"ok": True, "mutated": False})
                    continue
                try:
                    if torch.cuda.is_available() and bench_stream is not None:
                        with torch.cuda.stream(bench_stream):
                            sub_out = run_fn(*target_inp)
                        bench_stream.synchronize()
                    else:
                        sub_out = run_fn(*target_inp)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                    out_file = f"resp_{req_id}.pt"
                    _save_payload(out_dir / out_file, sub_out)
                finally:
                    with torch.no_grad():
                        for orig, saved in backups:
                            orig.copy_(saved)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                reply({"ok": True, "mutated": True, "output_file": out_file})

            elif cmd == "BENCH_CLEAR":
                bench_pool = []
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                reply({"ok": True})

            else:
                reply({"ok": False, "error": f"Unknown RPC command: {cmd}"})

        except Exception as exc:
            reply({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return 0


# ---------------------------------------------------------------------------
# Trusted Coordinator client (`SubmissionWorker`)
# ---------------------------------------------------------------------------


def _stage_submission_readonly(submission_dir: Path, dest_dir: Path) -> None:
    """Copy submission_dir into a clean read-only staging directory (no symlinks / __pycache__)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(submission_dir, followlinks=False):
        dp = Path(dirpath)
        rel_dir = dp.relative_to(submission_dir)
        kept: list[str] = []
        for d in sorted(dirnames):
            full_d = dp / d
            if full_d.is_symlink() or d == "__pycache__":
                continue
            target_d = dest_dir / rel_dir / d
            target_d.mkdir(parents=True, exist_ok=True)
            kept.append(d)
        dirnames[:] = kept

        for f in sorted(filenames):
            full_f = dp / f
            if full_f.is_symlink() or not full_f.is_file():
                continue
            target_f = dest_dir / rel_dir / f
            shutil.copyfile(full_f, target_f)
            os.chmod(target_f, 0o444)

    # Lock directories read+execute only (bottom-up so we can still create children first)
    for dirpath, _, _ in os.walk(dest_dir, topdown=False):
        os.chmod(dirpath, 0o555)


def _resolve_runner_uid_gid() -> tuple[int, int] | None:
    """Return (uid, gid) of `runner` user if running as root and `runner` exists."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return None
    try:
        import pwd

        pw = pwd.getpwnam("runner")
        return (pw.pw_uid, pw.pw_gid)
    except Exception:
        return None


class SubmissionWorker:
    """Manages an isolated untrusted worker subprocess with privilege drop & hard timeouts."""

    def __init__(self, submission_dir: Path) -> None:
        self.submission_dir = submission_dir.resolve()
        self._root_tmp = Path(tempfile.mkdtemp(prefix="kb_worker_"))
        self._staging_dir = self._root_tmp / "submission_ro"
        self._cache_dir = self._root_tmp / "runner_cache"
        self._rpc_dir = self._root_tmp / "rpc"
        self._in_dir = self._rpc_dir / "in"
        self._out_dir = self._rpc_dir / "out"
        self._worker_script = self._root_tmp / "_kb_worker.py"
        self._req_counter = 0
        self._proc: subprocess.Popen[str] | None = None
        self._paused = False
        self._runner_ids = _resolve_runner_uid_gid()

        self.torch_extensions_dir = self._cache_dir / "torch_ext"
        self.triton_cache_dir = self._cache_dir / "triton_cache"
        self.tmp_dir = self._cache_dir / "tmp"
        self.home_dir = self._cache_dir / "home"

        self._setup_dirs()
        self._spawn()

    def _setup_dirs(self) -> None:
        _stage_submission_readonly(self.submission_dir, self._staging_dir)
        for d in (
            self._cache_dir,
            self.torch_extensions_dir,
            self.triton_cache_dir,
            self.tmp_dir,
            self.home_dir,
            self._rpc_dir,
            self._in_dir,
            self._out_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        shutil.copyfile(Path(__file__).resolve(), self._worker_script)
        os.chmod(self._worker_script, 0o444)
        os.chmod(self._root_tmp, 0o755)
        os.chmod(self._rpc_dir, 0o755)
        os.chmod(self._in_dir, 0o755)

        if self._runner_ids is not None:
            uid, gid = self._runner_ids
            for d in (
                self._cache_dir,
                self.torch_extensions_dir,
                self.triton_cache_dir,
                self.tmp_dir,
                self.home_dir,
                self._out_dir,
            ):
                os.chown(d, uid, gid)
                os.chmod(d, 0o755)

    def _spawn(self) -> None:
        env: dict[str, str] = {}
        for key in _SAFE_ENV_KEYS:
            if key in os.environ:
                env[key] = os.environ[key]
        env.update(
            {
                "TORCH_EXTENSIONS_DIR": str(self.torch_extensions_dir),
                "TRITON_CACHE_DIR": str(self.triton_cache_dir),
                "TMPDIR": str(self.tmp_dir),
                "HOME": str(self.home_dir),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            }
        )

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "bufsize": 1,
            "env": env,
            "cwd": str(self._staging_dir),
        }
        if self._runner_ids is not None:
            uid, gid = self._runner_ids

            def _drop_privs() -> None:
                os.setgid(gid)
                os.setuid(uid)
                _set_no_new_privs()

            popen_kwargs["preexec_fn"] = _drop_privs
        elif sys.platform.startswith("linux"):
            popen_kwargs["preexec_fn"] = _set_no_new_privs

        self._proc = subprocess.Popen(
            [sys.executable, str(self._worker_script), str(self._rpc_dir), str(self._staging_dir)],
            **popen_kwargs,
        )

    def _next_id(self) -> str:
        self._req_counter += 1
        return str(self._req_counter)

    def _write_input(self, req_id: str, payload: Any, tag: str = "") -> str:
        fname = f"req_{req_id}{tag}.pt"
        path = self._in_dir / fname
        _save_payload(path, payload)
        os.chmod(path, 0o444)
        return fname

    def _cleanup_file(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _rpc(self, payload: dict[str, Any], *, timeout_sec: float = 60.0) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("Submission worker process is not running.")
        if self._paused:
            self.resume()
        assert self._proc.stdin is not None and self._proc.stdout is not None

        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

        # Wait for one reply line with hard wall-clock timeout using select
        import select

        deadline = time.monotonic() + timeout_sec
        fd = self._proc.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self.kill()
                raise TimeoutError(
                    f"Submission worker timed out after {timeout_sec:.1f}s during {payload.get('cmd')}"
                )
            rlist, _, _ = select.select([fd], [], [], min(0.5, remaining))
            if rlist:
                line = self._proc.stdout.readline()
                if not line:
                    stderr_tail = ""
                    try:
                        if self._proc.stderr is not None:
                            stderr_tail = self._proc.stderr.read()[-1000:]
                    except Exception:
                        pass
                    rc = self._proc.poll()
                    raise RuntimeError(
                        f"Submission worker exited unexpectedly (rc={rc}): {stderr_tail}"
                    )
                resp = json.loads(line)
                if not resp.get("ok"):
                    raise RuntimeError(resp.get("error", "Unknown worker error"))
                return resp

    def pause(self) -> None:
        """Send SIGSTOP to freeze untrusted worker during reference benchmarking."""
        if self._proc is not None and self._proc.poll() is None and not self._paused:
            try:
                os.kill(self._proc.pid, signal.SIGSTOP)
                self._paused = True
            except OSError:
                pass

    def resume(self) -> None:
        """Send SIGCONT to resume untrusted worker."""
        if self._proc is not None and self._proc.poll() is None and self._paused:
            try:
                os.kill(self._proc.pid, signal.SIGCONT)
                self._paused = False
            except OSError:
                pass

    def init_and_warmup(
        self, first_inputs: tuple[Any, ...] | None, *, timeout_sec: float
    ) -> float:
        req_id = self._next_id()
        in_file = self._write_input(req_id, first_inputs) if first_inputs is not None else None
        t0 = time.monotonic()
        try:
            self._rpc(
                {"id": req_id, "cmd": "INIT", "input_file": in_file},
                timeout_sec=timeout_sec,
            )
            return time.monotonic() - t0
        finally:
            if in_file:
                self._cleanup_file(self._in_dir / in_file)

    def call(
        self, inputs: tuple[Any, ...], *, timeout_sec: float = 60.0, allow_cuda: bool = True
    ) -> Any:
        req_id = self._next_id()
        in_file = self._write_input(req_id, inputs)
        out_file: str | None = None
        try:
            resp = self._rpc(
                {"id": req_id, "cmd": "CALL", "input_file": in_file},
                timeout_sec=timeout_sec,
            )
            out_file = resp["output_file"]
            return _load_payload(self._out_dir / out_file, allow_cuda=allow_cuda)
        finally:
            self._cleanup_file(self._in_dir / in_file)
            if out_file:
                self._cleanup_file(self._out_dir / out_file)

    def stream_test(
        self, inputs: tuple[Any, ...], *, timeout_sec: float = 60.0
    ) -> tuple[Any, list[int], list[str]]:
        req_id = self._next_id()
        in_file = self._write_input(req_id, inputs)
        out_file: str | None = None
        try:
            resp = self._rpc(
                {"id": req_id, "cmd": "STREAM_TEST", "input_file": in_file},
                timeout_sec=timeout_sec,
            )
            out_file = resp["output_file"]
            out = _load_payload(self._out_dir / out_file, allow_cuda=True)
            return out, list(resp.get("mutated_indices", [])), list(resp.get("type_violations", []))
        finally:
            self._cleanup_file(self._in_dir / in_file)
            if out_file:
                self._cleanup_file(self._out_dir / out_file)

    def profile_call(
        self, inputs: tuple[Any, ...], *, timeout_sec: float = 60.0
    ) -> list[tuple[str, float]]:
        req_id = self._next_id()
        in_file = self._write_input(req_id, inputs)
        try:
            resp = self._rpc(
                {"id": req_id, "cmd": "PROFILE", "input_file": in_file},
                timeout_sec=timeout_sec,
            )
            return [(str(k), float(v)) for k, v in resp.get("kernel_events", [])]
        finally:
            self._cleanup_file(self._in_dir / in_file)

    def mem_probe(
        self, inputs: tuple[Any, ...], *, timeout_sec: float = 60.0
    ) -> dict[str, Any]:
        req_id = self._next_id()
        in_file = self._write_input(req_id, inputs)
        try:
            return self._rpc(
                {"id": req_id, "cmd": "MEM_PROBE", "input_file": in_file},
                timeout_sec=timeout_sec,
            )
        finally:
            self._cleanup_file(self._in_dir / in_file)

    def bench_load_pool(
        self,
        pool: list[tuple[Any, ...]],
        *,
        warmup: int = 10,
        warmup_ms: float = 150.0,
        flush_l2: bool = True,
        timeout_sec: float = 90.0,
    ) -> None:
        req_id = self._next_id()
        files = [self._write_input(req_id, inp, tag=f"_p{i}") for i, inp in enumerate(pool)]
        try:
            self._rpc(
                {
                    "id": req_id,
                    "cmd": "BENCH_LOAD_POOL",
                    "input_files": files,
                    "warmup": warmup,
                    "warmup_ms": warmup_ms,
                    "flush_l2": flush_l2,
                },
                timeout_sec=timeout_sec,
            )
        finally:
            for f in files:
                self._cleanup_file(self._in_dir / f)

    def bench_round(
        self,
        *,
        round_idx: int,
        reps: int,
        flush_l2: bool = True,
        capture_rep: int | None = None,
        round_pool: list[tuple[Any, ...]] | None = None,
        timeout_sec: float = 90.0,
    ) -> tuple[list[float], float, float, Any]:
        req_id = self._next_id()
        round_files: list[str] | None = None
        if round_pool:
            round_files = [
                self._write_input(req_id, inp, tag=f"_r{i}") for i, inp in enumerate(round_pool)
            ]
        out_file: str | None = None
        t0 = time.perf_counter()
        try:
            resp = self._rpc(
                {
                    "id": req_id,
                    "cmd": "BENCH_ROUND",
                    "round_idx": round_idx,
                    "reps": reps,
                    "flush_l2": flush_l2,
                    "capture_rep": capture_rep,
                    "round_input_files": round_files,
                },
                timeout_sec=timeout_sec,
            )
            coord_wall_ms = (time.perf_counter() - t0) * 1000.0
            out_file = resp.get("output_file")
            captured = (
                _load_payload(self._out_dir / out_file, allow_cuda=True) if out_file else None
            )
            return (
                [float(x) for x in resp["times_ms"]],
                float(resp["wall_ms"]),
                coord_wall_ms,
                captured,
            )
        finally:
            if round_files:
                for f in round_files:
                    self._cleanup_file(self._in_dir / f)
            if out_file:
                self._cleanup_file(self._out_dir / out_file)

    def bench_spot_check(self, *, timeout_sec: float = 60.0) -> tuple[bool, Any]:
        req_id = self._next_id()
        out_file: str | None = None
        try:
            resp = self._rpc(
                {"id": req_id, "cmd": "BENCH_SPOT_CHECK"},
                timeout_sec=timeout_sec,
            )
            if not resp.get("mutated"):
                return False, None
            out_file = resp["output_file"]
            return True, _load_payload(self._out_dir / out_file, allow_cuda=True)
        finally:
            if out_file:
                self._cleanup_file(self._out_dir / out_file)

    def bench_clear(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._rpc({"id": self._next_id(), "cmd": "BENCH_CLEAR"}, timeout_sec=15.0)
            except Exception:
                pass

    def kill(self) -> None:
        if self._proc is not None:
            if self._paused:
                self.resume()
            try:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
            except Exception:
                pass
            self._proc = None

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                if self._paused:
                    self.resume()
                self._rpc({"id": self._next_id(), "cmd": "CLOSE"}, timeout_sec=5.0)
                self._proc.wait(timeout=5.0)
            except Exception:
                self.kill()
            self._proc = None
        # Restore write bits on staging dir so rmtree can remove it cleanly
        try:
            if self._staging_dir.exists():
                for dirpath, _, filenames in os.walk(self._staging_dir):
                    os.chmod(dirpath, 0o700)
                    for f in filenames:
                        os.chmod(Path(dirpath) / f, 0o600)
            shutil.rmtree(self._root_tmp, ignore_errors=True)
        except Exception:
            pass

    def __enter__(self) -> SubmissionWorker:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: _kb_worker.py <rpc_dir> <submission_ro_dir>\n")
        raise SystemExit(2)
    raise SystemExit(_worker_main(Path(sys.argv[1]), Path(sys.argv[2])))
