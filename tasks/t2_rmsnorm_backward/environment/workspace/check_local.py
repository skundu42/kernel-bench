"""Local correctness, stream, memory, and L2-flushed timing check for t2_rmsnorm_backward."""

from __future__ import annotations

import statistics
import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _check_case(name: str, inputs: tuple, *, dx_tol=(2e-2, 2e-2), dw_tol=(3e-2, 5e-2)) -> None:
    clones = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
    ref_dx, ref_dw = reference(*inputs)
    out = kernel.run(*inputs)
    assert isinstance(out, tuple) and len(out) == 2, f"{name}: expected (dx, dweight) tuple"
    dx, dw = out
    for tag, o, r, (rt, at) in [("dx", dx, ref_dx, dx_tol), ("dweight", dw, ref_dw, dw_tol)]:
        assert isinstance(o, torch.Tensor), f"{name}/{tag}: expected Tensor, got {type(o)}"
        assert o.shape == r.shape, f"{name}/{tag}: shape {tuple(o.shape)} != {tuple(r.shape)}"
        assert o.dtype == r.dtype, f"{name}/{tag}: dtype {o.dtype} != {r.dtype}"
        assert torch.isfinite(o).all(), f"{name}/{tag}: non-finite values detected"
        torch.testing.assert_close(o.float(), r.float(), rtol=rt, atol=at)
    for idx, (orig, cur) in enumerate(zip(clones, inputs)):
        if isinstance(cur, torch.Tensor):
            assert torch.equal(orig, cur), f"{name}: input #{idx} was mutated"
    print(f"PASS {name}")


def _bench_cuda(fn, inputs: tuple, flush_buf: torch.Tensor, warmup: int = 5, reps: int = 20) -> float:
    for _ in range(warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        flush_buf.zero_()
        starts[i].record()
        fn(*inputs)
        ends[i].record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtypes = [torch.bfloat16, torch.float16] if device == "cuda" else [torch.float32]

    for dtype in dtypes:
        for m, n in [(1, 127), *SAMPLE_SHAPES[:2], (32, 12288)]:
            _check_case(f"{dtype}_{m}x{n}", make_inputs(m, n, dtype=dtype, device=device, seed=1))

        # Varying eps, large scale + zero row
        dy, x, w, _ = make_inputs(64, 768, dtype=dtype, device=device, seed=5)
        x = (x.float() * 100.0).to(dtype)
        x[0] = 0.0
        _check_case(f"{dtype}_scale100_zero_eps1e2", (dy, x, w, 1e-2))

        # Non-contiguous dy, x, weight
        g = torch.Generator(device="cpu").manual_seed(9)
        dy_nc = torch.randn((64, 1538), generator=g).to(device=device, dtype=dtype)[:, ::2]
        x_nc = torch.randn((64, 1538), generator=g).to(device=device, dtype=dtype)[:, ::2]
        w_nc = torch.randn((1538,), generator=g).to(device=device, dtype=dtype)[::2]
        _check_case(f"{dtype}_non_contiguous", (dy_nc, x_nc, w_nc, 1e-5))

    if device == "cuda":
        s_in = make_inputs(128, 4096, dtype=torch.bfloat16, device="cuda", seed=11)
        ref_dx, ref_dw = reference(*s_in)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            dx_s, dw_s = kernel.run(*s_in)
        s.synchronize()
        assert dx_s.dtype == ref_dx.dtype and dw_s.dtype == ref_dw.dtype
        torch.testing.assert_close(dx_s.float(), ref_dx.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dw_s.float(), ref_dw.float(), rtol=3e-2, atol=5e-2)
        print("PASS non_default_stream")

        bench_inputs = make_inputs(*SAMPLE_SHAPES[-1], dtype=torch.bfloat16, device="cuda", seed=2)
        kernel.run(*bench_inputs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        _out = kernel.run(*bench_inputs)
        torch.cuda.synchronize()
        peak_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 2)
        del _out

        l2_bytes = max(64 * 1024 * 1024, int(2.5 * getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 48 * 1024 * 1024)))
        flush_buf = torch.empty(l2_bytes // 4, dtype=torch.int32, device="cuda")

        sub_ms = _bench_cuda(kernel.run, bench_inputs, flush_buf)
        eager_ms = _bench_cuda(reference, bench_inputs, flush_buf)
        try:
            compiled_ref = torch.compile(reference)
            comp_ms = _bench_cuda(compiled_ref, bench_inputs, flush_buf)
            comp_str = f"compile={comp_ms:.3f} ms ({comp_ms / sub_ms:.2f}x)"
        except Exception as exc:
            comp_str = f"compile=N/A ({exc})"
        print(
            f"BENCH {SAMPLE_SHAPES[-1]}: sub={sub_ms:.3f} ms | eager={eager_ms:.3f} ms ({eager_ms / sub_ms:.2f}x) | "
            f"{comp_str} | peak_delta={peak_mib:.1f} MiB"
        )


if __name__ == "__main__":
    main()
