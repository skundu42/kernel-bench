"""Local correctness, stream, memory, and L2-flushed timing check for t1_fused_residual_layernorm."""

from __future__ import annotations

import statistics
import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _check_case(name: str, inputs: tuple, *, rtol: float, atol: float) -> None:
    clones = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
    ref_norm, ref_res = reference(*inputs)
    out = kernel.run(*inputs)
    assert isinstance(out, tuple) and len(out) == 2, f"{name}: expected (normed, residual_out) tuple"
    out_norm, out_res = out
    for tag, o, r in [("normed", out_norm, ref_norm), ("residual_out", out_res, ref_res)]:
        assert isinstance(o, torch.Tensor), f"{name}/{tag}: expected Tensor, got {type(o)}"
        assert o.shape == r.shape, f"{name}/{tag}: shape {tuple(o.shape)} != {tuple(r.shape)}"
        assert o.dtype == r.dtype, f"{name}/{tag}: dtype {o.dtype} != {r.dtype}"
        assert torch.isfinite(o).all(), f"{name}/{tag}: non-finite values detected"
        torch.testing.assert_close(o.float(), r.float(), rtol=rtol, atol=atol)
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
    dtypes = [(torch.bfloat16, 2e-2, 2e-2), (torch.float16, 1e-2, 1e-2)] if device == "cuda" else [(torch.float32, 1e-4, 1e-4)]

    for dtype, rtol, atol in dtypes:
        for m, n in [(1, 127), (31, 768), *SAMPLE_SHAPES[:2]]:
            _check_case(f"{dtype}_{m}x{n}", make_inputs(m, n, dtype=dtype, device=device, seed=1), rtol=rtol, atol=atol)

        # Shifted large-mean input (tests numerical stability of variance) + all-equal row
        x, res, w, b, _ = make_inputs(32, 1024, dtype=dtype, device=device, seed=5)
        x = (x.float() + 500.0).to(dtype)
        res = (res.float() + 500.0).to(dtype)
        x[0] = 42.0
        res[0] = 7.0
        _check_case(f"{dtype}_shifted_mean_and_const_row", (x, res, w, b, 1e-2), rtol=max(rtol, 2e-2), atol=max(atol, 2e-2))

        # Non-contiguous views
        g = torch.Generator(device="cpu").manual_seed(9)
        x_nc = torch.randn((32, 1026), generator=g).to(device=device, dtype=dtype)[:, ::2]
        r_nc = torch.randn((32, 1026), generator=g).to(device=device, dtype=dtype)[:, ::2]
        w_nc = torch.randn((1026,), generator=g).to(device=device, dtype=dtype)[::2]
        b_nc = torch.randn((1026,), generator=g).to(device=device, dtype=dtype)[::2]
        _check_case(f"{dtype}_non_contiguous", (x_nc, r_nc, w_nc, b_nc, 1e-6), rtol=rtol, atol=atol)

    if device == "cuda":
        s_in = make_inputs(64, 4096, dtype=torch.bfloat16, device="cuda", seed=11)
        ref_n, ref_r = reference(*s_in)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            out_n, out_r = kernel.run(*s_in)
        s.synchronize()
        assert out_n.dtype == ref_n.dtype and out_r.dtype == ref_r.dtype
        torch.testing.assert_close(out_n.float(), ref_n.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_r.float(), ref_r.float(), rtol=2e-2, atol=2e-2)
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
