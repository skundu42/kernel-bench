"""Local correctness, stream, memory, and L2-flushed timing check for t1_fused_gelu_bias."""

from __future__ import annotations

import statistics
import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _check_case(name: str, inputs: tuple, *, rtol: float, atol: float) -> None:
    clones = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
    ref = reference(*inputs)
    out = kernel.run(*inputs)
    assert isinstance(out, torch.Tensor), f"{name}: expected Tensor, got {type(out)}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values detected"
    torch.testing.assert_close(out.float(), ref.float(), rtol=rtol, atol=atol)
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
        for b, n in [(1, 127), (19, 1), *SAMPLE_SHAPES[:2]]:
            _check_case(f"{dtype}_{b}x{n}", make_inputs(b, n, dtype=dtype, device=device, seed=1), rtol=rtol, atol=atol)

        # Extreme magnitude (u ~ +-100)
        x, bias, res = make_inputs(32, 256, dtype=dtype, device=device, seed=7)
        x = (x.float() * 40.0).clamp(-120.0, 120.0).to(dtype)
        bias = (bias.float() * 40.0).clamp(-120.0, 120.0).to(dtype)
        _check_case(f"{dtype}_extreme_100", (x, bias, res), rtol=rtol, atol=atol)

        # Transposed / strided non-contiguous inputs + strided bias
        g = torch.Generator(device="cpu").manual_seed(9)
        x_t = torch.randn((129, 64), generator=g, dtype=torch.float32).to(device=device, dtype=dtype).t()
        r_s = torch.randn((64, 258), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)[:, ::2]
        b_s = torch.randn((258,), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)[::2]
        _check_case(f"{dtype}_non_contiguous", (x_t, b_s, r_s), rtol=rtol, atol=atol)

    if device == "cuda":
        # Non-default CUDA stream check
        stream_inputs = make_inputs(64, 513, dtype=torch.bfloat16, device="cuda", seed=11)
        ref = reference(*stream_inputs)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            out_s = kernel.run(*stream_inputs)
        s.synchronize()
        assert out_s.dtype == ref.dtype and torch.isfinite(out_s).all()
        torch.testing.assert_close(out_s.float(), ref.float(), rtol=2e-2, atol=2e-2)
        print("PASS non_default_stream")

        # Peak VRAM delta & L2-flushed timing vs eager and torch.compile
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
