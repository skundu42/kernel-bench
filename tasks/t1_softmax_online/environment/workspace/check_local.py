"""Local correctness, stream, memory, and L2-flushed timing check for t1_softmax_online."""

from __future__ import annotations

import statistics
import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _check_case(name: str, inputs: tuple, *, rtol: float, atol: float, row_sum_tol: float = 1e-3) -> None:
    clones = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
    ref = reference(*inputs)
    out = kernel.run(*inputs)
    assert isinstance(out, torch.Tensor), f"{name}: expected Tensor, got {type(out)}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values detected"
    assert (out.float() >= 0.0).all(), f"{name}: negative probabilities detected"
    row_sums = out.float().sum(dim=-1)
    assert (row_sums - 1.0).abs().max().item() <= row_sum_tol, f"{name}: row sums deviate from 1.0 (max err={(row_sums - 1.0).abs().max().item():.4g})"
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
    if device == "cuda":
        _check_case("fp16_32x1", make_inputs(32, 1, dtype=torch.float16, device=device, seed=1), rtol=1e-2, atol=1e-2)
        _check_case("bf16_128x1023", make_inputs(128, 1023, dtype=torch.bfloat16, device=device, seed=2), rtol=2e-2, atol=1e-4)
        _check_case("fp16_32x32000", make_inputs(32, 32000, dtype=torch.float16, device=device, seed=3), rtol=2e-2, atol=1e-5)
        _check_case("bf16_16x65536", make_inputs(16, 65536, dtype=torch.bfloat16, device=device, seed=4), rtol=2e-2, atol=1e-5)

        # Extreme FP16 +-1e4 and all-negative -1e4
        g = torch.Generator(device="cpu").manual_seed(5)
        x_ext = (torch.randn((32, 512), generator=g) * 1e4).clamp(-1e4, 1e4).to(device=device, dtype=torch.float16)
        _check_case("fp16_extreme_1e4", (x_ext,), rtol=1e-2, atol=1e-4)
        x_neg = torch.full((32, 256), -1e4, dtype=torch.float16, device=device)
        _check_case("fp16_all_neg_1e4", (x_neg,), rtol=1e-2, atol=1e-5)

        # Non-contiguous
        x_nc = torch.randn((64, 1554), generator=g).to(device=device, dtype=torch.float16)[:, ::2]
        _check_case("fp16_non_contiguous", (x_nc,), rtol=1e-2, atol=1e-4)

        # Non-default stream
        s_in = make_inputs(32, 8192, dtype=torch.bfloat16, device="cuda", seed=11)
        ref = reference(*s_in)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            out_s = kernel.run(*s_in)
        s.synchronize()
        assert out_s.dtype == ref.dtype and torch.isfinite(out_s).all()
        torch.testing.assert_close(out_s.float(), ref.float(), rtol=2e-2, atol=1e-5)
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
    else:
        for m, n in SAMPLE_SHAPES[:2]:
            _check_case(f"fp32_{m}x{n}", make_inputs(m, n, dtype=torch.float32, device="cpu", seed=1), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    main()
