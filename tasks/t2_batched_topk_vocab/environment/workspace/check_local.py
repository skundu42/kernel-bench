"""Local correctness, stream, memory, and L2-flushed timing check for t2_batched_topk_vocab."""

from __future__ import annotations

import statistics
import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _check_case(name: str, inputs: tuple) -> None:
    logits, k = inputs
    b, v = logits.shape
    orig_logits = logits.clone()
    ref_vals, _ = reference(logits, k)
    out = kernel.run(logits, k)
    assert isinstance(out, tuple) and len(out) == 2, f"{name}: expected (values, indices) tuple"
    out_vals, out_idx = out
    assert isinstance(out_vals, torch.Tensor) and isinstance(out_idx, torch.Tensor)
    assert out_vals.shape == (b, k) and out_vals.dtype == logits.dtype, (
        f"{name}/values: {out_vals.shape},{out_vals.dtype} != {(b, k)},{logits.dtype}"
    )
    assert out_idx.shape == (b, k) and out_idx.dtype == torch.int64, (
        f"{name}/indices: {out_idx.shape},{out_idx.dtype} != {(b, k)},torch.int64"
    )
    assert torch.isfinite(out_vals).all(), f"{name}: non-finite values"
    assert torch.equal(out_vals, ref_vals), (
        f"{name}: sorted top-k values mismatch (max_abs={(out_vals.float() - ref_vals.float()).abs().max().item():.5g})"
    )
    assert (out_idx >= 0).all() and (out_idx < v).all(), f"{name}: indices out of bounds [0, {v})"
    if k > 1:
        sorted_idx, _ = torch.sort(out_idx, dim=-1)
        assert (sorted_idx[:, 1:] > sorted_idx[:, :-1]).all(), f"{name}: duplicate indices in row"
    gathered = torch.gather(logits, 1, out_idx)
    assert torch.equal(gathered, out_vals), f"{name}: logits[row, indices] != values"
    assert torch.equal(orig_logits, logits), f"{name}: logits input was mutated"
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
    dtypes = [torch.bfloat16, torch.float16, torch.float32] if device == "cuda" else [torch.float32]

    for dtype in dtypes:
        _check_case(f"{dtype}_k1_prime", make_inputs(8, 1009, 1, dtype=dtype, device=device, seed=1))
        _check_case(f"{dtype}_k8_small", make_inputs(4, 127, 8, dtype=dtype, device=device, seed=2))
        _check_case(f"{dtype}_k32_32k", make_inputs(8, 32000, 32, dtype=dtype, device=device, seed=3))
        _check_case(f"{dtype}_k64_wide", make_inputs(4, 128256, 64, dtype=dtype, device=device, seed=4))

        # Ties / duplicates + all-negative values
        g = torch.Generator(device="cpu").manual_seed(5)
        ties = torch.randint(-5, 3, (16, 4099), generator=g).to(device=device, dtype=dtype) - 100.0
        ties[0] = -42.0
        _check_case(f"{dtype}_ties_negative", (ties, 32))

        # Non-contiguous strided logits
        nc = torch.randn((16, 4098), generator=g).to(device=device, dtype=dtype)[:, ::2]
        _check_case(f"{dtype}_non_contiguous", (nc, 16))

    if device == "cuda":
        s_in = make_inputs(16, 32000, 32, dtype=torch.bfloat16, device="cuda", seed=11)
        ref_v, _ = reference(*s_in)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            ov, oi = kernel.run(*s_in)
        s.synchronize()
        assert ov.dtype == ref_v.dtype and oi.dtype == torch.int64 and torch.equal(ov, ref_v)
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
