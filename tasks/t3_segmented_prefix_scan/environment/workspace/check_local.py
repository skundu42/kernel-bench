"""Local correctness, contract, and L2-flushed timing check for t3_segmented_prefix_scan."""

from __future__ import annotations

import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _strong_ref(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    n = values.numel()
    if n == 0:
        return torch.empty_like(values)
    global_cs = torch.cumsum(values, dim=0)
    idx = torch.arange(n, device=values.device, dtype=offsets.dtype)
    seg_ids = torch.searchsorted(offsets[1:], idx, right=True)
    seg_starts = offsets[seg_ids]
    prev_idx = (seg_starts - 1).clamp_min(0)
    carry = torch.where(seg_starts > 0, global_cs[prev_idx], torch.zeros_like(global_cs))
    return global_cs - carry


def _bench_ms(fn, args, warmup: int = 5, iters: int = 20) -> float:
    flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int8, device="cuda")
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush_buf.zero_()
        starts[i].record()
        fn(*args)
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[len(times) // 2]


def _check_case(name: str, values: torch.Tensor, offsets: torch.Tensor, tol: float = 1e-3) -> None:
    v0, o0 = values.clone(), offsets.clone()
    ref = reference(values, offsets)
    out = kernel.run(values, offsets)
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    assert torch.equal(values, v0) and torch.equal(offsets, o0), f"{name}: inputs mutated!"
    if out.numel() > 0:
        torch.testing.assert_close(out, ref, rtol=tol, atol=tol)
    print(f"PASS {name}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _check_case("empty_n0", *make_inputs(0, 8, device=device, seed=1), tol=1e-4)
    _check_case("single_seg", *make_inputs(4099, 1, device=device, seed=2))
    _check_case("random_4099", *make_inputs(4099, 64, device=device, seed=3))
    _check_case("singletons_513", *make_inputs(513, 513, device=device, seed=4), tol=1e-4)

    # Trailing empty segments & non-contiguous values
    vals_raw = (torch.randn(4096 * 2, device=device) * 0.1)[::2]
    offs_te = torch.tensor([0, 0, 1300, 1300, 4096, 4096, 4096], dtype=torch.int64, device=device)
    _check_case("noncontig_trailing_empties", vals_raw, offs_te)

    if device == "cuda":
        side = torch.cuda.Stream()
        v_s, o_s = make_inputs(4097, 32, device="cuda", seed=5)
        ref_s = reference(v_s, o_s)
        with torch.cuda.stream(side):
            out_s = kernel.run(v_s, o_s)
        side.synchronize()
        torch.testing.assert_close(out_s, ref_s, rtol=1e-3, atol=1e-3)
        print("PASS non_default_stream")

        compiled_ref = torch.compile(_strong_ref)
        for n, segs in SAMPLE_SHAPES[1:]:
            inp = make_inputs(n, segs, device="cuda", seed=6)
            kernel.run(*inp)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            out = kernel.run(*inp)
            torch.cuda.synchronize()
            peak_mb = (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)
            del out
            sub_ms = _bench_ms(kernel.run, inp)
            eager_ms = _bench_ms(_strong_ref, inp)
            comp_ms = _bench_ms(compiled_ref, inp)
            print(
                f"BENCH ({n}, {segs}): sub={sub_ms:.3f} ms | eager={eager_ms:.3f} ms | "
                f"compile={comp_ms:.3f} ms | vs_strong={min(eager_ms, comp_ms) / sub_ms:.2f}x | "
                f"peak_alloc={peak_mb:.1f} MiB"
            )


if __name__ == "__main__":
    main()
