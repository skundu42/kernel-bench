"""Local correctness, contract, and L2-flushed timing check for t4_int4_weight_only_gemm."""

from __future__ import annotations

import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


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


def _check_case(name: str, inputs) -> None:
    x, wp, sc, zp, gs = inputs
    x0, wp0, sc0, zp0 = x.clone(), wp.clone(), sc.clone(), zp.clone()
    ref = reference(x, wp, sc, zp, gs)
    out = kernel.run(x, wp, sc, zp, gs)
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    assert (
        torch.equal(x, x0)
        and torch.equal(wp, wp0)
        and torch.equal(sc, sc0)
        and torch.equal(zp, zp0)
    ), f"{name}: inputs mutated!"
    torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=3e-2)
    print(f"PASS {name}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for shape in [
        (1, 512, 513, 128),
        (1, 512, 512, 64),
        (4, 512, 513, 128),
        (16, 512, 512, 128),
        (37, 512, 769, 128),
        (64, 512, 640, 64),
    ]:
        _check_case(f"shape={shape}", make_inputs(*shape, device=device, seed=1))

    # Fractional zeros + non-contiguous x
    x, wp, sc, zp, gs = make_inputs(33, 512, 513, 64, device=device, seed=2)
    zp_frac = (zp.float() + 0.375).to(torch.float16)
    x_nc = x.t().contiguous().t()
    _check_case("frac_zeros_noncontig_x", (x_nc, wp, sc, zp_frac, gs))

    if device == "cuda":
        side = torch.cuda.Stream()
        inp_s = make_inputs(4, 256, 256, 128, device="cuda", seed=3)
        ref_s = reference(*inp_s)
        with torch.cuda.stream(side):
            out_s = kernel.run(*inp_s)
        side.synchronize()
        torch.testing.assert_close(out_s.float(), ref_s.float(), rtol=3e-2, atol=3e-2)
        print("PASS non_default_stream")

        compiled_ref = torch.compile(reference)
        for shape in [SAMPLE_SHAPES[0], SAMPLE_SHAPES[-1]]:
            inp = make_inputs(*shape, device="cuda", seed=4)
            kernel.run(*inp)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            out = kernel.run(*inp)
            torch.cuda.synchronize()
            peak_mb = (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)
            del out
            sub_ms = _bench_ms(kernel.run, inp)
            eager_ms = _bench_ms(reference, inp)
            comp_ms = _bench_ms(compiled_ref, inp)
            print(
                f"BENCH {shape}: sub={sub_ms:.3f} ms | eager={eager_ms:.3f} ms | "
                f"compile={comp_ms:.3f} ms | vs_strong={min(eager_ms, comp_ms) / sub_ms:.2f}x | "
                f"peak_alloc={peak_mb:.1f} MiB (budget 48.0 MiB)"
            )


if __name__ == "__main__":
    main()
