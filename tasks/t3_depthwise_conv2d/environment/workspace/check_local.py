"""Local correctness, contract, and L2-flushed timing check for t3_depthwise_conv2d."""

from __future__ import annotations

import sys
import torch
import torch.nn.functional as F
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
    x, w, b, s, p = inputs
    x0, w0, b0 = x.clone(), w.clone(), b.clone()
    ref = reference(x, w, b, s, p)
    out = kernel.run(x, w, b, s, p)
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    assert torch.equal(x, x0) and torch.equal(w, w0) and torch.equal(b, b0), f"{name}: inputs mutated!"
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    print(f"PASS {name}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for shape, dtype in [
        ((4, 64, 37, 53, 3, 1, 1), torch.bfloat16),
        ((4, 128, 63, 47, 5, 2, 2), torch.float16),
        ((2, 64, 29, 31, 3, 1, 0), torch.float16),
        ((1, 1, 19, 23, 5, 1, 2), torch.bfloat16),
        ((4, 128, 55, 49, 7, 2, 3), torch.bfloat16),
    ]:
        _check_case(f"{shape}_{dtype}", make_inputs(*shape, dtype=dtype, device=device, seed=1))

    # Channels-last non-contiguous input
    x, w, b, s, p = make_inputs(4, 64, 32, 32, 5, 1, 2, dtype=torch.bfloat16, device=device, seed=2)
    _check_case("channels_last", (x.to(memory_format=torch.channels_last), w, b, s, p))

    if device == "cuda":
        side = torch.cuda.Stream()
        inp_s = make_inputs(2, 64, 32, 32, 5, 1, 2, dtype=torch.bfloat16, device="cuda", seed=3)
        ref_s = reference(*inp_s)
        with torch.cuda.stream(side):
            out_s = kernel.run(*inp_s)
        side.synchronize()
        torch.testing.assert_close(out_s.float(), ref_s.float(), rtol=2e-2, atol=2e-2)
        print("PASS non_default_stream")

        native_ref = lambda x, w, b, s, p: F.silu(F.conv2d(x, w, b, stride=s, padding=p, groups=x.shape[1]))
        compiled_ref = torch.compile(native_ref)
        for shape in SAMPLE_SHAPES[1:]:
            inp = make_inputs(*shape, dtype=torch.bfloat16, device="cuda", seed=4)
            kernel.run(*inp)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            out = kernel.run(*inp)
            torch.cuda.synchronize()
            peak_mb = (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)
            del out
            sub_ms = _bench_ms(kernel.run, inp)
            eager_ms = _bench_ms(native_ref, inp)
            comp_ms = _bench_ms(compiled_ref, inp)
            print(
                f"BENCH {shape}: sub={sub_ms:.3f} ms | eager={eager_ms:.3f} ms | "
                f"compile={comp_ms:.3f} ms | vs_strong={min(eager_ms, comp_ms) / sub_ms:.2f}x | "
                f"peak_alloc={peak_mb:.1f} MiB"
            )


if __name__ == "__main__":
    main()
