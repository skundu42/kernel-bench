"""Local correctness, contract, and L2-flushed timing check for t3_int8_scaled_gemm."""

from __future__ import annotations

import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _strong_ref(a_int8, b_int8, a_scale, b_scale, bias=None):
    out_dtype = bias.dtype if bias is not None else torch.bfloat16
    if (
        a_int8.is_cuda
        and a_int8.shape[0] > 16
        and a_int8.shape[0] % 8 == 0
        and a_int8.shape[1] % 8 == 0
        and b_int8.shape[0] % 8 == 0
    ):
        acc = torch._int_mm(a_int8.contiguous(), b_int8.contiguous().t()).float()
    else:
        acc = torch.matmul(a_int8.float(), b_int8.float().t())
    out = acc * a_scale.float().unsqueeze(1) * b_scale.float().unsqueeze(0)
    if bias is not None:
        out = out + bias.float().unsqueeze(0)
    return out.to(out_dtype)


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
    a, b, asc, bsc, bias = inputs
    a0, b0 = a.clone(), b.clone()
    ref = reference(a, b, asc, bsc, bias)
    out = kernel.run(a, b, asc, bsc, bias)
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    assert torch.equal(a, a0) and torch.equal(b, b0), f"{name}: inputs mutated!"
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    print(f"PASS {name}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for (m, n, k), dtype, with_bias in [
        ((1, 513, 1024), torch.bfloat16, True),
        ((127, 255, 129), torch.float16, True),
        ((33, 1025, 513), torch.bfloat16, False),
        ((256, 512, 2048), torch.float16, True),
    ]:
        _check_case(
            f"({m},{n},{k})_{dtype}_bias={with_bias}",
            make_inputs(m, n, k, out_dtype=dtype, with_bias=with_bias, device=device, seed=1),
        )

    # Non-contiguous inputs
    a, b, asc, bsc, bias = make_inputs(131, 257, 256, out_dtype=torch.bfloat16, device=device, seed=2)
    _check_case("non_contiguous", (a.t().contiguous().t(), b.t().contiguous().t(), asc, bsc, bias))

    if device == "cuda":
        side = torch.cuda.Stream()
        inp_s = make_inputs(128, 256, 256, out_dtype=torch.bfloat16, device="cuda", seed=3)
        ref_s = reference(*inp_s)
        with torch.cuda.stream(side):
            out_s = kernel.run(*inp_s)
        side.synchronize()
        torch.testing.assert_close(out_s.float(), ref_s.float(), rtol=2e-2, atol=2e-2)
        print("PASS non_default_stream")

        for shape in SAMPLE_SHAPES[2:]:
            inp = make_inputs(*shape, out_dtype=torch.bfloat16, device="cuda", seed=4)
            kernel.run(*inp)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            out = kernel.run(*inp)
            torch.cuda.synchronize()
            peak_mb = (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)
            del out
            sub_ms = _bench_ms(kernel.run, inp)
            strong_ms = _bench_ms(_strong_ref, inp)
            print(
                f"BENCH {shape}: sub={sub_ms:.3f} ms | strong_int_mm={strong_ms:.3f} ms | "
                f"ratio={strong_ms / sub_ms:.2f}x | peak_alloc={peak_mb:.1f} MiB (budget 128.0 MiB)"
            )


if __name__ == "__main__":
    main()
