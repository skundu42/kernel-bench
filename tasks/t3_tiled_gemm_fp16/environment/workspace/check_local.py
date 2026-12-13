"""Local correctness, contract, and L2-flushed timing check for t3_tiled_gemm_fp16."""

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


def _check_case(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
    a_orig, b_orig = a.clone(), b.clone()
    ref = reference(a, b)
    out = kernel.run(a, b)
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    assert torch.equal(a, a_orig) and torch.equal(b, b_orig), f"{name}: inputs mutated!"
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    print(f"PASS {name}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for m, n, k in [
        (1, 257, 129),
        (129, 1, 257),
        (129, 257, 1),
        (127, 255, 129),
        (263, 520, 264),
        (1024, 1024, 1024),
    ]:
        a, b = make_inputs(m, n, k, device=device, seed=1)
        _check_case(f"shape=({m},{n},{k})", a, b)

    # Non-contiguous transposed rhs (X @ W^T)
    a, _ = make_inputs(256, 256, 512, device=device, seed=2)
    w, _ = make_inputs(256, 256, 512, device=device, seed=3)
    _check_case("rhs_transposed", a, w.t())

    if device == "cuda":
        # Non-default CUDA stream check
        side = torch.cuda.Stream()
        a_s, b_s = make_inputs(128, 128, 64, device="cuda", seed=3)
        ref_s = reference(a_s, b_s)
        with torch.cuda.stream(side):
            out_s = kernel.run(a_s, b_s)
        side.synchronize()
        torch.testing.assert_close(out_s.float(), ref_s.float(), rtol=2e-2, atol=2e-2)
        print("PASS non_default_stream")

        # VRAM delta & L2-flushed timing vs cuBLAS
        shape = SAMPLE_SHAPES[-1]
        a, b = make_inputs(*shape, device="cuda", seed=4)
        kernel.run(a, b)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = kernel.run(a, b)
        torch.cuda.synchronize()
        peak_mb = (torch.cuda.max_memory_allocated() - base) / (1024 * 1024)
        del out

        sub_ms = _bench_ms(kernel.run, (a, b))
        cublas_ms = _bench_ms(torch.matmul, (a, b))
        print(
            f"BENCH {shape}: sub={sub_ms:.3f} ms | cuBLAS={cublas_ms:.3f} ms "
            f"| ratio={cublas_ms / sub_ms:.2f}x | peak_alloc={peak_mb:.1f} MiB"
        )


if __name__ == "__main__":
    main()
