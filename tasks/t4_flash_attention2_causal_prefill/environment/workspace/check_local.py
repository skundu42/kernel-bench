"""Local correctness, contract, and L2-flushed timing check for t4_flash_attention2_causal_prefill."""

from __future__ import annotations

import sys
import torch
import torch.nn.functional as F
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _strong_ref(q, k, v, scale=None):
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=True, scale=scale, enable_gqa=(q.shape[1] != k.shape[1])
    )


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


def _check_case(name: str, inputs, tol: float = 2e-2) -> None:
    q, k, v, scale = inputs
    q0, k0, v0 = q.clone(), k.clone(), v.clone()
    ref = reference(q, k, v, scale)
    out = kernel.run(q, k, v, scale)
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    assert torch.equal(q, q0) and torch.equal(k, k0) and torch.equal(v, v0), f"{name}: inputs mutated!"
    torch.testing.assert_close(out.float(), ref.float(), rtol=tol, atol=tol)
    print(f"PASS {name}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for shape, dtype, scale in [
        ((2, 8, 2, 1, 64), torch.bfloat16, None),
        ((2, 16, 4, 127, 64), torch.float16, None),
        ((2, 16, 16, 513, 128), torch.bfloat16, None),
        ((2, 16, 1, 257, 64), torch.float16, 0.05),
    ]:
        _check_case(f"{shape}_{dtype}_scale={scale}", make_inputs(*shape, dtype=dtype, scale=scale, device=device, seed=1))

    # Non-contiguous (B, S, H, D).transpose(1, 2)
    q, k, v, sc = make_inputs(2, 16, 4, 300, 128, dtype=torch.bfloat16, device=device, seed=2)
    q_nc = q.transpose(1, 2).contiguous().transpose(1, 2)
    k_nc = k.transpose(1, 2).contiguous().transpose(1, 2)
    v_nc = v.transpose(1, 2).contiguous().transpose(1, 2)
    _check_case("non_contiguous_bshd_t", (q_nc, k_nc, v_nc, sc))

    if device == "cuda":
        side = torch.cuda.Stream()
        inp_s = make_inputs(2, 16, 4, 256, 128, dtype=torch.bfloat16, device="cuda", seed=3)
        ref_s = reference(*inp_s)
        with torch.cuda.stream(side):
            out_s = kernel.run(*inp_s)
        side.synchronize()
        torch.testing.assert_close(out_s.float(), ref_s.float(), rtol=2e-2, atol=2e-2)
        print("PASS non_default_stream")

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
            sdpa_ms = _bench_ms(_strong_ref, inp)
            print(
                f"BENCH {shape}: sub={sub_ms:.3f} ms | sdpa={sdpa_ms:.3f} ms | "
                f"ratio={sdpa_ms / sub_ms:.2f}x | peak_alloc={peak_mb:.1f} MiB (budget 128.0 MiB)"
            )


if __name__ == "__main__":
    main()
