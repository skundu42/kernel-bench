"""Local correctness, contract, and L2-flushed timing check for t4_fused_moe_top2_dispatch."""

from __future__ import annotations

import sys
import torch
import torch.nn.functional as F
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _strong_ref(x, router_logits, w1, w2):
    T, D = x.shape
    E, two_h, _ = w1.shape
    H = two_h // 2
    topk_vals, topk_idx = torch.topk(router_logits.float(), k=2, dim=-1)
    weights = F.softmax(topk_vals, dim=-1).to(x.dtype)
    out = torch.zeros((T, D), dtype=x.dtype, device=x.device)
    flat_tok = torch.arange(T, device=x.device).repeat_interleave(2)
    flat_exp = topk_idx.reshape(-1)
    flat_w = weights.reshape(-1)
    for e in range(E):
        idx = (flat_exp == e).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        toks = flat_tok[idx]
        xe = x.index_select(0, toks)
        proj = F.linear(xe, w1[e])
        gate, up = proj.split(H, dim=-1)
        ye = F.linear(F.silu(gate) * up, w2[e])
        out.index_add_(0, toks, ye * flat_w[idx].unsqueeze(-1))
    return out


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
    x, rl, w1, w2 = inputs
    x0, rl0 = x.clone(), rl.clone()
    ref = reference(x, rl, w1, w2)
    out = kernel.run(x, rl, w1, w2)
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    assert torch.equal(x, x0) and torch.equal(rl, rl0), f"{name}: inputs mutated!"
    torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=3e-2)
    print(f"PASS {name}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for shape, dtype in [
        ((1, 256, 512, 8), torch.bfloat16),
        ((33, 512, 1024, 8), torch.float16),
        ((67, 384, 768, 8), torch.bfloat16),
        ((65, 256, 512, 2), torch.float16),
        ((64, 256, 512, 64), torch.bfloat16),
    ]:
        _check_case(f"{shape}_{dtype}", make_inputs(*shape, dtype=dtype, device=device, seed=1))

    # Skewed routing + router_logits matching x.dtype + non-contiguous x
    x, rl, w1, w2 = make_inputs(71, 512, 1024, 8, dtype=torch.bfloat16, device=device, seed=2)
    rl[:, 0] += 8.0
    rl[:, 1] += 6.0
    _check_case("skewed_bf16_logits_noncontig", (x.t().contiguous().t(), rl.to(x.dtype), w1, w2))

    if device == "cuda":
        side = torch.cuda.Stream()
        inp_s = make_inputs(64, 512, 1024, 8, dtype=torch.bfloat16, device="cuda", seed=3)
        ref_s = reference(*inp_s)
        with torch.cuda.stream(side):
            out_s = kernel.run(*inp_s)
        side.synchronize()
        torch.testing.assert_close(out_s.float(), ref_s.float(), rtol=3e-2, atol=3e-2)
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
            strong_ms = _bench_ms(_strong_ref, inp)
            print(
                f"BENCH {shape}: sub={sub_ms:.3f} ms | strong_native={strong_ms:.3f} ms | "
                f"speedup={strong_ms / sub_ms:.2f}x | peak_alloc={peak_mb:.1f} MiB (budget 96.0 MiB)"
            )


if __name__ == "__main__":
    main()
