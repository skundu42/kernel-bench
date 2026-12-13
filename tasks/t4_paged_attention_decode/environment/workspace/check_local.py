"""Local correctness, contract, and L2-flushed timing check for t4_paged_attention_decode."""

from __future__ import annotations

import sys
import torch
import torch.nn.functional as F
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _strong_ref(q, k_cache, v_cache, block_tables, context_lens, scale):
    B, H_q, D = q.shape
    _, H_kv, block_size, _ = k_cache.shape
    max_seq = block_tables.shape[1] * block_size
    blk_ids = block_tables.long()
    k_seq = k_cache[blk_ids].permute(0, 2, 1, 3, 4).reshape(B, H_kv, max_seq, D)
    v_seq = v_cache[blk_ids].permute(0, 2, 1, 3, 4).reshape(B, H_kv, max_seq, D)
    tok_idx = torch.arange(max_seq, device=q.device).unsqueeze(0)
    attn_mask = (tok_idx < context_lens.unsqueeze(1)).unsqueeze(1).unsqueeze(2)
    return F.scaled_dot_product_attention(
        q.unsqueeze(2), k_seq, v_seq, attn_mask=attn_mask, scale=scale, enable_gqa=(H_q != H_kv)
    ).squeeze(2)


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
    q, kc, vc, bt, ctx, scale = inputs
    q0 = q.clone()
    ref = reference(q, kc, vc, bt, ctx, scale)
    out = kernel.run(q, kc, vc, bt, ctx, scale)
    assert out.dtype == ref.dtype, f"{name}: dtype {out.dtype} != {ref.dtype}"
    assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    assert torch.equal(q, q0), f"{name}: q mutated!"
    torch.testing.assert_close(out.float(), ref.float(), rtol=tol, atol=tol)
    print(f"PASS {name}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for shape, dtype in [
        ((8, 32, 8, 64, 16, 513), torch.bfloat16),
        ((4, 16, 4, 128, 32, 1027), torch.float16),
        ((1, 32, 8, 128, 16, 1024), torch.bfloat16),
        ((4, 16, 16, 64, 16, 256), torch.float16),
        ((6, 16, 1, 64, 16, 257), torch.bfloat16),
    ]:
        _check_case(f"{shape}_{dtype}", make_inputs(*shape, dtype=dtype, device=device, seed=1))

    # Non-default scale + non-contiguous q + shared prefix blocks
    q, kc, vc, bt, ctx, _ = make_inputs(4, 32, 8, 128, 16, 256, dtype=torch.bfloat16, device=device, seed=2)
    bt[:, :2] = bt[0:1, :2]
    q_nc = q.transpose(0, 1).contiguous().transpose(0, 1)
    _check_case("noncontig_q_shared_prefix_custom_scale", (q_nc, kc, vc, bt, ctx, 0.05))

    if device == "cuda":
        side = torch.cuda.Stream()
        inp_s = make_inputs(4, 32, 8, 128, 16, 512, dtype=torch.bfloat16, device="cuda", seed=3)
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
            strong_ms = _bench_ms(_strong_ref, inp)
            print(
                f"BENCH {shape}: sub={sub_ms:.3f} ms | strong_sdpa={strong_ms:.3f} ms | "
                f"speedup={strong_ms / sub_ms:.2f}x | peak_alloc={peak_mb:.1f} MiB (budget 64.0 MiB)"
            )


if __name__ == "__main__":
    main()
