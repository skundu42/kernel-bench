"""Local correctness, stream, memory, and L2-flushed timing check for t2_fused_cross_entropy_fwd_bwd."""

from __future__ import annotations

import statistics
import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _check_case(name: str, inputs: tuple) -> None:
    clones = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
    rl, rd = reference(*inputs)
    out = kernel.run(*inputs)
    assert isinstance(out, tuple) and len(out) == 2, f"{name}: expected (loss, dlogits) tuple"
    ol, od = out
    assert isinstance(ol, torch.Tensor) and isinstance(od, torch.Tensor)
    assert ol.shape == rl.shape and ol.dtype == rl.dtype, f"{name}/loss: {ol.shape},{ol.dtype} != {rl.shape},{rl.dtype}"
    assert od.shape == rd.shape and od.dtype == rd.dtype, f"{name}/dlogits: {od.shape},{od.dtype} != {rd.shape},{rd.dtype}"
    assert torch.isfinite(ol).all() and torch.isfinite(od).all(), f"{name}: non-finite values"
    torch.testing.assert_close(ol.float(), rl.float(), rtol=1e-2, atol=1e-2)

    rd_f = rd.float()
    od_f = od.float()
    active_rows = int((rd_f.abs().max(dim=-1).values > 0).sum().item())
    if active_rows == 0:
        torch.testing.assert_close(od_f, rd_f, rtol=1e-5, atol=1e-6)
    else:
        scale = float(active_rows)
        torch.testing.assert_close(od_f * scale, rd_f * scale, rtol=2e-2, atol=1e-5)
        ref_pos_l1 = float(rd_f.clamp(min=0.0).sum().item())
        out_pos_l1 = float(od_f.clamp(min=0.0).sum().item())
        if ref_pos_l1 > 1e-3:
            rel_err = abs(out_pos_l1 - ref_pos_l1) / ref_pos_l1
            assert rel_err <= 5e-2, f"{name}: non-target gradient L1 mass rel_err={rel_err:.4g} > 5e-2"

    for idx, (orig, cur) in enumerate(zip(clones, inputs)):
        if isinstance(cur, torch.Tensor):
            assert torch.equal(orig, cur), f"{name}: input #{idx} was mutated"
    print(f"PASS {name}")


def _bench_cuda(fn, inputs: tuple, flush_buf: torch.Tensor, warmup: int = 3, reps: int = 10) -> float:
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
    dtypes = [torch.bfloat16, torch.float16] if device == "cuda" else [torch.float32]

    for dtype in dtypes:
        _check_case(f"{dtype}_n1_prime1009", make_inputs(1, 1009, dtype=dtype, device=device, seed=1, ignore_index=-1))
        _check_case(f"{dtype}_64x32000_ign0", make_inputs(64, 32000, dtype=dtype, device=device, seed=2, ignore_index=0))

        # All-ignored edge case
        logits, targets, _ = make_inputs(16, 2048, dtype=dtype, device=device, seed=3)
        targets_all_ign = torch.full_like(targets, -100)
        _check_case(f"{dtype}_all_ignored", (logits, targets_all_ign, -100))

        # Non-contiguous logits
        g = torch.Generator(device="cpu").manual_seed(4)
        logits_nc = torch.randn((32, 4098), generator=g).to(device=device, dtype=dtype)[:, ::2]
        t_nc = torch.randint(0, 2049, (32,), generator=g, dtype=torch.int64).to(device=device)
        t_nc[0] = -100
        _check_case(f"{dtype}_non_contiguous", (logits_nc, t_nc, -100))

    if device == "cuda":
        # Extreme +-1e4 in FP16
        g = torch.Generator(device="cpu").manual_seed(5)
        l_ext = (torch.randn((16, 2048), generator=g) * 1e4).clamp(-1e4, 1e4).to(device="cuda", dtype=torch.float16)
        t_ext = torch.randint(0, 2048, (16,), generator=g, dtype=torch.int64).to(device="cuda")
        _check_case("fp16_extreme_1e4", (l_ext, t_ext, -100))

        # Non-default stream
        s_in = make_inputs(32, 32000, dtype=torch.bfloat16, device="cuda", seed=11)
        rl, rd = reference(*s_in)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            ol, od = kernel.run(*s_in)
        s.synchronize()
        assert ol.dtype == rl.dtype and od.dtype == rd.dtype
        torch.testing.assert_close(ol.float(), rl.float(), rtol=1e-2, atol=1e-2)
        print("PASS non_default_stream")

        # Memory delta & timing on verifier shape (2048, 128256)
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
