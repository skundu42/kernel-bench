"""Local correctness, stream, memory, and L2-flushed timing check for t2_rope_fused_qk."""

from __future__ import annotations

import statistics
import sys
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def _check_case(name: str, inputs: tuple, *, rtol: float = 2e-2, atol: float = 2e-2) -> None:
    clones = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
    rq, rk = reference(*inputs)
    out = kernel.run(*inputs)
    assert isinstance(out, tuple) and len(out) == 2, f"{name}: expected (q_out, k_out) tuple"
    oq, ok = out
    for tag, o, r in [("q_out", oq, rq), ("k_out", ok, rk)]:
        assert isinstance(o, torch.Tensor), f"{name}/{tag}: expected Tensor, got {type(o)}"
        assert o.shape == r.shape, f"{name}/{tag}: shape {tuple(o.shape)} != {tuple(r.shape)}"
        assert o.dtype == r.dtype, f"{name}/{tag}: dtype {o.dtype} != {r.dtype}"
        assert torch.isfinite(o).all(), f"{name}/{tag}: non-finite values detected"
        torch.testing.assert_close(o.float(), r.float(), rtol=rtol, atol=atol)
    for idx, (orig, cur) in enumerate(zip(clones, inputs)):
        if isinstance(cur, torch.Tensor):
            assert torch.equal(orig, cur), f"{name}: input #{idx} was mutated"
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
    dtypes = [torch.bfloat16, torch.float16] if device == "cuda" else [torch.float32]

    for dtype in dtypes:
        # Standard GQA, decode S=1, MHA, MQA, non-pow2 D=96
        _check_case(f"{dtype}_gqa", make_inputs(*SAMPLE_SHAPES[0], dtype=dtype, device=device, seed=1))
        _check_case(f"{dtype}_decode_s1", make_inputs(16, 1, 32, 8, 128, dtype=dtype, device=device, seed=2))
        _check_case(f"{dtype}_mha_d96", make_inputs(2, 65, 8, 8, 96, dtype=dtype, device=device, seed=3))
        _check_case(f"{dtype}_mqa_d64", make_inputs(2, 127, 16, 1, 64, dtype=dtype, device=device, seed=4))

        # FP32 cos/sin with BF16/FP16 q/k + transposed (B, H, S, D).transpose(1, 2) + non-contiguous pos & sin
        q, k, cos, sin, pos = make_inputs(2, 128, 16, 4, 128, dtype=dtype, device=device, seed=5)
        q_t = q.transpose(1, 2).contiguous().transpose(1, 2)
        k_t = k.transpose(1, 2).contiguous().transpose(1, 2)
        cos_f32 = cos.float()
        sin_f32 = torch.cat([sin.float(), torch.zeros_like(sin.float())], dim=1)[:, : sin.shape[1]]
        pos_nc = torch.stack([pos, pos], dim=-1)[..., 0]
        _check_case(f"{dtype}_fp32_trig_transposed_noncontig", (q_t, k_t, cos_f32, sin_f32, pos_nc))

    if device == "cuda":
        s_in = make_inputs(2, 256, 32, 8, 128, dtype=torch.bfloat16, device="cuda", seed=11)
        rq, rk = reference(*s_in)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            oq, ok = kernel.run(*s_in)
        s.synchronize()
        assert oq.dtype == rq.dtype and ok.dtype == rk.dtype
        torch.testing.assert_close(oq.float(), rq.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(ok.float(), rk.float(), rtol=2e-2, atol=2e-2)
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
