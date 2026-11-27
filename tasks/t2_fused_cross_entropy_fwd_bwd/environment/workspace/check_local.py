"""Local correctness and timing check for t2_fused_cross_entropy_fwd_bwd."""

from __future__ import annotations

import sys
import time
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    for n, v in SAMPLE_SHAPES[:2]:
        inputs = make_inputs(n, v, dtype=dtype, device=device, seed=1)
        rl, rd = reference(*inputs)
        ol, od = kernel.run(*inputs)
        torch.testing.assert_close(ol.float(), rl.float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(od.float(), rd.float(), rtol=1e-2, atol=1e-3)
        print(f"PASS shape=({n}, {v})")
    if device == "cuda":
        inputs = make_inputs(*SAMPLE_SHAPES[-1], dtype=torch.bfloat16, device="cuda", seed=2)
        for _ in range(3):
            kernel.run(*inputs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            kernel.run(*inputs)
        torch.cuda.synchronize()
        print(f"Avg ms ({SAMPLE_SHAPES[-1]}): {(time.perf_counter() - t0) * 1000 / 10:.3f} ms")


if __name__ == "__main__":
    main()
