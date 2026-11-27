"""Local correctness and timing check for t2_rmsnorm_backward."""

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
    for m, n in SAMPLE_SHAPES[:2]:
        inputs = make_inputs(m, n, dtype=dtype, device=device, seed=1)
        ref_dx, ref_dw = reference(*inputs)
        dx, dw = kernel.run(*inputs)
        torch.testing.assert_close(dx.float(), ref_dx.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dw.float(), ref_dw.float(), rtol=3e-2, atol=5e-2)
        print(f"PASS shape=({m}, {n})")
    if device == "cuda":
        inputs = make_inputs(*SAMPLE_SHAPES[-1], dtype=torch.bfloat16, device="cuda", seed=2)
        for _ in range(5):
            kernel.run(*inputs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            kernel.run(*inputs)
        torch.cuda.synchronize()
        print(f"Avg ms ({SAMPLE_SHAPES[-1]}): {(time.perf_counter() - t0) * 1000 / 20:.3f} ms")


if __name__ == "__main__":
    main()
