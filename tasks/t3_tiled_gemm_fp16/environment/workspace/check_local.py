"""Local correctness and timing check for t3_tiled_gemm_fp16."""

from __future__ import annotations

import sys
import time
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for m, n, k in SAMPLE_SHAPES[:2]:
        inputs = make_inputs(m, n, k, device=device, seed=1)
        ref = reference(*inputs)
        out = kernel.run(*inputs)
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
        print(f"PASS shape=({m}, {n}, {k})")
    if device == "cuda":
        inputs = make_inputs(*SAMPLE_SHAPES[-1], device="cuda", seed=2)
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
