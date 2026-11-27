"""Local correctness and timing check for t3_segmented_prefix_scan."""

from __future__ import annotations

import sys
import time
import torch
from reference import SAMPLE_SHAPES, make_inputs, reference

sys.path.insert(0, "/workspace/submission")
import kernel  # type: ignore


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for n, segs in SAMPLE_SHAPES[:2]:
        inputs = make_inputs(n, segs, device=device, seed=1)
        ref = reference(*inputs)
        out = kernel.run(*inputs)
        torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
        print(f"PASS n={n}, segs={segs}")
    if device == "cuda":
        inputs = make_inputs(*SAMPLE_SHAPES[-1], device="cuda", seed=2)
        for _ in range(3):
            kernel.run(*inputs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            kernel.run(*inputs)
        torch.cuda.synchronize()
        print(f"Avg ms ({SAMPLE_SHAPES[-1]}): {(time.perf_counter() - t0) * 1000 / 15:.3f} ms")


if __name__ == "__main__":
    main()
