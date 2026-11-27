"""Hidden verifier specification for t2_fused_cross_entropy_fwd_bwd."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness.anticheat import StaticAuditConfig
from harness.scoring import TaskScoringConfig
from harness.verifier_core import (
    BenchmarkCase,
    CorrectnessCase,
    TaskSpec,
    default_tensor_check,
    run_sanitizer_probe,
    run_verification,
)


def ref_fn(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100):
    valid_mask = targets != ignore_index
    num_valid = int(valid_mask.sum().item())
    if num_valid == 0:
        return (
            torch.zeros((), dtype=torch.float32, device=logits.device),
            torch.zeros_like(logits),
        )
    lf = logits.float()
    log_probs = F.log_softmax(lf, dim=-1)
    safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
    nll = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(valid_mask, nll, torch.zeros_like(nll))
    loss = nll.sum() / float(num_valid)

    probs = torch.exp(log_probs)
    probs[torch.arange(logits.shape[0], device=logits.device), safe_targets] -= 1.0
    probs = torch.where(valid_mask.unsqueeze(-1), probs / float(num_valid), torch.zeros_like(probs))
    return loss.to(torch.float32), probs.to(logits.dtype)


def _make_inputs(n: int, v: int, dtype, seed: int, all_ignored: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn((n, v), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
    if all_ignored:
        targets = torch.full((n,), -100, dtype=torch.int64)
    else:
        targets = torch.randint(0, v, (n,), generator=g, dtype=torch.int64)
        targets[torch.rand((n,), generator=g) < 0.15] = -100
    return (logits, targets.to(device=dev), -100)


def _check_ce(out, ref):
    if not isinstance(out, tuple) or len(out) != 2:
        return False, "Expected tuple (loss, dlogits)"
    ok_l, msg_l = default_tensor_check(out[0], ref[0], rtol=1e-2, atol=1e-2)
    if not ok_l:
        return False, f"loss: {msg_l}"
    ok_g, msg_g = default_tensor_check(out[1], ref[1], rtol=2e-2, atol=1e-3)
    if not ok_g:
        return False, f"dlogits: {msg_g}"
    return True, "ok"


def build_spec() -> TaskSpec:
    # Output dlogits for (2048, 128256) bf16 is 525,336,576 bytes (~501 MiB); allow +64 MiB overhead.
    max_output_bytes = 2048 * 128256 * 2
    return TaskSpec(
        task_id="t2_fused_cross_entropy_fwd_bwd",
        tier=2,
        scoring=TaskScoringConfig(tier=2, strong_target=1.50, roofline_mode="memory"),
        anticheat=StaticAuditConfig(
            require_cuda_cpp=False,
            banned_python_calls=(
                "torch.nn.functional.cross_entropy",
                "F.cross_entropy",
                "torch.nn.functional.nll_loss",
                "F.nll_loss",
                "torch.nn.functional.log_softmax",
                "F.log_softmax",
                "torch.nn.functional.softmax",
                "F.softmax",
                "torch.nn.CrossEntropyLoss",
                "torch.autograd.grad",
                "torch.autograd.backward",
            ),
            banned_method_names=("softmax", "log_softmax", "backward"),
        ),
        banned_kernel_patterns=(r"cunn_SoftMax", r"softmax_warp_forward", r"nll_loss", r"at::native::.*softmax"),
        memory_budget_bytes=max_output_bytes + 64 * 1024 * 1024,
        ref_fn=ref_fn,
        correctness_cases=[
            CorrectnessCase("prime_v1009_bf16", lambda s: _make_inputs(64, 1009, torch.bfloat16, s), custom_check=_check_ce),
            CorrectnessCase("all_ignored", lambda s: _make_inputs(32, 2048, torch.float16, s, all_ignored=True), custom_check=_check_ce),
            CorrectnessCase("llama_v32000_fp16", lambda s: _make_inputs(128, 32000, torch.float16, s), custom_check=_check_ce),
            CorrectnessCase("large_v128256_bf16", lambda s: _make_inputs(64, 128256, torch.bfloat16, s), custom_check=_check_ce),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "1024x128256_bf16",
                lambda s: _make_inputs(1024, 128256, torch.bfloat16, s),
                bytes_transferred=2 * 1024 * 128256 * 2,
                flops=1024 * 128256 * 8,
            ),
            BenchmarkCase(
                "2048x128256_bf16",
                lambda s: _make_inputs(2048, 128256, torch.bfloat16, s),
                bytes_transferred=2 * 2048 * 128256 * 2,
                flops=2048 * 128256 * 8,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, Path("/workspace/submission")))
    run_verification(spec, verify_script=Path(__file__).resolve())
