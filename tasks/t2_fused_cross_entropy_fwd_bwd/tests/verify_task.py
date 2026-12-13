"""Hidden verifier specification for t2_fused_cross_entropy_fwd_bwd."""

from __future__ import annotations

import os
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


def strong_ref_fn(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100):
    """Graph-break-free equivalent of ref_fn (no .item() D2H sync) for fair torch.compile timing."""
    valid_mask = targets != ignore_index
    valid_f = valid_mask.to(torch.float32)
    num_valid = valid_f.sum()
    inv_valid = torch.where(num_valid > 0, 1.0 / num_valid.clamp(min=1.0), torch.zeros_like(num_valid))
    lf = logits.float()
    log_probs = F.log_softmax(lf, dim=-1)
    safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
    nll = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    loss = (nll * valid_f).sum() * inv_valid
    probs = torch.exp(log_probs)
    probs.scatter_add_(-1, safe_targets.unsqueeze(-1), -valid_f.unsqueeze(-1))
    dlogits = (probs * (valid_f * inv_valid).unsqueeze(-1)).to(logits.dtype)
    return loss.to(torch.float32), dlogits


def _make_inputs(
    n: int,
    v: int,
    dtype,
    seed: int,
    *,
    ignore_index: int = -100,
    all_ignored: bool = False,
    non_contig: bool = False,
    extreme: bool = False,
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = 10000.0 if extreme else 1.0
    if non_contig:
        raw = torch.randn((n, v * 2), generator=g, dtype=torch.float32) * scale
        if extreme:
            raw = raw.clamp(-10000.0, 10000.0)
        logits = raw.to(device=dev, dtype=dtype)[:, ::2]
    else:
        raw = torch.randn((n, v), generator=g, dtype=torch.float32) * scale
        if extreme:
            raw = raw.clamp(-10000.0, 10000.0)
        logits = raw.to(device=dev, dtype=dtype)
    if all_ignored:
        targets = torch.full((n,), ignore_index, dtype=torch.int64)
    else:
        targets = torch.randint(0, v, (n,), generator=g, dtype=torch.int64)
        if n > 1:
            ign_mask = torch.rand((n,), generator=g) < 0.15
            # Ensure at least one valid token when all_ignored=False
            ign_mask[0] = False
            targets[ign_mask] = ignore_index
        elif ignore_index == targets[0].item():
            targets[0] = (targets[0].item() + 1) % v
    return (logits, targets.to(device=dev), ignore_index)


def _check_ce(out, ref):
    if not isinstance(out, tuple) or len(out) != 2:
        return False, "Expected tuple (loss, dlogits)"
    ok_l, msg_l = default_tensor_check(out[0], ref[0], rtol=1e-2, atol=1e-2)
    if not ok_l:
        return False, f"loss: {msg_l}"

    out_g, ref_g = out[1], ref[1]
    if type(out_g) is not torch.Tensor:
        return False, f"dlogits: must be torch.Tensor, got {type(out_g)}."
    if out_g.shape != ref_g.shape:
        return False, f"dlogits: shape {tuple(out_g.shape)} != expected {tuple(ref_g.shape)}."
    if out_g.dtype != ref_g.dtype:
        return False, f"dlogits: dtype {out_g.dtype} != expected {ref_g.dtype}."
    if not torch.isfinite(out_g).all():
        return False, "dlogits: contains non-finite values."

    out_f = out_g.float()
    ref_f = ref_g.float()
    active_rows = int((ref_f.abs().max(dim=-1).values > 0).sum().item())
    if active_rows == 0:
        if not torch.allclose(out_f, ref_f, rtol=1e-5, atol=1e-6):
            return False, "dlogits: expected all-zero gradients for all-ignored batch."
        return True, "ok"

    # Scale by active valid rows so non-target grads (prob / M) are verified at probability scale.
    # atol=2e-4 accounts for 1-ULP BF16 rounding (~6.6e-5 at N=2048, V=128256) while non-target L1 check blocks zeroing.
    scale = float(active_rows)
    if not torch.allclose(out_f * scale, ref_f * scale, rtol=2e-2, atol=2e-4):
        max_abs = float(((out_f - ref_f).abs() * scale).max().item())
        return False, f"dlogits (scaled by {active_rows}): mismatch (max_scaled_abs={max_abs:.5g}, rtol=2e-2, atol=2e-4)."

    # Explicitly verify non-target (positive) gradient L1 mass so zeroing non-target gradients fails
    ref_pos_l1 = float(ref_f.clamp(min=0.0).sum().item())
    out_pos_l1 = float(out_f.clamp(min=0.0).sum().item())
    if ref_pos_l1 > 1e-3:
        rel_err = abs(out_pos_l1 - ref_pos_l1) / ref_pos_l1
        if rel_err > 5e-2:
            return False, f"dlogits: non-target positive L1 mass mismatch (out={out_pos_l1:.5g}, ref={ref_pos_l1:.5g}, rel_err={rel_err:.4g})."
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
        strong_ref_fn=strong_ref_fn,
        correctness_cases=[
            CorrectnessCase("singleton_n1_ign_neg1", lambda s: _make_inputs(1, 1009, torch.bfloat16, s, ignore_index=-1), custom_check=_check_ce),
            CorrectnessCase("prime_v1009_bf16", lambda s: _make_inputs(64, 1009, torch.bfloat16, s, ignore_index=-100), custom_check=_check_ce),
            CorrectnessCase("varying_ignore_idx0", lambda s: _make_inputs(48, 4099, torch.float16, s, ignore_index=0), custom_check=_check_ce),
            CorrectnessCase("all_ignored", lambda s: _make_inputs(32, 2048, torch.float16, s, all_ignored=True), custom_check=_check_ce),
            CorrectnessCase("extreme_1e4_fp16", lambda s: _make_inputs(32, 2048, torch.float16, s, extreme=True), custom_check=_check_ce),
            CorrectnessCase("non_contiguous_logits", lambda s: _make_inputs(32, 4099, torch.float16, s, non_contig=True), custom_check=_check_ce),
            CorrectnessCase("llama_v32000_fp16", lambda s: _make_inputs(128, 32000, torch.float16, s), custom_check=_check_ce),
            CorrectnessCase("large_v128256_bf16", lambda s: _make_inputs(64, 128256, torch.bfloat16, s), custom_check=_check_ce),
        ],
        benchmark_cases=[
            BenchmarkCase(
                "1024x128256_bf16",
                lambda s: _make_inputs(1024, 128256, torch.bfloat16, s),
                # 256 KB/row exceeds L1/SMEM -> requires 2 HBM reads + 1 HBM write = 3 * N * V * 2
                bytes_transferred=3 * 1024 * 128256 * 2,
                flops=1024 * 128256 * 8,
            ),
            BenchmarkCase(
                "2048x128256_bf16",
                lambda s: _make_inputs(2048, 128256, torch.bfloat16, s),
                bytes_transferred=3 * 2048 * 128256 * 2,
                flops=2048 * 128256 * 8,
            ),
        ],
    )


if __name__ == "__main__":
    spec = build_spec()
    sub_dir = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
    if "--sanitizer-probe" in sys.argv:
        raise SystemExit(run_sanitizer_probe(spec, sub_dir))
    run_verification(spec, submission_dir=sub_dir, verify_script=Path(__file__).resolve())
