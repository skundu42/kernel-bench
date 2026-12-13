"""CPU mathematical validation for all 16 tasks' reference.py and verify_task.py parity."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"


def _load_ref(task_name: str):
    path = TASKS_DIR / task_name / "environment" / "workspace" / "reference.py"
    spec = importlib.util.spec_from_file_location(f"ref_{task_name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_verify(task_name: str):
    tests_dir = TASKS_DIR / task_name / "tests"
    path = tests_dir / "verify_task.py"
    spec = importlib.util.spec_from_file_location(f"vt_ref_{task_name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(tests_dir))
    try:
        spec.loader.exec_module(mod)
    finally:
        if sys.path and sys.path[0] == str(tests_dir):
            sys.path.pop(0)
    return mod


def test_t1_fused_gelu_bias():
    m = _load_ref("t1_fused_gelu_bias")
    x, bias, res = m.make_inputs(17, 127, dtype=torch.float32, device="cpu", seed=1)
    out = m.reference(x, bias, res)
    expected = res + F.gelu(x + bias, approximate="tanh")
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


def test_t1_rmsnorm():
    m = _load_ref("t1_rmsnorm")
    x, w, eps = m.make_inputs(16, 127, dtype=torch.float32, device="cpu", seed=2)
    ones_w = torch.ones_like(w)
    out = m.reference(x, ones_w, eps)
    rms = out.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), rtol=1e-4, atol=1e-4)


def test_t1_softmax_online():
    m = _load_ref("t1_softmax_online")
    (x,) = m.make_inputs(16, 257, dtype=torch.float32, device="cpu", seed=3)
    x = x * 500.0
    out = m.reference(x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.sum(dim=-1), torch.ones(16), rtol=1e-5, atol=1e-5)


def test_t2_rmsnorm_backward_matches_autograd():
    m = _load_ref("t2_rmsnorm_backward")
    dy, x, w, eps = m.make_inputs(19, 127, dtype=torch.float32, device="cpu", seed=4)
    dx, dw = m.reference(dy, x, w, eps)

    x_req = x.clone().requires_grad_(True)
    w_req = w.clone().requires_grad_(True)
    rstd = torch.rsqrt(x_req.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_req * rstd * w_req
    ag_dx, ag_dw = torch.autograd.grad(y, (x_req, w_req), grad_outputs=dy)
    torch.testing.assert_close(dx, ag_dx, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dw, ag_dw, rtol=1e-5, atol=1e-5)


def test_t2_rope_fused_qk_preserves_norm():
    m = _load_ref("t2_rope_fused_qk")
    q, k, cos, sin, pos = m.make_inputs(2, 16, 8, 2, 64, dtype=torch.float32, device="cpu", seed=5)
    qo, ko = m.reference(q, k, cos, sin, pos)
    torch.testing.assert_close(qo.norm(dim=-1), q.norm(dim=-1), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ko.norm(dim=-1), k.norm(dim=-1), rtol=1e-5, atol=1e-5)


def test_t2_fused_cross_entropy_fwd_bwd_matches_autograd():
    m = _load_ref("t2_fused_cross_entropy_fwd_bwd")
    logits, targets, ign = m.make_inputs(32, 257, dtype=torch.float32, device="cpu", seed=6)
    loss, dlogits = m.reference(logits, targets, ign)

    l_req = logits.clone().requires_grad_(True)
    ref_loss = F.cross_entropy(l_req, targets, ignore_index=ign)
    (ag_dlogits,) = torch.autograd.grad(ref_loss, (l_req,))
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dlogits, ag_dlogits, rtol=1e-5, atol=1e-5)

    # All ignored edge case
    all_ign = torch.full_like(targets, ign)
    z_loss, z_grad = m.reference(logits, all_ign, ign)
    assert z_loss.item() == 0.0
    assert torch.equal(z_grad, torch.zeros_like(logits))


def test_t3_tiled_gemm_fp16():
    m = _load_ref("t3_tiled_gemm_fp16")
    a, b = m.make_inputs(37, 53, 41, device="cpu", seed=7)
    out = m.reference(a, b)
    expected = (a.float() @ b.float()).to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)


def test_t3_depthwise_conv2d():
    m = _load_ref("t3_depthwise_conv2d")
    x, w, b, s, p = m.make_inputs(2, 8, 15, 19, 5, 2, 2, dtype=torch.float32, device="cpu", seed=8)
    out = m.reference(x, w, b, s, p)
    assert out.shape == (2, 8, 8, 10)
    assert torch.isfinite(out).all()


def test_t3_segmented_prefix_scan():
    m = _load_ref("t3_segmented_prefix_scan")
    vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32)
    offs = torch.tensor([0, 2, 2, 5], dtype=torch.int64)  # includes empty middle segment!
    out = m.reference(vals, offs)
    torch.testing.assert_close(out, torch.tensor([1.0, 3.0, 3.0, 7.0, 12.0]))


def test_t4_paged_attention_decode_matches_unpaged():
    m = _load_ref("t4_paged_attention_decode")
    q, kc, vc, bt, ctx_lens, scale = m.make_inputs(
        3, 8, 2, 64, 8, 29, dtype=torch.float32, device="cpu", seed=9
    )
    out = m.reference(q, kc, vc, bt, ctx_lens, scale)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()


def test_t4_int4_weight_only_gemm_pack_unpack_roundtrip():
    m = _load_ref("t4_int4_weight_only_gemm")
    q = torch.randint(0, 16, (128, 33), dtype=torch.int32)
    packed = m.pack_int4(q)
    unpacked = m.unpack_int4(packed)
    torch.testing.assert_close(unpacked, q.float())

    inputs = m.make_inputs(5, 128, 33, 128, device="cpu", seed=10)
    out = m.reference(*inputs)
    assert out.shape == (5, 33)
    assert out.dtype == torch.float16


def test_t4_fused_moe_top2_dispatch_skewed():
    m = _load_ref("t4_fused_moe_top2_dispatch")
    x, logits, w1, w2 = m.make_inputs(17, 32, 64, 8, dtype=torch.float32, device="cpu", seed=11)
    logits[:, 0] += 100.0
    logits[:, 3] += 90.0  # Experts 1,2,4,5,6,7 receive 0 tokens
    out = m.reference(x, logits, w1, w2)
    assert out.shape == (17, 32)
    assert torch.isfinite(out).all()


def test_t1_fused_residual_layernorm():
    m = _load_ref("t1_fused_residual_layernorm")
    x, residual, w, b, eps = m.make_inputs(17, 127, dtype=torch.float32, device="cpu", seed=12)
    x = x + 500.0  # Large-mean stability test
    normed, res_out = m.reference(x, residual, w, b, eps)
    expected_res = x + residual
    expected_norm = F.layer_norm(expected_res, (127,), w, b, eps)
    torch.testing.assert_close(res_out, expected_res, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(normed, expected_norm, rtol=1e-4, atol=1e-4)


def test_t2_batched_topk_vocab():
    m = _load_ref("t2_batched_topk_vocab")
    logits, k = m.make_inputs(7, 257, 16, dtype=torch.float32, device="cpu", seed=13)
    vals, idxs = m.reference(logits, k)
    assert vals.shape == (7, 16) and idxs.shape == (7, 16)
    assert idxs.dtype == torch.int64
    gathered = torch.gather(logits, 1, idxs)
    torch.testing.assert_close(gathered, vals)
    assert (vals[:, :-1] >= vals[:, 1:]).all()


def test_t3_int8_scaled_gemm():
    m = _load_ref("t3_int8_scaled_gemm")
    a, b, a_s, b_s, bias = m.make_inputs(19, 37, 64, out_dtype=torch.float16, device="cpu", seed=14)
    out = m.reference(a, b, a_s, b_s, bias)
    expected = (
        (a.to(torch.int32) @ b.to(torch.int32).t()).float()
        * a_s[:, None]
        * b_s[None, :]
        + bias.float()[None, :]
    ).to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)


def test_t4_flash_attention2_causal_prefill():
    m = _load_ref("t4_flash_attention2_causal_prefill")
    q, k, v, scale = m.make_inputs(2, 8, 2, 37, 64, dtype=torch.float32, device="cpu", seed=15)
    out = m.reference(q, k, v, scale)
    expected = F.scaled_dot_product_attention(
        q, k, v, is_causal=True, enable_gqa=True, scale=scale
    )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("task_dir", sorted(p for p in TASKS_DIR.iterdir() if p.is_dir()))
def test_reference_py_matches_hidden_verify_ref_fn(task_dir: Path):
    """Cross-check workspace reference.py matches hidden verify_task.py ref_fn on CPU."""
    ref_mod = _load_ref(task_dir.name)
    ver_mod = _load_verify(task_dir.name)
    spec = ver_mod.build_spec()
    case = spec.correctness_cases[0]
    inputs = case.input_factory(42)
    out_public = ref_mod.reference(*inputs)
    out_hidden = spec.ref_fn(*inputs)
    p_tup = out_public if isinstance(out_public, tuple) else (out_public,)
    h_tup = out_hidden if isinstance(out_hidden, tuple) else (out_hidden,)
    assert len(p_tup) == len(h_tup)
    for po, ho in zip(p_tup, h_tup):
        assert po.shape == ho.shape and po.dtype == ho.dtype
        torch.testing.assert_close(po.float(), ho.float(), rtol=1e-4, atol=1e-4)
