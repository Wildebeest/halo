"""CPU verification for Inkling 2's streaming attention residual autograd function, zero-copy striding, and guards."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual, Inkling2UnweightedRMSNorm
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopTextConfig,
)

from halo.kernels.attention_residual import _flatten_zero_copy, fused_attention_residual
from halo.models.families import inkling2 as inkling2_patch
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _can_use_fused_attention_residual,
    _is_stock_unweighted_rms_norm,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT


def _reference_attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden = stacked.shape[-1]
    q = queries.float().view(-1, hidden)
    weights = (stacked @ q.T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


@pytest.mark.parametrize("num_queries", [1, 3, 4])
@pytest.mark.parametrize("k_prev", [0, 1, 8])
@pytest.mark.parametrize(
    ("block_dtype", "partial_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ],
    ids=["fp32-fp32", "bf16-fp32", "bf16-bf16"],
)
@pytest.mark.parametrize("train_q", [False, True], ids=["frozen-q", "train-q"])
def test_fused_attention_residual_matches_reference_fwd_and_bwd(
    num_queries, k_prev, block_dtype, partial_dtype, train_q
):
    torch.manual_seed(13)
    bsz, seq, hidden = 2, 11, 67  # non-power-of-two hidden
    b_base = torch.randn(bsz, seq, k_prev, hidden, dtype=block_dtype)
    p_base = torch.randn(bsz, seq, hidden, dtype=partial_dtype)
    q_base = torch.randn(num_queries, hidden, dtype=torch.float32)
    probe = torch.randn(bsz, seq, num_queries, hidden, dtype=torch.float32)

    b_ref = b_base.clone().requires_grad_(True)
    p_ref = p_base.clone().requires_grad_(True)
    q_ref = q_base.clone().requires_grad_(train_q)
    out_ref = _reference_attention_residual(b_ref, p_ref, q_ref)
    (out_ref * probe).sum().backward()

    b_got = b_base.clone().requires_grad_(True)
    p_got = p_base.clone().requires_grad_(True)
    q_got = q_base.clone().requires_grad_(train_q)
    out_got = fused_attention_residual(b_got, p_got, q_got)
    (out_got * probe).sum().backward()

    torch.testing.assert_close(out_got, out_ref, atol=1e-5, rtol=1e-5)
    b_tol = 1e-5 if block_dtype == torch.float32 else 2e-2
    p_tol = 1e-5 if partial_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(b_got.grad, b_ref.grad, atol=b_tol, rtol=b_tol)
    torch.testing.assert_close(p_got.grad, p_ref.grad, atol=p_tol, rtol=p_tol)
    if train_q:
        torch.testing.assert_close(q_got.grad, q_ref.grad, atol=1e-4, rtol=1e-4)
    else:
        assert q_got.grad is None


def test_strided_block_slice_is_zero_copy_and_exact():
    """Mini passes ``block_states[..., start:, :]`` to message_input for every loop layer; flattening must not copy."""
    torch.manual_seed(9)
    full_blocks = torch.randn(2, 7, 5, 48, dtype=torch.bfloat16, requires_grad=True)
    sliced = full_blocks[:, :, 2:, :]
    assert not sliced.is_contiguous()
    flat = _flatten_zero_copy(sliced, 14, (3, 48))
    assert flat.data_ptr() == sliced.data_ptr(), "strided block slice unexpectedly copied storage"

    partial = torch.randn(2, 7, 48, dtype=torch.float32, requires_grad=True)
    queries = torch.randn(4, 48, dtype=torch.float32, requires_grad=True)
    out = fused_attention_residual(sliced, partial, queries)
    ref = _reference_attention_residual(sliced.detach().clone(), partial.detach().clone(), queries.detach().clone())
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    out.sum().backward()
    assert full_blocks.grad is not None
    assert torch.equal(full_blocks.grad[:, :, :2, :], torch.zeros_like(full_blocks[:, :, :2, :]))


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("k_prev", [0, 3])
def test_matches_upstream_block_and_message_residuals(num_queries, k_prev):
    torch.manual_seed(21)
    hidden = 64
    cfg = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    mod = Inkling2BlockAttentionResidual(cfg, num_queries=num_queries)
    torch.nn.init.normal_(mod.query, std=0.8)
    b = torch.randn(2, 5, k_prev, hidden, dtype=torch.bfloat16)
    p = torch.randn(2, 5, hidden, dtype=torch.float32)
    probe = torch.randn(num_queries, 2, 5, hidden)

    b1, p1 = b.clone().requires_grad_(True), p.clone().requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    out_up = torch.stack(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD(mod, b1, p1))
    (out_up * probe).sum().backward()
    q_grad_up = mod.query.grad.clone()

    b2, p2 = b.clone().requires_grad_(True), p.clone().requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    out_got = torch.stack(fused_attention_residual(b2, p2, mod.query, eps=mod.norm.eps).unbind(-2))
    (out_got * probe).sum().backward()

    torch.testing.assert_close(out_got, out_up, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b2.grad, b1.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(p2.grad, p1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mod.query.grad, q_grad_up, atol=1e-4, rtol=1e-4)

    loop_cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    loop_cfg._attn_implementation = "eager"
    msg = Inkling2LoopMessageAttentionResidual(loop_cfg)
    torch.nn.init.normal_(msg.query, std=0.8)
    mh = loop_cfg.hidden_size
    mb = torch.randn(2, 4, 3, mh)
    mp = torch.randn(2, 4, mh)
    up_msg = UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(msg, mb, mp, 1)
    got_msg = fused_attention_residual(mb, mp, msg.query[1], eps=msg.norm.eps)
    torch.testing.assert_close(got_msg, up_msg, atol=1e-5, rtol=1e-5)


def test_independent_needs_grad_empty_tokens_inference_reuse_and_retain_graph():
    torch.manual_seed(3)
    # Non-contiguous inputs via transpose + block-only / query-only / partial-only grad modes.
    for req_b, req_p, req_q in ((True, False, False), (False, True, False), (False, False, True), (True, False, True)):
        b = torch.randn(5, 2, 3, 32).transpose(0, 1).requires_grad_(req_b)
        p = torch.randn(5, 2, 32).transpose(0, 1).requires_grad_(req_p)
        q = torch.randn(3, 32, requires_grad=req_q)
        out = fused_attention_residual(b, p, q)
        out.sum().backward()
        assert (b.grad is not None) is req_b
        assert (p.grad is not None) is req_p
        assert (q.grad is not None) is req_q

    # Inference-mode states reused inside grad mode with a trainable query must not fail.
    with torch.inference_mode():
        b_inf = torch.randn(1, 4, 2, 16)
        p_inf = torch.randn(1, 4, 16)
    q_train = torch.randn(2, 16, requires_grad=True)
    out_inf = fused_attention_residual(b_inf, p_inf, q_train)
    out_inf.sum().backward()
    assert q_train.grad is not None and torch.isfinite(q_train.grad).all()

    # Empty tokens (T = 0) stays connected to autograd cleanly.
    b0 = torch.empty(0, 4, 2, 32, requires_grad=True)
    p0 = torch.empty(0, 4, 32, requires_grad=True)
    q0 = torch.randn(3, 32, requires_grad=True)
    out0 = fused_attention_residual(b0, p0, q0)
    assert out0.shape == (0, 4, 3, 32)
    out0.sum().backward()
    assert b0.grad is not None and p0.grad is not None and q0.grad is not None
    assert torch.equal(q0.grad, torch.zeros_like(q0))

    # retain_graph=True repeats exact grads; create_graph=True stays detached (@once_differentiable).
    b3 = torch.randn(2, 3, 2, 16, requires_grad=True)
    p3 = torch.randn(2, 3, 16, requires_grad=True)
    q3 = torch.randn(2, 16, requires_grad=True)
    loss = fused_attention_residual(b3, p3, q3).square().sum()
    g1 = torch.autograd.grad(loss, (b3, p3, q3), retain_graph=True)
    g2 = torch.autograd.grad(loss, (b3, p3, q3), retain_graph=False)
    for a, c in zip(g1, g2, strict=True):
        torch.testing.assert_close(a, c, atol=0, rtol=0)
    (gb,) = torch.autograd.grad(fused_attention_residual(b3, p3, q3).sum(), (b3,), create_graph=True)
    assert not gb.requires_grad


def test_dispatch_guards_isolate_each_condition_from_an_eligible_baseline(monkeypatch):
    """Start from a positively-passing guard setup (mocked CUDA eligibility) and verify every single refusal gate."""
    cfg = SimpleNamespace(hidden_size=32, _attn_implementation="eager")
    mod = Inkling2BlockAttentionResidual(cfg, num_queries=3)
    b = torch.randn(1, 4, 2, 32)
    p = torch.randn(1, 4, 32)

    # Stock CPU operands fail on is_cuda.
    assert not _can_use_fused_attention_residual(mod.norm, b, p, mod.query)
    assert _is_stock_unweighted_rms_norm(mod.norm)

    # Mock is_cuda -> True so we test each individual negative guard against a positively passing baseline.
    with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
        assert _can_use_fused_attention_residual(mod.norm, b, p, mod.query), "baseline guard must pass"

        # 1. Kill switch.
        monkeypatch.setenv("HALO_ATTN_RESIDUAL_KERNEL", "0")
        assert not _can_use_fused_attention_residual(mod.norm, b, p, mod.query)
        monkeypatch.delenv("HALO_ATTN_RESIDUAL_KERNEL", raising=False)

        # 2. Active CUDA autocast.
        with mock.patch.object(torch, "is_autocast_enabled", return_value=True):
            assert not _can_use_fused_attention_residual(mod.norm, b, p, mod.query)

        # 3. torch.compile.
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert not _can_use_fused_attention_residual(mod.norm, b, p, mod.query)

        # 4. Class-wide forward replacement on UnweightedRMSNorm.
        orig_cls_fwd = Inkling2UnweightedRMSNorm.forward
        try:
            Inkling2UnweightedRMSNorm.forward = lambda self, x: orig_cls_fwd(self, x)
            assert not _can_use_fused_attention_residual(mod.norm, b, p, mod.query)
        finally:
            Inkling2UnweightedRMSNorm.forward = orig_cls_fwd

        # 5. Custom norm module & hooks.
        assert not _can_use_fused_attention_residual(nn.Identity(), b, p, mod.query)
        handle = mod.norm.register_forward_hook(lambda *_a: None)
        try:
            assert not _can_use_fused_attention_residual(mod.norm, b, p, mod.query)
        finally:
            handle.remove()

        # 6. Subclass tensor (DTensor stand-in).
        class _FakeDTensor(torch.Tensor):
            pass

        sub_b = b.as_subclass(_FakeDTensor)
        assert not _can_use_fused_attention_residual(mod.norm, sub_b, p, mod.query)

        # 7. Positive dispatch through _block_attention_residual_forward calls fused_attention_residual.
        called = 0

        def _spy(*_args, **_kwargs):
            nonlocal called
            called += 1
            return torch.zeros(1, 4, 3, 32)

        with mock.patch.object(inkling2_patch, "fused_attention_residual", side_effect=_spy):
            inkling2_patch._block_attention_residual_forward(mod, b, p)
        assert called == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
