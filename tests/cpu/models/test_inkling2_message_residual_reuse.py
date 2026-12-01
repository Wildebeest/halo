#!/usr/bin/env python
"""Per-pass normalized block-state reuse in ``Inkling2LoopMessageAttentionResidual``: direct shared-backward parity
(fp32 and bf16), full-model parity across checkpoint modes and inference_mode, stock-only norm & hook guards
(local and global), and zero cross-step leaks."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextModel,
)

from halo.models.families import inkling2 as inkling2_patches
from halo.models.families.inkling2 import (
    _message_attention_residual_forward,
    _message_norm_stack,
    apply_inkling2_patches,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_VISION, excite_messages


def _build_tiny_model(dtype: torch.dtype = torch.float32) -> Inkling2LoopForConditionalGeneration:
    torch.manual_seed(0)
    cfg = Inkling2LoopConfig(
        text_config={**TINY_INKLING2_LOOP_TEXT, "_attn_implementation": "eager"},
        vision_config=dict(TINY_INKLING2_VISION),
    )
    model = Inkling2LoopForConditionalGeneration(cfg).to(dtype=dtype)
    excite_messages(model)
    return model.train()


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_direct_shared_backward_matches_uncached_patched_matmuls(state_dtype):
    """Compare cached vs uncached patched matmuls directly: same inputs across multiple query slices with distinct
    upstream gradients, checking ``block_states.grad``, ``partial_block_states.grad``, and every query slice grad."""
    apply_inkling2_patches()
    ref_model = _build_tiny_model(torch.float32)
    opt_model = copy.deepcopy(ref_model)
    ref_msg = ref_model.model.language_model.message_input
    opt_msg = opt_model.model.language_model.message_input

    # Disable reuse on the reference instance via a no-op hook while keeping the identical patched matmul path.
    noop_handle = ref_msg.norm.register_forward_hook(lambda _m, _i, _o: None)
    try:
        gen = torch.Generator().manual_seed(11)
        h = TINY_INKLING2_LOOP_TEXT["hidden_size"]
        num_loop_layers = (
            TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
        )
        base_blocks = torch.randn(2, 6, 3, h, generator=gen, dtype=state_dtype)
        base_partial = torch.randn(2, 6, h, generator=gen, dtype=state_dtype)
        grad_outs = [torch.randn(2, 6, 4, h, generator=gen, dtype=torch.float32) for _ in range(num_loop_layers)]

        rb, rp = base_blocks.clone().requires_grad_(True), base_partial.clone().requires_grad_(True)
        ob, op = base_blocks.clone().requires_grad_(True), base_partial.clone().requires_grad_(True)

        stack = _message_norm_stack()
        memo: dict[int, tuple] = {}
        stack.append(memo)
        try:
            ref_outs = [ref_msg(rb, rp, idx) for idx in range(num_loop_layers)]
            opt_outs = [opt_msg(ob, op, idx) for idx in range(num_loop_layers)]
            # Confirm cache actually populated once for opt_msg (not ref_msg).
            assert id(opt_msg) in memo and id(ref_msg) not in memo
        finally:
            memo.clear()
            stack.pop()

        sum((o * g).sum() for o, g in zip(ref_outs, grad_outs, strict=True)).backward()
        sum((o * g).sum() for o, g in zip(opt_outs, grad_outs, strict=True)).backward()

        rtol, atol = (1e-5, 1e-5) if state_dtype == torch.float32 else (2e-2, 2e-2)
        for o, r in zip(opt_outs, ref_outs, strict=True):
            torch.testing.assert_close(o, r, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ob.grad, rb.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(op.grad, rp.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(opt_msg.query.grad, ref_msg.query.grad, rtol=1e-5, atol=1e-5)
    finally:
        noop_handle.remove()


@pytest.mark.parametrize("gc_mode", ["off", "reentrant", "non_reentrant"])
def test_full_model_matches_uncached_across_checkpoint_modes_and_counts_stock_misses(gc_mode, monkeypatch):
    apply_inkling2_patches()
    ref_model = _build_tiny_model(torch.float32)
    opt_model = copy.deepcopy(ref_model)
    if gc_mode != "off":
        kwargs = {"use_reentrant": gc_mode == "reentrant"}
        ref_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
        opt_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

    vocab = TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]
    input_ids = torch.randint(0, vocab, (2, 12), generator=torch.Generator().manual_seed(7))
    labels = input_ids.clone()

    # Reference uses identical patched matmuls with reuse disabled by a no-op hook on its norm.
    ref_hook = ref_model.model.language_model.message_input.norm.register_forward_hook(lambda _m, _i, _o: None)
    try:
        ref_out = ref_model(input_ids=input_ids, labels=labels)
        ref_out.loss.backward()
    finally:
        ref_hook.remove()

    # Count stock norm executions on opt_model without modifying Inkling2LoopUnweightedRMSNorm.forward.
    norm_calls = 0
    in_message_input = False
    orig_rsqrt = torch.rsqrt
    orig_msg_forward = opt_model.model.language_model.message_input.forward

    def tracked_msg_forward(*args, **kwargs):
        nonlocal in_message_input
        in_message_input = True
        try:
            return orig_msg_forward(*args, **kwargs)
        finally:
            in_message_input = False

    def counted_rsqrt(x, *args, **kwargs):
        nonlocal norm_calls
        if in_message_input:
            norm_calls += 1
        return orig_rsqrt(x, *args, **kwargs)

    monkeypatch.setattr(opt_model.model.language_model.message_input, "forward", tracked_msg_forward)
    monkeypatch.setattr(torch, "rsqrt", counted_rsqrt)
    opt_out = opt_model(input_ids=input_ids, labels=labels)
    opt_out.loss.backward()

    expected_passes = TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1
    assert norm_calls == expected_passes, f"expected {expected_passes} stock norm calls, got {norm_calls}"
    assert not _message_norm_stack(), "memo stack must be empty after forward"

    torch.testing.assert_close(opt_out.logits, ref_out.logits, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(opt_out.loss, ref_out.loss, rtol=1e-5, atol=1e-5)
    for (name, p_opt), (_, p_ref) in zip(opt_model.named_parameters(), ref_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_opt.grad is None, f"unexpected grad on {name}"
        else:
            assert p_opt.grad is not None, f"missing grad on {name}"
            torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=1e-4, atol=1e-4, msg=f"grad mismatch on {name}")


def test_inference_mode_does_not_fail_and_matches_uncached():
    """Inference tensors have no ``_version`` counter; multi-pass eval under ``torch.inference_mode`` must succeed."""
    apply_inkling2_patches()
    model = _build_tiny_model(torch.float32).eval()
    vocab = TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]
    input_ids = torch.randint(0, vocab, (1, 10), generator=torch.Generator().manual_seed(13))

    with torch.inference_mode():
        opt_logits = model(input_ids=input_ids).logits
    ref_hook = model.model.language_model.message_input.norm.register_forward_hook(lambda _m, _i, _o: None)
    try:
        with torch.inference_mode():
            ref_logits = model(input_ids=input_ids).logits
    finally:
        ref_hook.remove()
    torch.testing.assert_close(opt_logits, ref_logits, rtol=1e-6, atol=1e-6)
    assert not _message_norm_stack()


def test_two_consecutive_steps_exception_cleanup_and_idempotent_patch():
    apply_inkling2_patches()
    wrapped = Inkling2LoopTextModel.forward
    apply_inkling2_patches()
    assert Inkling2LoopTextModel.forward is wrapped

    model = _build_tiny_model(torch.float32)
    vocab = TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]
    input_ids = torch.randint(0, vocab, (1, 10), generator=torch.Generator().manual_seed(3))
    labels = input_ids.clone()

    for _ in range(2):
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        assert not _message_norm_stack()

    orig_msg = model.model.language_model.message_input.forward

    def boom(*_args, **_kwargs):
        raise RuntimeError("injected failure")

    model.model.language_model.message_input.forward = boom
    with pytest.raises(RuntimeError, match="injected failure"):
        model(input_ids=input_ids)
    assert not _message_norm_stack()
    model.model.language_model.message_input.forward = orig_msg


def test_local_and_global_hooks_bypass_cache():
    apply_inkling2_patches()
    model = _build_tiny_model(torch.float32)
    vocab = TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]
    input_ids = torch.randint(0, vocab, (1, 10), generator=torch.Generator().manual_seed(5))
    loop_layers = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
    expected = (TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1) * loop_layers

    # Local forward hook.
    calls = 0

    def local_hook(_m, _i, _o):
        nonlocal calls
        calls += 1

    handle = model.model.language_model.message_input.norm.register_forward_hook(local_hook)
    try:
        model(input_ids=input_ids)
    finally:
        handle.remove()
    assert calls == expected

    # Global output-changing forward hook must fire on every message-norm invocation.
    global_calls = 0
    target_norm = model.model.language_model.message_input.norm

    def global_hook(mod, _inp, out):
        nonlocal global_calls
        if mod is target_norm:
            global_calls += 1
            return out * (1.0 + 0.01 * global_calls)
        return None

    g_handle = torch.nn.modules.module.register_module_forward_hook(global_hook)
    try:
        model(input_ids=input_ids)
    finally:
        g_handle.remove()
    assert global_calls == expected


def test_standalone_message_residual_calls_do_not_cache_across_backwards():
    apply_inkling2_patches()
    model = _build_tiny_model(torch.float32)
    msg = model.model.language_model.message_input
    h = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    blocks = torch.randn(1, 4, 2, h, requires_grad=True)
    partial = torch.randn(1, 4, h, requires_grad=True)

    for _ in range(2):
        blocks.grad = partial.grad = None
        out = _message_attention_residual_forward(msg, blocks, partial, 0)
        out.sum().backward()
        assert blocks.grad is not None and partial.grad is not None
    assert inkling2_patches._message_norm_stack() == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
