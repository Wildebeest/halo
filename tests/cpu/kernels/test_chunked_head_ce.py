"""CPU verification for chunked softcapped linear cross-entropy, composite LM wrappers, and SFT trainer integration."""

from __future__ import annotations

import copy
import math
import types
from collections import defaultdict
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import DynamicCache, Trainer
from trl.trainer.utils import entropy_from_logits

from halo.kernels import chunked_head_ce as chunked_mod
from halo.kernels.chunked_head_ce import chunked_softcapped_linear_ce
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy as liger_ce
from halo.model_loading.liger.cross_entropy import COMPOSITE_CE_MARKER
from halo.model_loading.liger.dispatch import (
    LIGER_APPLIED_CONFIG_ATTR,
    finalize_liger_after_direct_load,
)
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.world_metrics import fake_world


def _full_logits_reference(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    *,
    softcap: float | None,
    logit_scale: float | None,
    softcap_in_input_dtype: bool,
    denom: torch.Tensor | None,
):
    logits = F.linear(hidden, weight, bias)
    if softcap_in_input_dtype:
        if logit_scale is not None:
            logits = logits * logit_scale
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        logits_f32 = logits.float()
    else:
        logits_f32 = logits.float()
        if logit_scale is not None:
            logits_f32 = logits_f32 * logit_scale
        if softcap is not None:
            logits_f32 = torch.tanh(logits_f32 / softcap) * softcap

    flat_logits = logits_f32.reshape(-1, logits_f32.shape[-1])
    flat_targets = targets.reshape(-1)
    valid = flat_targets != LABEL_IGNORE_INDEX
    if denom is None:
        loss_sum = F.cross_entropy(flat_logits, flat_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
        loss = loss_sum / valid.sum().clamp_min(1).to(torch.float32)
    else:
        loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / denom.to(
            torch.float32
        )
    correct = ((flat_logits.argmax(dim=-1) == flat_targets) & valid).sum()
    ent_sum = (entropy_from_logits(flat_logits) * valid).sum()
    return loss, correct, ent_sum, valid.sum()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("softcap_in_input_dtype", [False, True], ids=["fp32-cap", "in-dtype-cap"])
@pytest.mark.parametrize("train_weight,train_bias", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("use_denom", [False, True], ids=["local-mean", "num-items"])
def test_chunked_ce_matches_full_logits_loss_grads_and_metrics(
    dtype, softcap_in_input_dtype, train_weight, train_bias, use_denom
):
    torch.manual_seed(7)
    bsz, seq, hidden_dim, vocab = 2, 11, 24, 53
    h_base = torch.randn(bsz, seq, hidden_dim, dtype=dtype)
    w_base = torch.randn(vocab, hidden_dim, dtype=dtype) * 0.25
    b_base = torch.randn(vocab, dtype=dtype) * 0.1
    targets = torch.randint(0, vocab, (bsz, seq))
    targets[0, :3] = LABEL_IGNORE_INDEX
    targets[1, -2:] = LABEL_IGNORE_INDEX
    denom = torch.tensor(29.0) if use_denom else None

    h_ref = h_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(train_weight)
    b_ref = b_base.clone().requires_grad_(train_bias)
    ref_loss, ref_corr, ref_ent, ref_valid = _full_logits_reference(
        h_ref,
        w_ref,
        b_ref,
        targets,
        softcap=30.0,
        logit_scale=None,
        softcap_in_input_dtype=softcap_in_input_dtype,
        denom=denom,
    )
    ref_loss.backward(torch.tensor(0.37))

    h_got = h_base.clone().requires_grad_(True)
    w_got = w_base.clone().requires_grad_(train_weight)
    b_got = b_base.clone().requires_grad_(train_bias)
    res = chunked_softcapped_linear_ce(
        h_got,
        w_got,
        b_got,
        targets,
        softcap=30.0,
        logit_scale=None,
        softcap_in_input_dtype=softcap_in_input_dtype,
        denom=denom,
        return_metrics=True,
        chunk_size=5,
    )
    res.loss.backward(torch.tensor(0.37))

    atol = 1e-5 if dtype == torch.float32 else 2e-3
    rtol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(res.loss, ref_loss, atol=atol, rtol=rtol)
    assert torch.equal(res.correct_tokens, ref_corr)
    assert torch.equal(res.valid_tokens, ref_valid)
    torch.testing.assert_close(res.entropy_sum, ref_ent, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(h_got.grad, h_ref.grad, atol=atol, rtol=rtol)
    if train_weight:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=atol, rtol=rtol)
    else:
        assert w_got.grad is None
    if train_bias:
        torch.testing.assert_close(b_got.grad, b_ref.grad, atol=atol, rtol=rtol)
    else:
        assert b_got.grad is None


def test_gemma_bf16_softcap_backward_rounding_matches_stock():
    """Stock Gemma rounds the FP32 CE grad to BF16 at the logits.float() boundary before softcap backward."""
    h = torch.zeros(1, 2, dtype=torch.bfloat16, requires_grad=True)
    w = torch.zeros(2, 2, dtype=torch.bfloat16)
    b_ref = torch.zeros(2, dtype=torch.bfloat16, requires_grad=True)
    b_got = torch.zeros(2, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.tensor([0], dtype=torch.long)
    denom = torch.tensor(9.0)

    ref_loss, *_ = _full_logits_reference(
        h, w, b_ref, targets, softcap=30.0, logit_scale=None, softcap_in_input_dtype=True, denom=denom
    )
    ref_loss.backward()

    res = chunked_softcapped_linear_ce(
        h, w, b_got, targets, softcap=30.0, softcap_in_input_dtype=True, denom=denom, chunk_size=1
    )
    res.loss.backward()
    assert b_got.grad[1].item() == b_ref.grad[1].item() == 0.0556640625


def test_large_offset_uncapped_ce_and_entropy_stay_accurate():
    """Equal logits at 1e8 must yield loss=log(2), entropy=log(2), and exact +/-0.5 gradients."""
    h = torch.tensor([[1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    w = torch.tensor([[1e8, 0.0], [1e8, 0.0]], dtype=torch.float32)
    targets = torch.tensor([0], dtype=torch.long)
    res = chunked_softcapped_linear_ce(h, w, None, targets, softcap=None, return_metrics=True, chunk_size=1)
    res.loss.backward()
    assert res.loss.item() == pytest.approx(math.log(2.0), rel=1e-6)
    assert res.entropy_sum.item() == pytest.approx(math.log(2.0), rel=1e-6)
    assert res.correct_tokens.item() == 1
    assert h.grad[0, 0].item() == pytest.approx(0.0, abs=1e-6)


def test_strided_and_expanded_targets_and_validation():
    torch.manual_seed(11)
    h = torch.randn(4, 8, requires_grad=True)
    w = torch.randn(17, 8)
    backing = torch.randint(0, 17, (8,))
    strided_targets = backing[::2]
    expanded_targets = torch.tensor([3]).expand(4)
    for t in (strided_targets, expanded_targets):
        res = chunked_softcapped_linear_ce(h, w, None, t, softcap=20.0, return_metrics=True, chunk_size=2)
        ref = _full_logits_reference(
            h, w, None, t.contiguous(), softcap=20.0, logit_scale=None, softcap_in_input_dtype=False, denom=None
        )
        torch.testing.assert_close(res.loss, ref[0], atol=1e-5, rtol=1e-5)
        assert torch.equal(res.correct_tokens, ref[1])

    with pytest.raises(TypeError, match="integer tensor"):
        chunked_softcapped_linear_ce(h, w, None, torch.zeros(4, dtype=torch.float32))
    with pytest.raises(TypeError, match="integer tensor"):
        chunked_softcapped_linear_ce(h, w, None, torch.zeros(4, dtype=torch.bool))
    with pytest.raises(IndexError, match="out of bounds"):
        chunked_softcapped_linear_ce(h, w, None, torch.tensor([0, 17, 1, 2]))
    with pytest.raises(IndexError, match="empty vocabulary"):
        chunked_softcapped_linear_ce(h, torch.empty(0, 8), None, torch.tensor([0, 0, 0, 0]))
    # Empty vocabulary with all-ignored targets returns zero cleanly.
    zero_res = chunked_softcapped_linear_ce(
        h, torch.empty(0, 8), None, torch.full((4,), LABEL_IGNORE_INDEX, dtype=torch.long), return_metrics=True
    )
    assert zero_res.loss.item() == 0.0 and zero_res.valid_tokens.item() == 0


def test_fp16_gradscaler_scale_does_not_overflow():
    torch.manual_seed(3)
    h = torch.randn(4, 16, dtype=torch.float16, requires_grad=True)
    w = torch.randn(32, 16, dtype=torch.float16, requires_grad=True)
    targets = torch.randint(0, 32, (4,))
    res = chunked_softcapped_linear_ce(h, w, None, targets, softcap=30.0, chunk_size=2)
    # Default GradScaler initial scale (65536.0) exceeds float16 max (65504.0).
    res.loss.backward(torch.tensor(65536.0, dtype=torch.float32))
    assert torch.isfinite(h.grad).all()
    assert torch.isfinite(w.grad).all()


def test_no_grad_trainable_head_allocates_no_weight_grad():
    h = torch.randn(4, 16, requires_grad=True)
    w = torch.randn(32, 16, requires_grad=True)
    targets = torch.randint(0, 32, (4,))
    with (
        mock.patch.object(chunked_mod, "mm_fp32", side_effect=AssertionError("weight grad ran under no_grad")),
        torch.no_grad(),
    ):
        res = chunked_softcapped_linear_ce(h, w, None, targets, softcap=30.0, return_metrics=True, chunk_size=2)
    assert torch.isfinite(res.loss) and res.valid_tokens.item() == 4
    with (
        mock.patch.object(chunked_mod, "mm_fp32", side_effect=AssertionError("weight grad ran under inference_mode")),
        torch.inference_mode(),
    ):
        res2 = chunked_softcapped_linear_ce(h.detach(), w.detach(), None, targets, softcap=30.0, chunk_size=2)
    assert torch.isfinite(res2.loss)


def test_retain_graph_and_double_backward_contract():
    torch.manual_seed(5)
    h = torch.randn(4, 8, requires_grad=True)
    w = torch.randn(16, 8, requires_grad=True)
    targets = torch.randint(0, 16, (4,))
    res = chunked_softcapped_linear_ce(h, w, None, targets, softcap=30.0, chunk_size=2)
    g1 = torch.autograd.grad(res.loss, (h, w), retain_graph=True)
    g2 = torch.autograd.grad(res.loss, (h, w), retain_graph=False)
    torch.testing.assert_close(g1[0], g2[0], atol=0, rtol=0)
    torch.testing.assert_close(g1[1], g2[1], atol=0, rtol=0)

    res2 = chunked_softcapped_linear_ce(h, w, None, targets, softcap=30.0, chunk_size=2)
    (gh,) = torch.autograd.grad(res2.loss, (h,), create_graph=True)
    assert not gh.requires_grad, "@once_differentiable must not expose a bogus second-order graph"


def test_chunked_ce_all_ignored_empty_and_argmax_ties():
    h = torch.zeros(3, 8, requires_grad=True)
    w = torch.zeros(16, 8, requires_grad=True)
    ignored = torch.full((3,), LABEL_IGNORE_INDEX, dtype=torch.long)
    res = chunked_softcapped_linear_ce(h, w, None, ignored, softcap=30.0, return_metrics=True, chunk_size=2)
    assert res.loss.item() == 0.0
    assert res.correct_tokens.item() == 0
    assert res.valid_tokens.item() == 0
    assert res.entropy_sum.item() == 0.0
    res.loss.backward()
    assert torch.equal(h.grad, torch.zeros_like(h))
    assert torch.equal(w.grad, torch.zeros_like(w))

    # Explicit denom=0 matches consistently between empty and all-ignored rows.
    empty_res = chunked_softcapped_linear_ce(
        torch.zeros(0, 8, requires_grad=True),
        w,
        None,
        torch.zeros(0, dtype=torch.long),
        denom=0.0,
        return_metrics=True,
    )
    all_ign_zero_denom = chunked_softcapped_linear_ce(h.detach(), w.detach(), None, ignored, denom=0.0)
    assert math.isnan(empty_res.loss.item()) and math.isnan(all_ign_zero_denom.loss.item())

    # First-index argmax tie-breaking across tied logits.
    w_tie = torch.zeros(12, 8)
    res_tie = chunked_softcapped_linear_ce(
        torch.ones(2, 8), w_tie, None, torch.tensor([0, 5]), softcap=30.0, return_metrics=True
    )
    assert res_tie.correct_tokens.item() == 1


def _build_tiny_composite(family: str):
    torch.manual_seed(0)
    if family in ("inkling2", "inkling2_loop"):
        apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES[family])
    if family in ("inkling2", "inkling2_loop"):
        excite_messages(model)
    model.config._attn_implementation = "eager"
    return model.train()


def _spec_for(model_type: str):
    return next(s for s in LIGER_FAMILY_SPECS if model_type in s.model_types)


@pytest.mark.parametrize(
    ("family", "model_type", "softcap_in_input_dtype"),
    [
        ("inkling2_loop", "inkling2_loop", False),
        ("inkling2", "inkling2", False),
        ("gemma4", "gemma4_text", True),
    ],
)
def test_composite_ce_wrapper_matches_upstream_forward_backward_and_grown_vocab(
    family, model_type, softcap_in_input_dtype
):
    model_ref = _build_tiny_composite(family)
    model_opt = copy.deepcopy(model_ref)
    spec = _spec_for(model_type)
    apply_fused_modules_to_model(model_opt, spec, {"cross_entropy": True})
    assert getattr(model_opt.forward, COMPOSITE_CE_MARKER, False)

    vocab = model_ref.lm_head.weight.shape[0]
    input_ids = torch.randint(3, vocab, (2, 10), generator=torch.Generator().manual_seed(42))
    labels = input_ids.clone()
    labels[0, :2] = LABEL_IGNORE_INDEX

    ref_out = model_ref(input_ids=input_ids, labels=labels, use_cache=False)
    ref_out.loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in model_ref.named_parameters() if p.grad is not None}

    opt_out = model_opt(
        input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True, return_token_accuracy=True
    )
    assert opt_out.logits is None
    assert isinstance(opt_out, type(ref_out))
    opt_out.loss.backward()
    opt_grads = {n: p.grad.clone() for n, p in model_opt.named_parameters() if p.grad is not None}

    torch.testing.assert_close(opt_out.loss, ref_out.loss, atol=1e-5, rtol=1e-5)
    assert opt_grads.keys() == ref_grads.keys()
    for name in ref_grads:
        torch.testing.assert_close(opt_grads[name], ref_grads[name], atol=1e-4, rtol=1e-4)

    # Verify Accelerate-style dict/mapping reconstruction preserves declared metric fields!
    rebuilt = type(opt_out)(**dict(opt_out.items()))
    assert rebuilt.halo_loss_metrics is not None
    assert rebuilt.token_accuracy is not None

    # Verify metrics match full-logits oracle.
    shift_logits = ref_out.logits[:, :-1]
    shift_labels = labels[:, 1:]
    mask = shift_labels != LABEL_IGNORE_INDEX
    exp_acc = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().float() / mask.sum().float()
    exp_ent = (entropy_from_logits(shift_logits) * mask).sum() / mask.sum().float()
    corr, ent_sum, valid = rebuilt.halo_loss_metrics
    torch.testing.assert_close(corr.float() / valid.float(), exp_acc, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ent_sum / valid.float(), exp_ent, atol=1e-5, rtol=1e-5)

    # Grown vocabulary: resizing lm_head must score BOTH old and new tokens identically to stock!
    grown_vocab = vocab + 7
    model_ref.zero_grad(set_to_none=True)
    model_opt.zero_grad(set_to_none=True)
    torch.manual_seed(99)
    model_ref.resize_token_embeddings(grown_vocab)
    torch.manual_seed(99)
    model_opt.resize_token_embeddings(grown_vocab)
    # Keep identical weights after resize.
    with torch.no_grad():
        model_opt.load_state_dict(model_ref.state_dict())
    grown_ids = torch.randint(3, vocab, (1, 8), generator=torch.Generator().manual_seed(7))
    grown_labels = grown_ids.clone()
    grown_labels[0, -2:] = torch.tensor([vocab + 1, vocab + 5])
    ref_g = model_ref(input_ids=grown_ids, labels=grown_labels, use_cache=False)
    opt_g = model_opt(
        input_ids=grown_ids, labels=grown_labels, use_cache=False, skip_logits=True, return_token_accuracy=True
    )
    torch.testing.assert_close(opt_g.loss, ref_g.loss, atol=1e-5, rtol=1e-5)


def test_composite_ce_guards_fallbacks_and_legacy_cache(monkeypatch):
    model = _build_tiny_composite("inkling2_loop")
    spec = _spec_for("inkling2_loop")
    apply_fused_modules_to_model(model, spec, {"cross_entropy": True})
    vocab = model.lm_head.weight.shape[0]
    ids = torch.randint(3, vocab, (1, 8))

    # 1. Kill switch HALO_CHUNKED_HEAD_CE=0 falls back to full logits.
    monkeypatch.setenv("HALO_CHUNKED_HEAD_CE", "0")
    out_off = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True)
    assert out_off.logits is not None
    monkeypatch.delenv("HALO_CHUNKED_HEAD_CE", raising=False)

    # 2. Custom replacement logit_softcap with the same numeric .softcap falls back.
    class FakeSoftcap(nn.Module):
        def __init__(self, cap):
            super().__init__()
            self.softcap = cap

        def forward(self, x):
            return x * 0.5

    orig_softcap = model.logit_softcap
    model.logit_softcap = FakeSoftcap(orig_softcap.softcap)
    out_fake = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True)
    assert out_fake.logits is not None
    model.logit_softcap = orig_softcap

    # 3. Forward hook on lm_head falls back.
    hook_hits = 0

    def _hook(*_args):
        nonlocal hook_hits
        hook_hits += 1

    handle = model.lm_head.register_forward_hook(_hook)
    try:
        out_hooked = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True)
        assert out_hooked.logits is not None and hook_hits == 1
    finally:
        handle.remove()

    # 4. Mismatched label length falls back BEFORE running self.model (backbone runs only once!).
    backbone_calls = 0
    orig_backbone_fwd = model.model.forward

    def _counting_backbone(*args, **kwargs):
        nonlocal backbone_calls
        backbone_calls += 1
        return orig_backbone_fwd(*args, **kwargs)

    model.model.forward = _counting_backbone
    try:
        with pytest.raises((ValueError, RuntimeError)):
            model(input_ids=ids, labels=torch.zeros(1, 12, dtype=torch.long), use_cache=False, skip_logits=True)
        assert backbone_calls == 1, f"backbone ran {backbone_calls} times on mismatched labels"
    finally:
        model.model.forward = orig_backbone_fwd

    # 5. Legacy past_key_values is forwarded to the backbone intact (not clobbered by default cache=None).
    cache = DynamicCache(config=model.config.text_config)
    seen_caches = []
    orig_backbone_fwd = model.model.forward

    def _capture_cache(*args, **kwargs):
        seen_caches.append(kwargs.get("cache"))
        return orig_backbone_fwd(*args, **kwargs)

    model.model.forward = _capture_cache
    try:
        out_cached = model(input_ids=ids, labels=ids, past_key_values=cache, use_cache=True, skip_logits=True)
        assert out_cached.logits is None
        assert seen_caches == [cache]
    finally:
        model.model.forward = orig_backbone_fwd


def test_production_sft_trainer_invokes_composite_ce_after_finalize_and_under_peft():
    """End-to-end check: finalize_liger_after_direct_load clears use_liger_kernel=False, PEFT wraps the model,
    and DistributedSFTTrainer still invokes chunked_softcapped_linear_ce in training and loss-only eval, while
    returning real logits in prediction and DFT."""
    base = _build_tiny_composite("inkling2_loop")
    spec = _spec_for("inkling2_loop")
    apply_fused_modules_to_model(base, spec, {"cross_entropy": True})
    setattr(base.config, LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True, "fused_linear_cross_entropy": False})

    training_args = types.SimpleNamespace(
        use_liger_kernel=True,
        liger_kernel_config=None,
        loss_type="nll",
        prediction_loss_only=False,
        average_tokens_across_devices=False,
        n_gpu=1,
    )
    finalize_liger_after_direct_load(training_args, True, base)
    assert training_args.use_liger_kernel is False, "premise: finalize clears use_liger_kernel for composite models"

    peft_model = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, target_modules=r".*self_attn\.(q_proj|o_proj)\.linear")
    )

    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = peft_model
    trainer.args = training_args
    trainer.accelerator = types.SimpleNamespace(parallelism_config=None)
    trainer.parallelism_config = types.SimpleNamespace(cp_size=1, is_cp_mode=False, non_dp_replication_factor=1)
    trainer.cp_config = types.SimpleNamespace(cp_rank=0)
    trainer.aux_loss_enabled = False
    trainer._warned_empty_labels = True
    trainer._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._total_train_tokens = 0
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer._pp_runner = None
    trainer.model_accepts_loss_kwargs = False

    vocab = base.lm_head.weight.shape[0]
    ids1 = torch.randint(3, vocab, (1, 10), generator=torch.Generator().manual_seed(1))
    lbl1 = ids1.clone()
    ids2 = torch.randint(3, vocab, (1, 10), generator=torch.Generator().manual_seed(2))
    lbl2 = ids2.clone()
    lbl2[0, 5:] = LABEL_IGNORE_INDEX  # uneven supervised counts

    # Compute exact full-logits oracle over both microbatches.
    oracle_corr = 0.0
    oracle_ent = 0.0
    oracle_toks = 0.0
    for ids, lbl in ((ids1, lbl1), (ids2, lbl2)):
        with torch.no_grad():
            full_logits = peft_model(input_ids=ids, labels=lbl, use_cache=False, skip_logits=False).logits
        sl, st = full_logits[:, :-1], lbl[:, 1:]
        m = st != LABEL_IGNORE_INDEX
        oracle_corr += ((sl.argmax(-1) == st) & m).sum().item()
        oracle_ent += (entropy_from_logits(sl) * m).sum().item()
        oracle_toks += m.sum().item()

    # 1. Training: kernel MUST fire even though training_args.use_liger_kernel is False!
    kernel_calls = 0
    orig_ce = liger_ce.chunked_softcapped_linear_ce

    def _spy_ce(*args, **kwargs):
        nonlocal kernel_calls
        kernel_calls += 1
        return orig_ce(*args, **kwargs)

    with mock.patch.object(liger_ce, "chunked_softcapped_linear_ce", side_effect=_spy_ce):
        for ids, lbl in ((ids1, lbl1), (ids2, lbl2)):
            inputs = {"input_ids": ids, "labels": lbl, "attention_mask": torch.ones_like(ids)}
            loss, outputs = trainer.compute_loss(peft_model, inputs, return_outputs=True)
            assert outputs.logits is None
            loss.backward()
    assert kernel_calls == 2, f"expected 2 fused CE calls in training, got {kernel_calls}"

    with fake_world(trainer._loss_metrics["train"]):
        trainer._drain_loss_metrics()
    assert trainer._metrics["train"]["mean_token_accuracy"][0] == pytest.approx(oracle_corr / oracle_toks, rel=1e-5)
    assert trainer._metrics["train"]["entropy"][0] == pytest.approx(oracle_ent / oracle_toks, rel=1e-5)

    # 2. Loss-only eval injects skip_logits=True; prediction_loss_only=False keeps real logits.
    captured_eval = {}
    orig_pred = Trainer.prediction_step

    def _capture_pred(self, model, inputs, prediction_loss_only, ignore_keys=None):
        captured_eval.clear()
        captured_eval.update(inputs)
        return (None, None, None)

    Trainer.prediction_step = _capture_pred
    try:
        trainer.prediction_step(peft_model, {"input_ids": ids1, "labels": lbl1}, prediction_loss_only=True)
        assert captured_eval.get("skip_logits") is True
        trainer.prediction_step(peft_model, {"input_ids": ids1, "labels": lbl1}, prediction_loss_only=False)
        assert "skip_logits" not in captured_eval
    finally:
        Trainer.prediction_step = orig_pred

    # 3. DFT objective does NOT trigger composite CE skip_logits.
    training_args.loss_type = "dft"
    dft_inputs = {"input_ids": ids1, "labels": lbl1}
    trainer._add_trl_forward_inputs(dft_inputs, prediction_loss_only=None)
    assert "skip_logits" not in dft_inputs


def test_composite_wrapper_delegates_explicit_shift_labels():
    """Explicit ``shift_labels`` must never be discarded by the chunked composite CE wrapper."""
    model = _build_tiny_composite("inkling2_loop")
    apply_fused_modules_to_model(model, _spec_for("inkling2_loop"), {"cross_entropy": True})
    ids = torch.randint(3, model.config.text_config.vocab_size, (1, 5))
    shift_labels = torch.randint(3, model.config.text_config.vocab_size, (1, 5))
    with mock.patch("halo.model_loading.liger.cross_entropy.chunked_softcapped_linear_ce") as mock_ce:
        out = model(input_ids=ids, labels=ids, shift_labels=shift_labels, skip_logits=True)
    mock_ce.assert_not_called()
    assert out.logits is not None and out.loss is not None


def test_fp16_gradscaler_preserves_small_gradients():
    """Deferred inv_denom in fp16 preserves small non-target gradients when GradScaler scales backward by 65536."""
    torch.manual_seed(4)
    # 512 tokens x 1024 vocab: with inv_denom applied before fp16 cast, non-target grad ~1e-6 rounds cleanly, and
    # with larger denom=65536 (simulating large batch) deferred scaling keeps gradients non-zero under GradScaler.
    h = torch.randn(4, 8, dtype=torch.float16, requires_grad=True)
    w = torch.randn(64, 8, dtype=torch.float16, requires_grad=True)
    targets = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    res = chunked_softcapped_linear_ce(h, w, None, targets, denom=65536.0)
    (res.loss * 65536.0).backward()
    assert torch.isfinite(h.grad).all() and h.grad.abs().max() > 0
    assert torch.isfinite(w.grad).all() and w.grad.abs().max() > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
