"""GPU parity tests for Muse Glimmer's fused Triton norms, SwiGLU, QK-Norm+RoPE, sigmoid gate,
frozen-base LoRA combine (including nonzero-B and RNG state parity), and chunked softcapped CE."""

from __future__ import annotations

import copy
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer
from trl.trainer.utils import entropy_from_logits

import halo.models.families.muse_glimmer as mg_mod
from halo.env import env_pinned
from halo.kernels.chunked_head_ce import chunked_softcapped_linear_ce
from halo.kernels.muse_norms import (
    fused_centered_rms_norm,
    fused_muse_rms_norm,
    fused_post_norm_res_add,
    fused_post_norm_res_pre_norm,
    warm_muse_norm_kernels,
)
from halo.kernels.muse_ops import (
    fused_muse_lora_linear,
    fused_muse_qk_norm_rope,
    fused_muse_sigmoid_gate,
    fused_muse_swiglu,
    warm_muse_ops_kernels,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _eager_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * (1.0 + w.float())).type_as(x)


def _eager_muse_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if w is not None:
        out = out * w.float()
    return out.type_as(x)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e2])
@pytest.mark.parametrize("dim,eps", [(6656, 1e-5), (6656, 1e-8), (128, 1e-5)])
@pytest.mark.parametrize("train_w", [False, True])
def test_centered_and_standard_rms_norm_parity(scale: float, dim: int, eps: float, train_w: bool):
    torch.manual_seed(0)
    x_ref = (torch.randn(3, 17, dim, device="cuda", dtype=torch.bfloat16) * scale).requires_grad_(True)
    w_ref = (torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(train_w)
    dy = torch.randn_like(x_ref)

    x_fus = x_ref.detach().clone().requires_grad_(True)
    w_fus = w_ref.detach().clone().requires_grad_(train_w)

    y_ref = _eager_centered(x_ref, w_ref, eps)
    y_ref.backward(dy)
    y_fus = fused_centered_rms_norm(x_fus, w_fus, eps)
    y_fus.backward(dy)

    torch.testing.assert_close(y_fus, y_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x_fus.grad, x_ref.grad, atol=3e-2, rtol=3e-2)
    if train_w:
        torch.testing.assert_close(w_fus.grad, w_ref.grad, atol=5e-2, rtol=3e-2)

    # Weightless and weighted standard MuseGlimmerRMSNorm.
    for with_scale in (False, True):
        x1 = x_ref.detach().clone().requires_grad_(True)
        x2 = x_ref.detach().clone().requires_grad_(True)
        w1 = (torch.ones(dim, device="cuda", dtype=torch.bfloat16) + 0.1 * w_ref.detach()).requires_grad_(train_w)
        w2 = w1.detach().clone().requires_grad_(train_w)
        o1 = _eager_muse_norm(x1, w1 if with_scale else None, eps)
        o1.backward(dy)
        o2 = fused_muse_rms_norm(x2, w2 if with_scale else None, eps)
        o2.backward(dy)
        torch.testing.assert_close(o2, o1, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(x2.grad, x1.grad, atol=3e-2, rtol=3e-2)
        if with_scale and train_w:
            torch.testing.assert_close(w2.grad, w1.grad, atol=5e-2, rtol=3e-2)


@pytest.mark.parametrize("scale", [1e-2, 1.0, 50.0])
@pytest.mark.parametrize("train_w", [False, True])
def test_fused_post_norm_residual_sandwich_parity(scale: float, train_w: bool):
    torch.manual_seed(1)
    dim = 6656
    res1 = (torch.randn(2, 19, dim, device="cuda", dtype=torch.bfloat16) * scale).requires_grad_(True)
    x1 = (torch.randn(2, 19, dim, device="cuda", dtype=torch.bfloat16) * scale).requires_grad_(True)
    wp1 = (torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(train_w)
    wr1 = (torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(train_w)

    res2 = res1.detach().clone().requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    wp2 = wp1.detach().clone().requires_grad_(train_w)
    wr2 = wr1.detach().clone().requires_grad_(train_w)

    # 1. post_norm + residual + pre_norm
    mid_ref = res1 + _eager_centered(x1, wp1, 1e-8)
    pre_ref = _eager_centered(mid_ref, wr1, 1e-5)
    dmid = torch.randn_like(mid_ref)
    dpre = torch.randn_like(pre_ref)
    (mid_ref * dmid + pre_ref * dpre).sum().backward()

    mid_fus, pre_fus = fused_post_norm_res_pre_norm(res2, x2, wp2, wr2, 1e-8, 1e-5)
    (mid_fus * dmid + pre_fus * dpre).sum().backward()

    torch.testing.assert_close(mid_fus, mid_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pre_fus, pre_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res2.grad, res1.grad, atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(x2.grad, x1.grad, atol=4e-2, rtol=3e-2)
    if train_w:
        torch.testing.assert_close(wp2.grad, wp1.grad, atol=8e-2, rtol=4e-2)
        torch.testing.assert_close(wr2.grad, wr1.grad, atol=8e-2, rtol=4e-2)

    # 2. post_norm + residual add
    r1 = res1.detach().clone().requires_grad_(True)
    a1 = x1.detach().clone().requires_grad_(True)
    w1 = wp1.detach().clone().requires_grad_(train_w)
    r2 = r1.detach().clone().requires_grad_(True)
    a2 = a1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(train_w)
    dout = torch.randn_like(r1)

    o1 = r1 + _eager_centered(a1, w1, 1e-8)
    o1.backward(dout)
    o2 = fused_post_norm_res_add(r2, a2, w2, 1e-8)
    o2.backward(dout)

    torch.testing.assert_close(o2, o1, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(r2.grad, r1.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(a2.grad, a1.grad, atol=4e-2, rtol=3e-2)
    if train_w:
        torch.testing.assert_close(w2.grad, w1.grad, atol=8e-2, rtol=4e-2)


def test_swiglu_and_sigmoid_gate_parity():
    torch.manual_seed(2)
    g1 = torch.randn(2, 17, 19968, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u1 = torch.randn(2, 17, 19968, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g2 = g1.detach().clone().requires_grad_(True)
    u2 = u1.detach().clone().requires_grad_(True)
    dout = torch.randn_like(g1)

    y1 = F.silu(g1) * u1
    y1.backward(dout)
    y2 = fused_muse_swiglu(g2, u2)
    y2.backward(dout)
    torch.testing.assert_close(y2, y1, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(g2.grad, g1.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(u2.grad, u1.grad, atol=3e-2, rtol=3e-2)

    for gate_req_grad in (True, False):
        a1 = torch.randn(2, 17, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gr1 = torch.randn(2, 17, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=gate_req_grad)
        a2 = a1.detach().clone().requires_grad_(True)
        gr2 = gr1.detach().clone().requires_grad_(gate_req_grad)
        da = torch.randn_like(a1)
        o1 = a1 * torch.sigmoid(gr1)
        o1.backward(da)
        o2 = fused_muse_sigmoid_gate(a2, gr2)
        o2.backward(da)
        torch.testing.assert_close(o2, o1, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(a2.grad, a1.grad, atol=2e-2, rtol=2e-2)
        if gate_req_grad:
            torch.testing.assert_close(gr2.grad, gr1.grad, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("batch,cos_batch", [(1, 1), (3, 1), (3, 3)])
@pytest.mark.parametrize("use_rope", [True, False])
def test_qk_norm_rope_parity(batch: int, cos_batch: int, use_rope: bool):
    torch.manual_seed(3)
    seq, hq, hkv, dim = 19, 32, 2, 128
    q1 = torch.randn(batch, seq, hq, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k1 = torch.randn(batch, seq, hkv, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)

    angles = torch.randn(cos_batch, seq, dim // 2, device="cuda", dtype=torch.float32)
    emb = torch.cat([angles, angles], dim=-1)
    cos = emb.cos().to(torch.bfloat16) if use_rope else None
    sin = emb.sin().to(torch.bfloat16) if use_rope else None

    # Eager reference (matching MuseGlimmerTextAttention.forward).
    q_ref = _eager_muse_norm(q1.transpose(1, 2), None, 1e-5) * 3.87
    k_ref = _eager_muse_norm(k1.transpose(1, 2), None, 1e-5)
    if use_rope:
        q_ref, k_ref = modeling_muse_glimmer.apply_rotary_pos_emb(q_ref, k_ref, cos, sin)
    # Use transposed non-contiguous upstream grads to mimic FA4 backward layout.
    dq_out = torch.randn(batch, hq, seq, dim, device="cuda", dtype=torch.bfloat16)
    dk_out = torch.randn(batch, hkv, seq, dim, device="cuda", dtype=torch.bfloat16)
    (q_ref * dq_out).sum().add((k_ref * dk_out).sum()).backward()

    q_fus, k_fus = fused_muse_qk_norm_rope(q2, k2, cos, sin, eps=1e-5, qk_scale=3.87)
    (q_fus.transpose(1, 2) * dq_out).sum().add((k_fus.transpose(1, 2) * dk_out).sum()).backward()

    torch.testing.assert_close(q_fus.transpose(1, 2), q_ref, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(k_fus.transpose(1, 2), k_ref, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(q2.grad, q1.grad, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(k2.grad, k1.grad, atol=5e-2, rtol=3e-2)


@pytest.mark.parametrize("nonzero_b", [False, True])
@pytest.mark.parametrize("dropout_p", [0.05, 0.0])
def test_lora_combine_parity_and_rng_alignment(nonzero_b: bool, dropout_p: float):
    """Verify forward, dX (with exact dropout adjoint), dA, dB, and bit-identical CUDA RNG state."""
    torch.manual_seed(4)
    base = nn.Linear(512, 1024, bias=False, device="cuda", dtype=torch.bfloat16)
    for p in base.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(r=64, lora_alpha=128, lora_dropout=dropout_p, target_modules=["lin"])

    class _Wrap(nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin

    ref_model = get_peft_model(_Wrap(copy.deepcopy(base)), lora_cfg).to(device="cuda", dtype=torch.bfloat16)
    if nonzero_b:
        with torch.no_grad():
            ref_model.base_model.model.lin.lora_B["default"].weight.normal_(0.0, 0.05)
    fus_model = copy.deepcopy(ref_model)
    ref_mod = ref_model.base_model.model.lin.train()
    fus_mod = fus_model.base_model.model.lin.train()

    x_ref = torch.randn(2, 33, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    dout = torch.randn(2, 33, 1024, device="cuda", dtype=torch.bfloat16)

    rng0 = torch.cuda.get_rng_state()
    y_ref = ref_mod(x_ref)
    rng_after_fwd_ref = torch.cuda.get_rng_state()
    y_ref.backward(dout)
    rng_after_bwd_ref = torch.cuda.get_rng_state()
    next_draw_ref = F.dropout(x_ref.detach(), p=0.05, training=True)

    torch.cuda.set_rng_state(rng0)
    y_fus = fused_muse_lora_linear(fus_mod, x_fus)
    rng_after_fwd_fus = torch.cuda.get_rng_state()
    y_fus.backward(dout)
    rng_after_bwd_fus = torch.cuda.get_rng_state()
    next_draw_fus = F.dropout(x_fus.detach(), p=0.05, training=True)

    assert torch.equal(rng_after_fwd_fus, rng_after_fwd_ref)
    assert torch.equal(rng_after_bwd_fus, rng_after_bwd_ref)
    assert torch.equal(next_draw_fus, next_draw_ref)

    torch.testing.assert_close(y_fus, y_ref, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(x_fus.grad, x_ref.grad, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(
        fus_mod.lora_A["default"].weight.grad, ref_mod.lora_A["default"].weight.grad, atol=5e-2, rtol=3e-2
    )
    torch.testing.assert_close(
        fus_mod.lora_B["default"].weight.grad, ref_mod.lora_B["default"].weight.grad, atol=5e-2, rtol=3e-2
    )


def test_chunked_head_ce_muse_glimmer_parity_batched():
    """Verify Muse Glimmer head transform (output_multiplier + softcap=20.0 in bf16), B>1 shift, -100, metrics."""
    torch.manual_seed(5)
    batch, seq, hidden_dim, vocab = 3, 21, 256, 8192
    mult = 0.19611613513818404
    softcap = 20.0

    h1 = torch.randn(batch, seq, hidden_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w = torch.randn(vocab, hidden_dim, device="cuda", dtype=torch.bfloat16)  # frozen lm_head
    labels = torch.randint(0, vocab, (batch, seq), device="cuda", dtype=torch.long)
    labels[:, :4] = -100
    labels[1, 10:15] = -100

    # Eager MuseGlimmerForConditionalGeneration head path.
    logits = F.linear(h1, w)
    logits = logits * mult
    logits = logits / softcap
    logits = torch.tanh(logits)
    logits = logits * softcap
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    loss_ref = F.cross_entropy(shift_logits.float().view(-1, vocab), shift_labels.view(-1), ignore_index=-100)
    loss_ref.backward()

    with torch.no_grad():
        valid_mask = shift_labels != -100
        valid_ref = valid_mask.sum()
        correct_ref = ((shift_logits.argmax(dim=-1) == shift_labels) & valid_mask).sum()
        entropy_ref = (entropy_from_logits(shift_logits) * valid_mask).sum()

    res = chunked_softcapped_linear_ce(
        h2[:, :-1, :],
        w,
        None,
        labels[:, 1:],
        softcap=softcap,
        logit_scale=mult,
        softcap_in_input_dtype=True,
        return_metrics=True,
        chunk_size=16,
    )
    res.loss.backward()

    torch.testing.assert_close(res.loss, loss_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(h2.grad, h1.grad, atol=3e-3, rtol=5e-3)
    assert res.valid_tokens.item() == valid_ref.item()
    assert res.correct_tokens.item() == correct_ref.item()
    torch.testing.assert_close(res.entropy_sum, entropy_ref, atol=5e-2, rtol=2e-3)


def test_end_to_end_patched_tiny_muse_glimmer_lora_two_steps_and_save_reload():
    """Two full training steps (step 1 zero-B, step 2 nonzero-B) under GC + save/reload parity."""
    apply_muse_glimmer_patches()
    torch.manual_seed(7)
    family = TINY_DENSE_FAMILIES["muse_glimmer"]
    base_ref = tiny_family_model(family).to(device="cuda", dtype=torch.bfloat16)
    base_ref.config._attn_implementation = base_ref.config.text_config._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    model_ref = get_peft_model(base_ref, lora_cfg).to(device="cuda", dtype=torch.bfloat16)
    model_fus = copy.deepcopy(model_ref)

    model_ref.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model_fus.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Confirm patch_layer_forward preserved checkpointing on MuseGlimmerTextDecoderLayer.
    assert all(layer.gradient_checkpointing for layer in model_fus.base_model.model.model.language_model.layers)

    opt_ref = torch.optim.AdamW([p for p in model_ref.parameters() if p.requires_grad], lr=1e-3)
    opt_fus = torch.optim.AdamW([p for p in model_fus.parameters() if p.requires_grad], lr=1e-3)

    vocab = base_ref.config.text_config.vocab_size
    input_ids = torch.randint(0, vocab, (2, 16), device="cuda")
    labels = input_ids.clone()
    labels[:, :4] = -100

    warm_muse_norm_kernels(device=torch.device("cuda"), hidden_size=base_ref.config.text_config.hidden_size, head_dim=16)
    warm_muse_ops_kernels(device=torch.device("cuda"), head_dim=16)

    rng0 = torch.cuda.get_rng_state()
    losses_ref = []
    with env_pinned("HALO_MUSE_GLIMMER_FAST", "0"), env_pinned("HALO_CHUNKED_HEAD_CE", "0"):
        for _ in range(2):
            opt_ref.zero_grad()
            out = model_ref(input_ids=input_ids, labels=labels, use_cache=False)
            assert out.logits is not None
            out.loss.backward()
            opt_ref.step()
            losses_ref.append(out.loss.item())

    torch.cuda.set_rng_state(rng0)
    losses_fus = []
    for _ in range(2):
        opt_fus.zero_grad()
        out = model_fus(
            input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True, return_token_accuracy=True
        )
        assert out.logits is None
        assert getattr(out, "halo_loss_metrics", None) is not None
        out.loss.backward()
        opt_fus.step()
        losses_fus.append(out.loss.item())

    for lr_val, lf_val in zip(losses_ref, losses_fus, strict=True):
        assert abs(lf_val - lr_val) < 2e-2, f"fused={lf_val} vs ref={lr_val}"

    # Direct call without skip_logits must still return real logits.
    direct = model_fus(input_ids=input_ids, labels=labels, use_cache=False)
    assert direct.logits is not None and direct.logits.shape == (2, 16, vocab)

    # Save and reload adapter onto a PRISTINE base model (no prior PEFT injection), verify eval logits + 1 resumed step.
    with tempfile.TemporaryDirectory() as tmpdir:
        model_fus.save_pretrained(tmpdir)
        pristine_base = tiny_family_model(family).to(device="cuda", dtype=torch.bfloat16)
        pristine_base.config._attn_implementation = pristine_base.config.text_config._attn_implementation = "sdpa"
        # Copy the exact base weights (stripping PEFT base_layer prefix) onto the pristine model.
        base_sd = {
            k.replace("base_model.model.", "").replace(".base_layer.", "."): v
            for k, v in model_fus.state_dict().items()
            if "lora_" not in k
        }
        pristine_base.load_state_dict(base_sd, strict=True)
        reloaded = PeftModel.from_pretrained(pristine_base, tmpdir, is_trainable=True).to(
            device="cuda", dtype=torch.bfloat16
        )
        model_fus.eval()
        reloaded.eval()
        with torch.no_grad():
            o1 = model_fus(input_ids=input_ids, use_cache=False).logits
            o2 = reloaded(input_ids=input_ids, use_cache=False).logits
        torch.testing.assert_close(o2, o1, atol=1e-4, rtol=1e-4)

        # Confirm one resumed training step matches between model_fus and reloaded.
        model_fus.train()
        reloaded.train()
        r_opt1 = torch.optim.AdamW([p for p in model_fus.parameters() if p.requires_grad], lr=1e-3)
        r_opt2 = torch.optim.AdamW([p for p in reloaded.parameters() if p.requires_grad], lr=1e-3)
        rng_r = torch.cuda.get_rng_state()
        r_opt1.zero_grad()
        l1 = model_fus(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True).loss
        l1.backward()
        r_opt1.step()
        torch.cuda.set_rng_state(rng_r)
        r_opt2.zero_grad()
        l2 = reloaded(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True).loss
        l2.backward()
        r_opt2.step()
        assert abs(l1.item() - l2.item()) < 1e-4


def test_unused_output_branches_leave_unused_grads_none():
    """Verify set_materialize_grads(False) keeps untouched parameters at grad=None."""
    torch.manual_seed(13)
    q = torch.randn(1, 8, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 8, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    _oq, ok = fused_muse_qk_norm_rope(q, k, None, None, eps=1e-5, qk_scale=3.87)
    ok.sum().backward()
    assert q.grad is None and k.grad is not None

    res = torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x = torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wp = torch.zeros(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wr = torch.zeros(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mid, _pre = fused_post_norm_res_pre_norm(res, x, wp, wr, 1e-8, 1e-5)
    mid.sum().backward()
    assert wr.grad is None and wp.grad is not None


def test_selective_attn_only_gc_matches_full_gc_and_rng_state():
    """Verify adaptive/selective-MLP checkpointing preserves bit-identical RNG state and 2-step parity vs full GC."""
    apply_muse_glimmer_patches()
    torch.manual_seed(11)
    family = TINY_DENSE_FAMILIES["muse_glimmer"]
    base = tiny_family_model(family).to(device="cuda", dtype=torch.bfloat16)
    base.config._attn_implementation = base.config.text_config._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    m_full = get_peft_model(base, lora_cfg).to(device="cuda", dtype=torch.bfloat16)
    m_sel = copy.deepcopy(m_full)
    m_full.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m_sel.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    opt_full = torch.optim.AdamW([p for p in m_full.parameters() if p.requires_grad], lr=1e-3)
    opt_sel = torch.optim.AdamW([p for p in m_sel.parameters() if p.requires_grad], lr=1e-3)
    vocab = base.config.text_config.vocab_size
    input_ids = torch.randint(0, vocab, (2, 16), device="cuda")
    labels = input_ids.clone()
    labels[:, :4] = -100

    rng0 = torch.cuda.get_rng_state()
    losses_full = []
    with env_pinned("HALO_MUSE_GLIMMER_ADAPTIVE_GC", "0"):
        for _ in range(2):
            opt_full.zero_grad()
            out = m_full(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
            out.loss.backward()
            opt_full.step()
            losses_full.append(out.loss.item())
    rng_after_full = torch.cuda.get_rng_state()

    # Force selective ckpt_attn_only on half the layers and none on the other half, and also verify the live valve.
    n_layers = len(m_sel.base_model.model.model.language_model.layers)
    modes = ["ckpt_attn_only" if i % 2 == 0 else "none" for i in range(n_layers)]
    orig_plan = mg_mod._plan_adaptive_gc_modes
    mg_mod._plan_adaptive_gc_modes = lambda _m, _e, **_kw: (modes, 1 << 60, [0] * n_layers)
    try:
        torch.cuda.set_rng_state(rng0)
        losses_sel = []
        for _ in range(2):
            opt_sel.zero_grad()
            out = m_sel(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
            out.loss.backward()
            opt_sel.step()
            losses_sel.append(out.loss.item())
        rng_after_sel = torch.cuda.get_rng_state()

        # Trigger live memory safety valve (hard_cap=1 byte forces dynamic downgrade to full checkpointing).
        mg_mod._plan_adaptive_gc_modes = lambda _m, _e, **_kw: (modes, 1, [1] * n_layers)
        opt_sel.zero_grad()
        valve_out = m_sel(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
        valve_out.loss.backward()
        assert torch.isfinite(valve_out.loss)
    finally:
        mg_mod._plan_adaptive_gc_modes = orig_plan

    assert torch.equal(rng_after_sel, rng_after_full)
    # All layers must have gradient_checkpointing cleanly restored to True after forward.
    assert all(layer.gradient_checkpointing for layer in m_sel.base_model.model.model.language_model.layers)
    for lf, ls in zip(losses_full, losses_sel, strict=True):
        assert abs(ls - lf) < 1e-4, f"selective={ls} vs full={lf}"


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks, "centered_and_standard_rms_norm", lambda: test_centered_and_standard_rms_norm_parity(1.0, 6656, 1e-5, True)
    )
    record_check(
        checks, "post_norm_residual_sandwich", lambda: test_fused_post_norm_residual_sandwich_parity(1.0, True)
    )
    record_check(checks, "swiglu_and_sigmoid_gate", test_swiglu_and_sigmoid_gate_parity)
    record_check(checks, "qk_norm_rope", lambda: test_qk_norm_rope_parity(3, 1, True))
    record_check(checks, "qk_norm_nope", lambda: test_qk_norm_rope_parity(3, 1, False))
    record_check(checks, "lora_combine_nonzero_b_rng", lambda: test_lora_combine_parity_and_rng_alignment(True, 0.05))
    record_check(checks, "chunked_head_ce_batched", test_chunked_head_ce_muse_glimmer_parity_batched)
    record_check(
        checks,
        "end_to_end_tiny_muse_glimmer_lora",
        test_end_to_end_patched_tiny_muse_glimmer_lora_two_steps_and_save_reload,
    )
    record_check(checks, "selective_attn_only_gc_rng_and_parity", test_selective_attn_only_gc_matches_full_gc_and_rng_state)
    record_check(checks, "unused_output_branches_grad_none", test_unused_output_branches_leave_unused_grads_none)
    return {"checks": checks}


if __name__ == "__main__":
    run()
