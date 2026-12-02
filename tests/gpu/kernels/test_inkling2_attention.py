#!/usr/bin/env python
"""GPU verification for Inkling 2's fused Triton FlashAttention (``halo.kernels.inkling2_attention``):
- Load-time warmup and Triton 3.6 ``device_caches`` zero-recompilation stability across shapes, strides, and sink dtypes.
- BF16 parity vs dense FP64 oracle across D in {16, 32, 64, 128}, packed docs, padding/interior-holes/full-row masks,
  extreme finite sinks (3.4e38, -3.4e38, 2**26), FP32 & expanded-stride sinks, distance E-1/E elementwise checks,
  zero-stride dO, misaligned views, deterministic-mode fallback, sink-only and bias-only grads.
- Decisive 2-step checkpointed Inkling-2-Mini LoRA test proving fused reversed-bias execution and matching every LoRA
  adapter gradient and post-step parameter update against ``HALO_INKLING2_FUSED_ATTN=0``.
- Full-FT (trainable ``relative_position_bias.proj``) gradient parity proving fused execution.
- Speed & peak memory improvement over compiled FlexAttention on Inkling-2-Mini shapes."""

from __future__ import annotations

import contextlib
import os
import time
from unittest import mock

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as m_loop
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import inkling2_attention as ka
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"


def _compiled_cache_keys(jit_fn) -> dict[int, set]:
    """Return compiled kernel key sets from Triton 3.x ``device_caches`` (entry[0] is the binary dict)."""
    out: dict[int, set] = {}
    for dev, entry in jit_fn.device_caches.items():
        cache_dict = entry[0] if isinstance(entry, tuple) else entry
        out[dev] = set(cache_dict.keys())
    return out


def _compiled_count(jit_fn) -> int:
    return sum(len(v) for v in _compiled_cache_keys(jit_fn).values())


def _dense_fp64_oracle(q, k, v, bias, sinks, pos, pad, window, do, *, bias_reversed: bool):
    """Exact FP64 reference attention with compact relative bias and sink column."""
    batch, heads, length, head_dim = q.shape
    kv_heads = k.shape[1]
    gqa = heads // kv_heads
    extent = bias.shape[-1]

    q64 = q.double().detach().requires_grad_(True)
    k64 = k.double().detach().requires_grad_(True)
    v64 = v.double().detach().requires_grad_(True)
    b64 = bias.double().detach().requires_grad_(True)
    s64 = sinks.double().detach().requires_grad_(True)

    k_exp = k64.repeat_interleave(gqa, dim=1)
    v_exp = v64.repeat_interleave(gqa, dim=1)
    scores = torch.matmul(q64, k_exp.transpose(-1, -2)) * (head_dim**-0.5)

    idx = torch.arange(length, device=q.device)
    dist = idx[:, None] - idx[None, :]
    rel_idx = (extent - 1 - dist) if bias_reversed else dist
    gather_idx = rel_idx.clamp(0, extent - 1)[None, None].expand(batch, heads, length, length)
    rel_bias = b64.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= extent), 0.0)
    scores = scores + rel_bias

    docs = (pos.expand(batch, length) == 0).cumsum(dim=-1)
    keep = (idx[:, None] >= idx[None, :]) & (docs[:, :, None] == docs[:, None, :])
    if window is not None:
        keep = keep & (dist < window)
    if pad is not None:
        keep = keep & pad.bool()[:, None, :]
    scores = scores.masked_fill(~keep[:, None], float("-inf"))

    scores_sink = torch.cat([scores, s64], dim=-1)
    probs = torch.softmax(scores_sink, dim=-1)[..., :-1]
    out = torch.matmul(probs, v_exp).transpose(1, 2)  # [B, L, H, D]
    (out * do.double()).sum().backward()
    return out.detach(), q64.grad, k64.grad, v64.grad, b64.grad, s64.grad


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    assert torch.isfinite(got).all(), "non-finite values in fused output/grad"
    assert torch.isfinite(ref).all(), "non-finite values in reference"
    denom = ref.norm().clamp(min=1e-12)
    return ((got.double() - ref).norm() / denom).item()


def check_warmup_jit_stability() -> None:
    """Cold-cache warmup via ``warm_inkling2_attention_kernels`` compiles zero new binaries across shapes & strides."""
    kernels = (
        ka._inkling2_attn_fwd_kernel,
        ka._inkling2_attn_bwd_preprocess_kernel,
        ka._inkling2_attn_bwd_kv_kernel,
    )
    for k in kernels:
        k.device_caches.clear()

    cfg = Inkling2LoopTextConfig(
        hidden_size=256,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        swa_num_attention_heads=24,
        swa_num_key_value_heads=8,
        swa_head_dim=128,
        sliding_window_size=1024,
        rel_extent=1024,
        d_rel=16,
        layer_types=["hybrid_sliding", "full_attention"],
        vocab_size=256,
    )
    cfg._attn_implementation = INKLING2_RELATIVE_FLEX
    holder = torch.nn.ModuleList([m_loop.Inkling2LoopSlidingAttention(cfg, 0).to(device=DEV, dtype=torch.bfloat16)])

    with torch.inference_mode():
        ka.warm_inkling2_attention_kernels(holder, dtype=torch.bfloat16, device=torch.device(DEV))

    before_counts = tuple(_compiled_count(k) for k in kernels)
    before_keys = tuple(_compiled_cache_keys(k) for k in kernels)
    assert all(c > 0 for c in before_counts), f"warmup compiled zero binaries: {before_counts}"

    for B, L, E, rev, with_pad, W, sink_dt in [
        (1, 1, 16, True, False, 1024, torch.bfloat16),
        (1, 17, 64, True, True, 1024, torch.float32),
        (1, 128, 1024, True, False, None, torch.bfloat16),
        (2, 131, 1024, False, True, 1024, torch.float32),
        (4, 256, 1024, True, False, 1024, torch.bfloat16),
        (1, 512, 1024, False, False, None, torch.bfloat16),
    ]:
        # Include a misaligned +1-element storage offset view and an aligned-base odd-pitch view (pitch 129).
        if L == 17:
            q_raw = torch.randn(B * L * 24 * 128 + 1, device=DEV, dtype=torch.bfloat16)[1:]
            q = q_raw.view(B, L, 24, 128).transpose(1, 2).detach().requires_grad_(True)
        elif L == 128:
            q_odd = torch.randn(B, 24, L, 129, device=DEV, dtype=torch.bfloat16)[..., :128]
            q = q_odd.detach().requires_grad_(True)
        else:
            q = torch.randn(B, L, 24, 128, device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        k = torch.randn(B, L, 8, 128, device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        v = torch.randn(B, L, 8, 128, device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        b = (
            torch.randn(B, 24, L, E, device=DEV, dtype=torch.bfloat16).requires_grad_(True)
            if rev
            else torch.randn(B, L, 24, E, device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        )
        s = torch.randn(B, L, 24, device=DEV, dtype=sink_dt).transpose(1, 2).unsqueeze(-1).requires_grad_(True)
        pos = torch.arange(L, device=DEV).unsqueeze(0)
        pm = torch.ones(B, L, device=DEV, dtype=torch.long) if with_pad else None
        out = ka.fused_inkling2_attention(
            q, k, v, b, s, scaling=128**-0.5, position_ids=pos, padding_mask=pm, sliding_window=W, bias_reversed=rev
        )
        out.backward(torch.randn_like(out))

    # Singleton batch with >INT32_MAX unused batch stride confirms i64 stride ABI compiles zero new binaries.
    q_big = torch.randn(1, 16, 24, 128, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
    q_big = (
        q_big.as_strided((1, 24, 16, 128), (1 << 32, q_big.stride(1), q_big.stride(2), 1))
        .detach()
        .requires_grad_(True)
    )
    k_big = torch.randn(1, 16, 8, 128, device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    v_big = torch.randn(1, 16, 8, 128, device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    b_big = torch.randn(1, 24, 16, 1024, device=DEV, dtype=torch.bfloat16).requires_grad_(True)
    s_big = torch.randn(1, 16, 24, device=DEV, dtype=torch.bfloat16).transpose(1, 2).unsqueeze(-1).requires_grad_(True)
    out_big = ka.fused_inkling2_attention(
        q_big,
        k_big,
        v_big,
        b_big,
        s_big,
        scaling=128**-0.5,
        position_ids=torch.arange(16, device=DEV).unsqueeze(0),
        bias_reversed=True,
    )
    out_big.backward(torch.randn_like(out_big))

    after_counts = tuple(_compiled_count(k) for k in kernels)
    after_keys = tuple(_compiled_cache_keys(k) for k in kernels)
    log(f"  Cold-cache warmup counts={before_counts}, post-sweep counts={after_counts}")
    assert after_keys == before_keys, (
        f"Unexpected Triton recompilation after warmup: {before_counts} -> {after_counts}"
    )


def check_parity_vs_fp64_oracle() -> None:
    """Verify BF16 fwd+bwd parity across head dims, edge cases, extreme finite sinks, and partial-grad modes."""
    torch.manual_seed(11)
    cases = [
        ("D=128 packed+pad+empty sliding rev", 24, 8, 128, 3, 300, 128, 128, "mixed", True, torch.bfloat16),
        ("D=128 packed+pad+empty sliding direct", 24, 8, 128, 3, 300, 128, 128, "mixed", False, torch.bfloat16),
        (
            "D=128 packed full non-tile L=517 rev fp32_sink",
            24,
            8,
            128,
            2,
            517,
            None,
            128,
            "packed",
            True,
            torch.float32,
        ),
        ("D=128 L=1 unit seq rev", 24, 8, 128, 2, 1, 16, 16, "none", True, torch.bfloat16),
        ("D=64 packed+pad sliding rev", 8, 2, 64, 2, 195, 64, 64, "mixed", True, torch.bfloat16),
        ("D=32 packed full rev", 4, 2, 32, 2, 140, None, 32, "packed", True, torch.bfloat16),
        ("D=16 packed+pad sliding direct", 4, 2, 16, 2, 133, 32, 16, "mixed", False, torch.bfloat16),
    ]
    for label, H, KV, D, B, L, W, E, mode, rev, sink_dt in cases:
        q0 = torch.randn(B, L, H, D, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
        k0 = torch.randn(B, L, KV, D, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
        v0 = torch.randn(B, L, KV, D, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
        if rev:
            b0 = torch.randn(B, H, L, E, device=DEV, dtype=torch.bfloat16) * 0.25
        else:
            b0 = torch.randn(B, L, H, E, device=DEV, dtype=torch.bfloat16).transpose(1, 2) * 0.25
        s0 = torch.randn(B, L, H, device=DEV, dtype=sink_dt).transpose(1, 2).unsqueeze(-1)
        do = torch.randn(B, L, H, D, device=DEV, dtype=torch.bfloat16)
        pos = torch.arange(L, device=DEV).unsqueeze(0).expand(B, -1).clone()
        if mode in ("mixed", "packed") and L > 137:
            pos[0, 137:] = torch.arange(L - 137, device=DEV)
        pad = None
        if mode == "mixed":
            pad = torch.ones(B, L, device=DEV, dtype=torch.long)
            pad[0, :19] = 0
            pad[0, 70:77] = 0
            if B >= 2:
                pad[1, -43:] = 0
            if B >= 3:
                pad[2, :] = 0

        ref = _dense_fp64_oracle(q0, k0, v0, b0, s0, pos, pad, W, do, bias_reversed=rev)

        q, k, v, b, s = (t.detach().requires_grad_(True) for t in (q0, k0, v0, b0, s0))
        out = ka.fused_inkling2_attention(
            q,
            k,
            v,
            b,
            s,
            scaling=D**-0.5,
            position_ids=pos,
            padding_mask=pad,
            sliding_window=W,
            bias_reversed=rev,
        )
        out.backward(do)
        got = (out.detach(), q.grad, k.grad, v.grad, b.grad, s.grad)
        errs = {nm: _rel_err(g, rf) for nm, g, rf in zip(("O", "dQ", "dK", "dV", "dB", "dS"), got, ref, strict=True)}
        log(f"  [{label}] " + " ".join(f"{k_n}={v_n:.2e}" for k_n, v_n in errs.items()))
        for nm, err in errs.items():
            assert err < 1.5e-2, f"[{label}] {nm} relative error {err:.2e} >= 1.5e-2"

        # Elementwise zero check on fully masked row (row 2) and masked bias entries (dist > q)
        if pad is not None and B >= 3:
            assert out[2].abs().max().item() == 0.0, f"[{label}] fully masked row output non-zero"
            assert q.grad[2].abs().max().item() == 0.0, f"[{label}] fully masked row dQ non-zero"
            assert k.grad[2].abs().max().item() == 0.0, f"[{label}] fully masked row dK non-zero"
            assert v.grad[2].abs().max().item() == 0.0, f"[{label}] fully masked row dV non-zero"
            assert b.grad[2].abs().max().item() == 0.0, f"[{label}] fully masked row dB non-zero"
            assert s.grad[2].abs().max().item() == 0.0, f"[{label}] fully masked row dS non-zero"
        # Check distance E-1 (reachable for q >= E-1) vs unreached dist > q=0 on row 0
        if L > E and pad is None:
            idx_e_minus_1 = 0 if rev else (E - 1)
            # For q=0, dist=E-1 is impossible (k = -E+1 < 0) so dB[0, :, 0, idx_e_minus_1] MUST be exact 0.0
            assert b.grad[0, :, 0, idx_e_minus_1].abs().max().item() == 0.0
            # For q=E-1, dist=E-1 reaches k=0 and matches oracle elementwise
            elem_err = (
                (b.grad[0, :, E - 1, idx_e_minus_1].double() - ref[4][0, :, E - 1, idx_e_minus_1]).abs().max().item()
            )
            assert elem_err < 2e-2, f"[{label}] E-1 boundary elementwise error {elem_err:.2e}"

    # Extreme finite sink counterexamples: 3.4e38, -3.4e38 (masked & unmasked), and 2**26 bias+sink cancellation
    H, KV, D, E = 4, 2, 32, 16
    pos1 = torch.zeros((1, 1), device=DEV, dtype=torch.long)
    for case_name, b_val, s_val, pad1, exp_o, exp_dv in [
        ("fp32_sink_3.4e38", 0.0, 3.4e38, None, 0.0, 0.0),
        ("fp32_sink_-3.4e38_masked", 0.0, -3.4e38, torch.zeros((1, 1), device=DEV, dtype=torch.long), 0.0, 0.0),
        ("fp32_sink_-3.4e38_unmasked", 0.0, -3.4e38, None, 1.0, 1.0),
        ("large_equal_2p26", float(2**26), float(2**26), None, 0.5, 0.5),
    ]:
        q_e = torch.zeros((1, H, 1, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        k_e = torch.zeros((1, KV, 1, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        v_e = torch.ones((1, KV, 1, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        b_e = torch.full((1, H, 1, E), b_val, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        s_e = torch.full((1, H, 1, 1), s_val, device=DEV, dtype=torch.float32, requires_grad=True)
        do_e = torch.zeros((1, 1, H, D), device=DEV, dtype=torch.bfloat16)
        do_e[..., 0] = 1.0
        out_e = ka.fused_inkling2_attention(
            q_e, k_e, v_e, b_e, s_e, scaling=D**-0.5, position_ids=pos1, padding_mask=pad1, bias_reversed=True
        )
        out_e.backward(do_e)
        assert torch.isfinite(out_e).all(), f"{case_name} output non-finite"
        assert torch.isfinite(v_e.grad).all() and torch.isfinite(s_e.grad).all(), f"{case_name} grad non-finite"
        got_o = out_e[0, 0, 0, 0].item()
        got_dv = v_e.grad[0, 0, 0, 0].item() / (H // KV)
        assert abs(got_o - exp_o) < 1e-2, f"{case_name}: O={got_o}, expected {exp_o}"
        assert abs(got_dv - exp_dv) < 1e-2, f"{case_name}: dV/gqa={got_dv}, expected {exp_dv}"
    log("  Extreme finite sink cases (3.4e38, -3.4e38, 2**26): OK")

    # Zero-stride dO, expanded-stride sink, sink-only grad, bias-only grad, and deterministic-mode gating
    B, L, H, KV, D, E = 2, 131, 24, 8, 128, 64
    q0 = torch.randn(B, L, H, D, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
    k0 = torch.randn(B, L, KV, D, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
    v0 = torch.randn(B, L, KV, D, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
    b0 = torch.randn(B, H, L, E, device=DEV, dtype=torch.bfloat16) * 0.25
    s_exp = torch.randn(1, H, 1, 1, device=DEV, dtype=torch.bfloat16).expand(B, H, L, 1)
    pos = torch.arange(L, device=DEV).unsqueeze(0)

    q_z, k_z, v_z, b_z = (t.detach().requires_grad_(True) for t in (q0, k0, v0, b0))
    s_z = s_exp.clone().detach().requires_grad_(True)
    out_z = ka.fused_inkling2_attention(
        q_z, k_z, v_z, b_z, s_exp, scaling=D**-0.5, position_ids=pos, bias_reversed=True
    )
    out_z.sum().backward()
    ref_z = _dense_fp64_oracle(q0, k0, v0, b0, s_exp, pos, None, None, torch.ones_like(out_z), bias_reversed=True)
    for nm, g, rf in zip(("dQ", "dK", "dV", "dB"), (q_z.grad, k_z.grad, v_z.grad, b_z.grad), ref_z[1:5], strict=True):
        assert _rel_err(g, rf) < 1.5e-2, f"zero-stride dO / expanded sink {nm} mismatch"

    # Sink-only grad
    out_s = ka.fused_inkling2_attention(
        q0.detach(), k0.detach(), v0.detach(), b0.detach(), s_z, scaling=D**-0.5, position_ids=pos, bias_reversed=True
    )
    out_s.sum().backward()
    assert _rel_err(s_z.grad, ref_z[5]) < 1.5e-2

    # Bias-only grad
    b_only = b0.detach().requires_grad_(True)
    out_b = ka.fused_inkling2_attention(
        q0.detach(), k0.detach(), v0.detach(), b_only, s_exp, scaling=D**-0.5, position_ids=pos, bias_reversed=True
    )
    out_b.sum().backward()
    assert _rel_err(b_only.grad, ref_z[4]) < 1.5e-2

    # Deterministic mode refuses fused backward path
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert not ka.can_use_fused_inkling2_attention(q0, k0, v0, b0, s_exp)
        with torch.no_grad():
            assert ka.can_use_fused_inkling2_attention(q0, k0, v0, b0, s_exp)
    finally:
        torch.use_deterministic_algorithms(prev_det)
    log("  zero-stride dO, expanded sink, sink-only, bias-only, deterministic gate: OK")


def _build_tiny_mini_lora(seed: int = 0):
    torch.manual_seed(seed)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    model = model.to(device=DEV, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    # Give lora_B small deterministic non-zero init so both lora_A and lora_B carry active gradients on step 1 & step 2.
    g_init = torch.Generator(device=DEV).manual_seed(seed + 101)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, device=DEV, dtype=param.dtype, generator=g_init) * 0.02)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    model.train()
    return model


def _freeze_router_indices(model: torch.nn.Module, record_list: list[torch.Tensor], replay: bool):
    """Pin discrete MoE top-k expert indices on ``model``'s routers so BF16 tie-flips do not mask attention parity."""

    @contextlib.contextmanager
    def _ctx():
        call_idx = 0
        saved = []
        for mod in model.modules():
            if type(mod).__name__ == "Inkling2LoopTopKRouter":
                orig_fwd = mod.forward

                def _make_wrapped(m, orig):
                    def wrapped(hidden_states):
                        nonlocal call_idx
                        flat = hidden_states.float().reshape(-1, m.hidden_dim)
                        logits = torch.nn.functional.linear(flat, m.weight.float())
                        scores = m.score_fn(logits)
                        if not replay:
                            indices = torch.topk(
                                scores + m.e_score_correction_bias, m.top_k, dim=-1, sorted=False
                            ).indices
                            record_list.append(indices.detach().clone())
                        else:
                            indices = record_list[call_idx]
                            call_idx += 1
                        weights = scores.gather(1, indices)
                        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
                        return logits, weights * m.routed_scaling_factor, indices

                    return wrapped

                saved.append((mod, orig_fwd))
                mod.forward = _make_wrapped(mod, orig_fwd)
        try:
            yield
        finally:
            for mod, orig_fwd in saved:
                mod.forward = orig_fwd

    return _ctx()


def check_checkpointed_mini_lora_step() -> None:
    """Decisive 2-step checkpointed Mini LoRA test comparing every adapter grad & weight update with switch on/off."""
    gen = torch.Generator(device=DEV).manual_seed(77)
    base_model = _build_tiny_mini_lora(seed=7)
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    vocab = base_model.config.vocab_size
    batches = []
    for _ in range(2):
        ids = torch.randint(3, vocab, (2, 48), device=DEV, generator=gen)
        mask = torch.ones_like(ids)
        mask[1, :7] = 0
        labels = ids.clone()
        labels[mask == 0] = -100
        batches.append((ids, mask, labels))

    def run_two_steps(flag: str, recorded_topk: list[torch.Tensor], replay_topk: bool):
        model = _build_tiny_mini_lora(seed=7)
        model.load_state_dict(init_state, strict=True)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
        fused_calls = 0
        rev_calls = 0
        orig_fused = ka.fused_inkling2_attention

        def spy_fused(*args, **kwargs):
            nonlocal fused_calls, rev_calls
            fused_calls += 1
            if kwargs.get("bias_reversed", False):
                rev_calls += 1
            return orig_fused(*args, **kwargs)

        losses = []
        last_grads = {}
        with (
            mock.patch.dict(os.environ, {"HALO_INKLING2_FUSED_ATTN": flag}),
            mock.patch("halo.models.attention.inkling2_relative_flex.fused_inkling2_attention", side_effect=spy_fused),
            _freeze_router_indices(model, recorded_topk, replay=replay_topk),
        ):
            for ids, mask, labels in batches:
                opt.zero_grad(set_to_none=True)
                out = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
                out.loss.backward()
                last_grads = {
                    n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad
                }
                opt.step()
                losses.append(out.loss.item())
            params = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
        return losses, last_grads, params, fused_calls, rev_calls

    recorded: list[torch.Tensor] = []
    losses_off, grads_off, params_off, fused_off, rev_off = run_two_steps("0", recorded, replay_topk=False)
    losses_on, grads_on, params_on, fused_on, rev_on = run_two_steps("1", recorded, replay_topk=True)

    assert fused_on > 0 and rev_on > 0, f"expected fused reversed path to run, got fused={fused_on}, rev={rev_on}"
    assert fused_off == 0 and rev_off == 0, f"expected kill-switch to bypass fused path, got {fused_off}"
    assert grads_on.keys() == grads_off.keys()
    rpb_lora_keys = [k for k in grads_on if "relative_position_bias" in k]
    assert len(rpb_lora_keys) > 0, "premise: LoRA targets relative_position_bias.linear"
    for k in rpb_lora_keys:
        assert torch.isfinite(grads_on[k]).all(), f"{k} grad non-finite"
        assert grads_on[k].abs().max().item() > 0, f"{k} received zero gradient!"

    worst_g_name, worst_g = "", 0.0
    worst_p_name, worst_p = "", 0.0
    for k in grads_on:
        assert torch.isfinite(grads_on[k]).all() and torch.isfinite(grads_off[k]).all(), f"{k} grad non-finite"
        assert torch.isfinite(params_on[k]).all() and torch.isfinite(params_off[k]).all(), f"{k} param non-finite"
        g_err = ((grads_on[k] - grads_off[k]).norm() / grads_off[k].norm().clamp(min=1e-6)).item()
        p_err = ((params_on[k] - params_off[k]).norm() / params_off[k].norm().clamp(min=1e-6)).item()
        if g_err > worst_g:
            worst_g, worst_g_name = g_err, k
        if p_err > worst_p:
            worst_p, worst_p_name = p_err, k

    max_loss_diff = max(abs(a - b) for a, b in zip(losses_on, losses_off, strict=True))
    log(
        f"  Mini LoRA 2-step ckpt: fused_calls={fused_on} (rev={rev_on}), "
        f"losses_on={[round(x, 5) for x in losses_on]} vs off={[round(x, 5) for x in losses_off]} "
        f"(max|d|={max_loss_diff:.2e}), worst_grad_rel={worst_g:.2e} ({worst_g_name}), "
        f"worst_param_rel={worst_p:.2e} ({worst_p_name})"
    )
    assert max_loss_diff < 5e-3, f"loss diverged by {max_loss_diff:.2e}"
    assert worst_g < 5e-2, f"LoRA grad diverged: {worst_g:.2e} on {worst_g_name}"
    assert worst_p < 5e-2, f"LoRA post-step param diverged: {worst_p:.2e} on {worst_p_name}"


def check_full_ft_trainable_proj() -> None:
    """Verify full-FT (trainable ``relative_position_bias.proj``) runs the fused path and matches Flex gradients."""
    torch.manual_seed(13)
    m0 = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(m0)
    m0.config._attn_implementation = INKLING2_RELATIVE_FLEX
    m0 = m0.to(device=DEV, dtype=torch.bfloat16)
    init_sd = {k: v.detach().clone() for k, v in m0.state_dict().items()}
    ids = torch.randint(3, m0.config.vocab_size, (2, 40), device=DEV)

    def run(flag: str, recorded_topk: list[torch.Tensor], replay_topk: bool):
        m = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(device=DEV, dtype=torch.bfloat16)
        m.config._attn_implementation = INKLING2_RELATIVE_FLEX
        m.load_state_dict(init_sd, strict=True)
        m.zero_grad(set_to_none=True)
        calls = 0
        orig = ka.fused_inkling2_attention

        def spy(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        with (
            mock.patch.dict(os.environ, {"HALO_INKLING2_FUSED_ATTN": flag}),
            mock.patch("halo.models.attention.inkling2_relative_flex.fused_inkling2_attention", side_effect=spy),
            _freeze_router_indices(m, recorded_topk, replay=replay_topk),
        ):
            logits = m(input_ids=ids, use_cache=False).logits
            logits.float().square().mean().backward()
        return (
            {
                n: p.grad.detach().float().clone()
                for n, p in m.named_parameters()
                if "relative_position_bias.proj" in n
            },
            calls,
        )

    recorded: list[torch.Tensor] = []
    g_off, calls_off = run("0", recorded, replay_topk=False)
    g_on, calls_on = run("1", recorded, replay_topk=True)
    assert calls_on > 0 and calls_off == 0, f"expected fused calls >0 vs 0, got {calls_on} vs {calls_off}"
    assert len(g_on) > 0
    for k in g_on:
        assert torch.isfinite(g_on[k]).all() and torch.isfinite(g_off[k]).all()
    worst = max(((g_on[k] - g_off[k]).norm() / g_off[k].norm().clamp(min=1e-6)).item() for k in g_on)
    log(
        f"  Full-FT trainable proj: fused_calls={calls_on}, worst rel grad gap={worst:.2e} across {len(g_on)} proj params"
    )
    assert worst < 5e-2, f"trainable proj grad diverged: {worst:.2e}"


def check_b200_speed_and_memory() -> None:
    """Verify fused attention uses less peak memory (all GPUs) and runs faster on SM100+ for Mini shapes."""
    H, KV, D, D_REL, E = 24, 8, 128, 16, 1024
    is_sm100 = torch.cuda.get_device_capability()[0] >= 10

    class _DummyMod:
        pass

    def measure(fn, iters=6):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3, (torch.cuda.max_memory_allocated() - base) / (1024**2)

    for label, B, L, W in [
        ("1024x16 sliding", 16, 1024, 1024),
        ("8192x1 sliding", 1, 8192, 1024),
        ("8192x1 full", 1, 8192, None),
    ]:
        q0 = torch.randn(B, L, H, D, device=DEV, dtype=torch.bfloat16)
        k0 = torch.randn(B, L, KV, D, device=DEV, dtype=torch.bfloat16)
        v0 = torch.randn(B, L, KV, D, device=DEV, dtype=torch.bfloat16)
        r0 = torch.randn(B, L, H, D_REL, device=DEV, dtype=torch.bfloat16) * 0.25
        proj = torch.randn(D_REL, E, device=DEV, dtype=torch.bfloat16) * 0.25
        s0 = torch.randn(B, L, H, device=DEV, dtype=torch.bfloat16)
        do = torch.randn(B, L, H, D, device=DEV, dtype=torch.bfloat16)
        pos = torch.arange(L, device=DEV).unsqueeze(0)

        def run_flex():
            with mock.patch.dict(os.environ, {"HALO_INKLING2_FUSED_ATTN": "0"}):
                with torch.no_grad():
                    pb0 = (r0 @ proj).transpose(1, 2)
                    out0, _ = inkling2_relative_flex_attention(
                        _DummyMod(),
                        q0.transpose(1, 2),
                        k0.transpose(1, 2),
                        v0.transpose(1, 2),
                        None,
                        scaling=D**-0.5,
                        sliding_window=W,
                        position_bias=pb0,
                        sinks=s0.transpose(1, 2).unsqueeze(-1),
                        position_ids=pos,
                    )
                    del pb0, out0
                q, k, v, r, s = (t.detach().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
                pb = (r @ proj).transpose(1, 2)
                out, _ = inkling2_relative_flex_attention(
                    _DummyMod(),
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    None,
                    scaling=D**-0.5,
                    sliding_window=W,
                    position_bias=pb,
                    sinks=s.transpose(1, 2).unsqueeze(-1),
                    position_ids=pos,
                )
                out.backward(do)

        def run_fused():
            with mock.patch.dict(os.environ, {"HALO_INKLING2_FUSED_ATTN": "1"}):
                with torch.no_grad():
                    pb0 = ka.ReversedCompactBias(r0.transpose(1, 2).contiguous() @ proj.flip(-1))
                    out0, _ = inkling2_relative_flex_attention(
                        _DummyMod(),
                        q0.transpose(1, 2),
                        k0.transpose(1, 2),
                        v0.transpose(1, 2),
                        None,
                        scaling=D**-0.5,
                        sliding_window=W,
                        position_bias=pb0,
                        sinks=s0.transpose(1, 2).unsqueeze(-1),
                        position_ids=pos,
                    )
                    del pb0, out0
                q, k, v, r, s = (t.detach().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
                pb = ka.ReversedCompactBias(r.transpose(1, 2).contiguous() @ proj.flip(-1))
                out, _ = inkling2_relative_flex_attention(
                    _DummyMod(),
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    None,
                    scaling=D**-0.5,
                    sliding_window=W,
                    position_bias=pb,
                    sinks=s.transpose(1, 2).unsqueeze(-1),
                    position_ids=pos,
                )
                out.backward(do)

        flex_ms, flex_mb = measure(run_flex, iters=5)
        fused_ms, fused_mb = measure(run_fused, iters=6)
        log(
            f"  [{label}] ckpt(2f+b): Flex {flex_ms:.2f} ms (+{flex_mb:.0f} MiB) -> "
            f"Fused {fused_ms:.2f} ms (+{fused_mb:.0f} MiB) [{flex_ms / fused_ms:.2f}x]"
        )
        assert fused_mb < flex_mb, (
            f"[{label}] fused peak mem ({fused_mb:.0f} MiB) not lower than flex ({flex_mb:.0f} MiB)"
        )
        if is_sm100:
            assert fused_ms < flex_ms, f"[{label}] fused ({fused_ms:.2f} ms) not faster than flex ({flex_ms:.2f} ms)"


@gpu_test_main(exact_world_size=1, prefix="inkling2_attention", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "warmup_jit_stability", check_warmup_jit_stability)
    record_check(checks, "parity_vs_fp64_oracle", check_parity_vs_fp64_oracle)
    record_check(checks, "checkpointed_mini_lora_step", check_checkpointed_mini_lora_step)
    record_check(checks, "full_ft_trainable_proj", check_full_ft_trainable_proj)
    record_check(checks, "b200_speed_and_memory", check_b200_speed_and_memory)
    return {"checks": checks}


if __name__ == "__main__":
    run()
