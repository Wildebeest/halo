#!/usr/bin/env python
"""CUDA/Triton verification for Inkling 2's streaming attention residual kernel: parity across Q in {1, 3, 4},
K_prev in {0, 1, 8}, bf16/fp16/fp32/fp64 states, strided Mini slices, independent requires_grad, CUDA autocast
fallback, load-time warm-up JIT stability, Mini looped-model parity across checkpointing modes, and Small 8k peak
memory & latency."""

from __future__ import annotations

import copy
import time
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

import halo.models.families.inkling2 as inkling2_family
from halo.env import env_pinned
from halo.kernels.attention_residual import (
    _attn_res_bwd_dots_kernel,
    _attn_res_bwd_dx_kernel,
    _attn_res_bwd_prep_kernel,
    _attn_res_mix_fwd_kernel,
    _attn_res_stats_fwd_kernel,
    fused_attention_residual,
)
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _warm_inkling2_attention_residual,
    apply_inkling2_patches,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"


def _reference_residual(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden = stacked.shape[-1]
    q = queries.float().view(-1, hidden)
    weights = (stacked @ q.T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def check_parity(num_queries: int, k_prev: int, block_dtype: torch.dtype, partial_dtype: torch.dtype, train_q: bool):
    gen = torch.Generator(device=DEV).manual_seed(100 + num_queries * 10 + k_prev)
    bsz, seq, hidden = 2, 131, 2304
    b_base = torch.randn(bsz, seq, k_prev, hidden, device=DEV, dtype=block_dtype, generator=gen)
    p_base = torch.randn(bsz, seq, hidden, device=DEV, dtype=partial_dtype, generator=gen)
    q_base = torch.randn(num_queries, hidden, device=DEV, dtype=torch.float32, generator=gen)
    probe = torch.randn(bsz, seq, num_queries, hidden, device=DEV, dtype=torch.float32, generator=gen)

    b_ref = b_base.clone().requires_grad_(True)
    p_ref = p_base.clone().requires_grad_(True)
    q_ref = q_base.clone().requires_grad_(train_q)
    out_ref = _reference_residual(b_ref, p_ref, q_ref)
    (out_ref * probe).sum().backward()

    b_got = b_base.clone().requires_grad_(True)
    p_got = p_base.clone().requires_grad_(True)
    q_got = q_base.clone().requires_grad_(train_q)
    out_got = fused_attention_residual(b_got, p_got, q_got)
    (out_got * probe).sum().backward()

    torch.testing.assert_close(out_got, out_ref, rtol=1e-4, atol=1e-4)
    b_tol = 1e-4 if block_dtype in (torch.float32, torch.float64) else 2e-2
    p_tol = 1e-4 if partial_dtype in (torch.float32, torch.float64) else 2e-2
    torch.testing.assert_close(b_got.grad, b_ref.grad, rtol=b_tol, atol=b_tol)
    torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=p_tol, atol=p_tol)
    if train_q:
        torch.testing.assert_close(q_got.grad, q_ref.grad, rtol=1e-3, atol=1e-3)
    else:
        assert q_got.grad is None


def check_strided_autocast_and_independent_grads():
    gen = torch.Generator(device=DEV).manual_seed(55)
    # 1. Strided Mini slice + noncontiguous grad_out + independent requires_grad combos.
    full_b = torch.randn(2, 64, 5, 512, device=DEV, dtype=torch.bfloat16, generator=gen)
    for req_b, req_p, req_q in ((True, False, False), (False, True, False), (False, False, True)):
        b_full = full_b.clone().requires_grad_(req_b)
        b_slice = b_full[:, :, 2:, :]
        p = torch.randn(2, 64, 512, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=req_p)
        q = torch.randn(4, 512, device=DEV, dtype=torch.float32, generator=gen, requires_grad=req_q)
        probe = torch.randn(64, 2, 4, 512, device=DEV, generator=gen).transpose(0, 1)
        out = fused_attention_residual(b_slice, p, q)
        (out * probe).sum().backward()
        assert (b_full.grad is not None) is req_b
        assert (p.grad is not None) is req_p
        assert (q.grad is not None) is req_q

    # 2. CUDA autocast parity: switch on == switch off (falls back to eager under active autocast).
    cfg = SimpleNamespace(hidden_size=256, _attn_implementation="eager")
    mod = Inkling2BlockAttentionResidual(cfg, num_queries=3).to(DEV)
    torch.nn.init.normal_(mod.query, std=0.5, generator=gen)
    b = torch.randn(1, 32, 2, 256, device=DEV, dtype=torch.bfloat16, generator=gen)
    p = torch.randn(1, 32, 256, device=DEV, dtype=torch.float32, generator=gen)
    for amp_dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            with env_pinned("HALO_ATTN_RESIDUAL_KERNEL", "0"):
                ref_out = torch.stack(_block_attention_residual_forward(mod, b, p))
            with env_pinned("HALO_ATTN_RESIDUAL_KERNEL", "1"):
                got_out = torch.stack(_block_attention_residual_forward(mod, b, p))
        assert got_out.dtype == ref_out.dtype
        torch.testing.assert_close(got_out, ref_out, rtol=0, atol=0)

    # Lazy-negative contiguous FP32 query and grad_out views must resolve sign before Triton reads storage.
    b_neg = torch.randn(2, 17, 3, 256, device=DEV, dtype=torch.bfloat16, generator=gen)
    p_neg = torch.randn(2, 17, 256, device=DEV, dtype=torch.float32, generator=gen)
    q_pos = torch.randn(4, 256, device=DEV, dtype=torch.float32, generator=gen)
    g_pos = torch.randn(2, 17, 4, 256, device=DEV, dtype=torch.float32, generator=gen)
    q_neg_view = torch.ops.aten._neg_view(q_pos)
    g_neg_view = torch.ops.aten._neg_view(g_pos)
    assert q_neg_view.is_neg() and g_neg_view.is_neg()
    b1, p1 = b_neg.clone().requires_grad_(True), p_neg.clone().requires_grad_(True)
    b0, p0 = b_neg.clone().requires_grad_(True), p_neg.clone().requires_grad_(True)
    o1 = fused_attention_residual(b1, p1, q_neg_view)
    o1.backward(g_neg_view)
    o0 = _reference_residual(b0, p0, -q_pos)
    o0.backward(-g_pos)
    torch.testing.assert_close(o1, o0, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(b1.grad.float(), b0.grad.float(), rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(p1.grad, p0.grad, rtol=1e-4, atol=1e-4)


def check_mini_loop_and_warmup_jit_stability():
    apply_inkling2_patches()
    torch.manual_seed(0)
    model_fp32 = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, dtype=torch.float32)
    excite_messages(model_fp32)
    model_fp32.config._attn_implementation = "eager"

    ids = torch.randint(
        3, model_fp32.config.vocab_size, (2, 24), device=DEV, generator=torch.Generator(DEV).manual_seed(4)
    )
    probe = torch.randn(2, 24, model_fp32.config.vocab_size, device=DEV, generator=torch.Generator(DEV).manual_seed(5))

    # 1. Exact FP32 end-to-end looped-model parity across checkpointing modes (avoids BF16 MoE top-k tie flips).
    for ckpt_mode in ("off", "reentrant", "non_reentrant"):
        m_on = copy.deepcopy(model_fp32).train()
        m_off = copy.deepcopy(model_fp32).train()
        if ckpt_mode != "off":
            kwargs = {"use_reentrant": ckpt_mode == "reentrant"}
            m_on.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
            m_off.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

        with env_pinned("HALO_ATTN_RESIDUAL_KERNEL", "0"):
            out_off = m_off(input_ids=ids, use_cache=False).logits
            (out_off.float() * probe).sum().backward()
        with env_pinned("HALO_ATTN_RESIDUAL_KERNEL", "1"):
            out_on = m_on(input_ids=ids, use_cache=False).logits
            (out_on.float() * probe).sum().backward()

        torch.testing.assert_close(out_on, out_off, rtol=1e-4, atol=1e-4)
        for (n1, p1), (_, p2) in zip(m_on.named_parameters(), m_off.named_parameters(), strict=True):
            assert (p1.grad is None) == (p2.grad is None), n1
            if p1.grad is not None:
                gap = ((p1.grad - p2.grad).abs().max() / p2.grad.abs().max().clamp(min=1e-4)).item()
                assert gap < 1e-3, f"fp32 {ckpt_mode} {n1} grad gap {gap:.3e}"

    # 2. BF16 warm-up (under no_grad) + Triton device_caches stability + per-call residual parity across checkpointing.
    model_bf16 = copy.deepcopy(model_fp32).to(dtype=torch.bfloat16)
    kernels = (
        _attn_res_stats_fwd_kernel,
        _attn_res_mix_fwd_kernel,
        _attn_res_bwd_dots_kernel,
        _attn_res_bwd_prep_kernel,
        _attn_res_bwd_dx_kernel,
    )
    for k in kernels:
        k.device_caches.clear()
    with torch.no_grad():
        _warm_inkling2_attention_residual(model_bf16)
    dev_idx = torch.cuda.current_device()
    cache_before = tuple(set(k.device_caches[dev_idx][0].keys()) for k in kernels)
    assert all(len(s) > 0 for s in cache_before), f"warmup compiled zero binaries: {[len(s) for s in cache_before]}"

    per_call_max_gap = 0.0
    fused_calls = 0
    orig_fused = inkling2_family.fused_attention_residual

    def _counting_fused(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return orig_fused(*args, **kwargs)

    bf16_ref_out = None
    bf16_ref_grads: dict[str, torch.Tensor | None] = {}
    for ckpt_mode in ("off", "reentrant", "non_reentrant"):
        m_bf16 = copy.deepcopy(model_bf16).train()
        if ckpt_mode != "off":
            m_bf16.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": ckpt_mode == "reentrant"}
            )

        handles = []
        seen_kinds: set[str] = set()
        if ckpt_mode == "off":

            def _verify_residual_hook(mod, args, output):
                nonlocal per_call_max_gap
                seen_kinds.add(mod.__class__.__name__)
                with torch.no_grad(), env_pinned("HALO_ATTN_RESIDUAL_KERNEL", "0"):
                    ref = mod.forward(*args)
                got_t = torch.stack(output) if isinstance(output, tuple) else output
                ref_t = torch.stack(ref) if isinstance(ref, tuple) else ref
                per_call_max_gap = max(per_call_max_gap, (got_t - ref_t).abs().max().item())
                torch.testing.assert_close(got_t, ref_t, rtol=1e-4, atol=1e-4)

            for mod in m_bf16.modules():
                if mod.__class__.__name__.endswith(("BlockAttentionResidual", "MessageAttentionResidual")):
                    handles.append(mod.register_forward_hook(_verify_residual_hook))

        try:
            with (
                env_pinned("HALO_ATTN_RESIDUAL_KERNEL", "1"),
                mock.patch.object(inkling2_family, "fused_attention_residual", side_effect=_counting_fused),
            ):
                calls_before = fused_calls
                out_bf16 = m_bf16(input_ids=ids, use_cache=False).logits
                (out_bf16.float() * probe).sum().backward()
                assert fused_calls > calls_before, f"bf16 {ckpt_mode} bypassed fused_attention_residual"
        finally:
            for h in handles:
                h.remove()

        assert torch.isfinite(out_bf16).all()
        if ckpt_mode == "off":
            assert any(k.endswith("BlockAttentionResidual") for k in seen_kinds), seen_kinds
            assert any(k.endswith("MessageAttentionResidual") for k in seen_kinds), seen_kinds
            bf16_ref_out = out_bf16.detach().clone()
            bf16_ref_grads = {}
            for n, p in m_bf16.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"bf16 off {n} non-finite grad"
                    bf16_ref_grads[n] = p.grad.detach().clone()
                else:
                    bf16_ref_grads[n] = None
        else:
            torch.testing.assert_close(out_bf16, bf16_ref_out, rtol=1e-4, atol=1e-4)
            grad_tol = 5e-3 if ckpt_mode == "non_reentrant" else 5e-2
            for n, p in m_bf16.named_parameters():
                ref_g = bf16_ref_grads[n]
                assert (p.grad is None) == (ref_g is None), f"bf16 {ckpt_mode} {n} grad presence mismatch"
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"bf16 {ckpt_mode} {n} non-finite grad"
                    gap = (
                        (p.grad.float() - ref_g.float()).abs().max() / ref_g.float().abs().max().clamp(min=1e-4)
                    ).item()
                    assert gap < grad_tol, f"bf16 {ckpt_mode} {n} grad gap {gap:.3e} >= {grad_tol}"

    cache_after = tuple(set(k.device_caches[dev_idx][0].keys()) for k in kernels)
    assert cache_after == cache_before, (
        f"JIT cache grew after warmup: {[len(s) for s in cache_before]} -> {[len(s) for s in cache_after]}"
    )
    counts = tuple(len(s) for s in cache_after)
    log(
        f"  mini loop fp32 parity + bf16 per-call max gap {per_call_max_gap:.2e} "
        f"({fused_calls} fused calls, JIT binaries stable {counts})"
    )


def check_small_shape_speed_and_peak_memory():
    """Inkling-2-Small's worst-case call: H=4608, 8 finished blocks + 1 partial, Q=3, T=8192."""
    hidden, blocks, tokens, num_queries = 4608, 8, 8192, 3
    cfg = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(cfg, num_queries=num_queries).to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(7)
    torch.nn.init.normal_(module.query, std=1.0, generator=gen)
    module.query.requires_grad_(False)

    b = torch.randn(1, tokens, blocks, hidden, device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_()
    p = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32, generator=gen).requires_grad_()
    probe = torch.randn(num_queries, 1, tokens, hidden, device=DEV, dtype=torch.float32, generator=gen)

    def _run(fn):
        b.grad = p.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        out = fn()
        (out * probe).sum().backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        peak_gib = (torch.cuda.max_memory_allocated() - base) / 2**30
        return out.detach(), b.grad.float().clone(), p.grad.clone(), ms, peak_gib

    def upstream_fn():
        return torch.stack(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD(module, b, p))

    def patched_fn():
        return torch.stack(_block_attention_residual_forward(module, b, p))

    _run(upstream_fn)
    _run(patched_fn)
    up = _run(upstream_fn)
    fu = _run(patched_fn)
    log(
        f"  Small 8k Q=3 K=9 fwd+bwd: upstream {up[3]:.1f} ms / {up[4]:.2f} GiB peak, "
        f"fused {fu[3]:.1f} ms / {fu[4]:.2f} GiB peak"
    )
    torch.testing.assert_close(fu[0], up[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(fu[1], up[1], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(fu[2], up[2], rtol=1e-4, atol=1e-4)
    assert fu[4] < up[4] * 0.35, f"fused peak {fu[4]:.2f} GiB is not <35% of upstream {up[4]:.2f} GiB"


@gpu_test_main(exact_world_size=1, prefix="attention_residual", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    checks: dict[str, bool] = {}
    record_check(checks, "q1_k0_bf16_bf16_frozen", lambda: check_parity(1, 0, torch.bfloat16, torch.bfloat16, False))
    record_check(checks, "q3_k8_bf16_fp32_frozen", lambda: check_parity(3, 8, torch.bfloat16, torch.float32, False))
    record_check(checks, "q4_k8_bf16_fp32_train_q", lambda: check_parity(4, 8, torch.bfloat16, torch.float32, True))
    record_check(
        checks, "q4_k15_bf16_fp32_last_fused", lambda: check_parity(4, 15, torch.bfloat16, torch.float32, True)
    )
    record_check(
        checks, "q4_k16_bf16_fp32_cap_plus_1", lambda: check_parity(4, 16, torch.bfloat16, torch.float32, True)
    )
    record_check(checks, "q3_k1_fp16_fp64_train_q", lambda: check_parity(3, 1, torch.float16, torch.float64, True))
    record_check(checks, "strided_autocast_and_independent_grads", check_strided_autocast_and_independent_grads)
    record_check(checks, "mini_loop_and_warmup_jit_stability", check_mini_loop_and_warmup_jit_stability)
    record_check(checks, "small_shape_speed_and_peak_memory", check_small_shape_speed_and_peak_memory)
    return {"checks": checks}


if __name__ == "__main__":
    run()
