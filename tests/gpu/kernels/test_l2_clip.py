#!/usr/bin/env python
"""CUDA/Triton verification for Inkling 2's fused ``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip``,
``UnweightedRMSNorm``, and ``GatedOutputProjection``: exact boundary/zero-norm derivatives, intermediate BF16 cast in
``LogScaledL2Clip``, frozen & trainable scale, Small & Loop patched modules, PEFT on ``o_proj.linear``, warm-up JIT
stability, and 8k speed benchmark."""

from __future__ import annotations

import copy
import time
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as m_small
import transformers.models.inkling2_loop.modeling_inkling2_loop as m_loop
from peft import LoraConfig, get_peft_model

import halo.kernels.l2_clip as lc
from halo.env import env_pinned
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"


def check_l2_clip_variants_and_boundaries():
    apply_inkling2_patches()
    cfg = SimpleNamespace(log_scaling_alpha=0.15, log_scaling_n_floor=16.0)
    gen = torch.Generator(device=DEV).manual_seed(41)

    for mod, prefix in ((m_small, "Inkling2"), (m_loop, "Inkling2Loop")):
        for dtype in (torch.float32, torch.bfloat16):
            for dim in (16, 24, 32, 64, 128, 320):  # covers all fast multi-row, generic single-pass, and tiled
                x_base = torch.randn(2, 24, 4, dim, device=DEV, dtype=dtype, generator=gen) * 2.0
                # Include exact zero vector and vectors on both sides + equality of threshold=5.0.
                x_base[0, 0, 0].zero_()
                x_base[0, 1, 0].fill_(0.0)
                x_base[0, 1, 0, 0] = 5.0 - 1e-6  # exact raw == 1.0 boundary
                x_base[0, 2, 0, 0] = 1e-9  # tiny norm
                probe = torch.randn_like(x_base)
                pos_bcast = torch.arange(24, device=DEV).unsqueeze(0)
                pos_packed = torch.cat([torch.arange(10, device=DEV), torch.arange(14, device=DEV)]).unsqueeze(0)
                pos_2row = torch.stack([pos_bcast[0], pos_packed[0]], dim=0)

                # 1. Plain L2Clip
                clip = getattr(mod, f"{prefix}L2Clip")(5.0).to(DEV)
                x1, x0 = x_base.clone().requires_grad_(True), x_base.clone().requires_grad_(True)
                with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
                    y1 = clip(x1)
                    (y1.float() * probe.float()).sum().backward()
                with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
                    y0 = clip(x0)
                    (y0.float() * probe.float()).sum().backward()
                tol = 1e-4 if dtype == torch.float32 else 2e-2
                assert torch.isfinite(y1).all() and torch.isfinite(x1.grad).all()
                torch.testing.assert_close(y1.float(), y0.float(), rtol=tol, atol=tol)
                torch.testing.assert_close(x1.grad.float(), x0.grad.float(), rtol=tol, atol=tol)

                # 2. ScaledL2Clip & LogScaledL2Clip (frozen + trainable scale)
                for train_scale in (False, True):
                    sclip = getattr(mod, f"{prefix}ScaledL2Clip")(4, dim, 5.0).to(DEV, dtype=dtype)
                    with torch.no_grad():
                        sclip.scale.normal_(mean=1.0, std=0.3, generator=gen)
                    sclip.scale.requires_grad_(train_scale)
                    sclip_off = copy.deepcopy(sclip)
                    x1, x0 = x_base.clone().requires_grad_(True), x_base.clone().requires_grad_(True)
                    with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
                        y1 = sclip(x1)
                        (y1.float() * probe.float()).sum().backward()
                    with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
                        y0 = sclip_off(x0)
                        (y0.float() * probe.float()).sum().backward()
                    torch.testing.assert_close(y1.float(), y0.float(), rtol=tol, atol=tol)
                    torch.testing.assert_close(x1.grad.float(), x0.grad.float(), rtol=tol, atol=tol)
                    if train_scale:
                        torch.testing.assert_close(
                            sclip.scale.grad.float(), sclip_off.scale.grad.float(), rtol=tol, atol=tol
                        )
                    else:
                        assert sclip.scale.grad is None

                    for pos in (pos_bcast, pos_2row):
                        lclip = getattr(mod, f"{prefix}LogScaledL2Clip")(cfg, 4, dim, 5.0).to(DEV, dtype=dtype)
                        with torch.no_grad():
                            lclip.scale.normal_(mean=1.0, std=0.3, generator=gen)
                        lclip.scale.requires_grad_(train_scale)
                        lclip_off = copy.deepcopy(lclip)
                        x1, x0 = x_base.clone().requires_grad_(True), x_base.clone().requires_grad_(True)
                        with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
                            y1 = lclip(x1, pos)
                            (y1.float() * probe.float()).sum().backward()
                        with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
                            y0 = lclip_off(x0, pos)
                            (y0.float() * probe.float()).sum().backward()
                        torch.testing.assert_close(y1.float(), y0.float(), rtol=tol, atol=tol)
                        torch.testing.assert_close(x1.grad.float(), x0.grad.float(), rtol=tol, atol=tol)
                        if train_scale:
                            torch.testing.assert_close(
                                lclip.scale.grad.float(), lclip_off.scale.grad.float(), rtol=tol, atol=tol
                            )

    # Unclipped row with huge finite FP32 dy must not produce inf * 0 -> NaN, and NaN input must propagate.
    with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
        for edge_dim in (16, 24):
            x_huge = torch.ones((2, edge_dim), device=DEV, dtype=torch.float32, requires_grad=True)
            y_huge = lc.fused_l2_clip(x_huge, threshold=10.0)
            y_huge.backward(torch.full_like(y_huge, float(2**125)))
            assert torch.isfinite(x_huge.grad).all(), f"unclipped huge dy produced NaN for D={edge_dim}"
            torch.testing.assert_close(x_huge.grad, torch.full_like(x_huge, float(2**125)))

            x_nan = torch.ones((2, edge_dim), device=DEV, dtype=torch.float32)
            x_nan[0, 0] = float("nan")
            y_nan = lc.fused_l2_clip(x_nan, threshold=10.0)
            assert torch.isnan(y_nan[0]).all() and torch.isfinite(y_nan[1]).all()


def check_unweighted_rms_norm_and_gated_output_peft():
    apply_inkling2_patches()
    gen = torch.Generator(device=DEV).manual_seed(51)

    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        for dim in (16, 32, 64, 128, 576):
            norm = m_loop.Inkling2LoopUnweightedRMSNorm(eps=1e-6).to(DEV)
            x = torch.randn(2, 33, 4, dim, device=DEV, dtype=dtype, generator=gen)
            probe = torch.randn_like(x)
            x1, x0 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
            with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
                y1 = norm(x1)
                (y1.float() * probe.float()).sum().backward()
            with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
                y0 = norm(x0)
                (y0.float() * probe.float()).sum().backward()
            torch.testing.assert_close(y1.float(), y0.float(), rtol=tol, atol=tol)
            torch.testing.assert_close(x1.grad.float(), x0.grad.float(), rtol=tol, atol=tol)

    # GatedOutputProjection with nonzero PEFT LoRA adapter on `o_proj.linear` (matching reference LoRA regex).
    base_o = m_loop.Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=256), 4, 64).to(
        DEV, dtype=torch.bfloat16
    )
    lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["linear"], bias="none")
    peft_on = get_peft_model(copy.deepcopy(base_o), lora_cfg).to(DEV)
    with torch.no_grad():
        for name, p in peft_on.named_parameters():
            if "lora_" in name:
                p.normal_(std=0.1, generator=gen)
    peft_off = copy.deepcopy(peft_on)

    a = torch.randn(2, 33, 256, device=DEV, dtype=torch.bfloat16, generator=gen)
    h = torch.randn(2, 33, 256, device=DEV, dtype=torch.bfloat16, generator=gen)
    probe = torch.randn_like(a)

    calls = 0
    orig_apply = lc._FusedSigmoidMul.apply

    def _count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_apply(*args, **kwargs)

    a1, h1 = a.clone().requires_grad_(True), h.clone().requires_grad_(True)
    with (
        env_pinned("HALO_L2_CLIP_KERNEL", "1"),
        mock.patch.object(lc._FusedSigmoidMul, "apply", side_effect=_count),
    ):
        y1 = peft_on(a1, h1)
        (y1.float() * probe.float()).sum().backward()
    assert calls == 1

    a0, h0 = a.clone().requires_grad_(True), h.clone().requires_grad_(True)
    with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
        y0 = peft_off(a0, h0)
        (y0.float() * probe.float()).sum().backward()

    torch.testing.assert_close(y1.float(), y0.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(a1.grad.float(), a0.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(h1.grad.float(), h0.grad.float(), rtol=2e-2, atol=2e-2)
    lora_checked = 0
    for (n, p1), (_, p0) in zip(peft_on.named_parameters(), peft_off.named_parameters(), strict=True):
        if "lora_" in n:
            assert p1.grad is not None and p1.grad.abs().max().item() > 0.0
            gap = (
                (p1.grad.float() - p0.grad.float()).abs().max() / p0.grad.float().abs().max().clamp(min=1e-4)
            ).item()
            assert gap < 2e-2, f"PEFT {n} grad gap {gap:.3e}"
            lora_checked += 1
    assert lora_checked == 2


def check_warmup_and_speed():
    apply_inkling2_patches()
    kernels = (
        lc._unweighted_rms_norm_fast_fwd_kernel,
        lc._unweighted_rms_norm_fast_bwd_kernel,
        lc._unweighted_rms_norm_fwd_kernel,
        lc._unweighted_rms_norm_bwd_kernel,
        lc._l2_clip_fast_fwd_kernel,
        lc._l2_clip_fast_bwd_kernel,
        lc._l2_clip_fwd_kernel,
        lc._l2_clip_bwd_kernel,
        lc._sigmoid_mul_fwd_kernel,
        lc._sigmoid_mul_bwd_kernel,
    )
    for k in kernels:
        k.device_caches.clear()
    with torch.inference_mode():
        lc.warm_l2_clip_kernels(
            device=torch.device(DEV),
            dtypes=(torch.bfloat16,),
            scale_dtypes=(torch.bfloat16,),
            fast_dims=(16, 128),
        )
    before = tuple(set(k.device_caches[torch.cuda.current_device()][0].keys()) for k in kernels)
    assert all(len(s) > 0 for s in before), f"warmup compiled zero binaries: {[len(s) for s in before]}"

    gen = torch.Generator(device=DEV).manual_seed(61)
    cfg = SimpleNamespace(log_scaling_alpha=0.1, log_scaling_n_floor=256.0)
    lclip = m_loop.Inkling2LoopLogScaledL2Clip(cfg, 16, 128, 10.0).to(DEV, dtype=torch.bfloat16)
    lclip.scale.requires_grad_(False)
    x = torch.randn(1, 8192, 16, 128, device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(True)
    pos = torch.arange(8192, device=DEV).unsqueeze(0)
    probe = torch.randn_like(x)

    # Exercise D=16 multi-row, scale-only backward (frozen x), +1 offset slice, and 1<<32 singleton stride.
    with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
        rpb = m_loop.Inkling2LoopLogScaledL2Clip(cfg, 24, 16, 10.0).to(DEV, dtype=torch.bfloat16)
        rpb.scale.requires_grad_(True)
        x_rpb_frozen = torch.randn(2, 65, 24, 16, device=DEV, dtype=torch.bfloat16, generator=gen)
        pos_rpb = torch.arange(65, device=DEV).unsqueeze(0)
        y_rpb = rpb(x_rpb_frozen, pos_rpb)
        y_rpb.float().sum().backward()
        assert rpb.scale.grad is not None and torch.isfinite(rpb.scale.grad).all()
        with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
            rpb_ref = copy.deepcopy(rpb)
            rpb_ref.scale.grad = None
            rpb_ref(x_rpb_frozen, pos_rpb).float().sum().backward()
        torch.testing.assert_close(rpb.scale.grad.float(), rpb_ref.scale.grad.float(), rtol=2e-2, atol=2e-2)

        # True contiguous +1-offset misaligned slice and 1<<32 singleton stride must not grow the JIT cache.
        storage = torch.randn(4 * 16 + 1, device=DEV, dtype=torch.bfloat16, generator=gen)
        x_mis = storage[1:].view(4, 16)
        assert x_mis.is_contiguous() and (x_mis.data_ptr() % 16) != 0
        x_mis = x_mis.detach().requires_grad_(True)
        lc.fused_l2_clip(x_mis, threshold=10.0).float().sum().backward()
        lc.fused_unweighted_rms_norm(x_mis).float().sum().backward()
        x_big_stride = (
            torch.randn(128, device=DEV, dtype=torch.bfloat16, generator=gen)
            .as_strided((1, 128), (1 << 32, 1))
            .detach()
            .requires_grad_(True)
        )
        lc.fused_l2_clip(x_big_stride, threshold=10.0).float().sum().backward()
        lc.fused_unweighted_rms_norm(x_big_stride).float().sum().backward()

    def _bench(fn, flag: str) -> float:
        with env_pinned("HALO_L2_CLIP_KERNEL", flag):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / 20 * 1e3

    def _run_lclip():
        x.grad = None
        (lclip(x, pos).float() * probe.float()).sum().backward()

    t_on = _bench(_run_lclip, "1")
    t_off = _bench(_run_lclip, "0")

    unorm = m_loop.Inkling2LoopUnweightedRMSNorm(eps=1e-6).to(DEV)
    xv = torch.randn(1, 8192, 8, 128, device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(True)
    pv = torch.randn_like(xv)

    def _run_unorm():
        xv.grad = None
        (unorm(xv).float() * pv.float()).sum().backward()

    tu_on = _bench(_run_unorm, "1")
    tu_off = _bench(_run_unorm, "0")

    a = torch.randn(1, 8192, 2304, device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(True)
    g = torch.randn(1, 8192, 2304, device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(True)
    pa = torch.randn_like(a)

    def _run_sig():
        a.grad = g.grad = None
        (lc.fused_sigmoid_mul(a, g).float() * pa.float()).sum().backward()

    ts_on = _bench(_run_sig, "1")
    ts_off = _bench(_run_sig, "0")

    after = tuple(set(k.device_caches[torch.cuda.current_device()][0].keys()) for k in kernels)
    assert after == before, f"JIT cache grew after warmup: {[len(s) for s in before]} -> {[len(s) for s in after]}"
    counts = tuple(len(s) for s in after)
    log(
        f"  LogScaledL2Clip 1x8192x16x128: eager {t_off:.2f} ms vs fused {t_on:.2f} ms ({t_off / t_on:.2f}x); "
        f"UnweightedRMSNorm: {tu_off:.2f} vs {tu_on:.2f} ms ({tu_off / tu_on:.2f}x); "
        f"SigmoidMul: {ts_off:.2f} vs {ts_on:.2f} ms ({ts_off / ts_on:.2f}x); JIT stable {counts}"
    )
    assert t_on < t_off and tu_on < tu_off and ts_on < ts_off


@gpu_test_main(exact_world_size=1, prefix="l2_clip", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "l2_clip_variants_and_boundaries", check_l2_clip_variants_and_boundaries)
    record_check(checks, "unweighted_rms_norm_and_gated_output_peft", check_unweighted_rms_norm_and_gated_output_peft)
    record_check(checks, "warmup_and_speed", check_warmup_and_speed)
    return {"checks": checks}


if __name__ == "__main__":
    run()
