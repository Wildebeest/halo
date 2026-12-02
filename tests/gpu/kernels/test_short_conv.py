#!/usr/bin/env python
"""CUDA module-level on/off parity, edge-case coverage, tiny Inkling-2-Mini LoRA step parity, warm-up, and
speed/memory benchmarks for ``halo.kernels.short_conv``."""

import os
import time
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import short_conv as sc
from halo.kernels.short_conv import (
    _FusedShortConvFn,
    fused_dynamic_short_conv,
    warm_short_conv_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"


def _assert_close_finite(got: torch.Tensor, ref: torch.Tensor, *, rtol: float, atol: float, label: str) -> None:
    assert torch.isfinite(got).all(), f"{label}: got contains non-finite values"
    assert torch.isfinite(ref).all(), f"{label}: ref contains non-finite values"
    torch.testing.assert_close(got.float(), ref.float(), rtol=rtol, atol=atol, msg=lambda m: f"{label}: {m}")


def check_patched_static_module_parity() -> None:
    """Compare patched Inkling2[Loop]ShortConvolution with HALO_SHORT_CONV_KERNEL=1 vs 0 (and verify Triton launched)
    across bf16/fp16/fp32, K=2/4, masks (fractional/bool/all-zero), packed positions (including negative), S<K,
    noncontiguous inputs, mixed fp32 weights with bf16 activations, and frozen/trainable weights."""
    apply_inkling2_patches()
    g = torch.Generator(device=DEV).manual_seed(0)

    launch_count = 0
    orig_apply = _FusedShortConvFn.apply

    def counting_apply(*args, **kwargs):
        nonlocal launch_count
        launch_count += 1
        return orig_apply(*args, **kwargs)

    cases = [
        (
            inkling2_modeling.Inkling2ShortConvolution,
            torch.float32,
            torch.float32,
            2,
            67,
            128,
            4,
            "none",
            "none",
            True,
            False,
        ),
        (
            inkling2_loop_modeling.Inkling2LoopShortConvolution,
            torch.bfloat16,
            torch.bfloat16,
            2,
            67,
            128,
            4,
            "bool",
            "none",
            False,
            True,
        ),
        (
            inkling2_loop_modeling.Inkling2LoopShortConvolution,
            torch.bfloat16,
            torch.float32,
            2,
            35,
            128,
            4,
            "fractional",
            "none",
            True,
            False,
        ),
        (
            inkling2_modeling.Inkling2ShortConvolution,
            torch.float16,
            torch.float16,
            1,
            50,
            96,
            4,
            "all_zero",
            "packed",
            True,
            False,
        ),
        (
            inkling2_loop_modeling.Inkling2LoopShortConvolution,
            torch.float32,
            torch.float32,
            1,
            12,
            64,
            2,
            "none",
            "neg_packed",
            True,
            False,
        ),
        (
            inkling2_modeling.Inkling2ShortConvolution,
            torch.float32,
            torch.float32,
            2,
            2,
            64,
            4,
            "bool",
            "none",
            True,
            False,
        ),  # S < K
    ]
    with mock.patch.object(_FusedShortConvFn, "apply", side_effect=counting_apply):
        for cls, dtype, w_dtype, batch, seq_len, hidden, k, mask_kind, iso_kind, train_w, noncontig in cases:
            mod = cls(hidden, k, layer_idx=0, conv_idx=0).to(device=DEV, dtype=w_dtype)
            with torch.no_grad():
                mod.conv1d.weight.normal_(0, 0.25)
            mod.conv1d.weight.requires_grad_(train_w)

            x0 = torch.randn(batch, seq_len, hidden, device=DEV, dtype=dtype, generator=g)
            dy = torch.randn_like(x0)
            conv_mask = None
            if mask_kind == "bool":
                conv_mask = torch.ones(batch, seq_len, device=DEV, dtype=torch.bool)
                conv_mask[-1, : min(7, seq_len)] = False
            elif mask_kind == "fractional":
                conv_mask = torch.rand(batch, seq_len, device=DEV, dtype=torch.float32, generator=g)
            elif mask_kind == "all_zero":
                conv_mask = torch.zeros(batch, seq_len, device=DEV, dtype=torch.bool)

            doc_pos = None
            if iso_kind == "packed":
                doc_pos = torch.cat([torch.arange(19, device=DEV), torch.arange(seq_len - 19, device=DEV)]).unsqueeze(
                    0
                )
            elif iso_kind == "neg_packed":
                doc_pos = torch.tensor([[0, -1, 1, 2, 0, -2, 1, 2, 3, 0, 1, 2]], device=DEV, dtype=torch.long)

            def run(flag: str):
                x = x0.clone()
                if noncontig:
                    x = x.transpose(1, 2).contiguous().transpose(1, 2)
                x.requires_grad_(True)
                mod.zero_grad(set_to_none=True)
                mod.document_positions = doc_pos
                try:
                    with mock.patch.dict(os.environ, {"HALO_SHORT_CONV_KERNEL": flag}):
                        y = mod(x, conv_mask=conv_mask)
                    (y.float() * dy.float()).sum().backward()
                finally:
                    mod.document_positions = None
                return y.detach(), x.grad.detach(), (mod.conv1d.weight.grad.detach().clone() if train_w else None)

            before = launch_count
            y_on, dx_on, dw_on = run("1")
            assert launch_count == before + 1, (
                f"Triton kernel did not launch for static case {(dtype, w_dtype, k, mask_kind, iso_kind)}"
            )
            y_off, dx_off, dw_off = run("0")

            rtol, atol = (2e-4, 2e-4) if dtype == torch.float32 else (3e-2, 3e-2)
            label = f"static {dtype}/{w_dtype} K={k} {mask_kind} {iso_kind}"
            _assert_close_finite(y_on, y_off, rtol=rtol, atol=atol, label=f"{label} y")
            _assert_close_finite(dx_on, dx_off, rtol=rtol, atol=atol, label=f"{label} dx")
            if train_w:
                _assert_close_finite(dw_on, dw_off, rtol=rtol, atol=atol, label=f"{label} dw")
    log(f"  patched static module on/off parity passed ({launch_count} Triton launches verified)")


def check_patched_dynamic_module_parity() -> None:
    """Compare patched Inkling2[Loop]DynamicShortConvolution with HALO_SHORT_CONV_KERNEL=1 vs 0 (verifying Triton
    launched) across mixed dtypes, 64-bit seq_idx, negative positions, head_dim > 128, K=16, S<K, frozen x/dyn,
    and large-x zero-mask ddyn safety."""
    apply_inkling2_patches()
    g = torch.Generator(device=DEV).manual_seed(1)

    launch_count = 0
    orig_apply = _FusedShortConvFn.apply

    def counting_apply(*args, **kwargs):
        nonlocal launch_count
        launch_count += 1
        return orig_apply(*args, **kwargs)

    cases = [
        (
            inkling2_modeling.Inkling2DynamicShortConvolution,
            torch.float32,
            torch.float32,
            2,
            41,
            4,
            32,
            4,
            "none",
            "none",
            True,
            True,
            True,
        ),
        (
            inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
            torch.bfloat16,
            torch.bfloat16,
            2,
            41,
            4,
            160,
            4,
            "bool",
            "seq_idx_64",
            True,
            False,
            True,
        ),
        (
            inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
            torch.bfloat16,
            torch.float32,
            1,
            37,
            4,
            20,
            16,
            "fractional",
            "neg_packed",
            True,
            True,
            True,
        ),
        (
            inkling2_modeling.Inkling2DynamicShortConvolution,
            torch.float16,
            torch.float16,
            2,
            3,
            2,
            32,
            8,
            "all_zero",
            "none",
            False,
            True,
            True,
        ),  # S < K, frozen x
        (
            inkling2_modeling.Inkling2DynamicShortConvolution,
            torch.float32,
            torch.float32,
            2,
            25,
            2,
            32,
            4,
            "bool",
            "none",
            True,
            True,
            False,
        ),  # frozen dyn
    ]
    with mock.patch.object(_FusedShortConvFn, "apply", side_effect=counting_apply):
        for (
            cls,
            dtype,
            w_dtype,
            batch,
            seq_len,
            num_heads,
            head_dim,
            k,
            mask_kind,
            iso_kind,
            train_x,
            train_w,
            train_dyn,
        ) in cases:
            hidden = num_heads * head_dim
            input_size = 48
            mod = cls(hidden, input_size, num_heads, k, layer_idx=0, conv_idx=0).to(device=DEV, dtype=dtype)
            mod.static_weight.data = mod.static_weight.data.to(w_dtype).normal_(0, 0.2)
            mod.static_weight.requires_grad_(train_w)
            mod.weight_proj.weight.requires_grad_(train_dyn)

            x0 = torch.randn(batch, seq_len, hidden, device=DEV, dtype=dtype, generator=g)
            din0 = torch.randn(batch, seq_len, input_size, device=DEV, dtype=dtype, generator=g)
            dy = torch.randn_like(x0)

            conv_mask = None
            if mask_kind == "bool":
                conv_mask = torch.ones(batch, seq_len, device=DEV, dtype=torch.bool)
                conv_mask[-1, : min(5, seq_len)] = False
            elif mask_kind == "fractional":
                conv_mask = torch.rand(batch, seq_len, device=DEV, dtype=torch.float32, generator=g)
            elif mask_kind == "all_zero":
                conv_mask = torch.zeros(batch, seq_len, device=DEV, dtype=torch.bool)

            doc_pos = None
            seq_idx = None
            if iso_kind == "neg_packed":
                doc_pos = torch.cat([torch.arange(15, device=DEV), torch.arange(seq_len - 15, device=DEV)]).unsqueeze(
                    0
                )
                doc_pos[0, 3] = -1
            elif iso_kind == "seq_idx_64":
                seq_idx = torch.zeros(batch, seq_len, device=DEV, dtype=torch.int64)
                seq_idx[:, 12:25] = 1 << 32  # collides with 0 if narrowed to int32!
                seq_idx[:, 25:] = -1

            def run(flag: str):
                x = x0.clone().requires_grad_(train_x)
                din = din0.clone().requires_grad_(train_dyn)
                mod.zero_grad(set_to_none=True)
                mod.document_positions = doc_pos
                try:
                    with mock.patch.dict(os.environ, {"HALO_SHORT_CONV_KERNEL": flag}):
                        y = mod(x, din, conv_mask=conv_mask, seq_idx=seq_idx)
                    (y.float() * dy.float()).sum().backward()
                finally:
                    mod.document_positions = None
                return (
                    y.detach(),
                    x.grad.detach() if x.grad is not None else None,
                    din.grad.detach() if din.grad is not None else None,
                    mod.static_weight.grad.detach().clone() if mod.static_weight.grad is not None else None,
                    mod.weight_proj.weight.grad.detach().clone() if mod.weight_proj.weight.grad is not None else None,
                )

            before = launch_count
            y_on, dx_on, ddin_on, dw_on, dp_on = run("1")
            assert launch_count == before + 1, (
                f"Triton kernel did not launch for dynamic case {(dtype, head_dim, k, iso_kind)}"
            )
            y_off, dx_off, ddin_off, dw_off, dp_off = run("0")

            rtol, atol = (2e-4, 2e-4) if dtype == torch.float32 else (3e-2, 3e-2)
            label = f"dynamic {dtype}/{w_dtype} D={head_dim} K={k} {iso_kind}"
            _assert_close_finite(y_on, y_off, rtol=rtol, atol=atol, label=f"{label} y")
            if train_x:
                _assert_close_finite(dx_on, dx_off, rtol=rtol, atol=atol, label=f"{label} dx")
            else:
                assert dx_on is None
            if train_dyn:
                _assert_close_finite(ddin_on, ddin_off, rtol=rtol, atol=atol, label=f"{label} ddin")
                _assert_close_finite(dp_on, dp_off, rtol=rtol, atol=atol, label=f"{label} dproj")
            if train_w:
                _assert_close_finite(dw_on, dw_off, rtol=rtol, atol=atol, label=f"{label} dw")

    # Masked-out huge FP32 x must not produce Inf * 0 -> NaN in ddyn.
    x_big = torch.full((1, 8, 32), 2.0**120, device=DEV, dtype=torch.float32, requires_grad=True)
    w_big = torch.ones((4, 32), device=DEV, dtype=torch.float32)
    d_big = torch.ones((1, 8, 2, 4), device=DEV, dtype=torch.float32, requires_grad=True)
    m_zero = torch.zeros((1, 8), device=DEV, dtype=torch.float32)
    y_big = fused_dynamic_short_conv(x_big, w_big, d_big, conv_mask=m_zero)
    (y_big * (2.0**20)).sum().backward()
    assert torch.isfinite(d_big.grad).all() and (d_big.grad == 0).all()
    log(f"  patched dynamic module on/off parity passed ({launch_count} Triton launches verified)")


def check_mini_step_parity() -> None:
    """Real tiny Inkling-2-Mini forward + backward parity (loss and all gradients) with HALO_SHORT_CONV_KERNEL=1 vs 0."""
    apply_inkling2_patches()
    torch.manual_seed(7)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(device=DEV, dtype=torch.bfloat16)
    excite_messages(model)
    model.config._attn_implementation = "eager"
    input_ids = torch.randint(
        3, model.config.vocab_size, (2, 40), device=DEV, generator=torch.Generator(DEV).manual_seed(8)
    )
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :5] = 0

    def run(flag: str):
        model.zero_grad(set_to_none=True)
        with mock.patch.dict(os.environ, {"HALO_SHORT_CONV_KERNEL": flag}):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
            out.loss.backward()
        return out.loss.detach().float(), {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

    loss_on, grads_on = run("1")
    loss_off, grads_off = run("0")
    assert grads_on.keys() == grads_off.keys()
    _assert_close_finite(loss_on, loss_off, rtol=2e-2, atol=2e-2, label="mini loss")
    worst = 0.0
    for name in grads_off:
        g_on, g_off = grads_on[name].float(), grads_off[name].float()
        assert torch.isfinite(g_on).all(), f"{name} non-finite"
        rel = ((g_on - g_off).abs().max() / g_off.abs().max().clamp(min=1e-4)).item()
        worst = max(worst, rel)
    log(f"  tiny Mini step parity: loss {loss_on.item():.4f} vs {loss_off.item():.4f}, max rel grad gap {worst:.2e}")
    assert worst < 5e-2, f"Mini step grad gap {worst:.2e}"


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 10 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**20


def check_speed_and_memory() -> None:
    """Benchmark static (H=2304, S=8192, K=4) and dynamic (8x128=1024, S=8192, K=4) fwd+bwd on bf16 vs upstream."""
    apply_inkling2_patches()
    g = torch.Generator(device=DEV).manual_seed(2)
    batch, seq_len, k = 1, 8192, 4

    dmod = inkling2_modeling.Inkling2DynamicShortConvolution(1024, 2304, 8, k, layer_idx=0, conv_idx=0).to(
        device=DEV, dtype=torch.bfloat16
    )
    dmod.static_weight.requires_grad_(False)
    x = torch.randn(batch, seq_len, 1024, device=DEV, dtype=torch.bfloat16, generator=g, requires_grad=True)
    din = torch.randn(batch, seq_len, 2304, device=DEV, dtype=torch.bfloat16, generator=g, requires_grad=True)

    def bench_dyn(flag: str):
        with mock.patch.dict(os.environ, {"HALO_SHORT_CONV_KERNEL": flag}):

            def step():
                x.grad = din.grad = None
                dmod.zero_grad(set_to_none=True)
                dmod(x, din).float().square().mean().backward()

            return _time_and_peak(step)

    t_eager, m_eager = bench_dyn("0")
    t_fused, m_fused = bench_dyn("1")
    log(
        f"  dynamic 1x8192 K=4 fwd+bwd: eager {t_eager:.2f} ms / {m_eager:.0f} MiB, "
        f"fused {t_fused:.2f} ms / {m_fused:.0f} MiB ({t_eager / t_fused:.2f}x, {m_eager / max(m_fused, 1.0):.1f}x less mem)"
    )
    assert t_fused < t_eager, f"fused dynamic conv ({t_fused:.2f} ms) slower than eager ({t_eager:.2f} ms)"
    assert m_fused < m_eager, f"fused dynamic conv ({m_fused:.0f} MiB) uses more memory than eager ({m_eager:.0f} MiB)"

    smod = inkling2_modeling.Inkling2ShortConvolution(2304, k, layer_idx=0, conv_idx=0).to(
        device=DEV, dtype=torch.bfloat16
    )
    smod.conv1d.weight.requires_grad_(False)
    xs = torch.randn(batch, seq_len, 2304, device=DEV, dtype=torch.bfloat16, generator=g, requires_grad=True)

    def bench_stat(flag: str):
        with mock.patch.dict(os.environ, {"HALO_SHORT_CONV_KERNEL": flag}):

            def step():
                xs.grad = None
                smod(xs).float().square().mean().backward()

            return _time_and_peak(step)

    ts_eager, ms_eager = bench_stat("0")
    ts_fused, ms_fused = bench_stat("1")
    log(
        f"  static  1x8192 K=4 fwd+bwd: eager {ts_eager:.2f} ms / {ms_eager:.0f} MiB, "
        f"fused {ts_fused:.2f} ms / {ms_fused:.0f} MiB ({ts_eager / ts_fused:.2f}x)"
    )
    assert ts_fused < ts_eager, f"fused static conv ({ts_fused:.2f} ms) slower than eager ({ts_eager:.2f} ms)"


def check_warmup() -> None:
    all_kernels = (
        sc._short_conv_fwd_aligned_kernel,
        sc._short_conv_bwd_dx_aligned_kernel,
        sc._short_conv_bwd_ddyn_aligned_kernel,
        sc._short_conv_bwd_dw_aligned_kernel,
        sc._short_conv_fwd_kernel,
        sc._short_conv_bwd_dx_kernel,
        sc._short_conv_bwd_ddyn_kernel,
        sc._short_conv_bwd_dw_kernel,
    )
    dev_idx = torch.cuda.current_device()
    for k in all_kernels:
        k.device_caches.clear()
    warm_short_conv_kernels(
        [
            (False, 4, 2304, 1, torch.bfloat16, torch.bfloat16, torch.bfloat16, False),
            (True, 4, 1024, 8, torch.bfloat16, torch.bfloat16, torch.bfloat16, True),
        ],
        device=torch.device(DEV),
    )
    before = tuple(set(k.device_caches[dev_idx][0].keys()) for k in all_kernels)
    assert all(len(s) > 0 for s in before[:4]), (
        f"aligned warmup compiled zero binaries: {[len(s) for s in before[:4]]}"
    )

    # Sweep diverse shapes, broadcast pos_ids with restarts, S=1 transposed view, +1 offset, and 1<<32 batch stride.
    w_stat = torch.randn(2304, 4, device=DEV, dtype=torch.bfloat16)
    w_dyn = torch.randn(4, 1024, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    for b, s in ((1, 33), (4, 129), (1, 1024)):
        xs = torch.randn(b, s, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        pos_bcast = torch.arange(s, device=DEV, dtype=torch.int64).unsqueeze(0)
        sc.fused_static_short_conv(xs, w_stat, document_positions=pos_bcast).float().sum().backward()

        xd = torch.randn(b, s, 1024, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        dyn = torch.randn(b, s, 8, 4, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        w_dyn.grad = None
        sc.fused_dynamic_short_conv(xd, w_dyn, dyn, document_positions=pos_bcast).float().sum().backward()

    # Verify broadcast [1, S] document_positions with restarts matches explicit [B, S] copy on y, dx, dw, ddyn.
    pos_restart = torch.cat([torch.arange(12, device=DEV), torch.arange(21, device=DEV)]).unsqueeze(0)
    pos_full = pos_restart.expand(3, 33).contiguous()
    xd1 = torch.randn(3, 33, 1024, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    xd2 = xd1.detach().clone().requires_grad_(True)
    dyn1 = torch.randn(3, 33, 8, 4, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dyn2 = dyn1.detach().clone().requires_grad_(True)
    wd1 = w_dyn.detach().clone().requires_grad_(True)
    wd2 = w_dyn.detach().clone().requires_grad_(True)
    grad_probe = torch.randn(3, 33, 1024, device=DEV, dtype=torch.bfloat16)
    y1 = sc.fused_dynamic_short_conv(xd1, wd1, dyn1, document_positions=pos_restart)
    (y1.float() * grad_probe.float()).sum().backward()
    y2 = sc.fused_dynamic_short_conv(xd2, wd2, dyn2, document_positions=pos_full)
    (y2.float() * grad_probe.float()).sum().backward()
    torch.testing.assert_close(y1, y2, rtol=0, atol=0)
    torch.testing.assert_close(xd1.grad, xd2.grad, rtol=0, atol=0)
    torch.testing.assert_close(wd1.grad, wd2.grad, rtol=0, atol=0)
    torch.testing.assert_close(dyn1.grad, dyn2.grad, rtol=0, atol=0)

    # S=1 transposed contiguous view (stride(1) == 1) must stay on the aligned path without compiling generic kernels.
    x_s1 = torch.randn(2, 2304, 1, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
    assert x_s1.is_contiguous() and x_s1.stride(1) == 1
    x_s1 = x_s1.detach().requires_grad_(True)
    dy_s1 = torch.randn(2, 2304, 1, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
    sc.fused_static_short_conv(x_s1, w_stat).backward(dy_s1)

    # True contiguous +1-offset misaligned slice and 1<<32 singleton batch stride must preserve all 8 JIT key sets.
    storage = torch.randn(2 * 17 * 2304 + 1, device=DEV, dtype=torch.bfloat16)
    x_mis = storage[1:].view(2, 17, 2304)
    assert x_mis.is_contiguous() and (x_mis.data_ptr() % 16) != 0
    x_mis = x_mis.detach().requires_grad_(True)
    sc.fused_static_short_conv(x_mis, w_stat).float().sum().backward()
    x_big = (
        torch.randn(1, 17, 2304, device=DEV, dtype=torch.bfloat16)
        .as_strided((1, 17, 2304), (1 << 32, 2304, 1))
        .detach()
        .requires_grad_(True)
    )
    sc.fused_static_short_conv(x_big, w_stat).float().sum().backward()

    after = tuple(set(k.device_caches[dev_idx][0].keys()) for k in all_kernels)
    assert after == before, (
        f"short-conv JIT cache grew after warmup: {[len(s) for s in before]} -> {[len(s) for s in after]}"
    )
    log(f"  short-conv JIT stable (aligned+generic): {tuple(len(s) for s in after)}")

    # High-magnitude FP32 dx must scale before adding so 2**127 does not overflow prematurely.
    x_ov = torch.zeros(1, 4, 128, device=DEV, dtype=torch.float32, requires_grad=True)
    w_ov = torch.zeros(128, 4, device=DEV, dtype=torch.float32)
    w_ov[:, 3] = 1.0  # unit current-tap weight (WEIGHT_REVERSED)
    y_ov = sc.fused_static_short_conv(x_ov, w_ov)
    y_ov.backward(torch.full_like(y_ov, float(2**127)))
    assert torch.isfinite(x_ov.grad).all(), "high-magnitude FP32 short-conv dx overflowed"


@gpu_test_main(exact_world_size=1, prefix="short_conv", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "patched_static_module_parity", check_patched_static_module_parity)
    record_check(checks, "patched_dynamic_module_parity", check_patched_dynamic_module_parity)
    record_check(checks, "mini_step_parity", check_mini_step_parity)
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "warmup", check_warmup)
    return {"checks": checks}


if __name__ == "__main__":
    run()
