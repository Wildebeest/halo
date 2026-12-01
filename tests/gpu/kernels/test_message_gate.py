#!/usr/bin/env python
"""CUDA/Triton verification for Inkling-2-Mini's fused ``Inkling2LoopMessageGate``: strided ``unbind(-2)`` messages,
BF16/FP32 gate masters, nonzero PEFT LoRA adapters on all three projections, CUDA autocast & hooked-norm fallback,
warm-up JIT stability, and 8k speed/memory benchmark."""

from __future__ import annotations

import copy
import time
from types import SimpleNamespace
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

import halo.kernels.message_gate as mg
from halo.env import env_pinned
from halo.models.families.inkling2 import _warm_inkling2_message_gate, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"


def _make_gate(hidden: int, bottleneck: int, proj_dtype: torch.dtype, seed: int) -> Inkling2LoopMessageGate:
    cfg = SimpleNamespace(
        hidden_size=hidden,
        loop_gate_rank=bottleneck,
        rms_norm_eps=1e-6,
    )
    mod = Inkling2LoopMessageGate(cfg).to(device=DEV, dtype=proj_dtype)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(std=0.2, generator=gen)
    return mod


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def check_parity_and_strided_messages():
    apply_inkling2_patches()
    for state_dtype, proj_dtype in (
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ):
        gate_on = _make_gate(hidden=576, bottleneck=64, proj_dtype=proj_dtype, seed=10)
        gate_off = copy.deepcopy(gate_on)
        gen = torch.Generator(device=DEV).manual_seed(17)
        x_base = torch.randn(2, 65, 576, device=DEV, dtype=state_dtype, generator=gen)
        msgs_base = torch.randn(2, 65, 4, 576, device=DEV, dtype=state_dtype, generator=gen)
        probe = torch.randn(2, 65, 576, device=DEV, dtype=torch.float32, generator=gen)

        x_on = x_base.clone().requires_grad_(True)
        m_on_full = msgs_base.clone().requires_grad_(True)
        with env_pinned("HALO_MESSAGE_GATE_KERNEL", "1"):
            y_on = gate_on(x_on, m_on_full.unbind(-2)[1])
            (y_on * probe).sum().backward()

        x_off = x_base.clone().requires_grad_(True)
        m_off_full = msgs_base.clone().requires_grad_(True)
        with env_pinned("HALO_MESSAGE_GATE_KERNEL", "0"):
            y_off = gate_off(x_off, m_off_full.unbind(-2)[1])
            (y_off * probe).sum().backward()

        tol = 1e-4 if (state_dtype == torch.float32 and proj_dtype == torch.float32) else 2e-2
        torch.testing.assert_close(y_on, y_off, rtol=tol, atol=tol)
        torch.testing.assert_close(x_on.grad.float(), x_off.grad.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(m_on_full.grad.float(), m_off_full.grad.float(), rtol=tol, atol=tol)
        for (n, p_on), (_, p_off) in zip(gate_on.named_parameters(), gate_off.named_parameters(), strict=True):
            gap = (
                (p_on.grad.float() - p_off.grad.float()).abs().max() / p_off.grad.float().abs().max().clamp(min=1e-4)
            ).item()
            assert gap < tol, f"{state_dtype}/{proj_dtype} {n} grad gap {gap:.3e}"

    # Mixed projection dtypes: BF16 down_proj + FP32 forget/message_gate_proj (shared FP32 backward cast).
    gate_mix = _make_gate(hidden=256, bottleneck=32, proj_dtype=torch.float32, seed=19)
    gate_mix.down_proj.to(dtype=torch.bfloat16)
    gate_mix_off = copy.deepcopy(gate_mix)
    gen = torch.Generator(device=DEV).manual_seed(20)
    x_m = torch.randn(2, 33, 256, device=DEV, dtype=torch.bfloat16, generator=gen)
    msgs_m = torch.randn(2, 33, 4, 256, device=DEV, dtype=torch.bfloat16, generator=gen)
    probe_m = torch.randn(2, 33, 256, device=DEV, dtype=torch.float32, generator=gen)
    x1, m1 = x_m.clone().requires_grad_(True), msgs_m.clone().requires_grad_(True)
    with env_pinned("HALO_MESSAGE_GATE_KERNEL", "1"):
        (gate_mix(x1, m1.unbind(-2)[2]) * probe_m).sum().backward()
    x0, m0 = x_m.clone().requires_grad_(True), msgs_m.clone().requires_grad_(True)
    with env_pinned("HALO_MESSAGE_GATE_KERNEL", "0"):
        (gate_mix_off(x0, m0.unbind(-2)[2]) * probe_m).sum().backward()
    torch.testing.assert_close(x1.grad.float(), x0.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(m1.grad.float(), m0.grad.float(), rtol=2e-2, atol=2e-2)
    for (n, p1), (_, p0) in zip(gate_mix.named_parameters(), gate_mix_off.named_parameters(), strict=True):
        gap = ((p1.grad.float() - p0.grad.float()).abs().max() / p0.grad.float().abs().max().clamp(min=1e-4)).item()
        assert gap < 2e-2, f"mixed-proj {n} grad gap {gap:.3e}"


def check_peft_adapters_and_fallbacks():
    apply_inkling2_patches()
    base_gate = _make_gate(hidden=256, bottleneck=32, proj_dtype=torch.bfloat16, seed=21)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["down_proj", "forget_gate_proj", "message_gate_proj"],
        bias="none",
    )
    peft_on = get_peft_model(copy.deepcopy(base_gate), lora_cfg).to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(22)
    with torch.no_grad():
        for name, p in peft_on.named_parameters():
            if "lora_" in name:
                p.normal_(std=0.1, generator=gen)
    peft_off = copy.deepcopy(peft_on)

    x_base = torch.randn(2, 33, 256, device=DEV, dtype=torch.float32, generator=gen)
    msgs_base = torch.randn(2, 33, 4, 256, device=DEV, dtype=torch.float32, generator=gen)
    probe = torch.randn(2, 33, 256, device=DEV, dtype=torch.float32, generator=gen)

    calls = 0
    orig_apply = mg._FusedMessageGateNormCat.apply

    def _count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_apply(*args, **kwargs)

    x_on = x_base.clone().requires_grad_(True)
    m_on = msgs_base.clone().requires_grad_(True)
    with (
        env_pinned("HALO_MESSAGE_GATE_KERNEL", "1"),
        mock.patch.object(mg._FusedMessageGateNormCat, "apply", side_effect=_count),
    ):
        y_on = peft_on(x_on, m_on.unbind(-2)[3])
        (y_on * probe).sum().backward()
    assert calls == 1, f"PEFT message gate bypassed fused kernel (calls={calls})"

    x_off = x_base.clone().requires_grad_(True)
    m_off = msgs_base.clone().requires_grad_(True)
    with env_pinned("HALO_MESSAGE_GATE_KERNEL", "0"):
        y_off = peft_off(x_off, m_off.unbind(-2)[3])
        (y_off * probe).sum().backward()

    torch.testing.assert_close(y_on, y_off, rtol=1e-3, atol=1e-3)
    lora_checked = 0
    for (n, p_on), (_, p_off) in zip(peft_on.named_parameters(), peft_off.named_parameters(), strict=True):
        if "lora_" in n:
            assert p_on.grad is not None and p_off.grad is not None
            assert p_on.grad.abs().max().item() > 0.0, f"zero LoRA grad for {n}"
            gap = (
                (p_on.grad.float() - p_off.grad.float()).abs().max() / p_off.grad.float().abs().max().clamp(min=1e-4)
            ).item()
            assert gap < 2e-2, f"PEFT {n} grad gap {gap:.3e}"
            lora_checked += 1
    assert lora_checked == 6

    # Autocast & hooked-norm fallbacks must bypass Triton cleanly and match switch=0 bitwise.
    gate = _make_gate(hidden=128, bottleneck=16, proj_dtype=torch.bfloat16, seed=25)
    x_a = torch.randn(1, 16, 128, device=DEV, dtype=torch.float32, generator=gen)
    m_a = torch.randn(1, 16, 128, device=DEV, dtype=torch.float32, generator=gen)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with env_pinned("HALO_MESSAGE_GATE_KERNEL", "0"):
            ref_amp = gate(x_a, m_a)
        with env_pinned("HALO_MESSAGE_GATE_KERNEL", "1"):
            got_amp = gate(x_a, m_a)
    torch.testing.assert_close(got_amp, ref_amp, rtol=0, atol=0)

    hook_fired = 0

    def _norm_hook(_mod, _inp, _out):
        nonlocal hook_fired
        hook_fired += 1

    handle = gate.norm.register_forward_hook(_norm_hook)
    try:
        with env_pinned("HALO_MESSAGE_GATE_KERNEL", "1"):
            gate(x_a, m_a)
    finally:
        handle.remove()
    assert hook_fired == 2, f"hooked norm was bypassed (hook_fired={hook_fired})"


def check_warmup_and_speed():
    apply_inkling2_patches()
    gate = _make_gate(hidden=2304, bottleneck=64, proj_dtype=torch.bfloat16, seed=31)
    kernels = (
        mg._msg_gate_norm_cat_fwd_kernel,
        mg._msg_gate_norm_cat_bwd_kernel,
        mg._msg_gate_blend_fwd_kernel,
        mg._msg_gate_blend_bwd_kernel,
    )
    for k in kernels:
        k.device_caches.clear()
    with torch.inference_mode():
        _warm_inkling2_message_gate(gate)
    before = tuple(_compiled_binaries(k) for k in kernels)
    assert all(c > 0 for c in before), f"warmup compiled zero binaries: {before}"

    gen = torch.Generator(device=DEV).manual_seed(32)
    x = torch.randn(1, 8192, 2304, device=DEV, dtype=torch.float32, generator=gen).requires_grad_(True)
    msgs = torch.randn(1, 8192, 4, 2304, device=DEV, dtype=torch.float32, generator=gen).requires_grad_(True)
    probe = torch.randn(1, 8192, 2304, device=DEV, dtype=torch.float32, generator=gen)
    for p in gate.parameters():
        p.requires_grad_(False)

    def _bench(flag: str) -> tuple[float, float]:
        with env_pinned("HALO_MESSAGE_GATE_KERNEL", flag):
            for _ in range(3):
                x.grad = msgs.grad = None
                out = gate(x, msgs.unbind(-2)[0])
                (out * probe).sum().backward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            for _ in range(10):
                x.grad = msgs.grad = None
                out = gate(x, msgs.unbind(-2)[0])
                (out * probe).sum().backward()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / 10 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**20

    t_on, mem_on = _bench("1")
    after = tuple(_compiled_binaries(k) for k in kernels)
    assert after == before, f"JIT cache grew after warmup: {before} -> {after}"
    t_off, mem_off = _bench("0")
    log(
        f"  MessageGate 1x8192 H=2304 fwd+bwd: eager {t_off:.2f} ms / {mem_off:.0f} MiB, "
        f"fused {t_on:.2f} ms / {mem_on:.0f} MiB ({t_off / t_on:.2f}x, JIT stable {after})"
    )
    assert t_on < t_off, f"fused ({t_on:.2f} ms) slower than eager ({t_off:.2f} ms)"


@gpu_test_main(exact_world_size=1, prefix="message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "parity_and_strided_messages", check_parity_and_strided_messages)
    record_check(checks, "peft_adapters_and_fallbacks", check_peft_adapters_and_fallbacks)
    record_check(checks, "warmup_and_speed", check_warmup_and_speed)
    return {"checks": checks}


if __name__ == "__main__":
    run()
