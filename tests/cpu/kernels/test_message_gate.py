"""CPU contract and eager-fallback parity tests for Inkling-2-Mini's fused message gate."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.env import env_pinned
from halo.kernels.message_gate import (
    fused_message_gate_blend,
    fused_message_gate_norm_cat,
    message_gate_kernel_enabled,
)
from halo.models.families.inkling2 import apply_inkling2_patches


def _make_gate(hidden: int = 32, bottleneck: int = 8, dtype: torch.dtype = torch.float32) -> Inkling2LoopMessageGate:
    cfg = SimpleNamespace(
        hidden_size=hidden,
        loop_gate_rank=bottleneck,
        rms_norm_eps=1e-6,
    )
    mod = Inkling2LoopMessageGate(cfg).to(dtype=dtype)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(std=0.25, generator=gen)
    return mod


def test_env_switch_toggles_cleanly():
    with env_pinned("HALO_MESSAGE_GATE_KERNEL", "0"):
        assert not message_gate_kernel_enabled()
    with env_pinned("HALO_MESSAGE_GATE_KERNEL", "1"):
        assert message_gate_kernel_enabled()


@pytest.mark.parametrize("proj_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_cpu_helpers_and_patched_module_match_reference(proj_dtype: torch.dtype, state_dtype: torch.dtype):
    apply_inkling2_patches()
    gen = torch.Generator().manual_seed(42)
    gate = _make_gate(hidden=32, bottleneck=8, dtype=proj_dtype)
    gate_off = copy.deepcopy(gate)

    x_base = torch.randn(2, 7, 32, dtype=state_dtype, generator=gen)
    # Strided unbind(-2) message view matching Inkling2LoopTextModel.
    msgs_base = torch.randn(2, 7, 4, 32, dtype=state_dtype, generator=gen)
    probe = torch.randn(2, 7, 32, dtype=torch.float32, generator=gen)

    x1 = x_base.clone().requires_grad_(True)
    m1_full = msgs_base.clone().requires_grad_(True)
    m1 = m1_full.unbind(-2)[2]
    with env_pinned("HALO_MESSAGE_GATE_KERNEL", "1"):
        y1 = gate(x1, m1)
        (y1 * probe).sum().backward()

    x0 = x_base.clone().requires_grad_(True)
    m0_full = msgs_base.clone().requires_grad_(True)
    m0 = m0_full.unbind(-2)[2]
    with env_pinned("HALO_MESSAGE_GATE_KERNEL", "0"):
        y0 = gate_off(x0, m0)
        (y0 * probe).sum().backward()

    torch.testing.assert_close(y1, y0, rtol=0, atol=0)
    torch.testing.assert_close(x1.grad, x0.grad, rtol=0, atol=0)
    torch.testing.assert_close(m1_full.grad, m0_full.grad, rtol=0, atol=0)
    for (n, p1), (_, p0) in zip(gate.named_parameters(), gate_off.named_parameters(), strict=True):
        torch.testing.assert_close(p1.grad, p0.grad, rtol=0, atol=0, msg=n)


def test_empty_tokens_preserve_shapes_and_dtypes():
    x = torch.empty((2, 0, 16), dtype=torch.float32, requires_grad=True)
    m = torch.empty((2, 0, 16), dtype=torch.float32, requires_grad=True)
    cat = fused_message_gate_norm_cat(x, m, out_dtype=torch.bfloat16)
    assert cat.shape == (2, 0, 32) and cat.dtype == torch.bfloat16
    f = torch.empty((2, 0, 16), dtype=torch.bfloat16, requires_grad=True)
    g = torch.empty((2, 0, 16), dtype=torch.bfloat16, requires_grad=True)
    out = fused_message_gate_blend(f, g, x, m)
    assert out.shape == (2, 0, 16) and out.dtype == torch.float32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
