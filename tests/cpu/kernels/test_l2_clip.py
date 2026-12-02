"""CPU contract and eager-fallback parity tests for Inkling 2's fused L2Clip, UnweightedRMSNorm, and GatedOutput."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as m_small
import transformers.models.inkling2_loop.modeling_inkling2_loop as m_loop

from halo.env import env_pinned
from halo.kernels.l2_clip import (
    fused_l2_clip,
    fused_sigmoid_mul,
    fused_unweighted_rms_norm,
    l2_clip_kernel_enabled,
)
from halo.models.families.inkling2 import apply_inkling2_patches


def test_env_switch_toggles_cleanly():
    with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
        assert not l2_clip_kernel_enabled()
    with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
        assert l2_clip_kernel_enabled()


@pytest.mark.parametrize("mod,prefix", [(m_small, "Inkling2"), (m_loop, "Inkling2Loop")])
def test_patched_clip_norm_and_gated_output_match_on_cpu(mod, prefix: str):
    apply_inkling2_patches()
    cfg = SimpleNamespace(
        hidden_size=32,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=8.0,
        rms_norm_eps=1e-6,
    )
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(2, 10, 4, 16, dtype=torch.float32, generator=gen)
    pos = torch.arange(10).unsqueeze(0)

    # UnweightedRMSNorm
    norm = getattr(mod, f"{prefix}UnweightedRMSNorm")(eps=1e-6)
    with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
        y0 = norm(x)
    with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
        y1 = norm(x)
    torch.testing.assert_close(y1, y0, rtol=0, atol=0)

    # L2Clip, ScaledL2Clip, LogScaledL2Clip
    for cls_name, args in (
        ("L2Clip", (2.5,)),
        ("ScaledL2Clip", (4, 16, 2.5)),
        ("LogScaledL2Clip", (cfg, 4, 16, 2.5)),
    ):
        inst = getattr(mod, f"{prefix}{cls_name}")(*args)
        call_args = (x, pos) if cls_name == "LogScaledL2Clip" else (x,)
        with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
            r0 = inst(*call_args)
        with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
            r1 = inst(*call_args)
        torch.testing.assert_close(r1, r0, rtol=0, atol=0)

    # GatedOutputProjection
    oproj = getattr(mod, f"{prefix}GatedOutputProjection")(cfg, 2, 16)
    a = torch.randn(2, 10, 32, dtype=torch.float32, generator=gen)
    h = torch.randn(2, 10, 32, dtype=torch.float32, generator=gen)
    with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
        o0 = oproj(a, h)
    with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
        o1 = oproj(a, h)
    torch.testing.assert_close(o1, o0, rtol=0, atol=0)


def test_empty_and_zero_norm_edge_cases():
    x_empty = torch.empty((2, 0, 4, 16), dtype=torch.bfloat16)
    assert fused_unweighted_rms_norm(x_empty).shape == (2, 0, 4, 16)
    assert fused_l2_clip(x_empty, threshold=5.0).shape == (2, 0, 4, 16)
    assert fused_sigmoid_mul(x_empty, x_empty).shape == (2, 0, 4, 16)

    # Scalar (0D) tensor must survive patched UnweightedRMSNorm forward and backward on CPU/eager fallback.
    apply_inkling2_patches()
    norm = m_loop.Inkling2LoopUnweightedRMSNorm(eps=1e-6)
    x_s1 = torch.tensor(3.0, dtype=torch.float32, requires_grad=True)
    x_s0 = torch.tensor(3.0, dtype=torch.float32, requires_grad=True)
    with env_pinned("HALO_L2_CLIP_KERNEL", "1"):
        y_s1 = norm(x_s1)
        y_s1.backward()
    with env_pinned("HALO_L2_CLIP_KERNEL", "0"):
        y_s0 = norm(x_s0)
        y_s0.backward()
    torch.testing.assert_close(y_s1, y_s0, rtol=0, atol=0)
    torch.testing.assert_close(x_s1.grad, x_s0.grad, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
