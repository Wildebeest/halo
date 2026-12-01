#!/usr/bin/env python
"""Softcapped-SwiGLU (Inkling 2) packed and split combine: analytical gradients, exact upstream parity (forward &
backward including bf16 midpoint and fp64 cast), dispatch plumbing, empty/odd width guards, and strict stock-module
latching in EPInkling2MoELayer / EPInkling2LoopMoELayer."""

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2SoftcappedSwiGLU,
    Inkling2SparseMoeBlock,
)
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopSparseMoeBlock,
)

from halo.distributed.expert_parallel.families import inkling2 as ep_inkling2
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, softcapped_silu_mul_eager
from tests.common.fake_cuda import CudaLike
from tests.common.parallelism import single_process_ep_config

SOFTCAP_PAIRS = ((4.0, 25.0), (0.5, 0.3), (1.0, 1.0))


def _grid(dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.tensor([-64.0, -8.0, -4.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 4.0, 8.0, 64.0], dtype=dtype)
    return values.repeat_interleave(values.numel()), values.repeat(values.numel())


def _kernel_math_fp64(
    gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Double-precision analytical reference for the Triton forward and backward equations."""
    g, u, d = gate.double(), up.double(), dout.double()
    inv_g, inv_u = 1.0 / gate_cap, 1.0 / up_cap
    t_gate = torch.tanh(g * inv_g)
    t_up = torch.tanh(u * inv_u)
    s = torch.sigmoid(g)
    s_gate = gate_cap * t_gate
    s_up = up_cap * t_up
    out = s_gate * s * s_up
    d_gs = d * s_up
    dgate = ((d_gs * s) * gate_cap) * (1.0 - t_gate * t_gate) * inv_g + (d_gs * s_gate) * (s * (1.0 - s))
    dup = ((d * (s_gate * s)) * up_cap) * (1.0 - t_up * t_up) * inv_u
    return out, dgate, dup


def _kernel_math_fp32_order(
    gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mirrors the Triton kernel's exact fp32 arithmetic & rounding order (including bf16 cast)."""
    dtype = gate.dtype
    g, u, d = gate.float(), up.float(), dout.float()
    inv_g = torch.tensor(1.0 / gate_cap, dtype=torch.float32)
    inv_u = torch.tensor(1.0 / up_cap, dtype=torch.float32)
    t_gate = torch.tanh(g * inv_g)
    t_up = torch.tanh(u * inv_u)
    s = torch.sigmoid(g)
    s_gate = gate_cap * t_gate
    s_up = up_cap * t_up
    out = (s_gate * s * s_up).to(dtype)
    d_gs = d * s_up
    dgate = (((d_gs * s) * gate_cap) * (1.0 - t_gate * t_gate) * inv_g + (d_gs * s_gate) * (s * (1.0 - s))).to(dtype)
    dup = (((d * (s_gate * s)) * up_cap) * (1.0 - t_up * t_up) * inv_u).to(dtype)
    return out, dgate, dup


@pytest.mark.parametrize(("gate_cap", "up_cap"), SOFTCAP_PAIRS)
def test_analytical_kernel_math_matches_double_autograd(gate_cap, up_cap):
    gate, up = _grid(torch.float64)
    dout = torch.linspace(-1.5, 1.5, gate.numel(), dtype=torch.float64)
    out, dgate, dup = _kernel_math_fp64(gate, up, gate_cap, up_cap, dout)

    eg, eu = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    eout = (torch.tanh(eg / gate_cap) * gate_cap) * torch.sigmoid(eg) * (torch.tanh(eu / up_cap) * up_cap)
    (eout * dout).sum().backward()

    torch.testing.assert_close(out, eout.detach(), rtol=0, atol=1e-12)
    torch.testing.assert_close(dgate, eg.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(dup, eu.grad, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("gate_cap", "up_cap"), SOFTCAP_PAIRS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_eager_matches_upstream_inkling2_modules_fwd_and_bwd(gate_cap, up_cap, dtype):
    gate, up = _grid(dtype)
    dout = torch.linspace(-1.5, 1.5, gate.numel(), dtype=dtype)
    for cfg_cls, mod_cls in (
        (Inkling2TextConfig, Inkling2SoftcappedSwiGLU),
        (Inkling2LoopTextConfig, Inkling2LoopSoftcappedSwiGLU),
    ):
        upstream = mod_cls(cfg_cls(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap))
        ug, uu = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
        uout = upstream(ug, uu)
        uout.backward(dout)

        combine = GluCombine.softcapped_silu(gate_cap, up_cap)
        sg, su = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
        sout = combine(sg, su)
        sout.backward(dout)
        assert torch.equal(sout, uout)
        assert torch.equal(sg.grad, ug.grad)
        assert torch.equal(su.grad, uu.grad)

        gu = torch.cat([gate, up], dim=-1).clone().requires_grad_(True)
        pout = combine.packed(gu)
        pout.backward(dout)
        assert torch.equal(pout, uout)
        assert torch.equal(gu.grad, torch.cat([ug.grad, uu.grad], dim=-1))


def test_bf16_midpoint_rounding_matches_cuda_autograd():
    """Preserving the cap multiply + fp32 reciprocal order matches ATen CUDA's `BinaryDivTrueKernel` rounding
    (1.5390625 in bf16, vs 1.53125 when cancelling `7 * (1 / 7)`)."""
    gate = torch.tensor([128.0], dtype=torch.bfloat16, requires_grad=True)
    up = torch.tensor([0.0], dtype=torch.bfloat16, requires_grad=True)
    dout = torch.tensor([1.0234375], dtype=torch.bfloat16)
    upstream = Inkling2LoopSoftcappedSwiGLU(Inkling2LoopTextConfig(mlp_gate_softcap=1.5, mlp_up_softcap=7.0))
    uout = upstream(gate, up)
    uout.backward(dout)

    kout, kdgate, kdup = _kernel_math_fp32_order(gate.detach(), up.detach(), 1.5, 7.0, dout)
    assert torch.equal(kout, uout.detach())
    assert torch.equal(kdgate, gate.grad)
    assert torch.equal(kdup, torch.tensor([1.5390625], dtype=torch.bfloat16))


@pytest.mark.parametrize("bad", [(0.0, 25.0), (-1.0, 25.0), (4.0, 0.0), (float("nan"), 25.0), (4.0, float("inf"))])
def test_softcapped_silu_rejects_invalid_caps(bad):
    with pytest.raises(ValueError, match="positive finite softcaps"):
        GluCombine.softcapped_silu(*bad)


def test_zero_width_and_odd_packed_width_guards():
    for shape in ((3, 0), (0, 0), (2, 3, 0)):
        t = torch.empty(shape)
        rows = fused_glu._as_rows(t)
        assert rows.shape == (int(torch.tensor(shape[:-1]).prod().item()), 0)
    with pytest.raises(ValueError, match="even trailing width"):
        GluCombine.softcapped_silu(4.0, 25.0).packed(torch.randn(4, 5))


def test_cuda_dispatch_routes_packed_and_separate_with_softcapped_activation(monkeypatch):
    recorded: list[tuple[str, GluCombine]] = []

    class _RecSplit:
        @staticmethod
        def apply(gate, up, combine):
            recorded.append(("split", combine))
            return softcapped_silu_mul_eager(
                gate.as_subclass(torch.Tensor), up.as_subclass(torch.Tensor), combine.alpha, combine.limit
            )

    class _RecPacked:
        @staticmethod
        def apply(gate_up, combine):
            recorded.append(("packed", combine))
            g, u = gate_up.as_subclass(torch.Tensor).chunk(2, dim=-1)
            return softcapped_silu_mul_eager(g, u, combine.alpha, combine.limit)

    monkeypatch.setattr(fused_glu, "_FusedGLU", _RecSplit)
    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", _RecPacked)

    combine = GluCombine.softcapped_silu(4.0, 25.0)
    assert combine.activation == fused_glu._SOFTCAPPED_SILU
    assert combine.name == "softcapped_silu"
    gate, up = _grid(torch.float32)
    out_split = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    out_packed = combine.packed(torch.cat([gate, up], dim=-1).as_subclass(CudaLike))
    assert recorded == [("split", combine), ("packed", combine)]
    assert torch.equal(out_split, out_packed)


def test_inkling2_latch_rejects_custom_or_modified_activations_and_honors_switch(monkeypatch):
    cfg = Inkling2LoopTextConfig(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
    stock = Inkling2LoopSoftcappedSwiGLU(cfg)
    assert ep_inkling2._resolve_inkling2_glu(stock) == GluCombine.softcapped_silu(4.0, 25.0)

    # HALO_FUSED_GLU=0 returns the module's own bound forward directly.
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    assert ep_inkling2._resolve_inkling2_glu(stock) == stock.forward
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)

    # Custom subclass (e.g., detaching gate or adding a trainable parameter) must never latch the fused kernel.
    class _DetachedGate(Inkling2LoopSoftcappedSwiGLU):
        def forward(self, gate, up):
            return super().forward(gate.detach(), up)

    detached = _DetachedGate(cfg)
    assert ep_inkling2._resolve_inkling2_glu(detached) == detached.forward

    # Adding a parameter or hook to a stock instance also disables fusion.
    with_param = Inkling2LoopSoftcappedSwiGLU(cfg)
    with_param.scale = torch.nn.Parameter(torch.ones(()))
    assert ep_inkling2._resolve_inkling2_glu(with_param) == with_param.forward

    # Instance-level forward override disables fusion.
    patched = Inkling2LoopSoftcappedSwiGLU(cfg)
    patched.forward = lambda g, u: g * u
    assert ep_inkling2._resolve_inkling2_glu(patched) == patched.forward


def test_ep_inkling2_layers_latch_packed_softcapped_glu():
    for cfg_cls, block_cls, wrapper_cls in (
        (Inkling2TextConfig, Inkling2SparseMoeBlock, EPInkling2MoELayer),
        (Inkling2LoopTextConfig, Inkling2LoopSparseMoeBlock, EPInkling2LoopMoELayer),
    ):
        cfg = cfg_cls(
            hidden_size=32,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
        )
        block = block_cls(cfg)
        layer = wrapper_cls(block, single_process_ep_config(4)).cpu()
        assert layer._fused_glu_mul == GluCombine.softcapped_silu(4.0, 25.0)
        assert layer._glu_combine_name() == "softcapped_silu"
        gate_up = torch.randn(5, 32)
        expected = block.experts.act_fn(*gate_up.chunk(2, dim=-1))
        assert torch.equal(layer._glu_combine_packed(gate_up), expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
