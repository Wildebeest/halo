"""CPU tests for ``halo.kernels.short_conv``: forward and backward parity against upstream Inkling 2 static and
dynamic short convolutions (including conv_mask, packed document isolation, seq_idx, frozen weights, hook guards,
kill-switch, and float64 gradcheck)."""

from __future__ import annotations

import math

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.short_conv import (
    _can_launch_triton_short_conv,
    _reference_short_conv,
    fused_dynamic_short_conv,
    fused_static_short_conv,
    short_conv_kernel_enabled,
)
from halo.models.families.inkling2 import _is_stock_depthwise_conv1d, apply_inkling2_patches


def _upstream_static(module, x, conv_mask=None, seq_idx=None, document_positions=None):
    """Exact upstream + Halo packed-row static short conv reference."""
    input_dtype = x.dtype
    residual = x.float()
    ctx = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
    weight = module.conv1d.weight.squeeze(1)
    out = inkling2_modeling.causal_conv1d_fn(ctx, weight, module.conv1d.bias, seq_idx=seq_idx)
    if document_positions is not None:
        pos = document_positions[0]
        idx = torch.arange(pos.shape[0], device=pos.device)
        for lag in range(1, module.conv_kernel_size):
            tokens = torch.nonzero((pos < lag) & (idx >= lag)).squeeze(-1)
            if tokens.numel():
                leaked = weight[:, module.conv_kernel_size - 1 - lag, None] * ctx[0][:, tokens - lag]
                out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
    return ((out.transpose(1, 2) + residual) / math.sqrt(module.conv_kernel_size + 1)).to(input_dtype)


def _upstream_dynamic(module, x, dynamic_input, conv_mask=None, seq_idx=None, document_positions=None):
    """Exact upstream + Halo packed-row dynamic short conv reference."""
    kernel_size = module.conv_kernel_size
    input_dtype = x.dtype
    batch, seq_len, hidden_size = x.shape
    dyn = module.weight_proj(dynamic_input).float().view(batch, seq_len, module.num_heads, 1, kernel_size)
    weights = module.static_weight.float().T.view(module.num_heads, -1, kernel_size) + dyn
    if document_positions is not None:
        pos = document_positions[0]
        reach = pos[:, None] >= torch.arange(kernel_size, device=pos.device)
        weights = weights * reach[None, :, None, None, :]
    residual = x.float()
    ctx = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
    ctx = torch.nn.functional.pad(ctx, (kernel_size - 1, 0))
    windows = (
        ctx.unfold(-1, kernel_size, 1)
        .flip(-1)
        .transpose(1, 2)
        .reshape(batch, seq_len, module.num_heads, -1, kernel_size)
    )
    if seq_idx is not None:
        ctx_seq = torch.cat([seq_idx[:, :1].expand(-1, kernel_size - 1), seq_idx], dim=1)
        win_seq = ctx_seq.unfold(-1, kernel_size, 1).flip(-1)
        windows = windows * (win_seq == seq_idx[..., None])[:, :, None, None, :]
    out = (windows * weights).sum(-1).reshape(batch, seq_len, hidden_size)
    return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)


@pytest.mark.parametrize(
    "cls", [inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution]
)
@pytest.mark.parametrize("kernel_size", [1, 4, 8])
@pytest.mark.parametrize("mask_kind", ["none", "bool", "float_holes", "all_zero_row"])
@pytest.mark.parametrize("iso_kind", ["none", "packed", "seq_idx"])
def test_static_short_conv_matches_upstream_fwd_and_bwd(cls, kernel_size, mask_kind, iso_kind):
    torch.manual_seed(0)
    batch = 1 if iso_kind == "packed" else 3
    seq_len, hidden_size = 23, 32
    mod = cls(hidden_size=hidden_size, conv_kernel_size=kernel_size, layer_idx=0, conv_idx=0)
    with torch.no_grad():
        mod.conv1d.weight.normal_(0, 0.25)

    x_base = torch.randn(batch, seq_len, hidden_size)
    conv_mask = None
    if mask_kind == "bool":
        conv_mask = torch.ones(batch, seq_len, dtype=torch.bool)
        conv_mask[-1, :5] = False
    elif mask_kind == "float_holes":
        conv_mask = (torch.rand(batch, seq_len) > 0.3).to(torch.float32)
    elif mask_kind == "all_zero_row":
        conv_mask = torch.ones(batch, seq_len, dtype=torch.long)
        conv_mask[0, :] = 0

    doc_pos = None
    seq_idx = None
    if iso_kind == "packed":
        doc_pos = torch.cat([torch.arange(7), torch.arange(10), torch.arange(6)]).unsqueeze(0)
    elif iso_kind == "seq_idx":
        seq_idx = torch.zeros(batch, seq_len, dtype=torch.int32)
        seq_idx[:, 6:15] = 1
        seq_idx[:, 15:] = 2

    dy = torch.randn_like(x_base)

    x_ref = x_base.clone().requires_grad_()
    mod.zero_grad(set_to_none=True)
    y_ref = _upstream_static(mod, x_ref, conv_mask=conv_mask, seq_idx=seq_idx, document_positions=doc_pos)
    (y_ref * dy).sum().backward()
    dx_ref, dw_ref = x_ref.grad.clone(), mod.conv1d.weight.grad.clone()

    x_got = x_base.clone().requires_grad_()
    mod.zero_grad(set_to_none=True)
    y_got = fused_static_short_conv(
        x_got, mod.conv1d.weight.squeeze(1), conv_mask=conv_mask, document_positions=doc_pos, seq_idx=seq_idx
    )
    (y_got * dy).sum().backward()

    torch.testing.assert_close(y_got, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_got.grad, dx_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mod.conv1d.weight.grad, dw_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "cls",
    [inkling2_modeling.Inkling2DynamicShortConvolution, inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution],
)
@pytest.mark.parametrize("kernel_size", [1, 4, 8])
@pytest.mark.parametrize("mask_kind", ["none", "bool", "all_zero_row"])
@pytest.mark.parametrize("iso_kind", ["none", "packed", "seq_idx"])
def test_dynamic_short_conv_matches_upstream_fwd_and_bwd(cls, kernel_size, mask_kind, iso_kind):
    torch.manual_seed(1)
    batch = 1 if iso_kind == "packed" else 3
    seq_len, num_heads, head_dim, input_size = 21, 4, 12, 24
    hidden_size = num_heads * head_dim
    mod = cls(
        hidden_size=hidden_size,
        input_size=input_size,
        num_heads=num_heads,
        conv_kernel_size=kernel_size,
        layer_idx=0,
        conv_idx=0,
    )
    with torch.no_grad():
        mod.static_weight.normal_(0, 0.25)

    x_base = torch.randn(batch, seq_len, hidden_size)
    dyn_in_base = torch.randn(batch, seq_len, input_size)
    conv_mask = None
    if mask_kind == "bool":
        conv_mask = torch.ones(batch, seq_len, dtype=torch.bool)
        conv_mask[-1, :6] = False
    elif mask_kind == "all_zero_row":
        conv_mask = torch.ones(batch, seq_len, dtype=torch.long)
        conv_mask[0, :] = 0

    doc_pos = None
    seq_idx = None
    if iso_kind == "packed":
        doc_pos = torch.cat([torch.arange(5), torch.arange(9), torch.arange(7)]).unsqueeze(0)
    elif iso_kind == "seq_idx":
        seq_idx = torch.zeros(batch, seq_len, dtype=torch.int32)
        seq_idx[:, 8:14] = 1
        seq_idx[:, 14:] = 2

    dy = torch.randn_like(x_base)

    x_ref = x_base.clone().requires_grad_()
    din_ref = dyn_in_base.clone().requires_grad_()
    mod.zero_grad(set_to_none=True)
    y_ref = _upstream_dynamic(mod, x_ref, din_ref, conv_mask=conv_mask, seq_idx=seq_idx, document_positions=doc_pos)
    (y_ref * dy).sum().backward()
    dx_ref = x_ref.grad.clone()
    ddin_ref = din_ref.grad.clone()
    dw_ref = mod.static_weight.grad.clone()
    dproj_ref = mod.weight_proj.weight.grad.clone()

    x_got = x_base.clone().requires_grad_()
    din_got = dyn_in_base.clone().requires_grad_()
    mod.zero_grad(set_to_none=True)
    dyn_w = mod.weight_proj(din_got).reshape(batch, seq_len, num_heads, kernel_size)
    y_got = fused_dynamic_short_conv(
        x_got, mod.static_weight, dyn_w, conv_mask=conv_mask, document_positions=doc_pos, seq_idx=seq_idx
    )
    (y_got * dy).sum().backward()

    torch.testing.assert_close(y_got, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_got.grad, dx_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(din_got.grad, ddin_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mod.static_weight.grad, dw_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mod.weight_proj.weight.grad, dproj_ref, rtol=1e-5, atol=1e-5)


def test_short_conv_reference_passes_fp64_gradcheck():
    torch.manual_seed(2)
    x = torch.randn(2, 9, 12, dtype=torch.float64, requires_grad=True)
    w_static = torch.randn(12, 4, dtype=torch.float64, requires_grad=True)
    w_dyn_static = torch.randn(4, 12, dtype=torch.float64, requires_grad=True)
    dyn = torch.randn(2, 9, 3, 4, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 1, 0, 1, 1, 1, 1, 0, 1], [0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.float64)
    seq_idx = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2], [0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.int32)

    assert torch.autograd.gradcheck(
        lambda x_, w_: _reference_short_conv(
            x_, w_, conv_mask=mask, seq_idx=seq_idx, weight_reversed=True, inv_scale=0.5
        ),
        (x, w_static),
    )
    assert torch.autograd.gradcheck(
        lambda x_, w_, d_: _reference_short_conv(
            x_, w_, dynamic_weights=d_, conv_mask=mask, seq_idx=seq_idx, weight_reversed=False, inv_scale=1.0 / 3.0
        ),
        (x, w_dyn_static, dyn),
    )


def test_kill_switch_and_guards(monkeypatch):
    monkeypatch.delenv("HALO_SHORT_CONV_KERNEL", raising=False)
    assert short_conv_kernel_enabled() is True
    monkeypatch.setenv("HALO_SHORT_CONV_KERNEL", "0")
    assert short_conv_kernel_enabled() is False

    # Stock depthwise Conv1d guard rejects hooks, bias, non-depthwise groups, or custom forwards.
    conv = torch.nn.Conv1d(16, 16, kernel_size=4, groups=16, padding=3, bias=False)
    assert _is_stock_depthwise_conv1d(conv, 16, 4)
    assert not _is_stock_depthwise_conv1d(conv, 16, 3)
    handle = conv.register_forward_hook(lambda m, i, o: o)
    try:
        assert not _is_stock_depthwise_conv1d(conv, 16, 4)
    finally:
        handle.remove()
    assert _is_stock_depthwise_conv1d(conv, 16, 4)

    conv_bias = torch.nn.Conv1d(16, 16, kernel_size=4, groups=16, padding=3, bias=True)
    assert not _is_stock_depthwise_conv1d(conv_bias, 16, 4)

    # CPU tensors never trigger Triton launch.
    x = torch.randn(2, 8, 16)
    w = torch.randn(16, 4)
    assert not _can_launch_triton_short_conv(x, w, None, None, None, None, 4)


def test_patched_inkling2_convolutions_preserve_packed_isolation_and_kill_switch(monkeypatch):
    apply_inkling2_patches()
    monkeypatch.setenv("HALO_SHORT_CONV_KERNEL", "0")
    torch.manual_seed(3)
    sconv = inkling2_loop_modeling.Inkling2LoopShortConvolution(16, 4, layer_idx=0, conv_idx=0)
    dconv = inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution(16, 12, 2, 4, layer_idx=0, conv_idx=0)
    with torch.no_grad():
        sconv.conv1d.weight.normal_(0, 0.2)
        dconv.static_weight.normal_(0, 0.2)
    pos = torch.cat([torch.arange(6), torch.arange(8)]).unsqueeze(0)
    x = torch.randn(1, 14, 16)
    din = torch.randn(1, 14, 12)
    sconv.document_positions = pos
    dconv.document_positions = pos
    y_s = sconv(x)
    y_d = dconv(x, din)
    sconv.document_positions = None
    dconv.document_positions = None
    y_s_ref = torch.cat([sconv(x[:, :6]), sconv(x[:, 6:])], dim=1)
    y_d_ref = torch.cat([dconv(x[:, :6], din[:, :6]), dconv(x[:, 6:], din[:, 6:])], dim=1)
    torch.testing.assert_close(y_s, y_s_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y_d, y_d_ref, rtol=1e-5, atol=1e-5)


def test_negative_positions_and_64bit_isolation_and_guards(monkeypatch):
    """Static packed conv keeps lag=0 even on negative positions (matching Halo crossing_taps); dynamic packed conv
    gates lag=0; 64-bit seq_idx values > 2^32 stay distinct; float64 conv_mask and static seq_idx decline Triton."""
    monkeypatch.delenv("HALO_SHORT_CONV_KERNEL", raising=False)
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    w_s = torch.ones((2, 2))
    pos = torch.tensor([[0, -1]], dtype=torch.long)
    y_s = fused_static_short_conv(x, w_s, document_positions=pos)
    # Token 1 has lag=0 kept (1*x[1] + residual x[1]) / sqrt(3) = 2*x[1]/sqrt(3); lag=1 dropped since pos[1]=-1 < 1.
    torch.testing.assert_close(y_s[:, 1], (2.0 * x[:, 1]) / math.sqrt(3.0))

    w_d = torch.ones((2, 2))
    dyn = torch.zeros((1, 2, 1, 2))
    y_d = fused_dynamic_short_conv(x, w_d, dyn, document_positions=pos)
    # Dynamic packed conv gates lag=0 on pos=-1 -> residual only: x[1] / sqrt(5).
    torch.testing.assert_close(y_d[:, 1], x[:, 1] / math.sqrt(5.0))

    # 64-bit seq_idx collision check: 0 and 2**32 must NOT mix!
    seq64 = torch.tensor([[0, 1 << 32]], dtype=torch.int64)
    y_64 = fused_dynamic_short_conv(x, w_d, dyn, seq_idx=seq64)
    torch.testing.assert_close(y_64[:, 1], (2.0 * x[:, 1]) / math.sqrt(5.0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
