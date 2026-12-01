"""Fused streaming Triton kernels for Inkling-2-Mini's ``Inkling2LoopMessageGate``.
Fuses ``cat(rms_norm(x), rms_norm(m)).to(dtype)`` and ``(1 - tanh(f)) * x + tanh(g) * m`` around the gate's three
unchanged ``nn.Linear`` projections, preserving PEFT adapters, FSDP2 hooks, and strided message views."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

_BLOCK_H = 512
_MAX_GRID_X = (1 << 31) - 1
_MAX_GRID_YZ = 65535
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def message_gate_kernel_enabled() -> bool:
    """Whether ``Inkling2LoopMessageGate`` uses the fused streaming Triton kernels on CUDA."""
    return env_flag("HALO_MESSAGE_GATE_KERNEL", default=True)


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    t = type(tensor)
    if t is torch.Tensor:
        return True
    return t is torch.nn.Parameter and type(tensor.data) is torch.Tensor


def _flatten_rows_zero_copy(tensor: torch.Tensor, n_rows: int, hidden_size: int) -> torch.Tensor:
    """Flatten leading dims into ``[n_rows, hidden_size]`` without copying strided ``unbind(-2)`` message views."""
    t = tensor.resolve_neg()
    try:
        flat = t.view(n_rows, hidden_size)
    except RuntimeError:
        flat = t.reshape(n_rows, hidden_size)
    if flat.numel() > 0 and flat.stride(-1) != 1:
        flat = flat.contiguous()
    return flat


def _grid_fits_norm_cat(n_rows: int, hidden_size: int) -> bool:
    return 0 < n_rows <= _MAX_GRID_X and hidden_size > 0


def _grid_fits_blend(n_rows: int, hidden_size: int) -> bool:
    return 0 < n_rows <= _MAX_GRID_X and 0 < triton.cdiv(hidden_size, _BLOCK_H) <= _MAX_GRID_YZ


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "hidden_size",
        "stride_xt",
        "stride_mt",
        "stride_ot",
    ]
)
def _msg_gate_norm_cat_fwd_kernel(
    x_ptr,
    m_ptr,
    out_ptr,
    inv_rms_x_ptr,
    inv_rms_m_ptr,
    n_rows,
    hidden_size,
    stride_xt,
    stride_mt,
    stride_ot,
    eps,
    BLOCK_H: tl.constexpr,
):
    """Per (row t, half side in {0, 1}): unweighted FP32 RMSNorm of x or m, written directly to out[t, side*H:]."""
    t = tl.program_id(0).to(tl.int64)
    side = tl.program_id(1)
    if t >= n_rows:
        return

    is_x = side == 0
    in_base = t * stride_xt if is_x else t * stride_mt
    out_base = t * stride_ot + side.to(tl.int64) * hidden_size

    sq = tl.zeros((), dtype=tl.float32)
    for h0 in range(0, hidden_size, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden_size
        if is_x:
            v = tl.load(x_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        else:
            v = tl.load(m_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        sq += tl.sum(v * v, axis=0)

    inv_rms = tl.rsqrt(sq / hidden_size + eps)
    if is_x:
        tl.store(inv_rms_x_ptr + t, inv_rms)
    else:
        tl.store(inv_rms_m_ptr + t, inv_rms)

    for h0 in range(0, hidden_size, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden_size
        if is_x:
            v = tl.load(x_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        else:
            v = tl.load(m_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_base + h_offs, (v * inv_rms).to(out_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "hidden_size",
        "stride_xt",
        "stride_mt",
        "stride_dot",
        "write_x",
        "write_m",
    ]
)
def _msg_gate_norm_cat_bwd_kernel(
    dout_ptr,
    x_ptr,
    m_ptr,
    inv_rms_x_ptr,
    inv_rms_m_ptr,
    dx_ptr,
    dm_ptr,
    n_rows,
    hidden_size,
    stride_xt,
    stride_mt,
    stride_dot,
    write_x,
    write_m,
    BLOCK_H: tl.constexpr,
):
    """Per (row t, half side in {0, 1}): exact FP32 unweighted RMSNorm backward into dx or dm."""
    t = tl.program_id(0).to(tl.int64)
    side = tl.program_id(1)
    if t >= n_rows:
        return

    is_x = side == 0
    if is_x and write_x == 0:
        return
    if (not is_x) and write_m == 0:
        return

    in_base = t * stride_xt if is_x else t * stride_mt
    dout_base = t * stride_dot + side.to(tl.int64) * hidden_size
    inv_rms = tl.load(inv_rms_x_ptr + t if is_x else inv_rms_m_ptr + t).to(tl.float32)

    dot = tl.zeros((), dtype=tl.float32)
    for h0 in range(0, hidden_size, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden_size
        dy = tl.load(dout_ptr + dout_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        if is_x:
            v = tl.load(x_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        else:
            v = tl.load(m_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dot += tl.sum(dy * v, axis=0)

    c_val = (dot / hidden_size) * (inv_rms * inv_rms)
    out_row_base = t * hidden_size
    for h0 in range(0, hidden_size, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden_size
        dy = tl.load(dout_ptr + dout_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        if is_x:
            v = tl.load(x_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dv = inv_rms * (dy - c_val * v)
            tl.store(dx_ptr + out_row_base + h_offs, dv.to(dx_ptr.dtype.element_ty), mask=h_mask)
        else:
            v = tl.load(m_ptr + in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dv = inv_rms * (dy - c_val * v)
            tl.store(dm_ptr + out_row_base + h_offs, dv.to(dm_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "hidden_size",
        "stride_ft",
        "stride_gt",
        "stride_xt",
        "stride_mt",
        "stride_ot",
    ]
)
def _msg_gate_blend_fwd_kernel(
    f_raw_ptr,
    g_raw_ptr,
    x_ptr,
    m_ptr,
    out_ptr,
    n_rows,
    hidden_size,
    stride_ft,
    stride_gt,
    stride_xt,
    stride_mt,
    stride_ot,
    BLOCK_H: tl.constexpr,
):
    """Per (row t, h-tile): out = (1 - tanh(f_raw)) * x + tanh(g_raw) * m in FP32."""
    t = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    if t >= n_rows:
        return
    h_mask = h_offs < hidden_size

    f_raw = tl.load(f_raw_ptr + t * stride_ft + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    g_raw = tl.load(g_raw_ptr + t * stride_gt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + t * stride_xt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * stride_mt + h_offs, mask=h_mask, other=0.0).to(tl.float32)

    f = tanh(f_raw)
    g = tanh(g_raw)
    out = (1.0 - f) * x + g * m
    tl.store(out_ptr + t * stride_ot + h_offs, out, mask=h_mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "hidden_size",
        "stride_dot",
        "stride_ft",
        "stride_gt",
        "stride_xt",
        "stride_mt",
        "write_f",
        "write_g",
        "write_x",
        "write_m",
    ]
)
def _msg_gate_blend_bwd_kernel(
    dout_ptr,
    f_raw_ptr,
    g_raw_ptr,
    x_ptr,
    m_ptr,
    df_ptr,
    dg_ptr,
    dx_ptr,
    dm_ptr,
    n_rows,
    hidden_size,
    stride_dot,
    stride_ft,
    stride_gt,
    stride_xt,
    stride_mt,
    write_f,
    write_g,
    write_x,
    write_m,
    BLOCK_H: tl.constexpr,
):
    """Per (row t, h-tile): recompute tanh(f_raw), tanh(g_raw) and write df, dg, dx, dm in one streaming pass."""
    t = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    if t >= n_rows:
        return
    h_mask = h_offs < hidden_size

    dout = tl.load(dout_ptr + t * stride_dot + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    out_row_base = t * hidden_size
    if write_f != 0 or write_x != 0:
        f_raw = tl.load(f_raw_ptr + t * stride_ft + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        f = tanh(f_raw)
        if write_f != 0:
            x = tl.load(x_ptr + t * stride_xt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            df = (-dout * x) * (1.0 - f * f)
            tl.store(df_ptr + out_row_base + h_offs, df.to(df_ptr.dtype.element_ty), mask=h_mask)
        if write_x != 0:
            dx = dout * (1.0 - f)
            tl.store(dx_ptr + out_row_base + h_offs, dx.to(dx_ptr.dtype.element_ty), mask=h_mask)
    if write_g != 0 or write_m != 0:
        g_raw = tl.load(g_raw_ptr + t * stride_gt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        g = tanh(g_raw)
        if write_g != 0:
            m = tl.load(m_ptr + t * stride_mt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dg = (dout * m) * (1.0 - g * g)
            tl.store(dg_ptr + out_row_base + h_offs, dg.to(dg_ptr.dtype.element_ty), mask=h_mask)
        if write_m != 0:
            dm = dout * g
            tl.store(dm_ptr + out_row_base + h_offs, dm.to(dm_ptr.dtype.element_ty), mask=h_mask)


class _FusedMessageGateNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        m_2d: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        n_rows, hidden_size = x_2d.shape
        device = x_2d.device
        will_save = not torch.is_inference_mode_enabled() and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        if will_save:
            if x_2d.is_inference():
                x_2d = x_2d.clone()
            if m_2d.is_inference():
                m_2d = m_2d.clone()

        out = torch.empty((n_rows, 2 * hidden_size), device=device, dtype=out_dtype)
        inv_rms_x = torch.empty((n_rows,), device=device, dtype=torch.float32)
        inv_rms_m = torch.empty((n_rows,), device=device, dtype=torch.float32)

        with torch.cuda.device(device):
            _msg_gate_norm_cat_fwd_kernel[(n_rows, 2)](
                x_2d,
                m_2d,
                out,
                inv_rms_x,
                inv_rms_m,
                n_rows,
                hidden_size,
                x_2d.stride(0),
                m_2d.stride(0),
                out.stride(0),
                float(eps),
                BLOCK_H=_BLOCK_H,
            )

        ctx.save_for_backward(
            x_2d if ctx.needs_input_grad[0] else None,
            m_2d if ctx.needs_input_grad[1] else None,
            inv_rms_x if ctx.needs_input_grad[0] else None,
            inv_rms_m if ctx.needs_input_grad[1] else None,
        )
        ctx.meta = (n_rows, hidden_size, x_2d.dtype, m_2d.dtype, device)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, m_2d, inv_rms_x, inv_rms_m = ctx.saved_tensors
        n_rows, hidden_size, x_dtype, m_dtype, device = ctx.meta
        need_x = ctx.needs_input_grad[0]
        need_m = ctx.needs_input_grad[1]
        if not (need_x or need_m):
            return None, None, None, None

        dout = _flatten_rows_zero_copy(grad_out, n_rows, 2 * hidden_size)
        dx = torch.empty((n_rows, hidden_size), device=device, dtype=x_dtype) if need_x else None
        dm = torch.empty((n_rows, hidden_size), device=device, dtype=m_dtype) if need_m else None

        # Reuse same-device pointers on inactive halves (the kernel returns before any load/store on inactive halves).
        x_arg = x_2d if need_x else m_2d
        m_arg = m_2d if need_m else x_2d
        inv_x_arg = inv_rms_x if need_x else inv_rms_m
        inv_m_arg = inv_rms_m if need_m else inv_rms_x
        dx_arg = dx if need_x else dm
        dm_arg = dm if need_m else dx

        with torch.cuda.device(device):
            _msg_gate_norm_cat_bwd_kernel[(n_rows, 2)](
                dout,
                x_arg,
                m_arg,
                inv_x_arg,
                inv_m_arg,
                dx_arg,
                dm_arg,
                n_rows,
                hidden_size,
                x_arg.stride(0),
                m_arg.stride(0),
                dout.stride(0),
                int(need_x),
                int(need_m),
                BLOCK_H=_BLOCK_H,
            )

        return dx, dm, None, None


class _FusedMessageGateBlend(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        f_raw_2d: torch.Tensor,
        g_raw_2d: torch.Tensor,
        x_2d: torch.Tensor,
        m_2d: torch.Tensor,
    ) -> torch.Tensor:
        n_rows, hidden_size = x_2d.shape
        device = x_2d.device
        will_save = not torch.is_inference_mode_enabled() and any(ctx.needs_input_grad)
        if will_save:
            if f_raw_2d.is_inference():
                f_raw_2d = f_raw_2d.clone()
            if g_raw_2d.is_inference():
                g_raw_2d = g_raw_2d.clone()
            if x_2d.is_inference():
                x_2d = x_2d.clone()
            if m_2d.is_inference():
                m_2d = m_2d.clone()

        out = torch.empty((n_rows, hidden_size), device=device, dtype=torch.float32)
        with torch.cuda.device(device):
            _msg_gate_blend_fwd_kernel[(n_rows, triton.cdiv(hidden_size, _BLOCK_H))](
                f_raw_2d,
                g_raw_2d,
                x_2d,
                m_2d,
                out,
                n_rows,
                hidden_size,
                f_raw_2d.stride(0),
                g_raw_2d.stride(0),
                x_2d.stride(0),
                m_2d.stride(0),
                out.stride(0),
                BLOCK_H=_BLOCK_H,
            )

        ctx.save_for_backward(
            f_raw_2d if (ctx.needs_input_grad[0] or ctx.needs_input_grad[2]) else None,
            g_raw_2d if (ctx.needs_input_grad[1] or ctx.needs_input_grad[3]) else None,
            x_2d if ctx.needs_input_grad[0] else None,
            m_2d if ctx.needs_input_grad[1] else None,
        )
        ctx.meta = (n_rows, hidden_size, f_raw_2d.dtype, g_raw_2d.dtype, x_2d.dtype, m_2d.dtype, device)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        f_raw_2d, g_raw_2d, x_2d, m_2d = ctx.saved_tensors
        n_rows, hidden_size, f_dtype, g_dtype, x_dtype, m_dtype, device = ctx.meta
        need_f, need_g, need_x, need_m = ctx.needs_input_grad
        if not (need_f or need_g or need_x or need_m):
            return None, None, None, None

        dout = _flatten_rows_zero_copy(grad_out.float(), n_rows, hidden_size)
        df = torch.empty((n_rows, hidden_size), device=device, dtype=f_dtype) if need_f else None
        dg = torch.empty((n_rows, hidden_size), device=device, dtype=g_dtype) if need_g else None
        dx = torch.empty((n_rows, hidden_size), device=device, dtype=x_dtype) if need_x else None
        dm = torch.empty((n_rows, hidden_size), device=device, dtype=m_dtype) if need_m else None

        # Use same-dtype placeholders only for inactive outputs whose dtype differs from active outputs.
        f_arg = f_raw_2d if f_raw_2d is not None else dout
        g_arg = g_raw_2d if g_raw_2d is not None else dout
        x_arg = x_2d if x_2d is not None else dout
        m_arg = m_2d if m_2d is not None else dout
        df_arg = df if need_f else f_arg
        dg_arg = dg if need_g else g_arg
        dx_arg = dx if need_x else x_arg
        dm_arg = dm if need_m else m_arg

        with torch.cuda.device(device):
            _msg_gate_blend_bwd_kernel[(n_rows, triton.cdiv(hidden_size, _BLOCK_H))](
                dout,
                f_arg,
                g_arg,
                x_arg,
                m_arg,
                df_arg,
                dg_arg,
                dx_arg,
                dm_arg,
                n_rows,
                hidden_size,
                dout.stride(0),
                f_arg.stride(0),
                g_arg.stride(0),
                x_arg.stride(0),
                m_arg.stride(0),
                int(need_f),
                int(need_g),
                int(need_x),
                int(need_m),
                BLOCK_H=_BLOCK_H,
            )

        return df, dg, dx, dm


def can_use_fused_message_gate(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_dtype: torch.dtype,
) -> bool:
    if (
        not message_gate_kernel_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not hidden_states.is_cuda
        or message.device != hidden_states.device
        or not (_is_plain_tensor(hidden_states) and _is_plain_tensor(message))
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or message.dtype not in _SUPPORTED_DTYPES
        or down_dtype not in _SUPPORTED_DTYPES
        or hidden_states.shape != message.shape
        or hidden_states.ndim < 1
    ):
        return False
    hidden_size = hidden_states.shape[-1]
    n_rows = math.prod(hidden_states.shape[:-1])
    return _grid_fits_norm_cat(n_rows, hidden_size) and _grid_fits_blend(n_rows, hidden_size)


def fused_message_gate_norm_cat(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    *,
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute ``torch.cat([rms_norm(x.float()), rms_norm(m.float())], dim=-1).to(out_dtype)`` in one Triton kernel."""
    leading = hidden_states.shape[:-1]
    hidden_size = hidden_states.shape[-1]
    n_rows = math.prod(leading)
    if n_rows == 0 or not hidden_states.is_cuda:
        xf, mf = hidden_states.float(), message.float()
        xn = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
        mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
        return torch.cat([xn, mn], dim=-1).to(out_dtype)
    x_2d = _flatten_rows_zero_copy(hidden_states, n_rows, hidden_size)
    m_2d = _flatten_rows_zero_copy(message, n_rows, hidden_size)
    return _FusedMessageGateNormCat.apply(x_2d, m_2d, float(eps), out_dtype).reshape(*leading, 2 * hidden_size)


def fused_message_gate_blend(
    forget_raw: torch.Tensor,
    message_raw: torch.Tensor,
    hidden_states: torch.Tensor,
    message: torch.Tensor,
) -> torch.Tensor:
    """Compute ``(1 - tanh(forget_raw.float())) * hidden_states.float() + tanh(message_raw.float()) * message.float()``
    in one streaming Triton kernel, returning FP32."""
    leading = hidden_states.shape[:-1]
    hidden_size = hidden_states.shape[-1]
    n_rows = math.prod(leading)
    if (
        n_rows == 0
        or not hidden_states.is_cuda
        or not (_is_plain_tensor(forget_raw) and _is_plain_tensor(message_raw))
        or forget_raw.dtype not in _SUPPORTED_DTYPES
        or message_raw.dtype not in _SUPPORTED_DTYPES
        or forget_raw.device != hidden_states.device
        or message_raw.device != hidden_states.device
        or forget_raw.shape != hidden_states.shape
        or message_raw.shape != hidden_states.shape
    ):
        return (1.0 - torch.tanh(forget_raw.float())) * hidden_states.float() + torch.tanh(
            message_raw.float()
        ) * message.float()
    f_2d = _flatten_rows_zero_copy(forget_raw, n_rows, hidden_size)
    g_2d = _flatten_rows_zero_copy(message_raw, n_rows, hidden_size)
    x_2d = _flatten_rows_zero_copy(hidden_states, n_rows, hidden_size)
    m_2d = _flatten_rows_zero_copy(message, n_rows, hidden_size)
    return _FusedMessageGateBlend.apply(f_2d, g_2d, x_2d, m_2d).reshape(*leading, hidden_size)


def warm_message_gate_kernels(
    *,
    device: torch.device,
    state_dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16),
    proj_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
) -> None:
    """Compile forward and backward Triton binaries for the message gate's state and projection dtype pairs."""
    if device.type != "cuda" or not message_gate_kernel_enabled():
        return
    with (
        torch.cuda.device(device),
        torch.autocast("cuda", enabled=False),
        torch.inference_mode(False),
        torch.enable_grad(),
    ):
        for state_dtype in state_dtypes:
            for proj_dtype in proj_dtypes:
                x = torch.zeros((2, 16), device=device, dtype=state_dtype, requires_grad=True)
                m = torch.zeros((2, 16), device=device, dtype=state_dtype, requires_grad=True)
                cat = fused_message_gate_norm_cat(x, m, eps=1e-6, out_dtype=proj_dtype)
                cat.sum().backward()

                x2 = torch.zeros((2, 16), device=device, dtype=state_dtype, requires_grad=True)
                m2 = torch.zeros((2, 16), device=device, dtype=state_dtype, requires_grad=True)
                f_raw = torch.zeros((2, 16), device=device, dtype=proj_dtype, requires_grad=True)
                g_raw = torch.zeros((2, 16), device=device, dtype=proj_dtype, requires_grad=True)
                out = fused_message_gate_blend(f_raw, g_raw, x2, m2)
                out.sum().backward()
