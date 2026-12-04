"""Fused Triton RMSNorm kernels for Muse Glimmer: standalone centered/standard/weightless RMSNorm,
post-norm + residual add, and post-norm + residual add + pre-norm preserving bf16 branch rounding."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_MAX_SINGLE_PASS_D = 8192
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DW_GROUPS = 64


def muse_glimmer_fast_enabled() -> bool:
    """Whether Muse Glimmer's fused Triton norms, SwiGLU, attention ops, and LoRA combine run on CUDA."""
    return env_flag("HALO_MUSE_GLIMMER_FAST", True)


def is_plain_tensor(tensor: torch.Tensor) -> bool:
    t = type(tensor)
    return t is torch.Tensor or (t is torch.nn.Parameter and type(tensor.data) is torch.Tensor)


def _num_warps_for_block(block_d: int) -> int:
    if block_d >= 4096:
        return 16
    if block_d >= 1024:
        return 8
    return 4


def _as_2d_rows(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.resolve_neg() if tensor.is_neg() else tensor
    dim = t.shape[-1]
    if t.ndim == 2:
        flat = t
    elif t.ndim == 3 and t.is_contiguous():
        flat = t.view(t.shape[0] * t.shape[1], dim)
    else:
        n_rows = math.prod(t.shape[:-1])
        try:
            flat = t.view(n_rows, dim)
        except RuntimeError:
            flat = t.reshape(n_rows, dim)
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    return flat


def _can_use_norm_kernel(*tensors: torch.Tensor | None, dim: int) -> bool:
    if (
        not muse_glimmer_fast_enabled()
        or dim <= 0
        or dim > _MAX_SINGLE_PASS_D
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
    ):
        return False
    device = None
    for t in tensors:
        if t is None:
            continue
        if not t.is_cuda or not is_plain_tensor(t) or t.dtype not in _SUPPORTED_DTYPES:
            return False
        if device is None:
            device = t.device
        elif t.device != device:
            return False
    return device is not None


# Specialize on dim and strides (constant per model, e.g. 6656 = 52*128) so Triton emits 128-bit vectorized loads.
@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    dim: tl.int64,
    stride_x: tl.int64,
    stride_y: tl.int64,
    eps,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / dim + eps
    rstd = tl.rsqrt(mean_sq)
    tl.store(rstd_ptr + row, rstd)
    out = x * rstd
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        out = out * (1.0 + w) if CENTERED else out * w
    tl.store(y_ptr + row * stride_y + cols, out.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    n_rows,
    dim: tl.int64,
    stride_x: tl.int64,
    stride_dy: tl.int64,
    stride_dx: tl.int64,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    DW_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_WEIGHT:
        if COMPUTE_DW:
            grp = row % DW_GROUPS
            tl.atomic_add(dw_partial_ptr + grp * dim + cols, dy * (x * rstd), mask=mask)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w_eff = (1.0 + w) if CENTERED else w
        m = dy * w_eff
    else:
        m = dy
    c = (tl.sum(m * x, axis=0) / dim) * (rstd * rstd)
    dx = rstd * (m - c * x)
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _post_norm_res_add_fwd_kernel(
    res_ptr,
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    dim: tl.int64,
    stride_res: tl.int64,
    stride_x: tl.int64,
    stride_out: tl.int64,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
    tl.store(rstd_ptr + row, rstd)
    # Round normalized branch to residual dtype BEFORE residual addition to match eager bf16 semantics.
    y_norm = ((x * rstd) * (1.0 + w)).to(out_ptr.dtype.element_ty).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    out = (res + y_norm).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _post_norm_res_pre_norm_fwd_kernel(
    res_ptr,
    x_ptr,
    w_post_ptr,
    w_pre_ptr,
    mid_ptr,
    pre_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    n_rows,
    dim: tl.int64,
    stride_res: tl.int64,
    stride_x: tl.int64,
    stride_mid: tl.int64,
    stride_pre: tl.int64,
    eps_post,
    eps_pre,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_post = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)
    y_norm = ((x * rstd_post) * (1.0 + w_post)).to(mid_ptr.dtype.element_ty).to(tl.float32)

    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    mid_cast = (res + y_norm).to(mid_ptr.dtype.element_ty)
    tl.store(mid_ptr + row * stride_mid + cols, mid_cast, mask=mask)

    mid = mid_cast.to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_pre = tl.rsqrt(tl.sum(mid * mid, axis=0) / dim + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    pre = ((mid * rstd_pre) * (1.0 + w_pre)).to(pre_ptr.dtype.element_ty)
    tl.store(pre_ptr + row * stride_pre + cols, pre, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _post_norm_res_pre_norm_bwd_kernel(
    dmid_ptr,
    dpre_ptr,
    x_ptr,
    mid_ptr,
    w_post_ptr,
    w_pre_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dres_ptr,
    dx_ptr,
    dw_post_partial_ptr,
    dw_pre_partial_ptr,
    n_rows,
    dim: tl.int64,
    stride_x: tl.int64,
    stride_mid: tl.int64,
    stride_dmid: tl.int64,
    stride_dpre: tl.int64,
    stride_dres: tl.int64,
    stride_dx: tl.int64,
    HAS_DMID: tl.constexpr,
    HAS_DPRE: tl.constexpr,
    COMPUTE_DW_POST: tl.constexpr,
    COMPUTE_DW_PRE: tl.constexpr,
    DW_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    if HAS_DPRE:
        rstd_pre = tl.load(rstd_pre_ptr + row).to(tl.float32)
        mid = tl.load(mid_ptr + row * stride_mid + cols, mask=mask, other=0.0).to(tl.float32)
        dpre = tl.load(dpre_ptr + row * stride_dpre + cols, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DW_PRE:
            grp = row % DW_GROUPS
            tl.atomic_add(dw_pre_partial_ptr + grp * dim + cols, dpre * (mid * rstd_pre), mask=mask)
        w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        m_pre = dpre * (1.0 + w_pre)
        c_pre = (tl.sum(m_pre * mid, axis=0) / dim) * (rstd_pre * rstd_pre)
        # Match eager bf16 boundary between pre_norm backward and residual gradient accumulation.
        dmid_from_pre = (rstd_pre * (m_pre - c_pre * mid)).to(dres_ptr.dtype.element_ty).to(tl.float32)
    else:
        dmid_from_pre = tl.zeros([BLOCK_D], dtype=tl.float32)

    if HAS_DMID:
        dmid_in = tl.load(dmid_ptr + row * stride_dmid + cols, mask=mask, other=0.0).to(tl.float32)
        dmid_tot_cast = (dmid_in + dmid_from_pre).to(dres_ptr.dtype.element_ty)
    else:
        dmid_tot_cast = dmid_from_pre.to(dres_ptr.dtype.element_ty)

    tl.store(dres_ptr + row * stride_dres + cols, dmid_tot_cast, mask=mask)

    dmid_tot = dmid_tot_cast.to(tl.float32)
    rstd_post = tl.load(rstd_post_ptr + row).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DW_POST:
        grp = row % DW_GROUPS
        tl.atomic_add(dw_post_partial_ptr + grp * dim + cols, dmid_tot * (x * rstd_post), mask=mask)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    m_post = dmid_tot * (1.0 + w_post)
    c_post = (tl.sum(m_post * x, axis=0) / dim) * (rstd_post * rstd_post)
    dx = rstd_post * (m_post - c_post * x)
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedMuseRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, centered: bool) -> torch.Tensor:
        shape = x.shape
        x_2d = _as_2d_rows(x)
        n_rows, dim = x_2d.shape
        y = torch.empty((n_rows, dim), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        has_weight = weight is not None
        w_1d = weight if (has_weight and weight.is_contiguous()) else (weight.contiguous() if has_weight else x_2d)
        if n_rows > 0:
            _rms_norm_fwd_kernel[(n_rows,)](
                x_2d,
                w_1d,
                y,
                rstd,
                n_rows,
                dim,
                x_2d.stride(0),
                y.stride(0),
                float(eps),
                HAS_WEIGHT=has_weight,
                CENTERED=centered,
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )
        ctx.save_for_backward(x_2d, w_1d if has_weight else None, rstd)
        ctx.shape = shape
        ctx.centered = centered
        ctx.has_weight = has_weight
        return y.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        dy_2d = _as_2d_rows(grad_out)
        n_rows, dim = x_2d.shape
        dx = torch.empty((n_rows, dim), device=x_2d.device, dtype=x_2d.dtype)
        compute_dw = ctx.has_weight and ctx.needs_input_grad[1]
        dw_partial = (
            torch.zeros((_DW_GROUPS, dim), device=x_2d.device, dtype=torch.float32) if compute_dw else x_2d
        )
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _rms_norm_bwd_kernel[(n_rows,)](
                dy_2d,
                x_2d,
                w_1d if ctx.has_weight else x_2d,
                rstd,
                dx,
                dw_partial,
                n_rows,
                dim,
                x_2d.stride(0),
                dy_2d.stride(0),
                dx.stride(0),
                HAS_WEIGHT=ctx.has_weight,
                CENTERED=ctx.centered,
                COMPUTE_DW=compute_dw,
                DW_GROUPS=_DW_GROUPS,
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )
        dw = dw_partial.sum(dim=0).to(w_1d.dtype) if compute_dw else None
        return dx.view(ctx.shape), dw, None, None


class _FusedPostNormResAdd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        shape = x.shape
        res_2d = _as_2d_rows(residual)
        x_2d = _as_2d_rows(x)
        w_1d = weight if weight.is_contiguous() else weight.contiguous()
        n_rows, dim = x_2d.shape
        out = torch.empty((n_rows, dim), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _post_norm_res_add_fwd_kernel[(n_rows,)](
                res_2d,
                x_2d,
                w_1d,
                out,
                rstd,
                n_rows,
                dim,
                res_2d.stride(0),
                x_2d.stride(0),
                out.stride(0),
                float(eps),
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        dy_2d = _as_2d_rows(grad_out)
        n_rows, dim = x_2d.shape
        dx = torch.empty((n_rows, dim), device=x_2d.device, dtype=x_2d.dtype)
        compute_dw = ctx.needs_input_grad[2]
        dw_partial = (
            torch.zeros((_DW_GROUPS, dim), device=x_2d.device, dtype=torch.float32) if compute_dw else x_2d
        )
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _rms_norm_bwd_kernel[(n_rows,)](
                dy_2d,
                x_2d,
                w_1d,
                rstd,
                dx,
                dw_partial,
                n_rows,
                dim,
                x_2d.stride(0),
                dy_2d.stride(0),
                dx.stride(0),
                HAS_WEIGHT=True,
                CENTERED=True,
                COMPUTE_DW=compute_dw,
                DW_GROUPS=_DW_GROUPS,
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )
        dw = dw_partial.sum(dim=0).to(w_1d.dtype) if compute_dw else None
        dres = grad_out if ctx.needs_input_grad[0] else None
        return dres, dx.view(ctx.shape), dw, None


class _FusedPostNormResPreNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        w_post: torch.Tensor,
        w_pre: torch.Tensor,
        eps_post: float,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        shape = x.shape
        res_2d = _as_2d_rows(residual)
        x_2d = _as_2d_rows(x)
        wp = w_post if w_post.is_contiguous() else w_post.contiguous()
        wr = w_pre if w_pre.is_contiguous() else w_pre.contiguous()
        n_rows, dim = x_2d.shape
        mid = torch.empty((n_rows, dim), device=x.device, dtype=x.dtype)
        pre = torch.empty((n_rows, dim), device=x.device, dtype=x.dtype)
        rstd_post = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        rstd_pre = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _post_norm_res_pre_norm_fwd_kernel[(n_rows,)](
                res_2d,
                x_2d,
                wp,
                wr,
                mid,
                pre,
                rstd_post,
                rstd_pre,
                n_rows,
                dim,
                res_2d.stride(0),
                x_2d.stride(0),
                mid.stride(0),
                pre.stride(0),
                float(eps_post),
                float(eps_pre),
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )
        ctx.save_for_backward(x_2d, mid, wp, wr, rstd_post, rstd_pre)
        ctx.shape = shape
        return mid.view(shape), pre.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mid: torch.Tensor | None, grad_pre: torch.Tensor | None):
        x_2d, mid_2d, wp, wr, rstd_post, rstd_pre = ctx.saved_tensors
        n_rows, dim = x_2d.shape
        has_dmid = grad_mid is not None
        has_dpre = grad_pre is not None
        if not has_dmid and not has_dpre:
            return None, None, None, None, None, None
        dmid_2d = _as_2d_rows(grad_mid) if has_dmid else x_2d
        dpre_2d = _as_2d_rows(grad_pre) if has_dpre else x_2d
        dres = torch.empty((n_rows, dim), device=x_2d.device, dtype=x_2d.dtype)
        dx = torch.empty((n_rows, dim), device=x_2d.device, dtype=x_2d.dtype)
        compute_dw_post = ctx.needs_input_grad[2]
        compute_dw_pre = ctx.needs_input_grad[3] and has_dpre
        dw_post_partial = (
            torch.zeros((_DW_GROUPS, dim), device=x_2d.device, dtype=torch.float32) if compute_dw_post else x_2d
        )
        dw_pre_partial = (
            torch.zeros((_DW_GROUPS, dim), device=x_2d.device, dtype=torch.float32) if compute_dw_pre else x_2d
        )
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _post_norm_res_pre_norm_bwd_kernel[(n_rows,)](
                dmid_2d,
                dpre_2d,
                x_2d,
                mid_2d,
                wp,
                wr,
                rstd_post,
                rstd_pre,
                dres,
                dx,
                dw_post_partial,
                dw_pre_partial,
                n_rows,
                dim,
                x_2d.stride(0),
                mid_2d.stride(0),
                dmid_2d.stride(0),
                dpre_2d.stride(0),
                dres.stride(0),
                dx.stride(0),
                HAS_DMID=has_dmid,
                HAS_DPRE=has_dpre,
                COMPUTE_DW_POST=compute_dw_post,
                COMPUTE_DW_PRE=compute_dw_pre,
                DW_GROUPS=_DW_GROUPS,
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )
        dw_post = dw_post_partial.sum(dim=0).to(wp.dtype) if compute_dw_post else None
        dw_pre = dw_pre_partial.sum(dim=0).to(wr.dtype) if compute_dw_pre else None
        return (
            dres.view(ctx.shape) if ctx.needs_input_grad[0] else None,
            dx.view(ctx.shape) if ctx.needs_input_grad[1] else None,
            dw_post,
            dw_pre,
            None,
            None,
        )


def _eager_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).type_as(x)


def _eager_muse_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        out = out * weight.float()
    return out.type_as(x)


def _det_trainable_blocked(*weights: torch.Tensor | None) -> bool:
    """Fall back to deterministic eager backward when atomic_add weight gradients would violate deterministic mode."""
    return torch.are_deterministic_algorithms_enabled() and any(
        w is not None and w.requires_grad for w in weights
    )


def fused_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Muse Glimmer centered RMSNorm: ``((x * rsqrt(mean(x^2)+eps)) * (1 + w)).to(x.dtype)``."""
    if (
        not _can_use_norm_kernel(x, weight, dim=x.shape[-1])
        or _det_trainable_blocked(weight)
        or weight.ndim != 1
        or weight.shape[0] != x.shape[-1]
    ):
        return _eager_centered_rms_norm(x, weight, eps)
    return _FusedMuseRMSNorm.apply(x, weight, float(eps), True)


def fused_muse_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Muse Glimmer standard or weightless RMSNorm in fp32 stats, cast back to ``x.dtype``."""
    if (
        not _can_use_norm_kernel(x, weight, dim=x.shape[-1])
        or _det_trainable_blocked(weight)
        or (weight is not None and (weight.ndim != 1 or weight.shape[0] != x.shape[-1]))
    ):
        return _eager_muse_rms_norm(x, weight, eps)
    return _FusedMuseRMSNorm.apply(x, weight, float(eps), False)


def fused_post_norm_res_add(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """``residual + centered_rms_norm(x, weight, eps)`` with exact bf16 branch rounding before add."""
    if (
        not _can_use_norm_kernel(residual, x, weight, dim=x.shape[-1])
        or _det_trainable_blocked(weight)
        or residual.shape != x.shape
        or residual.dtype != x.dtype
        or weight.ndim != 1
        or weight.shape[0] != x.shape[-1]
    ):
        return residual + _eager_centered_rms_norm(x, weight, eps)
    return _FusedPostNormResAdd.apply(residual, x, weight, float(eps))


def fused_post_norm_res_pre_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``mid = residual + centered_rms_norm(x, w_post, eps_post); pre = centered_rms_norm(mid, w_pre, eps_pre)``."""
    if (
        not _can_use_norm_kernel(residual, x, w_post, w_pre, dim=x.shape[-1])
        or _det_trainable_blocked(w_post, w_pre)
        or residual.shape != x.shape
        or residual.dtype != x.dtype
        or w_post.ndim != 1
        or w_pre.ndim != 1
        or w_post.shape[0] != x.shape[-1]
        or w_pre.shape[0] != x.shape[-1]
    ):
        mid = residual + _eager_centered_rms_norm(x, w_post, eps_post)
        return mid, _eager_centered_rms_norm(mid, w_pre, eps_pre)
    return _FusedPostNormResPreNorm.apply(residual, x, w_post, w_pre, float(eps_post), float(eps_pre))


def warm_muse_norm_kernels(
    *,
    device: torch.device,
    hidden_size: int,
    head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    weight_requires_grad: bool | None = None,
) -> None:
    """Compile all Muse Glimmer norm Triton kernels (fwd + bwd, frozen + trainable) without advancing RNG."""
    if device.type != "cuda" or not muse_glimmer_fast_enabled():
        return
    grad_modes = (False, True) if weight_requires_grad is None else (bool(weight_requires_grad),)
    with (
        torch.cuda.device(device),
        torch.autocast("cuda", enabled=False),
        torch.inference_mode(False),
        torch.enable_grad(),
    ):
        for dim in sorted({hidden_size, head_dim}):
            if dim <= 0 or dim > _MAX_SINGLE_PASS_D:
                continue
            x = torch.zeros((2, dim), device=device, dtype=dtype, requires_grad=True)
            fused_muse_rms_norm(x, None, 1e-5).sum().backward()
            x.grad = None

            for w_grad in grad_modes:
                if w_grad and torch.are_deterministic_algorithms_enabled():
                    continue
                w = torch.zeros((dim,), device=device, dtype=dtype, requires_grad=w_grad)
                fused_centered_rms_norm(x, w, 1e-5).sum().backward()
                x.grad = None
                w.grad = None

                fused_muse_rms_norm(x, w, 1e-5).sum().backward()
                x.grad = None
                w.grad = None

        if 0 < hidden_size <= _MAX_SINGLE_PASS_D:
            res = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
            x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
            for w_grad in grad_modes:
                if w_grad and torch.are_deterministic_algorithms_enabled():
                    continue
                wp = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=w_grad)
                wr = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=w_grad)
                fused_post_norm_res_add(res, x, wp, 1e-8).sum().backward()
                res.grad = x.grad = wp.grad = None

                mid, pre = fused_post_norm_res_pre_norm(res, x, wp, wr, 1e-8, 1e-5)
                (mid.sum() + pre.sum()).backward()
                res.grad = x.grad = wp.grad = wr.grad = None
