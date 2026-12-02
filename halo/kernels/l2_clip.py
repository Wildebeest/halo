"""Fused streaming Triton kernels for Inkling 2's per-head ``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip``,
``UnweightedRMSNorm``, and ``GatedOutputProjection`` (``sigmoid(gate) * x``). Multi-row vectorized fast path for
16-aligned power-of-two head dims ``{16, 32, 64, 128}`` and generic single-pass/tiled fallback for other widths."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_FAST_MULTI_ROW_CONFIG: dict[int, tuple[int, int]] = {
    16: (64, 4),
    32: (32, 4),
    64: (16, 4),
    128: (8, 4),
}
_SINGLE_PASS_MAX_D = 256
_TILED_BLOCK_D = 512
_SIGMOID_MUL_BLOCK = 1024
_MAX_GRID_X = (1 << 31) - 1
_MAX_GRID_YZ = 65535
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_L2_CLIP_EPS = 1e-6


def l2_clip_kernel_enabled() -> bool:
    """Whether Inkling 2's L2Clip, UnweightedRMSNorm, and GatedOutputProjection use fused Triton kernels on CUDA."""
    return env_flag("HALO_L2_CLIP_KERNEL", default=True)


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    t = type(tensor)
    if t is torch.Tensor:
        return True
    return t is torch.nn.Parameter and type(tensor.data) is torch.Tensor


def _flatten_rows_zero_copy(tensor: torch.Tensor, n_rows: int, dim: int) -> torch.Tensor:
    t = tensor.resolve_neg() if tensor.is_neg() else tensor
    try:
        flat = t.view(n_rows, dim)
    except RuntimeError:
        flat = t.reshape(n_rows, dim)
    if flat.numel() > 0:
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        if (flat.data_ptr() % 16) != 0:
            # `.contiguous()` is a no-op on already-contiguous offset slices; clone to guarantee 16-byte alignment.
            flat = flat.clone(memory_format=torch.contiguous_format)
    return flat


def _ensure_contiguous_aligned(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.resolve_neg() if tensor.is_neg() else tensor
    if not t.is_contiguous():
        t = t.contiguous()
    if t.numel() > 0 and (t.data_ptr() % 16) != 0:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def _is_aligned_2d(tensor: torch.Tensor) -> bool:
    return (tensor.data_ptr() % 16) == 0 and (tensor.stride(0) % 16) == 0 and tensor.stride(1) == 1


@triton.jit(do_not_specialize=["n_rows"])
def _unweighted_rms_norm_fast_fwd_kernel(
    x_ptr,
    out_ptr,
    inv_rms_ptr,
    n_rows,
    dim: tl.int64,
    stride_xt: tl.int64,
    stride_ot: tl.int64,
    eps,
    ROWS_PER_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Multi-row exact-D vectorized unweighted RMSNorm forward (dim == BLOCK_D, 16-aligned strides)."""
    rows = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK).to(tl.int64)
    row_mask = rows < n_rows
    d_offs = tl.arange(0, BLOCK_D)
    x = tl.load(x_ptr + rows[:, None] * stride_xt + d_offs[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / dim + eps)
    tl.store(inv_rms_ptr + rows, inv_rms, mask=row_mask)
    tl.store(
        out_ptr + rows[:, None] * stride_ot + d_offs[None, :],
        (x * inv_rms[:, None]).to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


@triton.jit(do_not_specialize=["n_rows"])
def _unweighted_rms_norm_fast_bwd_kernel(
    dout_ptr,
    x_ptr,
    inv_rms_ptr,
    dx_ptr,
    n_rows,
    dim: tl.int64,
    stride_xt: tl.int64,
    stride_dot: tl.int64,
    stride_dxt: tl.int64,
    ROWS_PER_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Multi-row exact-D vectorized unweighted RMSNorm backward (dim == BLOCK_D, 16-aligned strides)."""
    rows = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK).to(tl.int64)
    row_mask = rows < n_rows
    d_offs = tl.arange(0, BLOCK_D)
    inv_rms = tl.load(inv_rms_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + rows[:, None] * stride_xt + d_offs[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + rows[:, None] * stride_dot + d_offs[None, :], mask=row_mask[:, None], other=0.0).to(
        tl.float32
    )
    c_val = (tl.sum(dy * x, axis=1) / dim) * (inv_rms * inv_rms)
    dx = inv_rms[:, None] * (dy - c_val[:, None] * x)
    tl.store(
        dx_ptr + rows[:, None] * stride_dxt + d_offs[None, :],
        dx.to(dx_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


@triton.jit(do_not_specialize=["n_rows", "dim", "stride_xt", "stride_ot"])
def _unweighted_rms_norm_fwd_kernel(
    x_ptr,
    out_ptr,
    inv_rms_ptr,
    n_rows,
    dim: tl.int64,
    stride_xt: tl.int64,
    stride_ot: tl.int64,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Per row: y = (x.f32 * rsqrt(mean(x.f32^2) + eps)).to(x.dtype)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    x_base = row * stride_xt
    o_base = row * stride_ot
    if SINGLE_PASS:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
        tl.store(inv_rms_ptr + row, inv_rms)
        tl.store(out_ptr + o_base + d_offs, (x * inv_rms).to(out_ptr.dtype.element_ty), mask=d_mask)
    else:
        sq = tl.zeros((), dtype=tl.float32)
        for d0 in range(0, dim, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            sq += tl.sum(x * x, axis=0)
        inv_rms = tl.rsqrt(sq / dim + eps)
        tl.store(inv_rms_ptr + row, inv_rms)
        for d0 in range(0, dim, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + o_base + d_offs, (x * inv_rms).to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=["n_rows", "dim", "stride_xt", "stride_dot", "stride_dxt"])
def _unweighted_rms_norm_bwd_kernel(
    dout_ptr,
    x_ptr,
    inv_rms_ptr,
    dx_ptr,
    n_rows,
    dim: tl.int64,
    stride_xt: tl.int64,
    stride_dot: tl.int64,
    stride_dxt: tl.int64,
    SINGLE_PASS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Per row: exact FP32 unweighted RMSNorm backward into dx."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
    x_base = row * stride_xt
    do_base = row * stride_dot
    dx_base = row * stride_dxt
    if SINGLE_PASS:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + do_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        c_val = (tl.sum(dy * x, axis=0) / dim) * (inv_rms * inv_rms)
        dx = inv_rms * (dy - c_val * x)
        tl.store(dx_ptr + dx_base + d_offs, dx.to(dx_ptr.dtype.element_ty), mask=d_mask)
    else:
        dot = tl.zeros((), dtype=tl.float32)
        for d0 in range(0, dim, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dy = tl.load(dout_ptr + do_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dot += tl.sum(dy * x, axis=0)
        c_val = (dot / dim) * (inv_rms * inv_rms)
        for d0 in range(0, dim, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dy = tl.load(dout_ptr + do_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dx = inv_rms * (dy - c_val * x)
            tl.store(dx_ptr + dx_base + d_offs, dx.to(dx_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "num_heads",
        "seq_len",
        "pos_rows",
        "stride_pb",
        "stride_pt",
    ]
)
def _l2_clip_fast_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    n_rows,
    num_heads,
    seq_len,
    pos_rows,
    stride_xt: tl.int64,
    stride_sh: tl.int64,
    stride_pb: tl.int64,
    stride_pt: tl.int64,
    stride_ot: tl.int64,
    threshold,
    alpha,
    n_floor,
    EPS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Multi-row exact-D vectorized L2Clip / ScaledL2Clip / LogScaledL2Clip forward."""
    rows = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK).to(tl.int64)
    row_mask = rows < n_rows

    zero_i64 = tl.zeros((), dtype=tl.int64)
    nh_i64 = zero_i64 + num_heads
    h_idx = rows % nh_i64
    tok_idx = rows // nh_i64

    if HAS_LOG_SCALE:
        s_i64 = zero_i64 + seq_len
        b_idx = tok_idx // s_i64
        t_idx = tok_idx - b_idx * s_i64
        b_pos = tl.where(pos_rows == 1, zero_i64, b_idx)
        pos = tl.load(pos_ptr + b_pos * stride_pb + t_idx * stride_pt, mask=row_mask, other=0).to(tl.float32)
        log_s = 1.0 + alpha * tl.log(tl.maximum((pos + 1.0) / n_floor, 1.0))

    d_offs = tl.arange(0, BLOCK_D)
    x = tl.load(x_ptr + rows[:, None] * stride_xt + d_offs[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h_idx[:, None] * stride_sh + d_offs[None, :], mask=row_mask[:, None], other=0.0).to(
            tl.float32
        )
        z = x * sc
    else:
        z = x

    r = tl.sqrt(tl.sum(z * z, axis=1))
    tl.store(norm_ptr + rows, r, mask=row_mask)
    raw = threshold / (r + EPS)
    factor = tl.where(raw != raw, raw, tl.minimum(raw, 1.0))
    y = z * factor[:, None]
    if HAS_LOG_SCALE:
        # Match upstream's intermediate input-dtype cast between l2_clip and log_scale in registers.
        y = y.to(out_ptr.dtype.element_ty).to(tl.float32) * log_s[:, None]
    tl.store(
        out_ptr + rows[:, None] * stride_ot + d_offs[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "num_heads",
        "seq_len",
        "pos_rows",
        "stride_pb",
        "stride_pt",
        "write_dx",
        "write_dz",
    ]
)
def _l2_clip_fast_bwd_kernel(
    dout_ptr,
    x_ptr,
    scale_ptr,
    pos_ptr,
    norm_ptr,
    dx_ptr,
    dz_ptr,
    n_rows,
    num_heads,
    seq_len,
    pos_rows,
    stride_xt: tl.int64,
    stride_dot: tl.int64,
    stride_sh: tl.int64,
    stride_pb: tl.int64,
    stride_pt: tl.int64,
    stride_dxt: tl.int64,
    stride_dzt: tl.int64,
    threshold,
    alpha,
    n_floor,
    write_dx,
    write_dz,
    EPS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Multi-row exact-D vectorized L2Clip / ScaledL2Clip / LogScaledL2Clip backward."""
    rows = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK).to(tl.int64)
    row_mask = rows < n_rows

    zero_i64 = tl.zeros((), dtype=tl.int64)
    nh_i64 = zero_i64 + num_heads
    h_idx = rows % nh_i64
    tok_idx = rows // nh_i64

    if HAS_LOG_SCALE:
        s_i64 = zero_i64 + seq_len
        b_idx = tok_idx // s_i64
        t_idx = tok_idx - b_idx * s_i64
        b_pos = tl.where(pos_rows == 1, zero_i64, b_idx)
        pos = tl.load(pos_ptr + b_pos * stride_pb + t_idx * stride_pt, mask=row_mask, other=0).to(tl.float32)
        log_s = 1.0 + alpha * tl.log(tl.maximum((pos + 1.0) / n_floor, 1.0))

    r = tl.load(norm_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    denom = r + EPS
    raw = threshold / denom
    # PyTorch clamp(max=1.0) passes subgradient 1.0 when raw <= 1.0; guard r > 0 to avoid 0/0.
    is_clipped = (raw <= 1.0) & (r > 0.0)
    factor = tl.where(raw != raw, raw, tl.minimum(raw, 1.0))
    inv_denom_r = tl.where(is_clipped, 1.0 / (denom * tl.where(r > 0.0, r, 1.0)), 0.0)

    d_offs = tl.arange(0, BLOCK_D)
    x = tl.load(x_ptr + rows[:, None] * stride_xt + d_offs[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + rows[:, None] * stride_dot + d_offs[None, :], mask=row_mask[:, None], other=0.0).to(
        tl.float32
    )
    if HAS_LOG_SCALE:
        dy = (dy * log_s[:, None]).to(x_ptr.dtype.element_ty).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h_idx[:, None] * stride_sh + d_offs[None, :], mask=row_mask[:, None], other=0.0).to(
            tl.float32
        )
        z = x * sc
    else:
        z = x

    dot = tl.sum(dy * z, axis=1)
    # Explicitly zero c_val on unclipped rows so huge finite dy never triggers inf * 0 -> NaN.
    c_val = tl.where(is_clipped, dot * inv_denom_r, 0.0)
    dz = factor[:, None] * (dy - c_val[:, None] * z)
    if write_dx != 0:
        dx = dz * sc if HAS_SCALE else dz
        tl.store(
            dx_ptr + rows[:, None] * stride_dxt + d_offs[None, :],
            dx.to(dx_ptr.dtype.element_ty),
            mask=row_mask[:, None],
        )
    if write_dz != 0:
        tl.store(dz_ptr + rows[:, None] * stride_dzt + d_offs[None, :], dz * x, mask=row_mask[:, None])


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "num_heads",
        "dim",
        "seq_len",
        "pos_rows",
        "stride_xt",
        "stride_sh",
        "stride_pb",
        "stride_pt",
        "stride_ot",
    ]
)
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    n_rows,
    num_heads,
    dim: tl.int64,
    seq_len,
    pos_rows,
    stride_xt: tl.int64,
    stride_sh: tl.int64,
    stride_pb: tl.int64,
    stride_pt: tl.int64,
    stride_ot: tl.int64,
    threshold,
    alpha,
    n_floor,
    EPS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused L2Clip / ScaledL2Clip / LogScaledL2Clip forward with exact intermediate input-dtype cast."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    zero_i64 = tl.zeros((), dtype=tl.int64)
    nh_i64 = zero_i64 + num_heads
    h_idx = row % nh_i64
    tok_idx = row // nh_i64

    if HAS_LOG_SCALE:
        s_i64 = zero_i64 + seq_len
        b_idx = tok_idx // s_i64
        t_idx = tok_idx - b_idx * s_i64
        b_pos = tl.where(pos_rows == 1, zero_i64, b_idx)
        pos = tl.load(pos_ptr + b_pos * stride_pb + t_idx * stride_pt).to(tl.float32)
        log_s = 1.0 + alpha * tl.log(tl.maximum((pos + 1.0) / n_floor, 1.0))

    x_base = row * stride_xt
    o_base = row * stride_ot
    s_base = h_idx * stride_sh

    if SINGLE_PASS:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(scale_ptr + s_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            z = x * sc
        else:
            z = x
        r = tl.sqrt(tl.sum(z * z, axis=0))
        tl.store(norm_ptr + row, r)
        raw = threshold / (r + EPS)
        factor = tl.where(raw != raw, raw, tl.minimum(raw, 1.0))
        y = z * factor
        if HAS_LOG_SCALE:
            # Match upstream's intermediate input-dtype cast between l2_clip and log_scale in registers.
            y = y.to(out_ptr.dtype.element_ty).to(tl.float32) * log_s
        tl.store(out_ptr + o_base + d_offs, y.to(out_ptr.dtype.element_ty), mask=d_mask)
    else:
        sq = tl.zeros((), dtype=tl.float32)
        for d0 in range(0, dim, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_SCALE:
                sc = tl.load(scale_ptr + s_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                z = x * sc
            else:
                z = x
            sq += tl.sum(z * z, axis=0)
        r = tl.sqrt(sq)
        tl.store(norm_ptr + row, r)
        raw = threshold / (r + EPS)
        factor = tl.where(raw != raw, raw, tl.minimum(raw, 1.0))
        for d0 in range(0, dim, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_SCALE:
                sc = tl.load(scale_ptr + s_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                z = x * sc
            else:
                z = x
            y = z * factor
            if HAS_LOG_SCALE:
                y = y.to(out_ptr.dtype.element_ty).to(tl.float32) * log_s
            tl.store(out_ptr + o_base + d_offs, y.to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "num_heads",
        "dim",
        "seq_len",
        "pos_rows",
        "stride_xt",
        "stride_dot",
        "stride_sh",
        "stride_pb",
        "stride_pt",
        "stride_dxt",
        "stride_dzt",
        "write_dx",
        "write_dz",
    ]
)
def _l2_clip_bwd_kernel(
    dout_ptr,
    x_ptr,
    scale_ptr,
    pos_ptr,
    norm_ptr,
    dx_ptr,
    dz_ptr,
    n_rows,
    num_heads,
    dim: tl.int64,
    seq_len,
    pos_rows,
    stride_xt: tl.int64,
    stride_dot: tl.int64,
    stride_sh: tl.int64,
    stride_pb: tl.int64,
    stride_pt: tl.int64,
    stride_dxt: tl.int64,
    stride_dzt: tl.int64,
    threshold,
    alpha,
    n_floor,
    write_dx,
    write_dz,
    EPS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact L2Clip / ScaledL2Clip / LogScaledL2Clip backward (guards r == 0, matches clamp(max=1) at equality)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    zero_i64 = tl.zeros((), dtype=tl.int64)
    nh_i64 = zero_i64 + num_heads
    h_idx = row % nh_i64
    tok_idx = row // nh_i64

    if HAS_LOG_SCALE:
        s_i64 = zero_i64 + seq_len
        b_idx = tok_idx // s_i64
        t_idx = tok_idx - b_idx * s_i64
        b_pos = tl.where(pos_rows == 1, zero_i64, b_idx)
        pos = tl.load(pos_ptr + b_pos * stride_pb + t_idx * stride_pt).to(tl.float32)
        log_s = 1.0 + alpha * tl.log(tl.maximum((pos + 1.0) / n_floor, 1.0))

    r = tl.load(norm_ptr + row).to(tl.float32)
    denom = r + EPS
    raw = threshold / denom
    # PyTorch clamp(max=1.0) passes subgradient 1.0 when raw <= 1.0; guard r > 0 to avoid 0/0.
    is_clipped = (raw <= 1.0) & (r > 0.0)
    factor = tl.where(raw != raw, raw, tl.minimum(raw, 1.0))
    inv_denom_r = tl.where(is_clipped, 1.0 / (denom * tl.where(r > 0.0, r, 1.0)), 0.0)

    x_base = row * stride_xt
    do_base = row * stride_dot
    s_base = h_idx * stride_sh
    dx_base = row * stride_dxt
    dz_base = row * stride_dzt

    if SINGLE_PASS:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim
        x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + do_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        if HAS_LOG_SCALE:
            dy = (dy * log_s).to(x_ptr.dtype.element_ty).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(scale_ptr + s_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            z = x * sc
        else:
            z = x
        dot = tl.sum(dy * z, axis=0)
        c_val = tl.where(is_clipped, dot * inv_denom_r, 0.0)
        dz = factor * (dy - c_val * z)
        if write_dx != 0:
            dx = dz * sc if HAS_SCALE else dz
            tl.store(dx_ptr + dx_base + d_offs, dx.to(dx_ptr.dtype.element_ty), mask=d_mask)
        if write_dz != 0:
            tl.store(dz_ptr + dz_base + d_offs, dz * x, mask=d_mask)
    else:
        dot = tl.zeros((), dtype=tl.float32)
        if is_clipped:
            for d0 in range(0, dim, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D)
                d_mask = d_offs < dim
                x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dy = tl.load(dout_ptr + do_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                if HAS_LOG_SCALE:
                    dy = (dy * log_s).to(x_ptr.dtype.element_ty).to(tl.float32)
                if HAS_SCALE:
                    sc = tl.load(scale_ptr + s_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    z = x * sc
                else:
                    z = x
                dot += tl.sum(dy * z, axis=0)
        c_val = tl.where(is_clipped, dot * inv_denom_r, 0.0)
        for d0 in range(0, dim, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < dim
            x = tl.load(x_ptr + x_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dy = tl.load(dout_ptr + do_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_LOG_SCALE:
                dy = (dy * log_s).to(x_ptr.dtype.element_ty).to(tl.float32)
            if HAS_SCALE:
                sc = tl.load(scale_ptr + s_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                z = x * sc
            else:
                z = x
            dz = factor * (dy - c_val * z)
            if write_dx != 0:
                dx = dz * sc if HAS_SCALE else dz
                tl.store(dx_ptr + dx_base + d_offs, dx.to(dx_ptr.dtype.element_ty), mask=d_mask)
            if write_dz != 0:
                tl.store(dz_ptr + dz_base + d_offs, dz * x, mask=d_mask)


@triton.jit(do_not_specialize=["n_elems"])
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    """Per element: out = (x.f32 * sigmoid(g.f32)).to(x.dtype)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = x * tl.sigmoid(g)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elems", "write_x", "write_g"])
def _sigmoid_mul_bwd_kernel(dout_ptr, x_ptr, g_ptr, dx_ptr, dg_ptr, n_elems, write_x, write_g, BLOCK: tl.constexpr):
    """Per element: recompute sigmoid(g) in registers and write dx and dg."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    dy = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if write_x != 0:
        tl.store(dx_ptr + offs, (dy * s).to(dx_ptr.dtype.element_ty), mask=mask)
    if write_g != 0:
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dg_ptr + offs, (dy * x * s * (1.0 - s)).to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedUnweightedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, eps: float) -> torch.Tensor:
        n_rows, dim = x_2d.shape
        device = x_2d.device
        if not torch.is_inference_mode_enabled() and ctx.needs_input_grad[0] and x_2d.is_inference():
            x_2d = x_2d.clone()

        out = torch.empty((n_rows, dim), device=device, dtype=x_2d.dtype)
        inv_rms = torch.empty((n_rows,), device=device, dtype=torch.float32)
        fast_cfg = _FAST_MULTI_ROW_CONFIG.get(dim)
        use_fast = fast_cfg is not None and _is_aligned_2d(x_2d) and _is_aligned_2d(out)

        with torch.cuda.device(device):
            if use_fast:
                rows_per_block, num_warps = fast_cfg
                _unweighted_rms_norm_fast_fwd_kernel[(triton.cdiv(n_rows, rows_per_block),)](
                    x_2d,
                    out,
                    inv_rms,
                    n_rows,
                    dim,
                    x_2d.stride(0),
                    out.stride(0),
                    float(eps),
                    ROWS_PER_BLOCK=rows_per_block,
                    BLOCK_D=dim,
                    num_warps=num_warps,
                )
            else:
                single_pass = dim <= _SINGLE_PASS_MAX_D
                block_d = _SINGLE_PASS_MAX_D if single_pass else _TILED_BLOCK_D
                _unweighted_rms_norm_fwd_kernel[(n_rows,)](
                    x_2d,
                    out,
                    inv_rms,
                    n_rows,
                    dim,
                    x_2d.stride(0),
                    out.stride(0),
                    float(eps),
                    SINGLE_PASS=single_pass,
                    BLOCK_D=block_d,
                )

        ctx.save_for_backward(x_2d if ctx.needs_input_grad[0] else None, inv_rms if ctx.needs_input_grad[0] else None)
        ctx.meta = (n_rows, dim, x_2d.dtype, device)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, inv_rms = ctx.saved_tensors
        n_rows, dim, x_dtype, device = ctx.meta
        if not ctx.needs_input_grad[0]:
            return None, None
        dout = _flatten_rows_zero_copy(grad_out, n_rows, dim)
        dx = torch.empty((n_rows, dim), device=device, dtype=x_dtype)
        fast_cfg = _FAST_MULTI_ROW_CONFIG.get(dim)
        use_fast = fast_cfg is not None and _is_aligned_2d(x_2d) and _is_aligned_2d(dout) and _is_aligned_2d(dx)

        with torch.cuda.device(device):
            if use_fast:
                rows_per_block, num_warps = fast_cfg
                _unweighted_rms_norm_fast_bwd_kernel[(triton.cdiv(n_rows, rows_per_block),)](
                    dout,
                    x_2d,
                    inv_rms,
                    dx,
                    n_rows,
                    dim,
                    x_2d.stride(0),
                    dout.stride(0),
                    dx.stride(0),
                    ROWS_PER_BLOCK=rows_per_block,
                    BLOCK_D=dim,
                    num_warps=num_warps,
                )
            else:
                single_pass = dim <= _SINGLE_PASS_MAX_D
                block_d = _SINGLE_PASS_MAX_D if single_pass else _TILED_BLOCK_D
                _unweighted_rms_norm_bwd_kernel[(n_rows,)](
                    dout,
                    x_2d,
                    inv_rms,
                    dx,
                    n_rows,
                    dim,
                    x_2d.stride(0),
                    dout.stride(0),
                    dx.stride(0),
                    SINGLE_PASS=single_pass,
                    BLOCK_D=block_d,
                )
        return dx, None


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        num_heads: int,
        seq_len: int,
        threshold: float,
        alpha: float,
        n_floor: float,
    ) -> torch.Tensor:
        n_rows, dim = x_2d.shape
        device = x_2d.device
        has_scale = scale is not None
        has_log_scale = position_ids is not None

        will_save = not torch.is_inference_mode_enabled() and (
            ctx.needs_input_grad[0] or (has_scale and ctx.needs_input_grad[1])
        )
        if will_save:
            if x_2d.is_inference():
                x_2d = x_2d.clone()
            if has_scale and scale.is_inference():
                scale = scale.clone()

        if has_scale:
            scale_c = _ensure_contiguous_aligned(scale)
            stride_sh = scale_c.stride(0)
        else:
            scale_c = x_2d
            stride_sh = 0

        if has_log_scale:
            if (
                position_ids.device == device
                and position_ids.dtype is torch.int64
                and not position_ids.is_neg()
                and position_ids.is_contiguous()
                and (position_ids.data_ptr() % 16) == 0
            ):
                pos_c = position_ids
            else:
                pos_c = _ensure_contiguous_aligned(position_ids.to(device=device, dtype=torch.int64))
            if will_save and pos_c.is_inference():
                pos_c = pos_c.clone()
            pos_rows = pos_c.shape[0]
            stride_pb, stride_pt = pos_c.stride(0), pos_c.stride(1)
        else:
            pos_c = x_2d
            pos_rows = 1
            stride_pb = stride_pt = 0

        out = torch.empty((n_rows, dim), device=device, dtype=x_2d.dtype)
        norm = torch.empty((n_rows,), device=device, dtype=torch.float32)
        fast_cfg = _FAST_MULTI_ROW_CONFIG.get(dim)
        use_fast = (
            fast_cfg is not None
            and _is_aligned_2d(x_2d)
            and _is_aligned_2d(out)
            and (not has_scale or _is_aligned_2d(scale_c))
        )

        with torch.cuda.device(device):
            if use_fast:
                rows_per_block, num_warps = fast_cfg
                _l2_clip_fast_fwd_kernel[(triton.cdiv(n_rows, rows_per_block),)](
                    x_2d,
                    scale_c,
                    pos_c,
                    out,
                    norm,
                    n_rows,
                    num_heads,
                    seq_len,
                    pos_rows,
                    x_2d.stride(0),
                    stride_sh,
                    stride_pb,
                    stride_pt,
                    out.stride(0),
                    float(threshold),
                    float(alpha),
                    float(n_floor),
                    EPS=_L2_CLIP_EPS,
                    HAS_SCALE=has_scale,
                    HAS_LOG_SCALE=has_log_scale,
                    ROWS_PER_BLOCK=rows_per_block,
                    BLOCK_D=dim,
                    num_warps=num_warps,
                )
            else:
                single_pass = dim <= _SINGLE_PASS_MAX_D
                block_d = _SINGLE_PASS_MAX_D if single_pass else _TILED_BLOCK_D
                _l2_clip_fwd_kernel[(n_rows,)](
                    x_2d,
                    scale_c,
                    pos_c,
                    out,
                    norm,
                    n_rows,
                    num_heads,
                    dim,
                    seq_len,
                    pos_rows,
                    x_2d.stride(0),
                    stride_sh,
                    stride_pb,
                    stride_pt,
                    out.stride(0),
                    float(threshold),
                    float(alpha),
                    float(n_floor),
                    EPS=_L2_CLIP_EPS,
                    HAS_SCALE=has_scale,
                    HAS_LOG_SCALE=has_log_scale,
                    SINGLE_PASS=single_pass,
                    BLOCK_D=block_d,
                )

        need_any = ctx.needs_input_grad[0] or (has_scale and ctx.needs_input_grad[1])
        ctx.save_for_backward(
            x_2d if need_any else None,
            scale_c if (has_scale and need_any) else None,
            pos_c if (has_log_scale and need_any) else None,
            norm if need_any else None,
        )
        ctx.meta = (
            n_rows,
            num_heads,
            dim,
            seq_len,
            pos_rows,
            float(threshold),
            float(alpha),
            float(n_floor),
            has_scale,
            has_log_scale,
            x_2d.dtype,
            scale.dtype if has_scale else x_2d.dtype,
            device,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, scale_c, pos_c, norm = ctx.saved_tensors
        (
            n_rows,
            num_heads,
            dim,
            seq_len,
            pos_rows,
            threshold,
            alpha,
            n_floor,
            has_scale,
            has_log_scale,
            x_dtype,
            scale_dtype,
            device,
        ) = ctx.meta

        need_x = ctx.needs_input_grad[0]
        need_s = has_scale and ctx.needs_input_grad[1]
        if not (need_x or need_s):
            return None, None, None, None, None, None, None, None

        dout = _flatten_rows_zero_copy(grad_out, n_rows, dim)
        dx = torch.empty((n_rows, dim), device=device, dtype=x_dtype) if need_x else None
        # When scale is trainable, emit per-row FP32 dz*x and reduce deterministically in FP32 over tokens.
        dz_buf = torch.empty((n_rows, dim), device=device, dtype=torch.float32) if need_s else None

        scale_arg = scale_c if has_scale else x_2d
        stride_sh = scale_c.stride(0) if has_scale else 0
        pos_arg = pos_c if has_log_scale else x_2d
        stride_pb = pos_c.stride(0) if has_log_scale else 0
        stride_pt = pos_c.stride(1) if has_log_scale else 0
        dx_arg = dx if need_x else x_2d
        dz_arg = dz_buf if need_s else norm
        stride_dzt = dz_buf.stride(0) if need_s else 0

        fast_cfg = _FAST_MULTI_ROW_CONFIG.get(dim)
        use_fast = (
            fast_cfg is not None
            and _is_aligned_2d(x_2d)
            and _is_aligned_2d(dout)
            and _is_aligned_2d(dx_arg)
            and (not has_scale or _is_aligned_2d(scale_c))
            and (not need_s or _is_aligned_2d(dz_buf))
        )

        with torch.cuda.device(device):
            if use_fast:
                rows_per_block, num_warps = fast_cfg
                _l2_clip_fast_bwd_kernel[(triton.cdiv(n_rows, rows_per_block),)](
                    dout,
                    x_2d,
                    scale_arg,
                    pos_arg,
                    norm,
                    dx_arg,
                    dz_arg,
                    n_rows,
                    num_heads,
                    seq_len,
                    pos_rows,
                    x_2d.stride(0),
                    dout.stride(0),
                    stride_sh,
                    stride_pb,
                    stride_pt,
                    dx_arg.stride(0),
                    stride_dzt,
                    threshold,
                    alpha,
                    n_floor,
                    int(need_x),
                    int(need_s),
                    EPS=_L2_CLIP_EPS,
                    HAS_SCALE=has_scale,
                    HAS_LOG_SCALE=has_log_scale,
                    ROWS_PER_BLOCK=rows_per_block,
                    BLOCK_D=dim,
                    num_warps=num_warps,
                )
            else:
                single_pass = dim <= _SINGLE_PASS_MAX_D
                block_d = _SINGLE_PASS_MAX_D if single_pass else _TILED_BLOCK_D
                _l2_clip_bwd_kernel[(n_rows,)](
                    dout,
                    x_2d,
                    scale_arg,
                    pos_arg,
                    norm,
                    dx_arg,
                    dz_arg,
                    n_rows,
                    num_heads,
                    dim,
                    seq_len,
                    pos_rows,
                    x_2d.stride(0),
                    dout.stride(0),
                    stride_sh,
                    stride_pb,
                    stride_pt,
                    dx_arg.stride(0),
                    stride_dzt,
                    threshold,
                    alpha,
                    n_floor,
                    int(need_x),
                    int(need_s),
                    EPS=_L2_CLIP_EPS,
                    HAS_SCALE=has_scale,
                    HAS_LOG_SCALE=has_log_scale,
                    SINGLE_PASS=single_pass,
                    BLOCK_D=block_d,
                )

        dscale = None
        if need_s:
            dscale = dz_buf.view(-1, num_heads, dim).sum(dim=0).to(scale_dtype)

        return dx, dscale, None, None, None, None, None, None


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_c: torch.Tensor, g_c: torch.Tensor) -> torch.Tensor:
        n_elems = x_c.numel()
        device = x_c.device
        if not torch.is_inference_mode_enabled() and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            if x_c.is_inference():
                x_c = x_c.clone()
            if g_c.is_inference():
                g_c = g_c.clone()

        out = torch.empty_like(x_c)
        with torch.cuda.device(device):
            _sigmoid_mul_fwd_kernel[(triton.cdiv(n_elems, _SIGMOID_MUL_BLOCK),)](
                x_c, g_c, out, n_elems, BLOCK=_SIGMOID_MUL_BLOCK
            )

        ctx.save_for_backward(
            x_c if ctx.needs_input_grad[1] else None,
            g_c if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) else None,
        )
        ctx.meta = (n_elems, x_c.shape, x_c.dtype, g_c.dtype, device)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        n_elems, shape, x_dtype, g_dtype, device = ctx.meta
        need_x, need_g = ctx.needs_input_grad
        if not (need_x or need_g):
            return None, None
        dout = _ensure_contiguous_aligned(grad_out)
        dx = torch.empty(shape, device=device, dtype=x_dtype) if need_x else None
        dg = torch.empty(shape, device=device, dtype=g_dtype) if need_g else None
        x_arg = x_c if need_g else g_c
        dx_arg = dx if need_x else g_c
        dg_arg = dg if need_g else x_arg
        with torch.cuda.device(device):
            _sigmoid_mul_bwd_kernel[(triton.cdiv(n_elems, _SIGMOID_MUL_BLOCK),)](
                dout,
                x_arg,
                g_c,
                dx_arg,
                dg_arg,
                n_elems,
                int(need_x),
                int(need_g),
                BLOCK=_SIGMOID_MUL_BLOCK,
            )
        return dx, dg


def can_use_fused_unweighted_rms_norm(hidden_states: torch.Tensor) -> bool:
    if (
        not l2_clip_kernel_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not hidden_states.is_cuda
        or not _is_plain_tensor(hidden_states)
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or hidden_states.ndim < 1
    ):
        return False
    dim = hidden_states.shape[-1]
    n_rows = math.prod(hidden_states.shape[:-1])
    return 0 < n_rows <= _MAX_GRID_X and dim > 0


def fused_unweighted_rms_norm(hidden_states: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Fused Triton ``Inkling2[Loop]UnweightedRMSNorm``."""
    if not can_use_fused_unweighted_rms_norm(hidden_states):
        xf = hidden_states.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(hidden_states.dtype)
    leading = hidden_states.shape[:-1]
    dim = hidden_states.shape[-1]
    n_rows = math.prod(leading)
    x_2d = _flatten_rows_zero_copy(hidden_states, n_rows, dim)
    return _FusedUnweightedRMSNorm.apply(x_2d, float(eps)).reshape(*leading, dim)


def can_use_fused_l2_clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> bool:
    if (
        not l2_clip_kernel_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not hidden_states.is_cuda
        or not _is_plain_tensor(hidden_states)
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or hidden_states.ndim < 1
    ):
        return False
    dim = hidden_states.shape[-1]
    n_rows = math.prod(hidden_states.shape[:-1])
    if not (0 < n_rows <= _MAX_GRID_X and dim > 0):
        return False
    if scale is not None and (
        not _is_plain_tensor(scale)
        or scale.device != hidden_states.device
        or scale.dtype not in _SUPPORTED_DTYPES
        or hidden_states.ndim < 2
        or scale.ndim != 2
        or scale.shape != (hidden_states.shape[-2], dim)
    ):
        return False
    return position_ids is None or (
        _is_plain_tensor(position_ids)
        and position_ids.dtype in (torch.int32, torch.int64)
        and hidden_states.ndim == 4
        and position_ids.ndim == 2
        and position_ids.shape[1] == hidden_states.shape[1]
        and position_ids.shape[0] in (1, hidden_states.shape[0])
    )


def fused_l2_clip(
    hidden_states: torch.Tensor,
    *,
    threshold: float,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """Fused Triton ``L2Clip``, ``ScaledL2Clip``, or ``LogScaledL2Clip``."""
    if not can_use_fused_l2_clip(hidden_states, scale=scale, position_ids=position_ids):
        dtype = hidden_states.dtype
        z = hidden_states.float() * scale.float() if scale is not None else hidden_states.float()
        norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
        out = (z * (threshold / (norm + _L2_CLIP_EPS)).clamp(max=1.0)).to(dtype)
        if position_ids is not None:
            pos = position_ids.to(device=hidden_states.device)
            pos_scale = 1.0 + log_scaling_alpha * torch.log(((pos + 1).float() / log_scaling_n_floor).clamp(min=1.0))
            out = (out.float() * pos_scale[..., None, None]).to(dtype)
        return out
    leading = hidden_states.shape[:-1]
    dim = hidden_states.shape[-1]
    n_rows = math.prod(leading)
    num_heads = hidden_states.shape[-2] if (scale is not None or position_ids is not None) else 1
    seq_len = hidden_states.shape[1] if position_ids is not None else 1
    x_2d = _flatten_rows_zero_copy(hidden_states, n_rows, dim)
    return _FusedL2Clip.apply(
        x_2d,
        scale,
        position_ids,
        num_heads,
        seq_len,
        float(threshold),
        float(log_scaling_alpha),
        float(log_scaling_n_floor),
    ).reshape(*leading, dim)


def can_use_fused_sigmoid_mul(attn_output: torch.Tensor, gate_raw: torch.Tensor) -> bool:
    if (
        not l2_clip_kernel_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not attn_output.is_cuda
        or gate_raw.device != attn_output.device
        or not (_is_plain_tensor(attn_output) and _is_plain_tensor(gate_raw))
        or attn_output.dtype not in _SUPPORTED_DTYPES
        or gate_raw.dtype not in _SUPPORTED_DTYPES
        or attn_output.shape != gate_raw.shape
        or attn_output.numel() == 0
    ):
        return False
    return triton.cdiv(attn_output.numel(), _SIGMOID_MUL_BLOCK) <= _MAX_GRID_X


def fused_sigmoid_mul(attn_output: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
    """Compute ``(attn_output.float() * torch.sigmoid(gate_raw.float())).to(attn_output.dtype)`` in one kernel."""
    if not can_use_fused_sigmoid_mul(attn_output, gate_raw):
        return (attn_output.float() * torch.sigmoid(gate_raw.float())).to(attn_output.dtype)
    return _FusedSigmoidMul.apply(_ensure_contiguous_aligned(attn_output), _ensure_contiguous_aligned(gate_raw))


def warm_l2_clip_kernels(
    *,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
    scale_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
    fast_dims: tuple[int, ...] = (16, 128),
    norm_dtypes: tuple[torch.dtype, ...] | None = None,
    include_tiled: bool = True,
) -> None:
    """Compile forward and backward Triton binaries for L2Clip, UnweightedRMSNorm, and GatedOutputProjection."""
    if device.type != "cuda" or not l2_clip_kernel_enabled():
        return
    # Cover requested fast multi-row head dims, generic single-pass (dim=24), and generic tiled (dim=512).
    dims_list = [d for d in fast_dims if d in _FAST_MULTI_ROW_CONFIG]
    if 24 not in dims_list:
        dims_list.append(24)
    if include_tiled and 512 not in dims_list:
        dims_list.append(512)
    # Warm all four fast multi-row RMSNorm widths plus generic paths so scale-free norm sites never compile mid-step.
    unorm_dims = list(_FAST_MULTI_ROW_CONFIG.keys()) + [24] + ([512] if include_tiled else [])
    unorm_dtypes = norm_dtypes if norm_dtypes is not None else dtypes
    with (
        torch.cuda.device(device),
        torch.autocast("cuda", enabled=False),
        torch.inference_mode(False),
        torch.enable_grad(),
    ):
        for dtype in unorm_dtypes:
            for dim in unorm_dims:
                x_u = torch.zeros((2, 2, dim), device=device, dtype=dtype, requires_grad=True)
                fused_unweighted_rms_norm(x_u, eps=1e-6).sum().backward()

        for dtype in dtypes:
            # Gated output sigmoid*x
            x_g = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
            g_g = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
            fused_sigmoid_mul(x_g, g_g).sum().backward()

            for dim in dims_list:
                # Plain L2Clip
                x_c = torch.zeros((1, 2, 2, dim), device=device, dtype=dtype, requires_grad=True)
                fused_l2_clip(x_c, threshold=10.0).sum().backward()

                # ScaledL2Clip & LogScaledL2Clip (frozen + trainable scale)
                pos = torch.arange(2, device=device, dtype=torch.int64).unsqueeze(0)
                for s_dtype in scale_dtypes:
                    for train_s in (False, True):
                        x_s = torch.zeros((1, 2, 2, dim), device=device, dtype=dtype, requires_grad=True)
                        s = torch.ones((2, dim), device=device, dtype=s_dtype, requires_grad=train_s)
                        fused_l2_clip(x_s, threshold=10.0, scale=s).sum().backward()

                        x_l = torch.zeros((1, 2, 2, dim), device=device, dtype=dtype, requires_grad=True)
                        s_l = torch.ones((2, dim), device=device, dtype=s_dtype, requires_grad=train_s)
                        fused_l2_clip(
                            x_l,
                            threshold=10.0,
                            scale=s_l,
                            position_ids=pos,
                            log_scaling_alpha=0.1,
                            log_scaling_n_floor=256.0,
                        ).sum().backward()
