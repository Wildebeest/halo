"""Fused streaming Triton kernels for Inkling 2's static and dynamic depthwise causal short convolutions. Eliminates
repeated FP32 transposes and 5D ``[B, S, num_heads, head_dim, K]`` window/weight materialization while honoring
``conv_mask``, packed-document ``position_ids`` restarts, and ``seq_idx`` isolation."""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

MAX_FUSED_CONV_KERNEL_SIZE = 16
_MAX_GRID_DIM_X = 2**31 - 1
_MAX_GRID_DIM_YZ = 65535
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_ALIGNED_BLOCK_C = 128

# Isolation modes inside the Triton kernels.
_ISO_NONE = 0
_ISO_POSITIONS = 1
_ISO_SEQ_IDX = 2


def short_conv_kernel_enabled() -> bool:
    """Whether Inkling 2's static and dynamic short convolutions use the fused streaming Triton kernels on CUDA."""
    return env_flag("HALO_SHORT_CONV_KERNEL", default=True)


def _ensure_contiguous_aligned(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.resolve_neg() if tensor.is_neg() else tensor
    if not t.is_contiguous():
        t = t.contiguous()
    if t.numel() > 0 and (t.data_ptr() % 16) != 0:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def _is_aligned_3d(tensor: torch.Tensor, batch: int, seq_len: int, hidden_size: int) -> bool:
    return (
        (hidden_size % _ALIGNED_BLOCK_C) == 0
        and (tensor.data_ptr() % 16) == 0
        and (batch == 1 or (tensor.stride(0) % 16) == 0)
        and (seq_len == 1 or (tensor.stride(1) % 16) == 0)
        and tensor.stride(2) == 1
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_wk",
        "stride_wc",
        "stride_db",
        "stride_dt",
        "stride_dh",
        "stride_dk",
        "stride_mb",
        "stride_mt",
        "stride_ib",
        "stride_it",
    ]
)
def _short_conv_fwd_aligned_kernel(
    x_ptr,
    w_ptr,
    dyn_ptr,
    mask_ptr,
    iso_ptr,
    y_ptr,
    B,
    S,
    H: tl.int64,
    inv_scale,
    stride_xb: tl.int64,
    stride_xt: tl.int64,
    stride_wk: tl.int64,
    stride_wc: tl.int64,
    stride_db: tl.int64,
    stride_dt: tl.int64,
    stride_dh: tl.int64,
    stride_dk: tl.int64,
    stride_mb: tl.int64,
    stride_mt: tl.int64,
    stride_ib: tl.int64,
    stride_it: tl.int64,
    stride_yb: tl.int64,
    stride_yt: tl.int64,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    HAS_MASK: tl.constexpr,
    ISOLATION_MODE: tl.constexpr,
    WEIGHT_REVERSED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Exact-C 16-aligned vectorized static/dynamic short-conv forward (H % BLOCK_C == 0)."""
    pid_bt = tl.program_id(0)
    pid_c = tl.program_id(1)

    num_t_blocks = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t_blocks
    t_block = pid_bt - b * num_t_blocks

    b_i64 = b.to(tl.int64)
    t_i64 = t_block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    c_i64 = pid_c.to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    t_mask = t_i64 < S

    x_base = x_ptr + b_i64 * stride_xb
    x_cur = tl.load(
        x_base + t_i64[:, None] * stride_xt + c_i64[None, :],
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    if ISOLATION_MODE == 1:
        pos_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=t_mask, other=0)
    elif ISOLATION_MODE == 2:
        seq_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=t_mask, other=0)

    if HAS_DYNAMIC:
        h_i64 = c_i64 // HEAD_DIM
        dyn_base = dyn_ptr + b_i64 * stride_db + t_i64[:, None] * stride_dt + h_i64[None, :] * stride_dh

    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for step_i in tl.static_range(0, K):
        lag = (K - 1 - step_i) if WEIGHT_REVERSED else step_i
        src_t = t_i64 - lag
        in_bounds = t_mask & (src_t >= 0)
        src_t_safe = tl.maximum(src_t, 0)

        if ISOLATION_MODE == 1:
            tap_ok = in_bounds if WEIGHT_REVERSED and lag == 0 else in_bounds & (pos_t >= lag)
        elif ISOLATION_MODE == 2:
            src_seq = tl.load(iso_ptr + b_i64 * stride_ib + src_t_safe * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & (src_seq == seq_t)
        else:
            tap_ok = in_bounds

        if lag == 0:
            x_src = x_cur
        else:
            x_src = tl.load(
                x_base + src_t_safe[:, None] * stride_xt + c_i64[None, :],
                mask=tap_ok[:, None],
                other=0.0,
            ).to(tl.float32)

        if HAS_MASK:
            m_src = tl.load(
                mask_ptr + b_i64 * stride_mb + src_t_safe * stride_mt,
                mask=tap_ok,
                other=0.0,
            ).to(tl.float32)
            x_src = x_src * m_src[:, None]
        elif lag == 0:
            x_src = tl.where(tap_ok[:, None], x_src, 0.0)

        w_idx = (K - 1 - lag) if WEIGHT_REVERSED else lag
        w_s = tl.load(w_ptr + w_idx * stride_wk + c_i64 * stride_wc).to(tl.float32)
        if HAS_DYNAMIC:
            w_d = tl.load(dyn_base + lag * stride_dk, mask=tap_ok[:, None], other=0.0).to(tl.float32)
            w_eff = w_s[None, :] + w_d
        else:
            w_eff = w_s[None, :]

        acc += tl.where(tap_ok[:, None], x_src * w_eff, 0.0)

    out = (acc + x_cur) * inv_scale
    tl.store(
        y_ptr + b_i64 * stride_yb + t_i64[:, None] * stride_yt + c_i64[None, :],
        out.to(y_ptr.dtype.element_ty),
        mask=t_mask[:, None],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_wk",
        "stride_wc",
        "stride_db",
        "stride_dt",
        "stride_dh",
        "stride_dk",
        "stride_mb",
        "stride_mt",
        "stride_ib",
        "stride_it",
    ]
)
def _short_conv_bwd_dx_aligned_kernel(
    dy_ptr,
    w_ptr,
    dyn_ptr,
    mask_ptr,
    iso_ptr,
    dx_ptr,
    B,
    S,
    H: tl.int64,
    inv_scale,
    stride_dyb: tl.int64,
    stride_dyt: tl.int64,
    stride_wk: tl.int64,
    stride_wc: tl.int64,
    stride_db: tl.int64,
    stride_dt: tl.int64,
    stride_dh: tl.int64,
    stride_dk: tl.int64,
    stride_mb: tl.int64,
    stride_mt: tl.int64,
    stride_ib: tl.int64,
    stride_it: tl.int64,
    stride_dxb: tl.int64,
    stride_dxt: tl.int64,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    HAS_MASK: tl.constexpr,
    ISOLATION_MODE: tl.constexpr,
    WEIGHT_REVERSED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Exact-C 16-aligned vectorized static/dynamic short-conv dx backward (H % BLOCK_C == 0)."""
    pid_bt = tl.program_id(0)
    pid_c = tl.program_id(1)

    num_t_blocks = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t_blocks
    t_block = pid_bt - b * num_t_blocks

    b_i64 = b.to(tl.int64)
    s_i64 = t_block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    c_i64 = pid_c.to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    s_mask = s_i64 < S

    dy_base = dy_ptr + b_i64 * stride_dyb
    dy_cur_scaled = (
        tl.load(
            dy_base + s_i64[:, None] * stride_dyt + c_i64[None, :],
            mask=s_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        * inv_scale
    )

    if ISOLATION_MODE == 2:
        seq_s = tl.load(iso_ptr + b_i64 * stride_ib + s_i64 * stride_it, mask=s_mask, other=0)

    if HAS_DYNAMIC:
        h_i64 = c_i64 // HEAD_DIM
        dyn_b_base = dyn_ptr + b_i64 * stride_db + h_i64[None, :] * stride_dh

    d_ctx = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for lag in tl.static_range(0, K):
        dst_t = s_i64 + lag
        in_bounds = s_mask & (dst_t < S)
        dst_t_safe = tl.minimum(dst_t, S - 1)

        if ISOLATION_MODE == 1:
            if WEIGHT_REVERSED and lag == 0:
                tap_ok = in_bounds
            else:
                pos_dst = tl.load(iso_ptr + b_i64 * stride_ib + dst_t_safe * stride_it, mask=in_bounds, other=-1)
                tap_ok = in_bounds & (pos_dst >= lag)
        elif ISOLATION_MODE == 2:
            seq_dst = tl.load(iso_ptr + b_i64 * stride_ib + dst_t_safe * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & (seq_dst == seq_s)
        else:
            tap_ok = in_bounds

        if lag == 0:
            dy_dst = tl.where(tap_ok[:, None], dy_cur_scaled, 0.0)
        else:
            dy_dst = (
                tl.load(
                    dy_base + dst_t_safe[:, None] * stride_dyt + c_i64[None, :],
                    mask=tap_ok[:, None],
                    other=0.0,
                ).to(tl.float32)
                * inv_scale
            )

        w_idx = (K - 1 - lag) if WEIGHT_REVERSED else lag
        w_s = tl.load(w_ptr + w_idx * stride_wk + c_i64 * stride_wc).to(tl.float32)
        if HAS_DYNAMIC:
            w_d = tl.load(
                dyn_b_base + dst_t_safe[:, None] * stride_dt + lag * stride_dk,
                mask=tap_ok[:, None],
                other=0.0,
            ).to(tl.float32)
            w_eff = w_s[None, :] + w_d
        else:
            w_eff = w_s[None, :]

        d_ctx += tl.where(tap_ok[:, None], dy_dst * w_eff, 0.0)

    if HAS_MASK:
        m_s = tl.load(mask_ptr + b_i64 * stride_mb + s_i64 * stride_mt, mask=s_mask, other=0.0).to(tl.float32)
        d_ctx = d_ctx * m_s[:, None]

    dx = dy_cur_scaled + d_ctx
    tl.store(
        dx_ptr + b_i64 * stride_dxb + s_i64[:, None] * stride_dxt + c_i64[None, :],
        dx.to(dx_ptr.dtype.element_ty),
        mask=s_mask[:, None],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_mb",
        "stride_mt",
        "stride_ib",
        "stride_it",
        "stride_ddb",
        "stride_ddt",
        "stride_ddh",
        "stride_ddk",
    ]
)
def _short_conv_bwd_ddyn_aligned_kernel(
    dy_ptr,
    x_ptr,
    mask_ptr,
    iso_ptr,
    ddyn_ptr,
    B,
    S,
    inv_scale,
    stride_dyb: tl.int64,
    stride_dyt: tl.int64,
    stride_xb: tl.int64,
    stride_xt: tl.int64,
    stride_mb: tl.int64,
    stride_mt: tl.int64,
    stride_ib: tl.int64,
    stride_it: tl.int64,
    stride_ddb: tl.int64,
    stride_ddt: tl.int64,
    stride_ddh: tl.int64,
    stride_ddk: tl.int64,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_MASK: tl.constexpr,
    ISOLATION_MODE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EXACT_D: tl.constexpr,
):
    """16-aligned vectorized dynamic-weight backward for short-conv."""
    pid_bt = tl.program_id(0)
    h = tl.program_id(1)

    num_t_blocks = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t_blocks
    t_block = pid_bt - b * num_t_blocks

    b_i64 = b.to(tl.int64)
    t_i64 = t_block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_i64 < S
    h_i64 = h.to(tl.int64)

    if ISOLATION_MODE == 1:
        pos_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=t_mask, other=0)
    elif ISOLATION_MODE == 2:
        seq_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=t_mask, other=0)

    dy_base = dy_ptr + b_i64 * stride_dyb + t_i64[:, None] * stride_dyt
    x_base = x_ptr + b_i64 * stride_xb
    ddyn_base = ddyn_ptr + b_i64 * stride_ddb + t_i64 * stride_ddt + h_i64 * stride_ddh

    for lag in tl.static_range(0, K):
        src_t = t_i64 - lag
        in_bounds = t_mask & (src_t >= 0)
        src_t_safe = tl.maximum(src_t, 0)

        if ISOLATION_MODE == 1:
            tap_ok = in_bounds & (pos_t >= lag)
        elif ISOLATION_MODE == 2:
            src_seq = tl.load(iso_ptr + b_i64 * stride_ib + src_t_safe * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & (src_seq == seq_t)
        else:
            tap_ok = in_bounds

        if HAS_MASK:
            m_src = tl.load(
                mask_ptr + b_i64 * stride_mb + src_t_safe * stride_mt,
                mask=tap_ok,
                other=0.0,
            ).to(tl.float32)

        acc = tl.zeros([BLOCK_T], dtype=tl.float32)
        for d_start in range(0, HEAD_DIM, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            c_i64 = h_i64 * HEAD_DIM + d_offs.to(tl.int64)
            if EXACT_D:
                dy_tile = tl.load(dy_base + c_i64[None, :], mask=tap_ok[:, None], other=0.0).to(tl.float32)
                x_tile = tl.load(
                    x_base + src_t_safe[:, None] * stride_xt + c_i64[None, :], mask=tap_ok[:, None], other=0.0
                ).to(tl.float32)
            else:
                d_mask = d_offs < HEAD_DIM
                dy_tile = tl.load(dy_base + c_i64[None, :], mask=tap_ok[:, None] & d_mask[None, :], other=0.0).to(
                    tl.float32
                )
                x_tile = tl.load(
                    x_base + src_t_safe[:, None] * stride_xt + c_i64[None, :],
                    mask=tap_ok[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            if HAS_MASK:
                # Apply mask to source context BEFORE multiplying by dy to prevent Inf * 0 -> NaN.
                x_tile = x_tile * m_src[:, None]
            acc += tl.sum((dy_tile * inv_scale) * x_tile, axis=1)

        acc = tl.where(tap_ok, acc, 0.0)
        tl.store(ddyn_base + lag * stride_ddk, acc.to(ddyn_ptr.dtype.element_ty), mask=t_mask)


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "num_t_blocks_per_b",
        "total_tiles",
        "num_chunks",
        "stride_mb",
        "stride_mt",
        "stride_ib",
        "stride_it",
    ]
)
def _short_conv_bwd_dw_aligned_kernel(
    dy_ptr,
    x_ptr,
    mask_ptr,
    iso_ptr,
    partial_dw_ptr,
    B,
    S,
    H: tl.int64,
    num_t_blocks_per_b,
    total_tiles,
    num_chunks,
    inv_scale,
    stride_dyb: tl.int64,
    stride_dyt: tl.int64,
    stride_xb: tl.int64,
    stride_xt: tl.int64,
    stride_mb: tl.int64,
    stride_mt: tl.int64,
    stride_ib: tl.int64,
    stride_it: tl.int64,
    stride_p_chunk: tl.int64,
    stride_p_k: tl.int64,
    HAS_MASK: tl.constexpr,
    ISOLATION_MODE: tl.constexpr,
    WEIGHT_REVERSED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Exact-C 16-aligned vectorized static-weight partial reduction for short-conv."""
    pid_chunk = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    lag = tl.program_id(2).to(tl.int64)

    c_i64 = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    tile_id = pid_chunk
    zero_i64 = tl.zeros((), dtype=tl.int64)
    num_t_blocks_i64 = zero_i64 + num_t_blocks_per_b
    total_tiles_i64 = zero_i64 + total_tiles
    num_chunks_i64 = zero_i64 + num_chunks
    while tile_id < total_tiles_i64:
        b_i64 = tile_id // num_t_blocks_i64
        t_block = tile_id - b_i64 * num_t_blocks_i64
        t_i64 = t_block * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        t_mask = t_i64 < S
        src_t = t_i64 - lag
        in_bounds = t_mask & (src_t >= 0)
        src_t_safe = tl.maximum(src_t, 0)

        if ISOLATION_MODE == 1:
            pos_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & ((lag == 0) | (pos_t >= lag)) if WEIGHT_REVERSED else in_bounds & (pos_t >= lag)
        elif ISOLATION_MODE == 2:
            seq_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=in_bounds, other=0)
            src_seq = tl.load(iso_ptr + b_i64 * stride_ib + src_t_safe * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & (src_seq == seq_t)
        else:
            tap_ok = in_bounds

        dy_tile = tl.load(
            dy_ptr + b_i64 * stride_dyb + t_i64[:, None] * stride_dyt + c_i64[None, :],
            mask=tap_ok[:, None],
            other=0.0,
        ).to(tl.float32)
        x_tile = tl.load(
            x_ptr + b_i64 * stride_xb + src_t_safe[:, None] * stride_xt + c_i64[None, :],
            mask=tap_ok[:, None],
            other=0.0,
        ).to(tl.float32)

        if HAS_MASK:
            m_src = tl.load(
                mask_ptr + b_i64 * stride_mb + src_t_safe * stride_mt,
                mask=tap_ok,
                other=0.0,
            ).to(tl.float32)
            x_tile = x_tile * m_src[:, None]

        acc += tl.sum((dy_tile * inv_scale) * x_tile, axis=0)
        tile_id = tile_id + num_chunks_i64

    tl.store(partial_dw_ptr + pid_chunk * stride_p_chunk + lag * stride_p_k + c_i64, acc)


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "H",
        "stride_xb",
        "stride_xt",
        "stride_wk",
        "stride_wc",
        "stride_db",
        "stride_dt",
        "stride_dh",
        "stride_dk",
        "stride_mb",
        "stride_mt",
        "stride_ib",
        "stride_it",
        "stride_yb",
        "stride_yt",
    ]
)
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    dyn_ptr,
    mask_ptr,
    iso_ptr,
    y_ptr,
    B,
    S,
    H: tl.int64,
    inv_scale,
    stride_xb: tl.int64,
    stride_xt: tl.int64,
    stride_xc: tl.int64,
    stride_wk: tl.int64,
    stride_wc: tl.int64,
    stride_db: tl.int64,
    stride_dt: tl.int64,
    stride_dh: tl.int64,
    stride_dk: tl.int64,
    stride_mb: tl.int64,
    stride_mt: tl.int64,
    stride_ib: tl.int64,
    stride_it: tl.int64,
    stride_yb: tl.int64,
    stride_yt: tl.int64,
    stride_yc: tl.int64,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    HAS_MASK: tl.constexpr,
    ISOLATION_MODE: tl.constexpr,
    WEIGHT_REVERSED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_c = tl.program_id(1)

    num_t_blocks = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t_blocks
    t_block = pid_bt - b * num_t_blocks

    b_i64 = b.to(tl.int64)
    t_i64 = t_block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    c_i64 = pid_c.to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    t_mask = t_i64 < S
    c_mask = c_i64 < H

    x_base = x_ptr + b_i64 * stride_xb
    x_cur = tl.load(
        x_base + t_i64[:, None] * stride_xt + c_i64[None, :] * stride_xc,
        mask=t_mask[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    if ISOLATION_MODE == 1:
        pos_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=t_mask, other=0)
    elif ISOLATION_MODE == 2:
        seq_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=t_mask, other=0)

    if HAS_DYNAMIC:
        h_i64 = c_i64 // HEAD_DIM
        dyn_base = dyn_ptr + b_i64 * stride_db + t_i64[:, None] * stride_dt + h_i64[None, :] * stride_dh

    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    # Match native causal_conv1d oldest-to-newest accumulation order for static conv (WEIGHT_REVERSED).
    for step_i in tl.static_range(0, K):
        lag = (K - 1 - step_i) if WEIGHT_REVERSED else step_i
        src_t = t_i64 - lag
        in_bounds = t_mask & (src_t >= 0)
        src_t_safe = tl.maximum(src_t, 0)

        if ISOLATION_MODE == 1:
            tap_ok = in_bounds if WEIGHT_REVERSED and lag == 0 else in_bounds & (pos_t >= lag)
        elif ISOLATION_MODE == 2:
            src_seq = tl.load(iso_ptr + b_i64 * stride_ib + src_t_safe * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & (src_seq == seq_t)
        else:
            tap_ok = in_bounds

        if lag == 0:
            x_src = x_cur
        else:
            x_src = tl.load(
                x_base + src_t_safe[:, None] * stride_xt + c_i64[None, :] * stride_xc,
                mask=tap_ok[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)

        if HAS_MASK:
            m_src = tl.load(
                mask_ptr + b_i64 * stride_mb + src_t_safe * stride_mt,
                mask=tap_ok,
                other=0.0,
            ).to(tl.float32)
            x_src = x_src * m_src[:, None]
        elif lag == 0:
            x_src = tl.where(tap_ok[:, None], x_src, 0.0)

        w_idx = (K - 1 - lag) if WEIGHT_REVERSED else lag
        w_s = tl.load(w_ptr + w_idx * stride_wk + c_i64 * stride_wc, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_DYNAMIC:
            w_d = tl.load(
                dyn_base + lag * stride_dk,
                mask=tap_ok[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w_eff = w_s[None, :] + w_d
        else:
            w_eff = w_s[None, :]

        acc += tl.where(tap_ok[:, None], x_src * w_eff, 0.0)

    out = (acc + x_cur) * inv_scale
    tl.store(
        y_ptr + b_i64 * stride_yb + t_i64[:, None] * stride_yt + c_i64[None, :] * stride_yc,
        out.to(y_ptr.dtype.element_ty),
        mask=t_mask[:, None] & c_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "H",
        "stride_dyb",
        "stride_dyt",
        "stride_wk",
        "stride_wc",
        "stride_db",
        "stride_dt",
        "stride_dh",
        "stride_dk",
        "stride_mb",
        "stride_mt",
        "stride_ib",
        "stride_it",
        "stride_dxb",
        "stride_dxt",
    ]
)
def _short_conv_bwd_dx_kernel(
    dy_ptr,
    w_ptr,
    dyn_ptr,
    mask_ptr,
    iso_ptr,
    dx_ptr,
    B,
    S,
    H: tl.int64,
    inv_scale,
    stride_dyb: tl.int64,
    stride_dyt: tl.int64,
    stride_dyc: tl.int64,
    stride_wk: tl.int64,
    stride_wc: tl.int64,
    stride_db: tl.int64,
    stride_dt: tl.int64,
    stride_dh: tl.int64,
    stride_dk: tl.int64,
    stride_mb: tl.int64,
    stride_mt: tl.int64,
    stride_ib: tl.int64,
    stride_it: tl.int64,
    stride_dxb: tl.int64,
    stride_dxt: tl.int64,
    stride_dxc: tl.int64,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    HAS_MASK: tl.constexpr,
    ISOLATION_MODE: tl.constexpr,
    WEIGHT_REVERSED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_c = tl.program_id(1)

    num_t_blocks = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t_blocks
    t_block = pid_bt - b * num_t_blocks

    b_i64 = b.to(tl.int64)
    s_i64 = t_block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    c_i64 = pid_c.to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    s_mask = s_i64 < S
    c_mask = c_i64 < H

    dy_base = dy_ptr + b_i64 * stride_dyb
    dy_cur_scaled = (
        tl.load(
            dy_base + s_i64[:, None] * stride_dyt + c_i64[None, :] * stride_dyc,
            mask=s_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        * inv_scale
    )

    if ISOLATION_MODE == 2:
        seq_s = tl.load(iso_ptr + b_i64 * stride_ib + s_i64 * stride_it, mask=s_mask, other=0)

    if HAS_DYNAMIC:
        h_i64 = c_i64 // HEAD_DIM
        dyn_b_base = dyn_ptr + b_i64 * stride_db + h_i64[None, :] * stride_dh

    d_ctx = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for lag in tl.static_range(0, K):
        dst_t = s_i64 + lag
        in_bounds = s_mask & (dst_t < S)
        dst_t_safe = tl.minimum(dst_t, S - 1)

        if ISOLATION_MODE == 1:
            if WEIGHT_REVERSED and lag == 0:
                tap_ok = in_bounds
            else:
                pos_dst = tl.load(iso_ptr + b_i64 * stride_ib + dst_t_safe * stride_it, mask=in_bounds, other=-1)
                tap_ok = in_bounds & (pos_dst >= lag)
        elif ISOLATION_MODE == 2:
            seq_dst = tl.load(iso_ptr + b_i64 * stride_ib + dst_t_safe * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & (seq_dst == seq_s)
        else:
            tap_ok = in_bounds

        if lag == 0:
            dy_dst = tl.where(tap_ok[:, None], dy_cur_scaled, 0.0)
        else:
            dy_dst = (
                tl.load(
                    dy_base + dst_t_safe[:, None] * stride_dyt + c_i64[None, :] * stride_dyc,
                    mask=tap_ok[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                * inv_scale
            )

        w_idx = (K - 1 - lag) if WEIGHT_REVERSED else lag
        w_s = tl.load(w_ptr + w_idx * stride_wk + c_i64 * stride_wc, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_DYNAMIC:
            w_d = tl.load(
                dyn_b_base + dst_t_safe[:, None] * stride_dt + lag * stride_dk,
                mask=tap_ok[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w_eff = w_s[None, :] + w_d
        else:
            w_eff = w_s[None, :]

        d_ctx += tl.where(tap_ok[:, None], dy_dst * w_eff, 0.0)

    if HAS_MASK:
        m_s = tl.load(mask_ptr + b_i64 * stride_mb + s_i64 * stride_mt, mask=s_mask, other=0.0).to(tl.float32)
        d_ctx = d_ctx * m_s[:, None]

    dx = dy_cur_scaled + d_ctx
    tl.store(
        dx_ptr + b_i64 * stride_dxb + s_i64[:, None] * stride_dxt + c_i64[None, :] * stride_dxc,
        dx.to(dx_ptr.dtype.element_ty),
        mask=s_mask[:, None] & c_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_dyb",
        "stride_dyt",
        "stride_xb",
        "stride_xt",
        "stride_mb",
        "stride_mt",
        "stride_ib",
        "stride_it",
        "stride_ddb",
        "stride_ddt",
        "stride_ddh",
        "stride_ddk",
    ]
)
def _short_conv_bwd_ddyn_kernel(
    dy_ptr,
    x_ptr,
    mask_ptr,
    iso_ptr,
    ddyn_ptr,
    B,
    S,
    inv_scale,
    stride_dyb: tl.int64,
    stride_dyt: tl.int64,
    stride_dyc: tl.int64,
    stride_xb: tl.int64,
    stride_xt: tl.int64,
    stride_xc: tl.int64,
    stride_mb: tl.int64,
    stride_mt: tl.int64,
    stride_ib: tl.int64,
    stride_it: tl.int64,
    stride_ddb: tl.int64,
    stride_ddt: tl.int64,
    stride_ddh: tl.int64,
    stride_ddk: tl.int64,
    K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_MASK: tl.constexpr,
    ISOLATION_MODE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    h = tl.program_id(1)

    num_t_blocks = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t_blocks
    t_block = pid_bt - b * num_t_blocks

    b_i64 = b.to(tl.int64)
    t_i64 = t_block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_i64 < S
    h_i64 = h.to(tl.int64)

    if ISOLATION_MODE == 1:
        pos_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=t_mask, other=0)
    elif ISOLATION_MODE == 2:
        seq_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=t_mask, other=0)

    dy_base = dy_ptr + b_i64 * stride_dyb + t_i64[:, None] * stride_dyt
    x_base = x_ptr + b_i64 * stride_xb
    ddyn_base = ddyn_ptr + b_i64 * stride_ddb + t_i64 * stride_ddt + h_i64 * stride_ddh

    for lag in tl.static_range(0, K):
        src_t = t_i64 - lag
        in_bounds = t_mask & (src_t >= 0)
        src_t_safe = tl.maximum(src_t, 0)

        if ISOLATION_MODE == 1:
            tap_ok = in_bounds & (pos_t >= lag)
        elif ISOLATION_MODE == 2:
            src_seq = tl.load(iso_ptr + b_i64 * stride_ib + src_t_safe * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & (src_seq == seq_t)
        else:
            tap_ok = in_bounds

        if HAS_MASK:
            m_src = tl.load(
                mask_ptr + b_i64 * stride_mb + src_t_safe * stride_mt,
                mask=tap_ok,
                other=0.0,
            ).to(tl.float32)

        acc = tl.zeros([BLOCK_T], dtype=tl.float32)
        for d_start in range(0, HEAD_DIM, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < HEAD_DIM
            c_i64 = h_i64 * HEAD_DIM + d_offs.to(tl.int64)
            dy_tile = tl.load(
                dy_base + c_i64[None, :] * stride_dyc,
                mask=tap_ok[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            x_tile = tl.load(
                x_base + src_t_safe[:, None] * stride_xt + c_i64[None, :] * stride_xc,
                mask=tap_ok[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                # Apply mask to source context BEFORE multiplying by dy to prevent Inf * 0 -> NaN.
                x_tile = x_tile * m_src[:, None]
            acc += tl.sum((dy_tile * inv_scale) * x_tile, axis=1)

        acc = tl.where(tap_ok, acc, 0.0)
        tl.store(ddyn_base + lag * stride_ddk, acc.to(ddyn_ptr.dtype.element_ty), mask=t_mask)


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "H",
        "num_t_blocks_per_b",
        "total_tiles",
        "num_chunks",
        "stride_dyb",
        "stride_dyt",
        "stride_xb",
        "stride_xt",
        "stride_mb",
        "stride_mt",
        "stride_ib",
        "stride_it",
        "stride_p_chunk",
        "stride_p_k",
    ]
)
def _short_conv_bwd_dw_kernel(
    dy_ptr,
    x_ptr,
    mask_ptr,
    iso_ptr,
    partial_dw_ptr,
    B,
    S,
    H: tl.int64,
    num_t_blocks_per_b,
    total_tiles,
    num_chunks,
    inv_scale,
    stride_dyb: tl.int64,
    stride_dyt: tl.int64,
    stride_dyc: tl.int64,
    stride_xb: tl.int64,
    stride_xt: tl.int64,
    stride_xc: tl.int64,
    stride_mb: tl.int64,
    stride_mt: tl.int64,
    stride_ib: tl.int64,
    stride_it: tl.int64,
    stride_p_chunk: tl.int64,
    stride_p_k: tl.int64,
    stride_p_c: tl.int64,
    HAS_MASK: tl.constexpr,
    ISOLATION_MODE: tl.constexpr,
    WEIGHT_REVERSED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_chunk = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    lag = tl.program_id(2).to(tl.int64)

    c_i64 = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_i64 < H

    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    tile_id = pid_chunk
    zero_i64 = tl.zeros((), dtype=tl.int64)
    num_t_blocks_i64 = zero_i64 + num_t_blocks_per_b
    total_tiles_i64 = zero_i64 + total_tiles
    num_chunks_i64 = zero_i64 + num_chunks
    while tile_id < total_tiles_i64:
        b_i64 = tile_id // num_t_blocks_i64
        t_block = tile_id - b_i64 * num_t_blocks_i64
        t_i64 = t_block * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        t_mask = t_i64 < S
        src_t = t_i64 - lag
        in_bounds = t_mask & (src_t >= 0)
        src_t_safe = tl.maximum(src_t, 0)

        if ISOLATION_MODE == 1:
            pos_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & ((lag == 0) | (pos_t >= lag)) if WEIGHT_REVERSED else in_bounds & (pos_t >= lag)
        elif ISOLATION_MODE == 2:
            seq_t = tl.load(iso_ptr + b_i64 * stride_ib + t_i64 * stride_it, mask=in_bounds, other=0)
            src_seq = tl.load(iso_ptr + b_i64 * stride_ib + src_t_safe * stride_it, mask=in_bounds, other=-1)
            tap_ok = in_bounds & (src_seq == seq_t)
        else:
            tap_ok = in_bounds

        dy_tile = tl.load(
            dy_ptr + b_i64 * stride_dyb + t_i64[:, None] * stride_dyt + c_i64[None, :] * stride_dyc,
            mask=tap_ok[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x_tile = tl.load(
            x_ptr + b_i64 * stride_xb + src_t_safe[:, None] * stride_xt + c_i64[None, :] * stride_xc,
            mask=tap_ok[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        if HAS_MASK:
            m_src = tl.load(
                mask_ptr + b_i64 * stride_mb + src_t_safe * stride_mt,
                mask=tap_ok,
                other=0.0,
            ).to(tl.float32)
            x_tile = x_tile * m_src[:, None]

        acc += tl.sum((dy_tile * inv_scale) * x_tile, axis=0)
        tile_id = tile_id + num_chunks_i64

    tl.store(
        partial_dw_ptr + pid_chunk * stride_p_chunk + lag * stride_p_k + c_i64 * stride_p_c,
        acc,
        mask=c_mask,
    )


def _reference_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    dynamic_weights: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    document_positions: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    weight_reversed: bool = False,
    inv_scale: float = 1.0,
) -> torch.Tensor:
    """Pure-PyTorch FP32 (or FP64 when inputs are float64) reference matching static and dynamic short convolution."""
    input_dtype = hidden_states.dtype
    acc_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
    batch, seq_len, hidden_size = hidden_states.shape
    x_f = hidden_states.to(acc_dtype)
    ctx = x_f if conv_mask is None else x_f * conv_mask.to(device=x_f.device, dtype=acc_dtype).unsqueeze(-1)
    w_kh = weight.to(acc_dtype).flip(-1).transpose(0, 1) if weight_reversed else weight.to(acc_dtype)
    kernel_size = w_kh.shape[0]
    if dynamic_weights is not None:
        num_heads = dynamic_weights.shape[2]
        head_dim = hidden_size // num_heads
        dyn_f = dynamic_weights.to(acc_dtype)  # [B, S, num_heads, K]
    else:
        num_heads = 1
        head_dim = hidden_size
        dyn_f = None

    pos = None
    if document_positions is not None:
        pos = document_positions.to(device=x_f.device).expand(batch, seq_len)
    sidx = None
    if seq_idx is not None:
        sidx = seq_idx.to(device=x_f.device)

    acc = torch.zeros_like(x_f)
    for lag in range(kernel_size):
        if lag == 0:
            shifted = ctx
            if pos is not None and not weight_reversed:
                shifted = shifted * (pos >= 0).unsqueeze(-1).to(acc_dtype)
        else:
            if lag >= seq_len:
                continue
            shifted = F.pad(ctx[:, :-lag, :], (0, 0, lag, 0))
            if pos is not None:
                shifted = shifted * (pos >= lag).unsqueeze(-1).to(acc_dtype)
            elif sidx is not None:
                same = torch.zeros((batch, seq_len), device=x_f.device, dtype=torch.bool)
                same[:, lag:] = sidx[:, :-lag] == sidx[:, lag:]
                shifted = shifted * same.unsqueeze(-1).to(acc_dtype)

        w_lag = w_kh[lag]  # [H]
        if dyn_f is not None:
            d_lag = (
                dyn_f[..., lag]
                .unsqueeze(-1)
                .expand(batch, seq_len, num_heads, head_dim)
                .reshape(batch, seq_len, hidden_size)
            )
            acc = acc + shifted * (w_lag + d_lag)
        else:
            acc = acc + shifted * w_lag

    return ((acc + x_f) * inv_scale).to(input_dtype)


def _prepare_isolation(
    document_positions: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    batch: int,
    seq_len: int,
    device: torch.device,
    placeholder: torch.Tensor,
) -> tuple[int, torch.Tensor, int, int]:
    # Preserve full 64-bit integer width so large IDs/positions (>= 2^31) never wrap when compared.
    if document_positions is not None:
        if (
            document_positions.device == device
            and document_positions.dtype is torch.int64
            and not document_positions.is_neg()
            and (document_positions.data_ptr() % 16) == 0
            and (
                document_positions.is_contiguous()
                or (document_positions.stride(0) == 0 and document_positions.stride(1) == 1)
            )
        ):
            iso = document_positions
        else:
            iso = _ensure_contiguous_aligned(document_positions.to(device=device, dtype=torch.int64))
        # Broadcast [1, S] or zero-batch-stride expanded positions via stride_ib=0 without allocating a copy.
        stride_ib = 0 if iso.shape[0] == 1 else iso.stride(0)
        return _ISO_POSITIONS, iso, stride_ib, iso.stride(1)
    if seq_idx is not None:
        if (
            seq_idx.device == device
            and seq_idx.dtype is torch.int64
            and not seq_idx.is_neg()
            and seq_idx.is_contiguous()
            and (seq_idx.data_ptr() % 16) == 0
        ):
            iso = seq_idx
        else:
            iso = _ensure_contiguous_aligned(seq_idx.to(device=device, dtype=torch.int64))
        return _ISO_SEQ_IDX, iso, iso.stride(0), iso.stride(1)
    return _ISO_NONE, placeholder, 0, 0


def _prepare_mask(
    conv_mask: torch.Tensor | None, device: torch.device, placeholder: torch.Tensor
) -> tuple[bool, torch.Tensor, int, int]:
    if conv_mask is None:
        return False, placeholder, 0, 0
    if (
        conv_mask.device == device
        and conv_mask.dtype is torch.float32
        and not conv_mask.is_neg()
        and conv_mask.is_contiguous()
        and (conv_mask.data_ptr() % 16) == 0
    ):
        mask_t = conv_mask
    else:
        mask_t = _ensure_contiguous_aligned(conv_mask.to(device=device, dtype=torch.float32))
    return True, mask_t, mask_t.stride(0), mask_t.stride(1)


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    t = type(tensor)
    if t is torch.Tensor:
        return True
    return t is torch.nn.Parameter and type(tensor.data) is torch.Tensor


def _can_launch_triton_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    dynamic_weights: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    document_positions: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    kernel_size: int,
    *,
    weight_reversed: bool = False,
) -> bool:
    if (
        not short_conv_kernel_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not hidden_states.is_cuda
        or weight.device != hidden_states.device
        or not (_is_plain_tensor(hidden_states) and _is_plain_tensor(weight))
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or weight.dtype not in _SUPPORTED_DTYPES
        or hidden_states.dim() != 3
        or weight.dim() != 2
        or kernel_size < 1
        or kernel_size > MAX_FUSED_CONV_KERNEL_SIZE
    ):
        return False
    # Delegate static conv with seq_idx to native causal_conv1d (which suppresses all taps on negative seq_idx).
    if weight_reversed and seq_idx is not None:
        return False
    batch, seq_len, hidden_size = hidden_states.shape
    if batch == 0 or seq_len == 0 or hidden_size == 0:
        return False
    expected_w_shape = (hidden_size, kernel_size) if weight_reversed else (kernel_size, hidden_size)
    if weight.shape != expected_w_shape:
        return False
    if document_positions is not None and seq_idx is not None:
        return False
    if conv_mask is not None and (
        not _is_plain_tensor(conv_mask)
        or conv_mask.requires_grad
        or conv_mask.is_complex()
        or conv_mask.dtype == torch.float64
        or conv_mask.dim() != 2
        or conv_mask.shape != (batch, seq_len)
    ):
        return False
    if seq_idx is not None and (
        not _is_plain_tensor(seq_idx)
        or seq_idx.is_complex()
        or seq_idx.is_floating_point()
        or seq_idx.dim() != 2
        or seq_idx.shape != (batch, seq_len)
    ):
        return False
    if document_positions is not None and (
        not _is_plain_tensor(document_positions)
        or document_positions.is_complex()
        or document_positions.is_floating_point()
        or document_positions.dim() != 2
        or document_positions.shape[1] != seq_len
        or document_positions.shape[0] not in (1, batch)
    ):
        return False
    if dynamic_weights is not None:
        if (
            not _is_plain_tensor(dynamic_weights)
            or dynamic_weights.device != hidden_states.device
            or dynamic_weights.dtype not in _SUPPORTED_DTYPES
            or dynamic_weights.dim() != 4
            or dynamic_weights.shape[0] != batch
            or dynamic_weights.shape[1] != seq_len
            or dynamic_weights.shape[3] != kernel_size
        ):
            return False
        num_heads = dynamic_weights.shape[2]
        if num_heads < 1 or num_heads > _MAX_GRID_DIM_YZ or hidden_size % num_heads != 0:
            return False
    block_t, block_c = 16, 64
    num_t_blocks = (seq_len + block_t - 1) // block_t
    num_c_blocks = (hidden_size + block_c - 1) // block_c
    return batch * num_t_blocks <= _MAX_GRID_DIM_X and num_c_blocks <= _MAX_GRID_DIM_YZ


can_use_fused_short_conv = _can_launch_triton_short_conv


class _FusedShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        dynamic_weights: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        document_positions: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        weight_reversed: bool,
        inv_scale: float,
    ) -> torch.Tensor:
        batch, seq_len, hidden_size = hidden_states.shape
        device = hidden_states.device
        kernel_size = weight.shape[1] if weight_reversed else weight.shape[0]
        has_dynamic = dynamic_weights is not None
        num_heads = dynamic_weights.shape[2] if has_dynamic else 1
        head_dim = hidden_size // num_heads

        # Inside autograd.Function.forward, torch.is_grad_enabled() is always False; check ctx.needs_input_grad instead
        # so inference tensors (including mask/isolation tensors) are cloned before save_for_backward.
        will_save_for_backward = not torch.is_inference_mode_enabled() and any(ctx.needs_input_grad)
        if will_save_for_backward:
            if hidden_states.is_inference():
                hidden_states = hidden_states.clone()
            if weight.is_inference():
                weight = weight.clone()
            if has_dynamic and dynamic_weights.is_inference():
                dynamic_weights = dynamic_weights.clone()

        x = _ensure_contiguous_aligned(hidden_states)
        w = _ensure_contiguous_aligned(weight)
        # Normalize static weight strides as (stride_wk, stride_wc) for [H, K] reversed or [K, H] layouts.
        stride_wk, stride_wc = (w.stride(1), w.stride(0)) if weight_reversed else (w.stride(0), w.stride(1))

        if has_dynamic:
            dyn = _ensure_contiguous_aligned(dynamic_weights)
            stride_db, stride_dt, stride_dh, stride_dk = dyn.stride()
        else:
            dyn = x
            stride_db = stride_dt = stride_dh = stride_dk = 0

        has_mask, mask_t, stride_mb, stride_mt = _prepare_mask(conv_mask, device, x)
        iso_mode, iso_t, stride_ib, stride_it = _prepare_isolation(
            document_positions, seq_idx, batch, seq_len, device, x
        )
        if will_save_for_backward:
            if has_mask and mask_t.is_inference():
                mask_t = mask_t.clone()
            if iso_mode != _ISO_NONE and iso_t.is_inference():
                iso_t = iso_t.clone()

        y = torch.empty_like(x)
        use_aligned = _is_aligned_3d(x, batch, seq_len, hidden_size) and _is_aligned_3d(y, batch, seq_len, hidden_size)

        with torch.cuda.device(device):
            if use_aligned:
                block_t = 16 if has_dynamic else 32
                block_c = _ALIGNED_BLOCK_C
                num_t_blocks = (seq_len + block_t - 1) // block_t
                grid = (batch * num_t_blocks, hidden_size // block_c)
                stride_xb = x.stride(0) if batch > 1 else 0
                stride_xt = x.stride(1) if seq_len > 1 else 0
                stride_yb = y.stride(0) if batch > 1 else 0
                stride_yt = y.stride(1) if seq_len > 1 else 0
                _short_conv_fwd_aligned_kernel[grid](
                    x,
                    w,
                    dyn,
                    mask_t,
                    iso_t,
                    y,
                    batch,
                    seq_len,
                    hidden_size,
                    inv_scale,
                    stride_xb,
                    stride_xt,
                    stride_wk,
                    stride_wc,
                    stride_db,
                    stride_dt,
                    stride_dh,
                    stride_dk,
                    stride_mb,
                    stride_mt,
                    stride_ib,
                    stride_it,
                    stride_yb,
                    stride_yt,
                    K=kernel_size,
                    HEAD_DIM=head_dim,
                    HAS_DYNAMIC=has_dynamic,
                    HAS_MASK=has_mask,
                    ISOLATION_MODE=iso_mode,
                    WEIGHT_REVERSED=weight_reversed,
                    BLOCK_T=block_t,
                    BLOCK_C=block_c,
                    num_warps=4,
                )
            else:
                block_t = 16
                block_c = 64
                num_t_blocks = (seq_len + block_t - 1) // block_t
                grid = (batch * num_t_blocks, (hidden_size + block_c - 1) // block_c)
                _short_conv_fwd_kernel[grid](
                    x,
                    w,
                    dyn,
                    mask_t,
                    iso_t,
                    y,
                    batch,
                    seq_len,
                    hidden_size,
                    inv_scale,
                    x.stride(0),
                    x.stride(1),
                    x.stride(2),
                    stride_wk,
                    stride_wc,
                    stride_db,
                    stride_dt,
                    stride_dh,
                    stride_dk,
                    stride_mb,
                    stride_mt,
                    stride_ib,
                    stride_it,
                    y.stride(0),
                    y.stride(1),
                    y.stride(2),
                    K=kernel_size,
                    HEAD_DIM=head_dim,
                    HAS_DYNAMIC=has_dynamic,
                    HAS_MASK=has_mask,
                    ISOLATION_MODE=iso_mode,
                    WEIGHT_REVERSED=weight_reversed,
                    BLOCK_T=block_t,
                    BLOCK_C=block_c,
                    num_warps=4,
                )

        ctx.save_for_backward(
            x if (ctx.needs_input_grad[1] or (has_dynamic and ctx.needs_input_grad[2])) else None,
            w if ctx.needs_input_grad[0] else None,
            dyn if (has_dynamic and ctx.needs_input_grad[0]) else None,
            mask_t if has_mask else None,
            iso_t if iso_mode != _ISO_NONE else None,
        )
        ctx.meta = (
            batch,
            seq_len,
            hidden_size,
            kernel_size,
            num_heads,
            head_dim,
            has_dynamic,
            has_mask,
            iso_mode,
            weight_reversed,
            inv_scale,
            x.dtype,
            w.dtype,
            dyn.dtype if has_dynamic else x.dtype,
            device,
        )
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x, w, dyn, mask_t, iso_t = ctx.saved_tensors
        (
            batch,
            seq_len,
            hidden_size,
            kernel_size,
            num_heads,
            head_dim,
            has_dynamic,
            has_mask,
            iso_mode,
            weight_reversed,
            inv_scale,
            x_dtype,
            w_dtype,
            dyn_dtype,
            device,
        ) = ctx.meta

        need_x_grad = ctx.needs_input_grad[0]
        need_w_grad = ctx.needs_input_grad[1]
        need_dyn_grad = has_dynamic and ctx.needs_input_grad[2]

        dy = _ensure_contiguous_aligned(grad_output)
        if mask_t is None:
            mask_arg = dy
            stride_mb = stride_mt = 0
        else:
            mask_arg = mask_t
            stride_mb, stride_mt = mask_t.stride(0), mask_t.stride(1)
        if iso_t is None:
            iso_arg = dy
            stride_ib = stride_it = 0
        else:
            iso_arg = iso_t
            stride_ib = 0 if (iso_mode == _ISO_POSITIONS and iso_t.shape[0] == 1) else iso_t.stride(0)
            stride_it = iso_t.stride(1)

        dx = None
        dw = None
        ddyn = None

        with torch.cuda.device(device):
            if need_x_grad:
                dx = torch.empty((batch, seq_len, hidden_size), device=device, dtype=x_dtype)
                if weight_reversed:
                    stride_wk, stride_wc = w.stride(1), w.stride(0)
                else:
                    stride_wk, stride_wc = w.stride(0), w.stride(1)
                if has_dynamic:
                    stride_db, stride_dt, stride_dh, stride_dk = dyn.stride()
                    dyn_arg = dyn
                else:
                    dyn_arg = dy
                    stride_db = stride_dt = stride_dh = stride_dk = 0

                if _is_aligned_3d(dy, batch, seq_len, hidden_size) and _is_aligned_3d(dx, batch, seq_len, hidden_size):
                    block_t = 16 if has_dynamic else 32
                    block_c = _ALIGNED_BLOCK_C
                    num_t_blocks = (seq_len + block_t - 1) // block_t
                    stride_dyb = dy.stride(0) if batch > 1 else 0
                    stride_dyt = dy.stride(1) if seq_len > 1 else 0
                    stride_dxb = dx.stride(0) if batch > 1 else 0
                    stride_dxt = dx.stride(1) if seq_len > 1 else 0
                    _short_conv_bwd_dx_aligned_kernel[(batch * num_t_blocks, hidden_size // block_c)](
                        dy,
                        w,
                        dyn_arg,
                        mask_arg,
                        iso_arg,
                        dx,
                        batch,
                        seq_len,
                        hidden_size,
                        inv_scale,
                        stride_dyb,
                        stride_dyt,
                        stride_wk,
                        stride_wc,
                        stride_db,
                        stride_dt,
                        stride_dh,
                        stride_dk,
                        stride_mb,
                        stride_mt,
                        stride_ib,
                        stride_it,
                        stride_dxb,
                        stride_dxt,
                        K=kernel_size,
                        HEAD_DIM=head_dim,
                        HAS_DYNAMIC=has_dynamic,
                        HAS_MASK=has_mask,
                        ISOLATION_MODE=iso_mode,
                        WEIGHT_REVERSED=weight_reversed,
                        BLOCK_T=block_t,
                        BLOCK_C=block_c,
                        num_warps=4,
                    )
                else:
                    block_t, block_c = 16, 64
                    num_t_blocks = (seq_len + block_t - 1) // block_t
                    num_c_blocks = (hidden_size + block_c - 1) // block_c
                    _short_conv_bwd_dx_kernel[(batch * num_t_blocks, num_c_blocks)](
                        dy,
                        w,
                        dyn_arg,
                        mask_arg,
                        iso_arg,
                        dx,
                        batch,
                        seq_len,
                        hidden_size,
                        inv_scale,
                        dy.stride(0),
                        dy.stride(1),
                        dy.stride(2),
                        stride_wk,
                        stride_wc,
                        stride_db,
                        stride_dt,
                        stride_dh,
                        stride_dk,
                        stride_mb,
                        stride_mt,
                        stride_ib,
                        stride_it,
                        dx.stride(0),
                        dx.stride(1),
                        dx.stride(2),
                        K=kernel_size,
                        HEAD_DIM=head_dim,
                        HAS_DYNAMIC=has_dynamic,
                        HAS_MASK=has_mask,
                        ISOLATION_MODE=iso_mode,
                        WEIGHT_REVERSED=weight_reversed,
                        BLOCK_T=block_t,
                        BLOCK_C=block_c,
                        num_warps=4,
                    )

            if need_dyn_grad:
                ddyn = torch.empty((batch, seq_len, num_heads, kernel_size), device=device, dtype=dyn_dtype)
                block_t = 16
                num_t_blocks = (seq_len + block_t - 1) // block_t
                block_d = max(16, min(128, triton.next_power_of_2(head_dim)))
                if _is_aligned_3d(dy, batch, seq_len, hidden_size) and _is_aligned_3d(x, batch, seq_len, hidden_size):
                    stride_dyb = dy.stride(0) if batch > 1 else 0
                    stride_dyt = dy.stride(1) if seq_len > 1 else 0
                    stride_xb = x.stride(0) if batch > 1 else 0
                    stride_xt = x.stride(1) if seq_len > 1 else 0
                    _short_conv_bwd_ddyn_aligned_kernel[(batch * num_t_blocks, num_heads)](
                        dy,
                        x,
                        mask_arg,
                        iso_arg,
                        ddyn,
                        batch,
                        seq_len,
                        inv_scale,
                        stride_dyb,
                        stride_dyt,
                        stride_xb,
                        stride_xt,
                        stride_mb,
                        stride_mt,
                        stride_ib,
                        stride_it,
                        ddyn.stride(0),
                        ddyn.stride(1),
                        ddyn.stride(2),
                        ddyn.stride(3),
                        K=kernel_size,
                        HEAD_DIM=head_dim,
                        HAS_MASK=has_mask,
                        ISOLATION_MODE=iso_mode,
                        BLOCK_T=block_t,
                        BLOCK_D=block_d,
                        EXACT_D=(head_dim % block_d) == 0,
                        num_warps=4,
                    )
                else:
                    _short_conv_bwd_ddyn_kernel[(batch * num_t_blocks, num_heads)](
                        dy,
                        x,
                        mask_arg,
                        iso_arg,
                        ddyn,
                        batch,
                        seq_len,
                        inv_scale,
                        dy.stride(0),
                        dy.stride(1),
                        dy.stride(2),
                        x.stride(0),
                        x.stride(1),
                        x.stride(2),
                        stride_mb,
                        stride_mt,
                        stride_ib,
                        stride_it,
                        ddyn.stride(0),
                        ddyn.stride(1),
                        ddyn.stride(2),
                        ddyn.stride(3),
                        K=kernel_size,
                        HEAD_DIM=head_dim,
                        HAS_MASK=has_mask,
                        ISOLATION_MODE=iso_mode,
                        BLOCK_T=block_t,
                        BLOCK_D=block_d,
                        num_warps=4,
                    )

            if need_w_grad:
                if _is_aligned_3d(dy, batch, seq_len, hidden_size) and _is_aligned_3d(x, batch, seq_len, hidden_size):
                    block_t, block_c = 32, _ALIGNED_BLOCK_C
                    num_t_blocks = (seq_len + block_t - 1) // block_t
                    total_tiles = batch * num_t_blocks
                    num_chunks = min(total_tiles, 128)
                    partial_dw = torch.empty(
                        (num_chunks, kernel_size, hidden_size), device=device, dtype=torch.float32
                    )
                    stride_dyb = dy.stride(0) if batch > 1 else 0
                    stride_dyt = dy.stride(1) if seq_len > 1 else 0
                    stride_xb = x.stride(0) if batch > 1 else 0
                    stride_xt = x.stride(1) if seq_len > 1 else 0
                    _short_conv_bwd_dw_aligned_kernel[(num_chunks, hidden_size // block_c, kernel_size)](
                        dy,
                        x,
                        mask_arg,
                        iso_arg,
                        partial_dw,
                        batch,
                        seq_len,
                        hidden_size,
                        num_t_blocks,
                        total_tiles,
                        num_chunks,
                        inv_scale,
                        stride_dyb,
                        stride_dyt,
                        stride_xb,
                        stride_xt,
                        stride_mb,
                        stride_mt,
                        stride_ib,
                        stride_it,
                        partial_dw.stride(0),
                        partial_dw.stride(1),
                        HAS_MASK=has_mask,
                        ISOLATION_MODE=iso_mode,
                        WEIGHT_REVERSED=weight_reversed,
                        BLOCK_T=block_t,
                        BLOCK_C=block_c,
                        num_warps=4,
                    )
                else:
                    block_t, block_c = 16, 64
                    num_t_blocks = (seq_len + block_t - 1) // block_t
                    num_c_blocks = (hidden_size + block_c - 1) // block_c
                    total_tiles = batch * num_t_blocks
                    num_chunks = min(total_tiles, 128)
                    partial_dw = torch.empty(
                        (num_chunks, kernel_size, hidden_size), device=device, dtype=torch.float32
                    )
                    _short_conv_bwd_dw_kernel[(num_chunks, num_c_blocks, kernel_size)](
                        dy,
                        x,
                        mask_arg,
                        iso_arg,
                        partial_dw,
                        batch,
                        seq_len,
                        hidden_size,
                        num_t_blocks,
                        total_tiles,
                        num_chunks,
                        inv_scale,
                        dy.stride(0),
                        dy.stride(1),
                        dy.stride(2),
                        x.stride(0),
                        x.stride(1),
                        x.stride(2),
                        stride_mb,
                        stride_mt,
                        stride_ib,
                        stride_it,
                        partial_dw.stride(0),
                        partial_dw.stride(1),
                        partial_dw.stride(2),
                        HAS_MASK=has_mask,
                        ISOLATION_MODE=iso_mode,
                        WEIGHT_REVERSED=weight_reversed,
                        BLOCK_T=block_t,
                        BLOCK_C=block_c,
                        num_warps=4,
                    )
                dw_kh = partial_dw.sum(dim=0)
                dw = dw_kh.flip(0).transpose(0, 1).contiguous().to(w_dtype) if weight_reversed else dw_kh.to(w_dtype)

        return dx, dw, ddyn, None, None, None, None, None


def _can_launch_dynamic_weights(dynamic_weights: torch.Tensor, hidden_states: torch.Tensor, kernel_size: int) -> bool:
    batch, seq_len, hidden_size = hidden_states.shape
    if (
        not _is_plain_tensor(dynamic_weights)
        or dynamic_weights.device != hidden_states.device
        or dynamic_weights.dtype not in _SUPPORTED_DTYPES
        or dynamic_weights.dim() != 4
        or dynamic_weights.shape[0] != batch
        or dynamic_weights.shape[1] != seq_len
        or dynamic_weights.shape[3] != kernel_size
    ):
        return False
    num_heads = dynamic_weights.shape[2]
    return 1 <= num_heads <= _MAX_GRID_DIM_YZ and hidden_size % num_heads == 0


def fused_static_short_conv(
    hidden_states: torch.Tensor,
    weight_hk: torch.Tensor,
    *,
    conv_mask: torch.Tensor | None = None,
    document_positions: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    _validated: bool = False,
) -> torch.Tensor:
    """Fused ``Inkling2[Loop]ShortConvolution``: ``(conv1d(mask(x), w) + x) / sqrt(K + 1)`` where ``weight_hk`` has
    shape ``[H, K]`` with ``weight_hk[:, K - 1 - lag]`` weighting token ``t - lag``."""
    kernel_size = weight_hk.shape[1]
    inv_scale = 1.0 / math.sqrt(kernel_size + 1)
    if _validated or _can_launch_triton_short_conv(
        hidden_states,
        weight_hk,
        None,
        conv_mask,
        document_positions,
        seq_idx,
        kernel_size,
        weight_reversed=True,
    ):
        return _FusedShortConvFn.apply(
            hidden_states, weight_hk, None, conv_mask, document_positions, seq_idx, True, inv_scale
        )
    return _reference_short_conv(
        hidden_states,
        weight_hk,
        conv_mask=conv_mask,
        document_positions=document_positions,
        seq_idx=seq_idx,
        weight_reversed=True,
        inv_scale=inv_scale,
    )


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    static_weight_kh: torch.Tensor,
    dynamic_weights: torch.Tensor,
    *,
    conv_mask: torch.Tensor | None = None,
    document_positions: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    _base_validated: bool = False,
) -> torch.Tensor:
    """Fused ``Inkling2[Loop]DynamicShortConvolution``: ``(dyn_conv(mask(x), static + dyn) + x) / sqrt(2*K + 1)``
    where ``static_weight_kh`` is ``[K, H]`` and ``dynamic_weights`` is ``[B, S, num_heads, K]`` (index 0 = lag 0)."""
    kernel_size = static_weight_kh.shape[0]
    inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)
    can_launch = (
        _can_launch_dynamic_weights(dynamic_weights, hidden_states, kernel_size)
        if _base_validated
        else _can_launch_triton_short_conv(
            hidden_states, static_weight_kh, dynamic_weights, conv_mask, document_positions, seq_idx, kernel_size
        )
    )
    if can_launch:
        return _FusedShortConvFn.apply(
            hidden_states, static_weight_kh, dynamic_weights, conv_mask, document_positions, seq_idx, False, inv_scale
        )
    return _reference_short_conv(
        hidden_states,
        static_weight_kh,
        dynamic_weights=dynamic_weights,
        conv_mask=conv_mask,
        document_positions=document_positions,
        seq_idx=seq_idx,
        weight_reversed=False,
        inv_scale=inv_scale,
    )


def warm_short_conv_kernels(
    specs: list[tuple[bool, int, int, int, torch.dtype, torch.dtype, torch.dtype, bool]],
    *,
    device: torch.device | None = None,
) -> None:
    """Compile the Triton short-conv kernels for each ``(has_dynamic, kernel_size, hidden_size, num_heads, x_dtype,
    w_dtype, dyn_dtype, train_weight)`` signature so no rank compiles mid-run."""
    if not specs or not short_conv_kernel_enabled() or not torch.cuda.is_available():
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if device.type != "cuda":
        return

    seen = sorted(set(specs), key=str)
    # B=2, S=256 avoids unit-batch/unit-chunk/unit-stride Triton specializations during warm-up.
    batch, seq_len = 2, 256
    with (
        torch.cuda.device(device),
        torch.autocast("cuda", enabled=False),
        torch.inference_mode(False),
        torch.enable_grad(),
    ):
        for has_dynamic, kernel_size, hidden_size, num_heads, x_dtype, w_dtype, dyn_dtype, train_weight in seen:
            if (
                kernel_size < 1
                or kernel_size > MAX_FUSED_CONV_KERNEL_SIZE
                or x_dtype not in _SUPPORTED_DTYPES
                or w_dtype not in _SUPPORTED_DTYPES
                or dyn_dtype not in _SUPPORTED_DTYPES
            ):
                continue
            iso_modes = (_ISO_NONE, _ISO_POSITIONS, _ISO_SEQ_IDX) if has_dynamic else (_ISO_NONE, _ISO_POSITIONS)
            for has_mask in (False, True):
                for iso_mode in iso_modes:
                    x = torch.zeros((batch, seq_len, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
                    mask = torch.ones((batch, seq_len), device=device, dtype=torch.bool) if has_mask else None
                    pos = torch.arange(seq_len, device=device).unsqueeze(0) if iso_mode == _ISO_POSITIONS else None
                    sidx = (
                        torch.zeros((batch, seq_len), device=device, dtype=torch.int64)
                        if iso_mode == _ISO_SEQ_IDX
                        else None
                    )
                    if has_dynamic:
                        w = torch.zeros(
                            (kernel_size, hidden_size), device=device, dtype=w_dtype, requires_grad=train_weight
                        )
                        dyn = torch.zeros(
                            (batch, seq_len, num_heads, kernel_size),
                            device=device,
                            dtype=dyn_dtype,
                            requires_grad=True,
                        )
                        y = fused_dynamic_short_conv(x, w, dyn, conv_mask=mask, document_positions=pos, seq_idx=sidx)
                    else:
                        w = torch.zeros(
                            (hidden_size, kernel_size), device=device, dtype=w_dtype, requires_grad=train_weight
                        )
                        y = fused_static_short_conv(x, w, conv_mask=mask, document_positions=pos)
                    y.float().sum().backward()
                    with contextlib.suppress(Exception):
                        del x, w, y
