"""Fused streaming Triton kernels for Inkling 2's block and message attention residuals.
Streams native-dtype finished and partial block states without materializing a 4D FP32 stack in forward or backward."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

# Hidden-dim tile width per program (power of two; H is a runtime argument so one binary covers every width).
_BLOCK_H = 512
# Maximum number of queries handled by the Triton path (Inkling 2 uses Q in {1, 3, 4}).
MAX_FUSED_QUERIES = 8
# Maximum K_total fused into one backward-prep CTA (covers Mini K<=5 and Small K<=9 with one binary per Q).
_MAX_FUSED_BWD_PREP_K = 16
_BWD_PREP_ROWS = 16
# Rows of (tokens * blocks) materialized per chunk when computing grad_queries for full fine-tuning (~72 MiB at H=4608).
_QUERY_GRAD_CHUNK_ROWS = 4096
# CUDA grid dimension limits: gridDim.x < 2^31, gridDim.y/z <= 65535.
_MAX_GRID_YZ = 65535
_MAX_GRID_X = (1 << 31) - 1


def attn_residual_kernel_enabled() -> bool:
    """Read per call (and at load warm-up) so ``HALO_ATTN_RESIDUAL_KERNEL=0`` falls back to the matmul path."""
    return env_flag("HALO_ATTN_RESIDUAL_KERNEL", True)


def _q_pad(num_queries: int) -> int:
    # Avoid Triton size-1 reduction axes by keeping Q_PAD >= 2.
    return max(2, triton.next_power_of_2(num_queries))


def _flatten_zero_copy(tensor: torch.Tensor, n_tokens: int, tail_shape: tuple[int, ...]) -> torch.Tensor:
    """Flatten leading dims into ``n_tokens`` without copying when strides allow (e.g. Mini's block slice view)."""
    t = tensor.resolve_neg() if tensor.is_neg() else tensor
    try:
        flat = t.view(n_tokens, *tail_shape)
    except RuntimeError:
        flat = t.reshape(n_tokens, *tail_shape)
    if flat.numel() > 0:
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        if (flat.data_ptr() % 16) != 0:
            flat = flat.clone(memory_format=torch.contiguous_format)
    return flat


def _grid_fits_triton(n_tokens: int, k_total: int, hidden_size: int) -> bool:
    return (
        0 < n_tokens <= _MAX_GRID_X
        and 0 < k_total <= _MAX_GRID_YZ
        and 0 < triton.cdiv(hidden_size, _BLOCK_H) <= _MAX_GRID_YZ
    )


@triton.jit(do_not_specialize=["n_tokens", "k_prev", "k_total", "hidden_size", "stride_bt", "stride_bk", "stride_pt"])
def _attn_res_stats_fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    scores_ptr,
    n_tokens,
    k_prev,
    k_total,
    hidden_size,
    stride_bt,
    stride_bk,
    stride_pt,
    eps,
    scale,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per (token t, block k): compute inv_rms and scaled query dot scores in a single read of x_k."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    if t >= n_tokens or k >= k_total:
        return

    q_offs = tl.arange(0, Q_PAD)
    q_mask = q_offs < NUM_QUERIES
    is_block = k < k_prev
    x_base = t * stride_bt + k * stride_bk if is_block else t * stride_pt

    sq = tl.zeros((), dtype=tl.float32)
    dots = tl.zeros((Q_PAD,), dtype=tl.float32)
    for h0 in range(0, hidden_size, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden_size
        if is_block:
            x = tl.load(block_ptr + x_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(partial_ptr + x_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        sq += tl.sum(x * x, axis=0)
        q_vals = tl.load(
            query_ptr + q_offs[:, None].to(tl.int64) * hidden_size + h_offs[None, :],
            mask=q_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dots += tl.sum(q_vals * x[None, :], axis=1)

    inv_rms = tl.rsqrt(sq / hidden_size + eps)
    tl.store(inv_rms_ptr + t * k_total + k, inv_rms)
    scores = dots * (inv_rms * scale)
    tl.store(scores_ptr + (t * k_total + k) * NUM_QUERIES + q_offs, scores, mask=q_mask)


@triton.jit(do_not_specialize=["n_tokens", "k_prev", "k_total", "hidden_size", "stride_bt", "stride_bk", "stride_pt"])
def _attn_res_mix_fwd_kernel(
    block_ptr,
    partial_ptr,
    inv_rms_ptr,
    weights_ptr,
    out_ptr,
    n_tokens,
    k_prev,
    k_total,
    hidden_size,
    stride_bt,
    stride_bk,
    stride_pt,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per (token t, h-tile): accumulate out[t, q, h] = sum_k (weights[t, k, q] * inv_rms[t, k]) * x_k[h]."""
    t = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    if t >= n_tokens:
        return
    h_mask = h_offs < hidden_size
    q_offs = tl.arange(0, Q_PAD)
    q_mask = q_offs < NUM_QUERIES

    acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    for k in range(0, k_total):
        k64 = tl.full((), k, dtype=tl.int64)
        inv_rms = tl.load(inv_rms_ptr + t * k_total + k64).to(tl.float32)
        w = tl.load(weights_ptr + (t * k_total + k64) * NUM_QUERIES + q_offs, mask=q_mask, other=0.0).to(tl.float32)
        w_eff = w * inv_rms
        if k < k_prev:
            x = tl.load(block_ptr + t * stride_bt + k64 * stride_bk + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * stride_pt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        acc += w_eff[:, None] * x[None, :]

    tl.store(
        out_ptr + (t * NUM_QUERIES + q_offs[:, None].to(tl.int64)) * hidden_size + h_offs[None, :],
        acc,
        mask=q_mask[:, None] & h_mask[None, :],
    )


@triton.jit(do_not_specialize=["n_tokens", "k_prev", "k_total", "hidden_size", "stride_bt", "stride_bk", "stride_pt"])
def _attn_res_bwd_dots_kernel(
    block_ptr,
    partial_ptr,
    grad_out_ptr,
    inv_rms_ptr,
    dw_ptr,
    n_tokens,
    k_prev,
    k_total,
    hidden_size,
    stride_bt,
    stride_bk,
    stride_pt,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per (token t, block k): compute d_weights[t, k, q] = inv_rms[t, k] * sum_h grad_out[t, q, h] * x_k[h]."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    if t >= n_tokens or k >= k_total:
        return

    q_offs = tl.arange(0, Q_PAD)
    q_mask = q_offs < NUM_QUERIES
    is_block = k < k_prev
    x_base = t * stride_bt + k * stride_bk if is_block else t * stride_pt
    inv_rms = tl.load(inv_rms_ptr + t * k_total + k).to(tl.float32)

    dots = tl.zeros((Q_PAD,), dtype=tl.float32)
    for h0 in range(0, hidden_size, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden_size
        if is_block:
            x = tl.load(block_ptr + x_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(partial_ptr + x_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dy = tl.load(
            grad_out_ptr + (t * NUM_QUERIES + q_offs[:, None].to(tl.int64)) * hidden_size + h_offs[None, :],
            mask=q_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dots += tl.sum(dy * x[None, :], axis=1)

    tl.store(dw_ptr + (t * k_total + k) * NUM_QUERIES + q_offs, dots * inv_rms, mask=q_mask)


@triton.jit(do_not_specialize=["n_tokens", "k_total", "hidden_size"])
def _attn_res_bwd_prep_kernel(
    weights_ptr,
    dw_ptr,
    scores_ptr,
    dscores_ptr,
    c_ptr,
    n_tokens,
    k_total,
    hidden_size: tl.int64,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    """Per token tile: fuse softmax Jacobian d_scores and RMSNorm scalar c_coeff in FP32."""
    t_offs = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK).to(tl.int64)
    t_mask = t_offs < n_tokens
    k_offs = tl.arange(0, K_PAD).to(tl.int64)
    k_mask = k_offs < k_total
    q_offs = tl.arange(0, Q_PAD).to(tl.int64)
    q_mask = q_offs < NUM_QUERIES

    k_tot64 = tl.zeros((), dtype=tl.int64) + k_total
    base = (t_offs[:, None, None] * k_tot64 + k_offs[None, :, None]) * NUM_QUERIES + q_offs[None, None, :]
    m3 = t_mask[:, None, None] & k_mask[None, :, None] & q_mask[None, None, :]
    w = tl.load(weights_ptr + base, mask=m3, other=0.0).to(tl.float32)
    dw = tl.load(dw_ptr + base, mask=m3, other=0.0).to(tl.float32)
    sc = tl.load(scores_ptr + base, mask=m3, other=0.0).to(tl.float32)

    p = w * dw
    z = tl.sum(p, axis=1)
    ds = w * (dw - z[:, None, :])
    tl.store(dscores_ptr + base, ds, mask=m3)

    c = (tl.sum(p, axis=2) + tl.sum(ds * sc, axis=2)) / hidden_size
    tl.store(c_ptr + t_offs[:, None] * k_tot64 + k_offs[None, :], c, mask=t_mask[:, None] & k_mask[None, :])


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "k_prev",
        "k_total",
        "hidden_size",
        "stride_bt",
        "stride_bk",
        "stride_pt",
        "write_block",
        "write_partial",
    ]
)
def _attn_res_bwd_dx_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    grad_out_ptr,
    inv_rms_ptr,
    weights_ptr,
    dscores_ptr,
    c_ptr,
    dblock_ptr,
    dpartial_ptr,
    n_tokens,
    k_prev,
    k_total,
    hidden_size,
    stride_bt,
    stride_bk,
    stride_pt,
    scale,
    write_block,
    write_partial,
    NUM_QUERIES: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per (token t, block k, h-tile): stream exact RMSNorm + attention backward directly to dblock/dpartial."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    if t >= n_tokens or k >= k_total:
        return
    is_block = k < k_prev
    if is_block and write_block == 0:
        return
    if (not is_block) and write_partial == 0:
        return

    h_offs = tl.program_id(2).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden_size
    q_offs = tl.arange(0, Q_PAD)
    q_mask = q_offs < NUM_QUERIES

    inv_rms = tl.load(inv_rms_ptr + t * k_total + k).to(tl.float32)
    c_val = tl.load(c_ptr + t * k_total + k).to(tl.float32)
    w = tl.load(weights_ptr + (t * k_total + k) * NUM_QUERIES + q_offs, mask=q_mask, other=0.0).to(tl.float32)
    ds = tl.load(dscores_ptr + (t * k_total + k) * NUM_QUERIES + q_offs, mask=q_mask, other=0.0).to(tl.float32)

    dy = tl.load(
        grad_out_ptr + (t * NUM_QUERIES + q_offs[:, None].to(tl.int64)) * hidden_size + h_offs[None, :],
        mask=q_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    qv = tl.load(
        query_ptr + q_offs[:, None].to(tl.int64) * hidden_size + h_offs[None, :],
        mask=q_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    if is_block:
        x = tl.load(block_ptr + t * stride_bt + k * stride_bk + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(partial_ptr + t * stride_pt + h_offs, mask=h_mask, other=0.0).to(tl.float32)

    dx_hat = tl.sum(w[:, None] * dy + (ds[:, None] * scale) * qv, axis=0)
    dx = inv_rms * dx_hat - (c_val * inv_rms * inv_rms) * x

    if is_block:
        tl.store(dblock_ptr + (t * k_prev + k) * hidden_size + h_offs, dx.to(dblock_ptr.dtype.element_ty), mask=h_mask)
    else:
        tl.store(dpartial_ptr + t * hidden_size + h_offs, dx.to(dpartial_ptr.dtype.element_ty), mask=h_mask)


def _accumulate_query_grad(
    block_3d: torch.Tensor,
    partial_2d: torch.Tensor,
    d_scores: torch.Tensor,
    inv_rms: torch.Tensor,
    scale: float,
    queries_dtype: torch.dtype,
) -> torch.Tensor:
    """Chunked FP32 query-gradient reduction (zero atomics, bounded peak memory even on BF16/strided inputs)."""
    n_tokens, k_prev, hidden_size = block_3d.shape
    num_queries = d_scores.shape[-1]
    coeff = d_scores * (inv_rms.unsqueeze(-1) * scale)  # [T, K, Q]
    grad_q_acc = torch.zeros((num_queries, hidden_size), device=partial_2d.device, dtype=torch.float32)

    # Partial block contribution (k = k_prev), chunked when upcasting half-precision partials.
    for t0 in range(0, n_tokens, _QUERY_GRAD_CHUNK_ROWS):
        t1 = min(t0 + _QUERY_GRAD_CHUNK_ROWS, n_tokens)
        grad_q_acc.add_(coeff[t0:t1, k_prev, :].t() @ partial_2d[t0:t1].float())

    if k_prev > 0:
        chunk_t = max(1, _QUERY_GRAD_CHUNK_ROWS // k_prev)
        for t0 in range(0, n_tokens, chunk_t):
            t1 = min(t0 + chunk_t, n_tokens)
            c_blk = coeff[t0:t1, :k_prev, :].reshape(-1, num_queries).t()
            x_blk = block_3d[t0:t1].reshape(-1, hidden_size).float()
            grad_q_acc.add_(c_blk @ x_blk)

    return grad_q_acc.to(queries_dtype)


def _eager_streaming_forward(
    block_3d: torch.Tensor,
    partial_2d: torch.Tensor,
    queries_2d: torch.Tensor,
    eps: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU / non-Triton implementation of the same two-stage streaming equations."""
    k_prev = block_3d.shape[1]
    hidden_size = partial_2d.shape[-1]
    stacked = (
        torch.cat([block_3d.float(), partial_2d.float().unsqueeze(1)], dim=1)
        if k_prev > 0
        else partial_2d.float().unsqueeze(1)
    )
    inv_rms = torch.rsqrt(stacked.square().mean(dim=-1) + eps)  # [T, K]
    normed = stacked * inv_rms.unsqueeze(-1)  # [T, K, H]
    scores = (normed @ queries_2d.float().t()) * scale  # [T, K, Q]
    weights = scores.softmax(dim=1)  # [T, K, Q]
    out = weights.transpose(1, 2) @ normed  # [T, Q, H]
    assert out.shape[-1] == hidden_size
    return out, inv_rms, scores, weights


def _eager_streaming_backward(
    block_3d: torch.Tensor,
    partial_2d: torch.Tensor,
    queries_2d: torch.Tensor,
    grad_out_3d: torch.Tensor,
    inv_rms: torch.Tensor,
    scores: torch.Tensor,
    weights: torch.Tensor,
    scale: float,
    needs_block: bool,
    needs_partial: bool,
    needs_queries: bool,
    queries_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Exact analytical backward matching the Triton kernels' equations (used on CPU / oversized grids)."""
    _n_tokens, k_prev, hidden_size = block_3d.shape
    stacked = (
        torch.cat([block_3d.float(), partial_2d.float().unsqueeze(1)], dim=1)
        if k_prev > 0
        else partial_2d.float().unsqueeze(1)
    )
    d_w = (stacked @ grad_out_3d.transpose(1, 2)) * inv_rms.unsqueeze(-1)  # [T, K, Q]
    dot_w_dw = (weights * d_w).sum(dim=1, keepdim=True)  # [T, 1, Q]
    d_scores = weights * (d_w - dot_w_dw)  # [T, K, Q]
    c_coeff = ((weights * d_w).sum(dim=-1) + (d_scores * scores).sum(dim=-1)) / hidden_size  # [T, K]

    grad_block = grad_partial = grad_queries = None
    if needs_block or needs_partial:
        q_f32 = queries_2d.float()
        dx_hat = weights @ grad_out_3d + (d_scores * scale) @ q_f32  # [T, K, H]
        dx = inv_rms.unsqueeze(-1) * dx_hat - (c_coeff * inv_rms * inv_rms).unsqueeze(-1) * stacked
        if needs_block:
            grad_block = dx[:, :k_prev, :].to(block_3d.dtype)
        if needs_partial:
            grad_partial = dx[:, k_prev, :].to(partial_2d.dtype)

    if needs_queries:
        grad_queries = _accumulate_query_grad(block_3d, partial_2d, d_scores, inv_rms, scale, queries_dtype)

    return grad_block, grad_partial, grad_queries


class _FusedAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_3d: torch.Tensor,
        partial_2d: torch.Tensor,
        queries_2d: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        n_tokens, k_prev, hidden_size = block_3d.shape
        k_total = k_prev + 1
        num_queries = queries_2d.shape[0]
        device = partial_2d.device
        scale = hidden_size**-0.5

        # Keep strided block/partial views zero-copy as long as the inner hidden dim is contiguous!
        block_v = block_3d if (k_prev == 0 or block_3d.stride(-1) == 1) else block_3d.contiguous()
        partial_v = partial_2d if partial_2d.stride(-1) == 1 else partial_2d.contiguous()
        if (
            queries_2d.dtype is torch.float32
            and not queries_2d.is_neg()
            and queries_2d.is_contiguous()
            and (queries_2d.data_ptr() % 16) == 0
        ):
            queries_c = queries_2d
        else:
            q_resolved = queries_2d.resolve_neg() if queries_2d.is_neg() else queries_2d
            queries_c = q_resolved.float().contiguous()
            if queries_c.numel() > 0 and (queries_c.data_ptr() % 16) != 0:
                queries_c = queries_c.clone(memory_format=torch.contiguous_format)

        use_triton = (
            block_v.is_cuda
            and partial_v.is_cuda
            and queries_c.is_cuda
            and _grid_fits_triton(n_tokens, k_total, hidden_size)
        )

        with torch.amp.autocast(device.type, enabled=False):
            if use_triton:
                q_pad = _q_pad(num_queries)
                inv_rms = torch.empty((n_tokens, k_total), device=device, dtype=torch.float32)
                scores = torch.empty((n_tokens, k_total, num_queries), device=device, dtype=torch.float32)
                block_arg = block_v if k_prev > 0 else partial_v
                stride_bt = block_v.stride(0) if k_prev > 0 else 0
                stride_bk = block_v.stride(1) if k_prev > 0 else 0
                stride_pt = partial_v.stride(0)
                with torch.cuda.device(device):
                    _attn_res_stats_fwd_kernel[(n_tokens, k_total)](
                        block_arg,
                        partial_v,
                        queries_c,
                        inv_rms,
                        scores,
                        n_tokens,
                        k_prev,
                        k_total,
                        hidden_size,
                        stride_bt,
                        stride_bk,
                        stride_pt,
                        eps,
                        scale,
                        NUM_QUERIES=num_queries,
                        Q_PAD=q_pad,
                        BLOCK_H=_BLOCK_H,
                    )
                    weights = scores.softmax(dim=1)
                    out = torch.empty((n_tokens, num_queries, hidden_size), device=device, dtype=torch.float32)
                    _attn_res_mix_fwd_kernel[(n_tokens, triton.cdiv(hidden_size, _BLOCK_H))](
                        block_arg,
                        partial_v,
                        inv_rms,
                        weights,
                        out,
                        n_tokens,
                        k_prev,
                        k_total,
                        hidden_size,
                        stride_bt,
                        stride_bk,
                        stride_pt,
                        NUM_QUERIES=num_queries,
                        Q_PAD=q_pad,
                        BLOCK_H=_BLOCK_H,
                    )
            else:
                out, inv_rms, scores, weights = _eager_streaming_forward(
                    block_v, partial_v, queries_c, eps=eps, scale=scale
                )

        ctx.save_for_backward(block_v, partial_v, queries_c, inv_rms, scores, weights)
        ctx.queries_dtype = queries_2d.dtype
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        block_v, partial_v, queries_c, inv_rms, scores, weights = ctx.saved_tensors
        n_tokens, k_prev, hidden_size = block_v.shape
        k_total = k_prev + 1
        num_queries = queries_c.shape[0]
        device = partial_v.device
        scale = ctx.scale

        needs_block = ctx.needs_input_grad[0]
        needs_partial = ctx.needs_input_grad[1]
        needs_queries = ctx.needs_input_grad[2]

        if (
            grad_out.dtype is torch.float32
            and not grad_out.is_neg()
            and grad_out.is_contiguous()
            and (grad_out.data_ptr() % 16) == 0
        ):
            grad_out_f32 = grad_out
        else:
            g_resolved = grad_out.resolve_neg() if grad_out.is_neg() else grad_out
            grad_out_f32 = g_resolved.float().contiguous()
            if grad_out_f32.numel() > 0 and (grad_out_f32.data_ptr() % 16) != 0:
                grad_out_f32 = grad_out_f32.clone(memory_format=torch.contiguous_format)
        use_triton = (
            block_v.is_cuda
            and partial_v.is_cuda
            and queries_c.is_cuda
            and _grid_fits_triton(n_tokens, k_total, hidden_size)
        )

        with torch.amp.autocast(device.type, enabled=False):
            if use_triton:
                q_pad = _q_pad(num_queries)
                block_arg = block_v if k_prev > 0 else partial_v
                stride_bt = block_v.stride(0) if k_prev > 0 else 0
                stride_bk = block_v.stride(1) if k_prev > 0 else 0
                stride_pt = partial_v.stride(0)
                with torch.cuda.device(device):
                    d_w = torch.empty((n_tokens, k_total, num_queries), device=device, dtype=torch.float32)
                    _attn_res_bwd_dots_kernel[(n_tokens, k_total)](
                        block_arg,
                        partial_v,
                        grad_out_f32,
                        inv_rms,
                        d_w,
                        n_tokens,
                        k_prev,
                        k_total,
                        hidden_size,
                        stride_bt,
                        stride_bk,
                        stride_pt,
                        NUM_QUERIES=num_queries,
                        Q_PAD=q_pad,
                        BLOCK_H=_BLOCK_H,
                    )
                    if k_total <= _MAX_FUSED_BWD_PREP_K:
                        weights_c = weights if weights.is_contiguous() else weights.contiguous()
                        scores_c = scores if scores.is_contiguous() else scores.contiguous()
                        d_scores = torch.empty((n_tokens, k_total, num_queries), device=device, dtype=torch.float32)
                        c_coeff = torch.empty((n_tokens, k_total), device=device, dtype=torch.float32)
                        _attn_res_bwd_prep_kernel[(triton.cdiv(n_tokens, _BWD_PREP_ROWS),)](
                            weights_c,
                            d_w,
                            scores_c,
                            d_scores,
                            c_coeff,
                            n_tokens,
                            k_total,
                            hidden_size,
                            NUM_QUERIES=num_queries,
                            Q_PAD=q_pad,
                            K_PAD=_MAX_FUSED_BWD_PREP_K,
                            ROWS_PER_BLOCK=_BWD_PREP_ROWS,
                            num_warps=4,
                        )
                    else:
                        dot_w_dw = (weights * d_w).sum(dim=1, keepdim=True)
                        d_scores = (weights * (d_w - dot_w_dw)).contiguous()
                        c_coeff = (
                            ((weights * d_w).sum(dim=-1) + (d_scores * scores).sum(dim=-1)) / hidden_size
                        ).contiguous()

                    grad_block = (
                        torch.empty((n_tokens, k_prev, hidden_size), device=device, dtype=block_v.dtype)
                        if needs_block
                        else None
                    )
                    grad_partial = (
                        torch.empty((n_tokens, hidden_size), device=device, dtype=partial_v.dtype)
                        if needs_partial
                        else None
                    )
                    write_block = int(needs_block and k_prev > 0)
                    write_partial = int(needs_partial)
                    if write_block or write_partial:
                        dblock_arg = grad_block if write_block else block_v
                        dpartial_arg = grad_partial if write_partial else partial_v
                        _attn_res_bwd_dx_kernel[(n_tokens, k_total, triton.cdiv(hidden_size, _BLOCK_H))](
                            block_arg,
                            partial_v,
                            queries_c,
                            grad_out_f32,
                            inv_rms,
                            weights,
                            d_scores,
                            c_coeff,
                            dblock_arg,
                            dpartial_arg,
                            n_tokens,
                            k_prev,
                            k_total,
                            hidden_size,
                            stride_bt,
                            stride_bk,
                            stride_pt,
                            scale,
                            write_block,
                            write_partial,
                            NUM_QUERIES=num_queries,
                            Q_PAD=q_pad,
                            BLOCK_H=_BLOCK_H,
                        )

                    grad_queries = (
                        _accumulate_query_grad(block_v, partial_v, d_scores, inv_rms, scale, ctx.queries_dtype)
                        if needs_queries
                        else None
                    )
            else:
                grad_block, grad_partial, grad_queries = _eager_streaming_backward(
                    block_v,
                    partial_v,
                    queries_c,
                    grad_out_f32,
                    inv_rms,
                    scores,
                    weights,
                    scale=scale,
                    needs_block=needs_block,
                    needs_partial=needs_partial,
                    needs_queries=needs_queries,
                    queries_dtype=ctx.queries_dtype,
                )

        return grad_block, grad_partial, grad_queries, None


def fused_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused streaming attention residual over ``[block_states, partial_block_states]``.

    Args:
        block_states: ``[..., K_prev, H]`` finished block states (``K_prev >= 0``).
        partial_block_states: ``[..., H]`` current partial block state.
        queries: ``[H]`` or ``[Q, H]`` learned query vectors (``1 <= Q <= MAX_FUSED_QUERIES``).
        eps: Unweighted RMSNorm epsilon.

    Returns:
        ``[..., Q, H]`` float32 attention-weighted normalized states.
    """
    if partial_block_states.ndim < 1:
        raise ValueError(f"partial_block_states must be at least 1D, got shape {tuple(partial_block_states.shape)}.")
    leading = partial_block_states.shape[:-1]
    hidden_size = partial_block_states.shape[-1]
    if block_states.ndim != partial_block_states.ndim + 1 or block_states.shape[:-2] != leading:
        raise ValueError(
            f"block_states shape {tuple(block_states.shape)} does not match partial_block_states shape "
            f"{tuple(partial_block_states.shape)}."
        )
    if block_states.shape[-1] != hidden_size:
        raise ValueError(
            f"block_states hidden_size {block_states.shape[-1]} != partial_block_states hidden_size {hidden_size}."
        )
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}.")
    if block_states.device != partial_block_states.device or queries.device != partial_block_states.device:
        raise ValueError(
            f"All operands must share one device, got block_states={block_states.device}, "
            f"partial_block_states={partial_block_states.device}, queries={queries.device}."
        )

    queries_2d = queries.reshape(-1, hidden_size)
    num_queries = queries_2d.shape[0]
    if num_queries <= 0 or num_queries > MAX_FUSED_QUERIES:
        raise ValueError(f"num_queries must be in 1..{MAX_FUSED_QUERIES}, got {num_queries}.")

    # Avoid saving inference-mode tensors directly when reused under grad mode with a trainable query.
    if torch.is_grad_enabled():
        if block_states.is_inference():
            block_states = block_states.clone()
        if partial_block_states.is_inference():
            partial_block_states = partial_block_states.clone()
        if queries_2d.is_inference():
            queries_2d = queries_2d.clone()

    n_tokens = math.prod(leading)
    k_prev = block_states.shape[-2]
    if n_tokens == 0:
        out = torch.empty(
            (*leading, num_queries, hidden_size), device=partial_block_states.device, dtype=torch.float32
        )
        if torch.is_grad_enabled() and (
            block_states.requires_grad or partial_block_states.requires_grad or queries_2d.requires_grad
        ):
            zero = (
                (block_states.sum() * 0.0).float()
                + (partial_block_states.sum() * 0.0).float()
                + (queries_2d.sum() * 0.0).float()
            )
            out = out + zero
        return out

    block_3d = _flatten_zero_copy(block_states, n_tokens, (k_prev, hidden_size))
    partial_2d = _flatten_zero_copy(partial_block_states, n_tokens, (hidden_size,))
    out_3d = _FusedAttentionResidual.apply(block_3d, partial_2d, queries_2d, float(eps))
    return out_3d.reshape(*leading, num_queries, hidden_size)


def warm_attention_residual_kernels(
    *,
    device: torch.device,
    dtype_pairs: tuple[tuple[torch.dtype, torch.dtype], ...] = (
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ),
    query_counts: tuple[int, ...] = (1, 3, 4),
) -> None:
    """Compile every forward and backward Triton binary for the family's query counts and state dtype pairs."""
    if device.type != "cuda" or not attn_residual_kernel_enabled():
        return
    with torch.cuda.device(device), torch.inference_mode(False), torch.enable_grad():
        for block_dtype, partial_dtype in dtype_pairs:
            k_counts = (2, 0) if block_dtype != partial_dtype else (2,)
            for k_prev in k_counts:
                for q in query_counts:
                    if q <= 0 or q > MAX_FUSED_QUERIES:
                        continue
                    block = torch.zeros((2, k_prev, 16), device=device, dtype=block_dtype, requires_grad=True)
                    partial = torch.zeros((2, 16), device=device, dtype=partial_dtype, requires_grad=True)
                    queries = torch.zeros((q, 16), device=device, dtype=torch.float32)
                    out = fused_attention_residual(block, partial, queries)
                    out.sum().backward()
