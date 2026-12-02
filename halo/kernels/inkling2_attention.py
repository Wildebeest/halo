"""Fused Blackwell-tuned Triton FlashAttention for Inkling 2 with compact relative position bias and fused sinks.
Reads strided head-first Q/K/V without contiguous copies, fuses sink softmax and gradients, and writes contiguous
token-first outputs and gradients."""

from __future__ import annotations

import logging
import math
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

logger = logging.getLogger(__name__)

_LOG2E = tl.constexpr(1.4426950408889634)
SUPPORTED_FUSED_HEAD_DIMS = frozenset({16, 32, 64, 128})
_SUPPORTED_DTYPES = frozenset({torch.bfloat16})
_MAX_GRID_YZ = 65535
_BOUNDS_CACHE_ATTR = "_inkling2_fused_attn_bounds"
_BWD_BM = 32
_BWD_BN = 64


class ReversedCompactBias(NamedTuple):
    """Carries contiguous ``[B, H, L, E]`` relative logits reversed along distance for stride-+1 coalesced loads."""

    tensor: torch.Tensor


def inkling2_fused_attn_enabled() -> bool:
    """Whether Inkling 2's fused Triton attention kernel runs instead of compiled FlexAttention."""
    return env_flag("HALO_INKLING2_FUSED_ATTN", default=True)


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    t = type(tensor)
    if t is torch.Tensor:
        return True
    return t is torch.nn.Parameter and type(tensor.data) is torch.Tensor


def can_use_fused_inkling2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    *,
    dropout: float = 0.0,
) -> bool:
    """True when all inputs satisfy the fused Triton attention kernel's dtype, device, shape, and determinism rules."""
    if (
        not inkling2_fused_attn_enabled()
        or dropout != 0.0
        or torch.compiler.is_compiling()
        or (torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled())
        or not query.is_cuda
        or query.dtype not in _SUPPORTED_DTYPES
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or position_bias.dtype != query.dtype
        or sinks.dtype not in (query.dtype, torch.float32)
        or key.device != query.device
        or value.device != query.device
        or position_bias.device != query.device
        or sinks.device != query.device
        or not (
            _is_plain_tensor(query)
            and _is_plain_tensor(key)
            and _is_plain_tensor(value)
            and _is_plain_tensor(position_bias)
            and _is_plain_tensor(sinks)
        )
    ):
        return False
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4 or position_bias.dim() != 4:
        return False
    batch, heads, length, head_dim = query.shape
    kv_heads = key.shape[1]
    extent = position_bias.shape[-1]
    if (
        batch <= 0
        or heads <= 0
        or kv_heads <= 0
        or length <= 0
        or extent <= 0
        or head_dim not in SUPPORTED_FUSED_HEAD_DIMS
        or heads % kv_heads != 0
        or batch * heads > _MAX_GRID_YZ
        or key.shape != (batch, kv_heads, length, head_dim)
        or value.shape != (batch, kv_heads, length, head_dim)
        or position_bias.shape != (batch, heads, length, extent)
    ):
        return False
    return sinks.shape in ((batch, heads, length, 1), (batch, heads, length))


def _can_cache_bounds(position_ids: torch.Tensor, padding_mask: torch.Tensor | None) -> bool:
    return (
        not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not position_ids.is_inference()
        and (padding_mask is None or not padding_mask.is_inference())
    )


def _bounds_cache_token(position_ids: torch.Tensor, padding_mask: torch.Tensor | None) -> tuple:
    return (
        position_ids._version,
        padding_mask,
        None if padding_mask is None else padding_mask._version,
    )


def _attention_bounds(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    bwd_bn: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Build and cache ``(first, valid, last_q_excl, has_pad)`` on ``position_ids`` for packed docs, window, padding."""
    if window is not None and window < 1:
        raise ValueError(f"inkling2_fused_attention sliding_window must be >= 1, got {window}.")
    if padding_mask is not None and (padding_mask.dim() != 2 or padding_mask.shape != (batch, length)):
        raise ValueError(
            f"inkling2_fused_attention takes a 2D padding_mask of shape {(batch, length)}, "
            f"got {tuple(padding_mask.shape)}."
        )
    cacheable = _can_cache_bounds(position_ids, padding_mask)
    key = (window, batch, length, bwd_bn)
    cache = None
    token = None
    if cacheable:
        token = _bounds_cache_token(position_ids, padding_mask)
        cache = getattr(position_ids, _BOUNDS_CACHE_ATTR, None)
        if cache is not None:
            entry = cache.get(key)
            if entry is not None and entry[0] == token[0] and entry[1] is token[1] and entry[2] == token[2]:
                return entry[3]
        else:
            cache = {}
            setattr(position_ids, _BOUNDS_CACHE_ATTR, cache)

    with torch.no_grad(), torch.autocast(position_ids.device.type, enabled=False):
        device = position_ids.device
        index = torch.arange(length, device=device, dtype=torch.int32)
        pos = position_ids.expand(batch, length)
        first = torch.where(pos == 0, index, 0).cummax(dim=-1).values
        if window is not None:
            clamped_w = min(window, length)
            first = torch.maximum(first, index - (clamped_w - 1))
        first = first.contiguous()

        has_pad = padding_mask is not None
        if has_pad:
            valid = padding_mask.to(device=device).bool().to(torch.int32).contiguous()
        else:
            valid = torch.empty(1, device=device, dtype=torch.int32)

        num_kv_blocks = triton.cdiv(length, bwd_bn)
        k1 = (torch.arange(num_kv_blocks, device=device, dtype=torch.int32) * bwd_bn + (bwd_bn - 1)).clamp(
            max=length - 1
        )
        k1_exp = k1.unsqueeze(0).expand(batch, num_kv_blocks).contiguous()
        # right=True so queries whose first[b, q] == k1 are included in KV block [k0, k1].
        last_q_excl = torch.searchsorted(first, k1_exp, right=True).to(torch.int32).contiguous()

    result = (first, valid, last_q_excl, has_pad)
    if cache is not None and token is not None:
        cache[key] = (*token, result)
    return result


def _fwd_tile_config(head_dim: int) -> tuple[int, int, int, int]:
    """Return ``(BM, BN, num_warps, num_stages)`` tuned for SM100 Blackwell at ``D=128`` and safe for smaller ``D``."""
    if head_dim >= 128:
        return 128, 128, 8, 2
    return 64, 64, 4, 2


def _ensure_unit_aligned(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_neg():
        tensor = tensor.resolve_neg()
    bad_pitch = any(s > 1 and (st % 16) != 0 for s, st in zip(tensor.shape[:-1], tensor.stride()[:-1], strict=True))
    if tensor.stride(-1) != 1 or bad_pitch:
        tensor = tensor.contiguous()
    if tensor.numel() > 0 and (tensor.data_ptr() % 16) != 0:
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    return tensor


def _canonical_strides_4d(tensor: torch.Tensor) -> tuple[int, int, int]:
    """Zero unused singleton outer strides so Triton keeps one 16-aligned specialization key."""
    s0, s1, s2, _ = tensor.shape
    st0, st1, st2, _ = tensor.stride()
    return (st0 if s0 > 1 else 0, st1 if s1 > 1 else 0, st2 if s2 > 1 else 0)


@triton.jit(
    do_not_specialize=[
        "B",
        "H_Q",
        "GQA",
        "L",
        "E",
        "ss_b",
        "ss_h",
        "ss_l",
        "scale_log2",
    ]
)
def _inkling2_attn_fwd_kernel(
    Q,
    K,
    V,
    Bias,
    Sinks,
    First,
    Valid,
    Out,
    MaxLog2,
    LogL2,
    B,
    H_Q,
    GQA,
    L,
    E,
    sq_b: tl.int64,
    sq_h: tl.int64,
    sq_l: tl.int64,
    sk_b: tl.int64,
    sk_h: tl.int64,
    sk_l: tl.int64,
    sv_b: tl.int64,
    sv_h: tl.int64,
    sv_l: tl.int64,
    sb_b: tl.int64,
    sb_h: tl.int64,
    sb_l: tl.int64,
    ss_b: tl.int64,
    ss_h: tl.int64,
    ss_l: tl.int64,
    so_b: tl.int64,
    so_l: tl.int64,
    so_h: tl.int64,
    scale_log2,
    D: tl.constexpr,
    HAS_PAD: tl.constexpr,
    BIAS_REVERSED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Online FlashAttention forward with compact relative bias, sink-initialized softmax, and split (m, log2(l))."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    q0 = pid_m * BM
    if q0 >= L:
        return

    b = pid_bh // H_Q
    h = pid_bh % H_Q
    h_kv = h // GQA

    z64 = tl.zeros((), dtype=tl.int64)
    b64 = z64 + b
    h64 = z64 + h
    hkv64 = z64 + h_kv
    L64 = z64 + L
    bh64 = b64 * (z64 + H_Q) + h64

    offs_m = q0 + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q_mask = offs_m < L

    q_ptrs = Q + b64 * sq_b + h64 * sq_h + (z64 + offs_m)[:, None] * sq_l + offs_d[None, :]
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

    first_row = tl.load(First + b64 * L64 + offs_m, mask=q_mask, other=L)
    k_min_q = tl.min(first_row, axis=0)
    k_start = (k_min_q // BN) * BN
    k_end = tl.minimum(q0 + BM, L)
    first_max_q = tl.max(tl.where(q_mask, first_row, 0), axis=0)

    sink_nat = tl.load(Sinks + b64 * ss_b + h64 * ss_h + (z64 + offs_m) * ss_l, mask=q_mask, other=0.0).to(tl.float32)
    m_i = sink_nat * _LOG2E
    l_i = tl.full((BM,), 1.0, dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)

    k_base = K + b64 * sk_b + hkv64 * sk_h
    v_base = V + b64 * sv_b + hkv64 * sv_h
    bias_bh = Bias + b64 * sb_b + h64 * sb_h
    if BIAS_REVERSED:
        bias_row_base = bias_bh + (z64 + offs_m)[:, None] * sb_l + (z64 + (E - 1) - offs_m)[:, None]
    else:
        bias_row_base = bias_bh + (z64 + offs_m)[:, None] * sb_l

    offs_n_base = tl.arange(0, BN)
    for k0 in range(k_start, k_end, BN):
        offs_n = k0 + offs_n_base
        k_mask = offs_n < L

        k_t = tl.load(k_base + (z64 + offs_n)[None, :] * sk_l + offs_d[:, None], mask=k_mask[None, :], other=0.0)
        qk = tl.dot(q, k_t) * scale_log2

        if q0 - (k0 + BN - 1) < E:
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = (dist >= 0) & (dist < E) & q_mask[:, None] & k_mask[None, :]
            if BIAS_REVERSED:
                b_ptrs = bias_row_base + (z64 + offs_n)[None, :]
            else:
                b_ptrs = bias_row_base + tl.where(in_rel, dist, 0)
            b_val = tl.load(b_ptrs, mask=in_rel, other=0.0).to(tl.float32)
            qk = qk + b_val * _LOG2E

        is_interior = (q0 >= k0 + BN - 1) & (first_max_q <= k0) & (k0 + BN <= L) & (not HAS_PAD)
        if is_interior:
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            qk_diff = tl.where(qk == m_ij[:, None], 0.0, qk - m_ij[:, None])
            p = tl.math.exp2(qk_diff)
        else:
            mask = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_row[:, None]) & k_mask[None, :]
            if HAS_PAD:
                v_col = tl.load(Valid + b64 * L64 + offs_n, mask=k_mask, other=0)
                mask = mask & (v_col[None, :] > 0)
            qk_masked = tl.where(mask, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk_masked, axis=1))
            qk_diff = tl.where(qk_masked == m_ij[:, None], 0.0, qk_masked - m_ij[:, None])
            p = tl.where(mask, tl.math.exp2(qk_diff), 0.0)

        alpha = tl.where(m_i == m_ij, 1.0, tl.math.exp2(m_i - m_ij))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_base + (z64 + offs_n)[:, None] * sv_l + offs_d[None, :], mask=k_mask[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    out = acc / l_i[:, None]
    log_l2 = tl.math.log2(l_i)
    o_ptrs = Out + b64 * so_b + (z64 + offs_m)[:, None] * so_l + h64 * so_h + offs_d[None, :]
    tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=q_mask[:, None])
    tl.store(MaxLog2 + bh64 * L64 + offs_m, m_i, mask=q_mask)
    tl.store(LogL2 + bh64 * L64 + offs_m, log_l2, mask=q_mask)


@triton.jit(
    do_not_specialize=[
        "B",
        "H_Q",
        "L",
        "ss_b",
        "ss_h",
        "ss_l",
        "sds_b",
        "sds_h",
        "sds_l",
    ]
)
def _inkling2_attn_bwd_preprocess_kernel(
    Out,
    dOut,
    Sinks,
    MaxLog2,
    LogL2,
    Delta,
    dSinks,
    B,
    H_Q,
    L,
    so_b: tl.int64,
    so_l: tl.int64,
    so_h: tl.int64,
    sdo_b: tl.int64,
    sdo_l: tl.int64,
    sdo_h: tl.int64,
    ss_b: tl.int64,
    ss_h: tl.int64,
    ss_l: tl.int64,
    sds_b: tl.int64,
    sds_h: tl.int64,
    sds_l: tl.int64,
    D: tl.constexpr,
    BM: tl.constexpr,
):
    """Compute FP32 ``delta = sum_D(O * dO)`` and sink gradient ``-exp2((sink * log2(e) - m) - log2(l)) * delta``."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    q0 = pid_m * BM
    if q0 >= L:
        return

    b = pid_bh // H_Q
    h = pid_bh % H_Q
    z64 = tl.zeros((), dtype=tl.int64)
    b64 = z64 + b
    h64 = z64 + h
    L64 = z64 + L
    bh64 = b64 * (z64 + H_Q) + h64

    offs_m = q0 + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q_mask = offs_m < L

    o = tl.load(
        Out + b64 * so_b + (z64 + offs_m)[:, None] * so_l + h64 * so_h + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        dOut + b64 * sdo_b + (z64 + offs_m)[:, None] * sdo_l + h64 * sdo_h + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + bh64 * L64 + offs_m, delta, mask=q_mask)

    sink_log2 = (
        tl.load(Sinks + b64 * ss_b + h64 * ss_h + (z64 + offs_m) * ss_l, mask=q_mask, other=0.0).to(tl.float32)
        * _LOG2E
    )
    m_val = tl.load(MaxLog2 + bh64 * L64 + offs_m, mask=q_mask, other=0.0)
    log_l2 = tl.load(LogL2 + bh64 * L64 + offs_m, mask=q_mask, other=0.0)
    sink_diff = tl.where(sink_log2 == m_val, 0.0, sink_log2 - m_val)
    d_sink = -tl.math.exp2(sink_diff - log_l2) * delta
    tl.store(
        dSinks + b64 * sds_b + h64 * sds_h + (z64 + offs_m) * sds_l, d_sink.to(dSinks.dtype.element_ty), mask=q_mask
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "H_Q",
        "H_KV",
        "GQA",
        "L",
        "E",
        "num_kv_blocks",
        "scale",
        "scale_log2",
    ]
)
def _inkling2_attn_bwd_kv_kernel(
    Q,
    K,
    V,
    Bias,
    dOut,
    MaxLog2,
    LogL2,
    Delta,
    First,
    Valid,
    LastQ,
    dQ_fp32,
    dK,
    dV,
    dBias,
    B,
    H_Q,
    H_KV,
    GQA,
    L,
    E,
    num_kv_blocks,
    sq_b: tl.int64,
    sq_h: tl.int64,
    sq_l: tl.int64,
    sk_b: tl.int64,
    sk_h: tl.int64,
    sk_l: tl.int64,
    sv_b: tl.int64,
    sv_h: tl.int64,
    sv_l: tl.int64,
    sb_b: tl.int64,
    sb_h: tl.int64,
    sb_l: tl.int64,
    sdo_b: tl.int64,
    sdo_l: tl.int64,
    sdo_h: tl.int64,
    sdq_b: tl.int64,
    sdq_l: tl.int64,
    sdq_h: tl.int64,
    sdk_b: tl.int64,
    sdk_l: tl.int64,
    sdk_h: tl.int64,
    sdv_b: tl.int64,
    sdv_l: tl.int64,
    sdv_h: tl.int64,
    sdb_b: tl.int64,
    sdb_h: tl.int64,
    sdb_l: tl.int64,
    scale,
    scale_log2,
    D: tl.constexpr,
    HAS_PAD: tl.constexpr,
    BIAS_REVERSED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Single-pass KV-owned backward: register dK/dV, atomic FP32 dQ, and direct zero-atomic coalesced dBias."""
    pid_n = tl.program_id(0)
    pid_bhkv = tl.program_id(1)
    k0 = pid_n * BN
    if k0 >= L:
        return

    b = pid_bhkv // H_KV
    h_kv = pid_bhkv % H_KV

    z64 = tl.zeros((), dtype=tl.int64)
    b64 = z64 + b
    hkv64 = z64 + h_kv
    L64 = z64 + L

    offs_n = k0 + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    k_mask = offs_n < L

    k_val = tl.load(
        K + b64 * sk_b + hkv64 * sk_h + (z64 + offs_n)[:, None] * sk_l + offs_d[None, :],
        mask=k_mask[:, None],
        other=0.0,
    )
    v_val = tl.load(
        V + b64 * sv_b + hkv64 * sv_h + (z64 + offs_n)[:, None] * sv_l + offs_d[None, :],
        mask=k_mask[:, None],
        other=0.0,
    )
    k_t = tl.trans(k_val)
    v_t = tl.trans(v_val)

    if HAS_PAD:
        valid_k = tl.load(Valid + b64 * L64 + offs_n, mask=k_mask, other=0) > 0
        k_valid_mask = k_mask & valid_k
    else:
        k_valid_mask = k_mask

    dk = tl.zeros((BN, D), dtype=tl.float32)
    dv = tl.zeros((BN, D), dtype=tl.float32)

    q_end = tl.load(LastQ + b64 * (z64 + num_kv_blocks) + pid_n)
    q_start = (k0 // BM) * BM
    offs_m_base = tl.arange(0, BM)
    k_full = (k0 + BN <= L) & (not HAS_PAD)

    for g in range(GQA):
        h = h_kv * GQA + g
        h64 = z64 + h
        bh64 = b64 * (z64 + H_Q) + h64
        q_base = Q + b64 * sq_b + h64 * sq_h
        do_base = dOut + b64 * sdo_b + h64 * sdo_h
        dq_base = dQ_fp32 + b64 * sdq_b + h64 * sdq_h
        bias_bh = Bias + b64 * sb_b + h64 * sb_h
        dbias_bh = dBias + b64 * sdb_b + h64 * sdb_h
        m_base = MaxLog2 + bh64 * L64
        logl_base = LogL2 + bh64 * L64
        delta_base = Delta + bh64 * L64

        for q0 in range(q_start, q_end, BM):
            offs_m = q0 + offs_m_base
            q_mask = offs_m < L
            q = tl.load(
                q_base + (z64 + offs_m)[:, None] * sq_l + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, k_t) * scale_log2

            has_rel = q0 - (k0 + BN - 1) < E
            if has_rel:
                dist = offs_m[:, None] - offs_n[None, :]
                in_rel = (dist >= 0) & (dist < E) & q_mask[:, None] & k_mask[None, :]
                if BIAS_REVERSED:
                    b_col = (z64 + (E - 1) - offs_m)[:, None] + (z64 + offs_n)[None, :]
                else:
                    b_col = z64 + tl.where(in_rel, dist, 0)
                b_val = tl.load(bias_bh + (z64 + offs_m)[:, None] * sb_l + b_col, mask=in_rel, other=0.0).to(
                    tl.float32
                )
                qk = qk + b_val * _LOG2E

            first_row = tl.load(First + b64 * L64 + offs_m, mask=q_mask, other=L)
            first_max = tl.max(tl.where(q_mask, first_row, 0), axis=0)
            m_val = tl.load(m_base + offs_m, mask=q_mask, other=0.0)
            log_l2 = tl.load(logl_base + offs_m, mask=q_mask, other=0.0)
            qk_diff = tl.where(qk == m_val[:, None], 0.0, qk - m_val[:, None])
            is_interior = k_full & (q0 + BM <= L) & (q0 >= k0 + BN - 1) & (first_max <= k0)
            if is_interior:
                p = tl.math.exp2(qk_diff - log_l2[:, None])
            else:
                mask = (
                    (offs_n[None, :] <= offs_m[:, None])
                    & (offs_n[None, :] >= first_row[:, None])
                    & q_mask[:, None]
                    & k_valid_mask[None, :]
                )
                p = tl.where(mask, tl.math.exp2(qk_diff - log_l2[:, None]), 0.0)

            do = tl.load(
                do_base + (z64 + offs_m)[:, None] * sdo_l + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            dv = tl.dot(tl.trans(p).to(do.dtype), do, dv)
            dp = tl.dot(do, v_t)
            delta = tl.load(delta_base + offs_m, mask=q_mask, other=0.0)
            ds = p * (dp - delta[:, None])

            dk = tl.dot(tl.trans(ds).to(q.dtype), q, dk)
            dq_tile = tl.dot(ds.to(k_val.dtype), k_val) * scale
            tl.atomic_add(
                dq_base + (z64 + offs_m)[:, None] * sdq_l + offs_d[None, :],
                dq_tile,
                mask=q_mask[:, None],
                sem="relaxed",
            )

            if has_rel:
                dist = offs_m[:, None] - offs_n[None, :]
                in_rel = (dist >= 0) & (dist < E) & q_mask[:, None] & k_mask[None, :]
                if BIAS_REVERSED:
                    db_col = (z64 + (E - 1) - offs_m)[:, None] + (z64 + offs_n)[None, :]
                else:
                    db_col = z64 + tl.where(in_rel, dist, 0)
                if is_interior:
                    db_val = ds
                else:
                    mask2 = (
                        (offs_n[None, :] <= offs_m[:, None])
                        & (offs_n[None, :] >= first_row[:, None])
                        & q_mask[:, None]
                        & k_valid_mask[None, :]
                    )
                    db_val = tl.where(mask2, ds, 0.0)
                tl.store(
                    dbias_bh + (z64 + offs_m)[:, None] * sdb_l + db_col,
                    db_val.to(dBias.dtype.element_ty),
                    mask=in_rel,
                )

    dk = dk * scale
    tl.store(
        dK + b64 * sdk_b + (z64 + offs_n)[:, None] * sdk_l + hkv64 * sdk_h + offs_d[None, :],
        dk.to(dK.dtype.element_ty),
        mask=k_mask[:, None],
    )
    tl.store(
        dV + b64 * sdv_b + (z64 + offs_n)[:, None] * sdv_l + hkv64 * sdv_h + offs_d[None, :],
        dv.to(dV.dtype.element_ty),
        mask=k_mask[:, None],
    )


class _FusedInkling2AttentionFn(torch.autograd.Function):
    """Autograd bridge for Inkling 2's fused Triton attention with compact relative bias and fused sinks."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_bias: torch.Tensor,
        sinks: torch.Tensor,
        first: torch.Tensor,
        valid: torch.Tensor,
        last_q_excl: torch.Tensor,
        has_pad: bool,
        scaling: float,
        bias_reversed: bool,
    ) -> torch.Tensor:
        query = _ensure_unit_aligned(query)
        key = _ensure_unit_aligned(key)
        value = _ensure_unit_aligned(value)
        position_bias = _ensure_unit_aligned(position_bias)

        sinks_3d = sinks.squeeze(-1) if sinks.dim() == 4 else sinks
        if sinks_3d.is_neg():
            sinks_3d = sinks_3d.resolve_neg()
        if sinks_3d.numel() > 0 and (sinks_3d.data_ptr() % 16) != 0:
            sinks_3d = sinks_3d.clone(memory_format=torch.contiguous_format)

        batch, heads, length, head_dim = query.shape
        kv_heads = key.shape[1]
        gqa = heads // kv_heads
        extent = position_bias.shape[-1]
        scale_log2 = float(scaling) * math.log2(math.e)
        f_bm, f_bn, f_nw, f_ns = _fwd_tile_config(head_dim)

        out = torch.empty((batch, length, heads, head_dim), device=query.device, dtype=query.dtype)
        max_log2 = torch.empty((batch, heads, length), device=query.device, dtype=torch.float32)
        log_l2 = torch.empty((batch, heads, length), device=query.device, dtype=torch.float32)

        sq_b, sq_h, sq_l = _canonical_strides_4d(query)
        sk_b, sk_h, sk_l = _canonical_strides_4d(key)
        sv_b, sv_h, sv_l = _canonical_strides_4d(value)
        sb_b, sb_h, sb_l = _canonical_strides_4d(position_bias)
        ss_b, ss_h, ss_l = sinks_3d.stride()
        so_b, so_l, so_h = _canonical_strides_4d(out)

        with torch.cuda.device(query.device):
            _inkling2_attn_fwd_kernel[(triton.cdiv(length, f_bm), batch * heads)](
                query,
                key,
                value,
                position_bias,
                sinks_3d,
                first,
                valid,
                out,
                max_log2,
                log_l2,
                batch,
                heads,
                gqa,
                length,
                extent,
                sq_b,
                sq_h,
                sq_l,
                sk_b,
                sk_h,
                sk_l,
                sv_b,
                sv_h,
                sv_l,
                sb_b,
                sb_h,
                sb_l,
                ss_b,
                ss_h,
                ss_l,
                so_b,
                so_l,
                so_h,
                scale_log2,
                D=head_dim,
                HAS_PAD=has_pad,
                BIAS_REVERSED=bias_reversed,
                BM=f_bm,
                BN=f_bn,
                num_warps=f_nw,
                num_stages=f_ns,
            )

        ctx.save_for_backward(
            query, key, value, position_bias, sinks_3d, out, max_log2, log_l2, first, valid, last_q_excl
        )
        ctx.has_pad = has_pad
        ctx.scaling = float(scaling)
        ctx.bias_reversed = bias_reversed
        ctx.sinks_was_4d = sinks.dim() == 4
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, position_bias, sinks_3d, out, max_log2, log_l2, first, valid, last_q_excl = (
            ctx.saved_tensors
        )
        need_dq, need_dk, need_dv, need_dbias, need_dsink = ctx.needs_input_grad[:5]
        if not (need_dq or need_dk or need_dv or need_dbias or need_dsink):
            return (None,) * 11

        if grad_out.dtype != query.dtype:
            grad_out = grad_out.to(dtype=query.dtype)
        grad_out = _ensure_unit_aligned(grad_out)

        batch, heads, length, head_dim = query.shape
        kv_heads = key.shape[1]
        gqa = heads // kv_heads
        extent = position_bias.shape[-1]
        scale = ctx.scaling
        scale_log2 = scale * math.log2(math.e)

        delta = torch.empty_like(max_log2)
        dsinks_3d = torch.empty((batch, heads, length), device=query.device, dtype=sinks_3d.dtype)

        so_b, so_l, so_h = _canonical_strides_4d(out)
        sdo_b, sdo_l, sdo_h = _canonical_strides_4d(grad_out)
        ss_b, ss_h, ss_l = sinks_3d.stride()
        sds_b, sds_h, sds_l = dsinks_3d.stride()

        with torch.cuda.device(query.device):
            _inkling2_attn_bwd_preprocess_kernel[(triton.cdiv(length, 64), batch * heads)](
                out,
                grad_out,
                sinks_3d,
                max_log2,
                log_l2,
                delta,
                dsinks_3d,
                batch,
                heads,
                length,
                so_b,
                so_l,
                so_h,
                sdo_b,
                sdo_l,
                sdo_h,
                ss_b,
                ss_h,
                ss_l,
                sds_b,
                sds_h,
                sds_l,
                D=head_dim,
                BM=64,
                num_warps=4,
            )

            grad_sinks = (dsinks_3d.unsqueeze(-1) if ctx.sinks_was_4d else dsinks_3d) if need_dsink else None
            if not (need_dq or need_dk or need_dv or need_dbias):
                return None, None, None, None, grad_sinks, None, None, None, None, None, None

            dq_fp32 = torch.zeros((batch, length, heads, head_dim), device=query.device, dtype=torch.float32)
            dk = torch.empty((batch, length, kv_heads, head_dim), device=query.device, dtype=query.dtype)
            dv = torch.empty((batch, length, kv_heads, head_dim), device=query.device, dtype=query.dtype)
            dbias = torch.zeros((batch, heads, length, extent), device=query.device, dtype=position_bias.dtype)
            num_kv_blocks = triton.cdiv(length, _BWD_BN)

            sq_b, sq_h, sq_l = _canonical_strides_4d(query)
            sk_b, sk_h, sk_l = _canonical_strides_4d(key)
            sv_b, sv_h, sv_l = _canonical_strides_4d(value)
            sb_b, sb_h, sb_l = _canonical_strides_4d(position_bias)
            sdq_b, sdq_l, sdq_h = _canonical_strides_4d(dq_fp32)
            sdk_b, sdk_l, sdk_h = _canonical_strides_4d(dk)
            sdv_b, sdv_l, sdv_h = _canonical_strides_4d(dv)
            sdb_b, sdb_h, sdb_l = _canonical_strides_4d(dbias)

            _inkling2_attn_bwd_kv_kernel[(num_kv_blocks, batch * kv_heads)](
                query,
                key,
                value,
                position_bias,
                grad_out,
                max_log2,
                log_l2,
                delta,
                first,
                valid,
                last_q_excl,
                dq_fp32,
                dk,
                dv,
                dbias,
                batch,
                heads,
                kv_heads,
                gqa,
                length,
                extent,
                num_kv_blocks,
                sq_b,
                sq_h,
                sq_l,
                sk_b,
                sk_h,
                sk_l,
                sv_b,
                sv_h,
                sv_l,
                sb_b,
                sb_h,
                sb_l,
                sdo_b,
                sdo_l,
                sdo_h,
                sdq_b,
                sdq_l,
                sdq_h,
                sdk_b,
                sdk_l,
                sdk_h,
                sdv_b,
                sdv_l,
                sdv_h,
                sdb_b,
                sdb_h,
                sdb_l,
                scale,
                scale_log2,
                D=head_dim,
                HAS_PAD=ctx.has_pad,
                BIAS_REVERSED=ctx.bias_reversed,
                BM=_BWD_BM,
                BN=_BWD_BN,
                num_warps=4,
                num_stages=2,
            )

        grad_q = dq_fp32.to(query.dtype).transpose(1, 2) if need_dq else None
        grad_k = dk.transpose(1, 2) if need_dk else None
        grad_v = dv.transpose(1, 2) if need_dv else None
        grad_bias = dbias if need_dbias else None
        return grad_q, grad_k, grad_v, grad_bias, grad_sinks, None, None, None, None, None, None


def fused_inkling2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    *,
    scaling: float,
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
    bias_reversed: bool = False,
) -> torch.Tensor:
    """Run Inkling 2's fused Triton FlashAttention with compact relative bias and fused sinks; returns ``[B, L, H, D]``."""
    batch, _, length, _ = query.shape
    if position_ids.device != query.device:
        raise ValueError(
            f"inkling2_fused_attention requires position_ids on {query.device}, got {position_ids.device}."
        )
    if padding_mask is not None and padding_mask.device != query.device:
        raise ValueError(
            f"inkling2_fused_attention requires padding_mask on {query.device}, got {padding_mask.device}."
        )
    first, valid, last_q_excl, has_pad = _attention_bounds(
        position_ids, padding_mask, sliding_window, batch, length, _BWD_BN
    )
    with torch.autocast(query.device.type, enabled=False):
        return _FusedInkling2AttentionFn.apply(
            query,
            key,
            value,
            position_bias,
            sinks,
            first,
            valid,
            last_q_excl,
            has_pad,
            float(scaling),
            bias_reversed,
        )


def warm_inkling2_attention_kernels(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | None = None,
) -> None:
    """Pre-compile Inkling 2's fused Triton attention forward and backward kernels for the model's head dims."""
    if not inkling2_fused_attn_enabled() or dtype not in _SUPPORTED_DTYPES:
        return
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if device.type != "cuda":
        return

    attn_classes = (
        inkling2_modeling.Inkling2SlidingAttention,
        inkling2_modeling.Inkling2FullAttention,
        inkling2_loop_modeling.Inkling2LoopSlidingAttention,
        inkling2_loop_modeling.Inkling2LoopFullAttention,
    )
    signatures = sorted(
        {
            (m.num_heads, m.num_key_value_heads, m.head_dim, m.rel_extent)
            for m in model.modules()
            if isinstance(m, attn_classes)
            and m.head_dim in SUPPORTED_FUSED_HEAD_DIMS
            and getattr(m.config, "_attn_implementation", None) == "inkling2_relative_flex"
        }
    )
    if not signatures:
        return

    with (
        torch.cuda.device(device),
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autocast(device.type, enabled=False),
    ):
        for heads, kv_heads, head_dim, extent in signatures:
            seq = 131  # odd non-tile length; dynamic dims and i64 strides are unspecialized
            batch = 2
            pos = torch.arange(seq, device=device, dtype=torch.long).unsqueeze(0)
            pad_mask = torch.ones((batch, seq), device=device, dtype=torch.long)
            pad_mask[0, :5] = 0
            q = torch.zeros((batch, seq, heads, head_dim), device=device, dtype=dtype).transpose(1, 2).requires_grad_()
            k = (
                torch.zeros((batch, seq, kv_heads, head_dim), device=device, dtype=dtype)
                .transpose(1, 2)
                .requires_grad_()
            )
            v = (
                torch.zeros((batch, seq, kv_heads, head_dim), device=device, dtype=dtype)
                .transpose(1, 2)
                .requires_grad_()
            )
            grad_out = torch.zeros((batch, seq, heads, head_dim), device=device, dtype=dtype)
            for sink_dtype in (dtype, torch.float32):
                sinks = (
                    torch.zeros((batch, seq, heads), device=device, dtype=sink_dtype)
                    .transpose(1, 2)
                    .unsqueeze(-1)
                    .requires_grad_()
                )
                for bias_reversed in (True, False):
                    if bias_reversed:
                        bias = torch.zeros((batch, heads, seq, extent), device=device, dtype=dtype, requires_grad=True)
                    else:
                        bias = (
                            torch.zeros((batch, seq, heads, extent), device=device, dtype=dtype)
                            .transpose(1, 2)
                            .requires_grad_()
                        )
                    for pm in (None, pad_mask):
                        out = fused_inkling2_attention(
                            q,
                            k,
                            v,
                            bias,
                            sinks,
                            scaling=head_dim**-0.5,
                            position_ids=pos,
                            padding_mask=pm,
                            bias_reversed=bias_reversed,
                        )
                        out.backward(grad_out)
                        q.grad = k.grad = v.grad = bias.grad = sinks.grad = None
    logger.info(f"Warmed Inkling 2 fused Triton attention kernels for {len(signatures)} signature(s) ({dtype})")
