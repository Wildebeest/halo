"""Fused Triton ops and frozen-base LoRA combine for Muse Glimmer: exact-bf16 SwiGLU,
attention sigmoid output gate, QK-Norm + Q-scale + RoPE/NoPE, and addmm LoRA combine."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.muse_norms import _is_plain_tensor, muse_glimmer_fast_enabled

_ELEM_BLOCK = 1024
_MAX_GRID_X = (1 << 31) - 1
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_QK_HEADS_PER_BLOCK = 4
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128, 256)


def _has_no_module_hooks(mod: nn.Module) -> bool:
    nn_mod = torch.nn.modules.module
    return (
        not mod._forward_hooks
        and not mod._forward_pre_hooks
        and not mod._backward_hooks
        and not mod._backward_pre_hooks
        and not nn_mod._global_forward_hooks
        and not nn_mod._global_forward_pre_hooks
        and not nn_mod._global_backward_hooks
        and not nn_mod._global_backward_pre_hooks
    )


def _ensure_contig(t: torch.Tensor) -> torch.Tensor:
    if t.is_neg():
        t = t.resolve_neg()
    return t if t.is_contiguous() else t.contiguous()


# ---------------------------------------------------------------------------
# 1. Exact-rounding SwiGLU: silu(gate).to(dtype) * up
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elem"])
def _muse_swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elem: tl.int64, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Round silu(gate) to output dtype before multiplying by up to match eager bf16/fp16.
    a = (g * tl.sigmoid(g)).to(out_ptr.dtype.element_ty).to(tl.float32)
    out = (a * u).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _muse_swiglu_bwd_kernel(
    gate_ptr, up_ptr, dout_ptr, dgate_ptr, dup_ptr, n_elem: tl.int64, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    a = (g * sig).to(dgate_ptr.dtype.element_ty).to(tl.float32)
    dup = (dout * a).to(dup_ptr.dtype.element_ty)
    da = (dout * u).to(dgate_ptr.dtype.element_ty).to(tl.float32)
    dgate = (da * (sig * (1.0 + g * (1.0 - sig)))).to(dgate_ptr.dtype.element_ty)
    tl.store(dgate_ptr + offs, dgate, mask=mask)
    tl.store(dup_ptr + offs, dup, mask=mask)


class _FusedMuseSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g = _ensure_contig(gate)
        u = _ensure_contig(up)
        out = torch.empty_like(g)
        n_elem = g.numel()
        if n_elem > 0:
            grid = (triton.cdiv(n_elem, _ELEM_BLOCK),)
            with torch.cuda.device(g.device):
                _muse_swiglu_fwd_kernel[grid](g, u, out, n_elem, BLOCK=_ELEM_BLOCK, num_warps=4)
        ctx.save_for_backward(g, u)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        g, u = ctx.saved_tensors
        dout = _ensure_contig(grad_out)
        dgate = torch.empty_like(g)
        dup = torch.empty_like(u)
        n_elem = g.numel()
        if n_elem > 0:
            grid = (triton.cdiv(n_elem, _ELEM_BLOCK),)
            with torch.cuda.device(g.device):
                _muse_swiglu_bwd_kernel[grid](g, u, dout, dgate, dup, n_elem, BLOCK=_ELEM_BLOCK, num_warps=4)
        return (
            dgate if ctx.needs_input_grad[0] else None,
            dup if ctx.needs_input_grad[1] else None,
        )


def fused_muse_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused ``F.silu(gate) * up`` preserving eager bf16/fp16 rounding and saving only ``(gate, up)``."""
    if (
        not muse_glimmer_fast_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not gate.is_cuda
        or up.device != gate.device
        or gate.dtype != up.dtype
        or gate.dtype not in _SUPPORTED_DTYPES
        or gate.shape != up.shape
        or not (_is_plain_tensor(gate) and _is_plain_tensor(up))
        or triton.cdiv(gate.numel(), _ELEM_BLOCK) > _MAX_GRID_X
    ):
        return F.silu(gate) * up
    return _FusedMuseSwiGLU.apply(gate, up)


# ---------------------------------------------------------------------------
# 2. Exact-rounding attention sigmoid gate: attn_output * sigmoid(gate_raw)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elem"])
def _muse_sigmoid_gate_fwd_kernel(a_ptr, g_ptr, out_ptr, sig_ptr, n_elem: tl.int64, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s_cast = tl.sigmoid(g).to(sig_ptr.dtype.element_ty)
    tl.store(sig_ptr + offs, s_cast, mask=mask)
    out = (a * s_cast.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _muse_sigmoid_gate_bwd_kernel(
    a_ptr,
    sig_ptr,
    dout_ptr,
    da_ptr,
    dg_ptr,
    n_elem: tl.int64,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    s = tl.load(sig_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if NEED_DA:
        da = (dout * s).to(da_ptr.dtype.element_ty)
        tl.store(da_ptr + offs, da, mask=mask)
    if NEED_DG:
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ds = (dout * a).to(dg_ptr.dtype.element_ty).to(tl.float32)
        dg = (ds * (s * (1.0 - s))).to(dg_ptr.dtype.element_ty)
        tl.store(dg_ptr + offs, dg, mask=mask)


class _FusedMuseSigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
        a = _ensure_contig(attn_out)
        g = _ensure_contig(gate_raw)
        out = torch.empty_like(a)
        sig = torch.empty_like(g)
        n_elem = a.numel()
        if n_elem > 0:
            grid = (triton.cdiv(n_elem, _ELEM_BLOCK),)
            with torch.cuda.device(a.device):
                _muse_sigmoid_gate_fwd_kernel[grid](a, g, out, sig, n_elem, BLOCK=_ELEM_BLOCK, num_warps=4)
        ctx.save_for_backward(a, sig)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a, sig = ctx.saved_tensors
        dout = _ensure_contig(grad_out)
        need_da = ctx.needs_input_grad[0]
        need_dg = ctx.needs_input_grad[1]
        if not need_da and not need_dg:
            return None, None
        da = torch.empty_like(a) if need_da else a
        dg = torch.empty_like(sig) if need_dg else sig
        n_elem = a.numel()
        if n_elem > 0:
            grid = (triton.cdiv(n_elem, _ELEM_BLOCK),)
            with torch.cuda.device(a.device):
                _muse_sigmoid_gate_bwd_kernel[grid](
                    a,
                    sig,
                    dout,
                    da,
                    dg,
                    n_elem,
                    NEED_DA=need_da,
                    NEED_DG=need_dg,
                    BLOCK=_ELEM_BLOCK,
                    num_warps=4,
                )
        return da if need_da else None, dg if need_dg else None


def fused_muse_sigmoid_gate(attn_output: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
    """Fused ``attn_output * torch.sigmoid(gate_raw)`` preserving eager bf16/fp16 rounding."""
    if (
        not muse_glimmer_fast_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not attn_output.is_cuda
        or gate_raw.device != attn_output.device
        or attn_output.dtype != gate_raw.dtype
        or attn_output.dtype not in _SUPPORTED_DTYPES
        or attn_output.shape != gate_raw.shape
        or not (_is_plain_tensor(attn_output) and _is_plain_tensor(gate_raw))
        or triton.cdiv(attn_output.numel(), _ELEM_BLOCK) > _MAX_GRID_X
    ):
        return attn_output * torch.sigmoid(gate_raw)
    return _FusedMuseSigmoidGate.apply(attn_output, gate_raw)


# ---------------------------------------------------------------------------
# 3. Fused QK-Norm + Q-scale + RoPE/NoPE in [B, S, H, D] layout
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "seq_len",
        "num_q_heads",
        "num_kv_heads",
        "q_groups",
        "cos_batch",
        "sq_b",
        "sq_s",
        "sq_h",
        "sk_b",
        "sk_s",
        "sk_h",
        "soq_b",
        "soq_s",
        "soq_h",
        "sok_b",
        "sok_s",
        "sok_h",
        "sc_b",
        "sc_s",
        "ss_b",
        "ss_s",
    ]
)
def _muse_qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    qrstd_ptr,
    krstd_ptr,
    batch_size: tl.int64,
    seq_len: tl.int64,
    num_q_heads: tl.int64,
    num_kv_heads: tl.int64,
    q_groups: tl.int64,
    cos_batch: tl.int64,
    sq_b: tl.int64,
    sq_s: tl.int64,
    sq_h: tl.int64,
    sk_b: tl.int64,
    sk_s: tl.int64,
    sk_h: tl.int64,
    soq_b: tl.int64,
    soq_s: tl.int64,
    soq_h: tl.int64,
    sok_b: tl.int64,
    sok_s: tl.int64,
    sok_h: tl.int64,
    sc_b: tl.int64,
    sc_s: tl.int64,
    ss_b: tl.int64,
    ss_s: tl.int64,
    eps,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok - b * seq_len
    if b >= batch_size:
        return

    is_q = grp < q_groups
    d_offs = tl.arange(0, HALF_D).to(tl.int64)
    h_local = tl.arange(0, BLOCK_H).to(tl.int64)

    if is_q:
        h_idx = grp * BLOCK_H + h_local
        h_mask = h_idx < num_q_heads
        in_base = b * sq_b + s * sq_s + h_idx[:, None] * sq_h
        out_base = b * soq_b + s * soq_s + h_idx[:, None] * soq_h
        x1 = tl.load(q_ptr + in_base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + in_base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=1)
        rstd = tl.rsqrt(sum_sq / (2 * HALF_D) + eps)
        tl.store(qrstd_ptr + (b * seq_len + s) * num_q_heads + h_idx, rstd, mask=h_mask)
        n1 = (x1 * rstd[:, None]).to(oq_ptr.dtype.element_ty).to(tl.float32)
        n2 = (x2 * rstd[:, None]).to(oq_ptr.dtype.element_ty).to(tl.float32)
        n1 = (n1 * qk_scale).to(oq_ptr.dtype.element_ty).to(tl.float32)
        n2 = (n2 * qk_scale).to(oq_ptr.dtype.element_ty).to(tl.float32)
        if HAS_ROPE:
            b_c = tl.where(cos_batch > 1, b, tl.full((), 0, dtype=tl.int64))
            c_base = b_c * sc_b + s * sc_s
            s_base = b_c * ss_b + s * ss_s
            c1 = tl.load(cos_ptr + c_base + d_offs).to(tl.float32)
            c2 = tl.load(cos_ptr + c_base + HALF_D + d_offs).to(tl.float32)
            s1 = tl.load(sin_ptr + s_base + d_offs).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + HALF_D + d_offs).to(tl.float32)
            p1a = (n1 * c1[None, :]).to(oq_ptr.dtype.element_ty).to(tl.float32)
            p1b = ((-n2) * s1[None, :]).to(oq_ptr.dtype.element_ty).to(tl.float32)
            p2a = (n2 * c2[None, :]).to(oq_ptr.dtype.element_ty).to(tl.float32)
            p2b = (n1 * s2[None, :]).to(oq_ptr.dtype.element_ty).to(tl.float32)
            y1 = (p1a + p1b).to(oq_ptr.dtype.element_ty)
            y2 = (p2a + p2b).to(oq_ptr.dtype.element_ty)
        else:
            y1 = n1.to(oq_ptr.dtype.element_ty)
            y2 = n2.to(oq_ptr.dtype.element_ty)
        tl.store(oq_ptr + out_base + d_offs[None, :], y1, mask=h_mask[:, None])
        tl.store(oq_ptr + out_base + (HALF_D + d_offs)[None, :], y2, mask=h_mask[:, None])
    else:
        h_idx = (grp - q_groups) * BLOCK_H + h_local
        h_mask = h_idx < num_kv_heads
        in_base = b * sk_b + s * sk_s + h_idx[:, None] * sk_h
        out_base = b * sok_b + s * sok_s + h_idx[:, None] * sok_h
        x1 = tl.load(k_ptr + in_base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + in_base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=1)
        rstd = tl.rsqrt(sum_sq / (2 * HALF_D) + eps)
        tl.store(krstd_ptr + (b * seq_len + s) * num_kv_heads + h_idx, rstd, mask=h_mask)
        n1 = (x1 * rstd[:, None]).to(ok_ptr.dtype.element_ty).to(tl.float32)
        n2 = (x2 * rstd[:, None]).to(ok_ptr.dtype.element_ty).to(tl.float32)
        if HAS_ROPE:
            b_c = tl.where(cos_batch > 1, b, tl.full((), 0, dtype=tl.int64))
            c_base = b_c * sc_b + s * sc_s
            s_base = b_c * ss_b + s * ss_s
            c1 = tl.load(cos_ptr + c_base + d_offs).to(tl.float32)
            c2 = tl.load(cos_ptr + c_base + HALF_D + d_offs).to(tl.float32)
            s1 = tl.load(sin_ptr + s_base + d_offs).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + HALF_D + d_offs).to(tl.float32)
            p1a = (n1 * c1[None, :]).to(ok_ptr.dtype.element_ty).to(tl.float32)
            p1b = ((-n2) * s1[None, :]).to(ok_ptr.dtype.element_ty).to(tl.float32)
            p2a = (n2 * c2[None, :]).to(ok_ptr.dtype.element_ty).to(tl.float32)
            p2b = (n1 * s2[None, :]).to(ok_ptr.dtype.element_ty).to(tl.float32)
            y1 = (p1a + p1b).to(ok_ptr.dtype.element_ty)
            y2 = (p2a + p2b).to(ok_ptr.dtype.element_ty)
        else:
            y1 = n1.to(ok_ptr.dtype.element_ty)
            y2 = n2.to(ok_ptr.dtype.element_ty)
        tl.store(ok_ptr + out_base + d_offs[None, :], y1, mask=h_mask[:, None])
        tl.store(ok_ptr + out_base + (HALF_D + d_offs)[None, :], y2, mask=h_mask[:, None])


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "seq_len",
        "num_q_heads",
        "num_kv_heads",
        "q_groups",
        "cos_batch",
        "sq_b",
        "sq_s",
        "sq_h",
        "sk_b",
        "sk_s",
        "sk_h",
        "sdq_b",
        "sdq_s",
        "sdq_h",
        "sdk_b",
        "sdk_s",
        "sdk_h",
        "sdxq_b",
        "sdxq_s",
        "sdxq_h",
        "sdxk_b",
        "sdxk_s",
        "sdxk_h",
        "sc_b",
        "sc_s",
        "ss_b",
        "ss_s",
    ]
)
def _muse_qk_norm_rope_bwd_kernel(
    q_ptr,
    k_ptr,
    dq_ptr,
    dk_ptr,
    cos_ptr,
    sin_ptr,
    qrstd_ptr,
    krstd_ptr,
    dxq_ptr,
    dxk_ptr,
    batch_size: tl.int64,
    seq_len: tl.int64,
    num_q_heads: tl.int64,
    num_kv_heads: tl.int64,
    q_groups: tl.int64,
    cos_batch: tl.int64,
    sq_b: tl.int64,
    sq_s: tl.int64,
    sq_h: tl.int64,
    sk_b: tl.int64,
    sk_s: tl.int64,
    sk_h: tl.int64,
    sdq_b: tl.int64,
    sdq_s: tl.int64,
    sdq_h: tl.int64,
    sdk_b: tl.int64,
    sdk_s: tl.int64,
    sdk_h: tl.int64,
    sdxq_b: tl.int64,
    sdxq_s: tl.int64,
    sdxq_h: tl.int64,
    sdxk_b: tl.int64,
    sdxk_s: tl.int64,
    sdxk_h: tl.int64,
    sc_b: tl.int64,
    sc_s: tl.int64,
    ss_b: tl.int64,
    ss_s: tl.int64,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok - b * seq_len
    if b >= batch_size:
        return

    is_q = grp < q_groups
    d_offs = tl.arange(0, HALF_D).to(tl.int64)
    h_local = tl.arange(0, BLOCK_H).to(tl.int64)

    if is_q:
        h_idx = grp * BLOCK_H + h_local
        h_mask = h_idx < num_q_heads
        dy_base = b * sdq_b + s * sdq_s + h_idx[:, None] * sdq_h
        dy1 = tl.load(dq_ptr + dy_base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        dy2 = tl.load(dq_ptr + dy_base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        if HAS_ROPE:
            b_c = tl.where(cos_batch > 1, b, tl.full((), 0, dtype=tl.int64))
            c_base = b_c * sc_b + s * sc_s
            s_base = b_c * ss_b + s * ss_s
            c1 = tl.load(cos_ptr + c_base + d_offs).to(tl.float32)
            c2 = tl.load(cos_ptr + c_base + HALF_D + d_offs).to(tl.float32)
            s1 = tl.load(sin_ptr + s_base + d_offs).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + HALF_D + d_offs).to(tl.float32)
            a1 = (dy1 * c1[None, :]).to(dxq_ptr.dtype.element_ty).to(tl.float32)
            b1 = (dy2 * s2[None, :]).to(dxq_ptr.dtype.element_ty).to(tl.float32)
            a2 = (dy2 * c2[None, :]).to(dxq_ptr.dtype.element_ty).to(tl.float32)
            b2 = ((-dy1) * s1[None, :]).to(dxq_ptr.dtype.element_ty).to(tl.float32)
            dn1 = (a1 + b1).to(dxq_ptr.dtype.element_ty).to(tl.float32)
            dn2 = (a2 + b2).to(dxq_ptr.dtype.element_ty).to(tl.float32)
        else:
            dn1 = dy1
            dn2 = dy2
        dn1 = (dn1 * qk_scale).to(dxq_ptr.dtype.element_ty).to(tl.float32)
        dn2 = (dn2 * qk_scale).to(dxq_ptr.dtype.element_ty).to(tl.float32)
        x_base = b * sq_b + s * sq_s + h_idx[:, None] * sq_h
        x1 = tl.load(q_ptr + x_base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + x_base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(qrstd_ptr + (b * seq_len + s) * num_q_heads + h_idx, mask=h_mask, other=0.0).to(tl.float32)
        coeff = (tl.sum(dn1 * x1 + dn2 * x2, axis=1) / (2 * HALF_D)) * (rstd * rstd)
        dx1 = (rstd[:, None] * (dn1 - coeff[:, None] * x1)).to(dxq_ptr.dtype.element_ty)
        dx2 = (rstd[:, None] * (dn2 - coeff[:, None] * x2)).to(dxq_ptr.dtype.element_ty)
        out_base = b * sdxq_b + s * sdxq_s + h_idx[:, None] * sdxq_h
        tl.store(dxq_ptr + out_base + d_offs[None, :], dx1, mask=h_mask[:, None])
        tl.store(dxq_ptr + out_base + (HALF_D + d_offs)[None, :], dx2, mask=h_mask[:, None])
    else:
        h_idx = (grp - q_groups) * BLOCK_H + h_local
        h_mask = h_idx < num_kv_heads
        dy_base = b * sdk_b + s * sdk_s + h_idx[:, None] * sdk_h
        dy1 = tl.load(dk_ptr + dy_base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        dy2 = tl.load(dk_ptr + dy_base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        if HAS_ROPE:
            b_c = tl.where(cos_batch > 1, b, tl.full((), 0, dtype=tl.int64))
            c_base = b_c * sc_b + s * sc_s
            s_base = b_c * ss_b + s * ss_s
            c1 = tl.load(cos_ptr + c_base + d_offs).to(tl.float32)
            c2 = tl.load(cos_ptr + c_base + HALF_D + d_offs).to(tl.float32)
            s1 = tl.load(sin_ptr + s_base + d_offs).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + HALF_D + d_offs).to(tl.float32)
            a1 = (dy1 * c1[None, :]).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            b1 = (dy2 * s2[None, :]).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            a2 = (dy2 * c2[None, :]).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            b2 = ((-dy1) * s1[None, :]).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            dn1 = (a1 + b1).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            dn2 = (a2 + b2).to(dxk_ptr.dtype.element_ty).to(tl.float32)
        else:
            dn1 = dy1
            dn2 = dy2
        x_base = b * sk_b + s * sk_s + h_idx[:, None] * sk_h
        x1 = tl.load(k_ptr + x_base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + x_base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(krstd_ptr + (b * seq_len + s) * num_kv_heads + h_idx, mask=h_mask, other=0.0).to(tl.float32)
        coeff = (tl.sum(dn1 * x1 + dn2 * x2, axis=1) / (2 * HALF_D)) * (rstd * rstd)
        dx1 = (rstd[:, None] * (dn1 - coeff[:, None] * x1)).to(dxk_ptr.dtype.element_ty)
        dx2 = (rstd[:, None] * (dn2 - coeff[:, None] * x2)).to(dxk_ptr.dtype.element_ty)
        out_base = b * sdxk_b + s * sdxk_s + h_idx[:, None] * sdxk_h
        tl.store(dxk_ptr + out_base + d_offs[None, :], dx1, mask=h_mask[:, None])
        tl.store(dxk_ptr + out_base + (HALF_D + d_offs)[None, :], dx2, mask=h_mask[:, None])


class _FusedMuseQKNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        qk_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Inputs are [B, S, H, D] with unit last stride.
        q = q_raw.contiguous() if q_raw.stride(-1) != 1 or q_raw.is_neg() else q_raw
        k = k_raw.contiguous() if k_raw.stride(-1) != 1 or k_raw.is_neg() else k_raw
        batch_size, seq_len, num_q_heads, head_dim = q.shape
        num_kv_heads = k.shape[2]
        oq = torch.empty((batch_size, seq_len, num_q_heads, head_dim), device=q.device, dtype=q.dtype)
        ok = torch.empty((batch_size, seq_len, num_kv_heads, head_dim), device=k.device, dtype=k.dtype)
        qrstd = torch.empty((batch_size, seq_len, num_q_heads), device=q.device, dtype=torch.float32)
        krstd = torch.empty((batch_size, seq_len, num_kv_heads), device=k.device, dtype=torch.float32)
        has_rope = cos is not None and sin is not None
        if has_rope:
            cos_t = cos.contiguous() if cos.stride(-1) != 1 else cos
            sin_t = sin.contiguous() if sin.stride(-1) != 1 else sin
            cos_batch = cos_t.shape[0]
            sc_b, sc_s = cos_t.stride(0), cos_t.stride(1)
            ss_b, ss_s = sin_t.stride(0), sin_t.stride(1)
        else:
            cos_t = q
            sin_t = q
            cos_batch = 1
            sc_b = sc_s = ss_b = ss_s = 0

        q_groups = triton.cdiv(num_q_heads, _QK_HEADS_PER_BLOCK)
        kv_groups = triton.cdiv(num_kv_heads, _QK_HEADS_PER_BLOCK)
        n_tokens = batch_size * seq_len
        if n_tokens > 0:
            with torch.cuda.device(q.device):
                _muse_qk_norm_rope_fwd_kernel[(n_tokens, q_groups + kv_groups)](
                    q,
                    k,
                    cos_t,
                    sin_t,
                    oq,
                    ok,
                    qrstd,
                    krstd,
                    batch_size,
                    seq_len,
                    num_q_heads,
                    num_kv_heads,
                    q_groups,
                    cos_batch,
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    k.stride(0),
                    k.stride(1),
                    k.stride(2),
                    oq.stride(0),
                    oq.stride(1),
                    oq.stride(2),
                    ok.stride(0),
                    ok.stride(1),
                    ok.stride(2),
                    sc_b,
                    sc_s,
                    ss_b,
                    ss_s,
                    float(eps),
                    float(qk_scale),
                    HAS_ROPE=has_rope,
                    BLOCK_H=_QK_HEADS_PER_BLOCK,
                    HALF_D=head_dim // 2,
                    num_warps=4,
                )
        ctx.save_for_backward(q, k, qrstd, krstd, cos_t if has_rope else None, sin_t if has_rope else None)
        ctx.has_rope = has_rope
        ctx.qk_scale = float(qk_scale)
        return oq, ok

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None):
        q, k, qrstd, krstd, cos_t, sin_t = ctx.saved_tensors
        if grad_q is None and grad_k is None:
            return None, None, None, None, None, None
        dq = torch.zeros_like(q) if grad_q is None else (grad_q.contiguous() if grad_q.stride(-1) != 1 or grad_q.is_neg() else grad_q)
        dk = torch.zeros_like(k) if grad_k is None else (grad_k.contiguous() if grad_k.stride(-1) != 1 or grad_k.is_neg() else grad_k)
        batch_size, seq_len, num_q_heads, head_dim = q.shape
        num_kv_heads = k.shape[2]
        dxq = torch.empty((batch_size, seq_len, num_q_heads, head_dim), device=q.device, dtype=q.dtype)
        dxk = torch.empty((batch_size, seq_len, num_kv_heads, head_dim), device=k.device, dtype=k.dtype)
        has_rope = ctx.has_rope
        if has_rope:
            cos_batch = cos_t.shape[0]
            sc_b, sc_s = cos_t.stride(0), cos_t.stride(1)
            ss_b, ss_s = sin_t.stride(0), sin_t.stride(1)
        else:
            cos_t = q
            sin_t = q
            cos_batch = 1
            sc_b = sc_s = ss_b = ss_s = 0

        q_groups = triton.cdiv(num_q_heads, _QK_HEADS_PER_BLOCK)
        kv_groups = triton.cdiv(num_kv_heads, _QK_HEADS_PER_BLOCK)
        n_tokens = batch_size * seq_len
        if n_tokens > 0:
            with torch.cuda.device(q.device):
                _muse_qk_norm_rope_bwd_kernel[(n_tokens, q_groups + kv_groups)](
                    q,
                    k,
                    dq,
                    dk,
                    cos_t,
                    sin_t,
                    qrstd,
                    krstd,
                    dxq,
                    dxk,
                    batch_size,
                    seq_len,
                    num_q_heads,
                    num_kv_heads,
                    q_groups,
                    cos_batch,
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    k.stride(0),
                    k.stride(1),
                    k.stride(2),
                    dq.stride(0),
                    dq.stride(1),
                    dq.stride(2),
                    dk.stride(0),
                    dk.stride(1),
                    dk.stride(2),
                    dxq.stride(0),
                    dxq.stride(1),
                    dxq.stride(2),
                    dxk.stride(0),
                    dxk.stride(1),
                    dxk.stride(2),
                    sc_b,
                    sc_s,
                    ss_b,
                    ss_s,
                    ctx.qk_scale,
                    HAS_ROPE=has_rope,
                    BLOCK_H=_QK_HEADS_PER_BLOCK,
                    HALF_D=head_dim // 2,
                    num_warps=4,
                )
        return (
            dxq if ctx.needs_input_grad[0] else None,
            dxk if ctx.needs_input_grad[1] else None,
            None,
            None,
            None,
            None,
        )


def can_use_fused_qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> bool:
    if (
        not muse_glimmer_fast_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not q_raw.is_cuda
        or k_raw.device != q_raw.device
        or q_raw.ndim != 4
        or k_raw.ndim != 4
        or q_raw.dtype != k_raw.dtype
        or q_raw.dtype not in _SUPPORTED_DTYPES
        or q_raw.shape[:2] != k_raw.shape[:2]
        or q_raw.shape[3] != k_raw.shape[3]
        or q_raw.shape[3] not in _SUPPORTED_HEAD_DIMS
        or not (_is_plain_tensor(q_raw) and _is_plain_tensor(k_raw))
    ):
        return False
    if (cos is None) != (sin is None):
        return False
    if cos is not None:
        assert sin is not None
        if (
            not cos.is_cuda
            or sin.device != q_raw.device
            or cos.device != q_raw.device
            or cos.ndim != 3
            or sin.ndim != 3
            or cos.shape != sin.shape
            or cos.shape[0] not in (1, q_raw.shape[0])
            or cos.shape[1] != q_raw.shape[1]
            or cos.shape[2] != q_raw.shape[3]
            or not (_is_plain_tensor(cos) and _is_plain_tensor(sin))
            or cos.requires_grad
            or sin.requires_grad
        ):
            return False
    return True


def fused_muse_qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QK weightless RMSNorm + Q-only ``qk_scale`` + optional RoPE on ``[B, S, H, D]`` tensors."""
    return _FusedMuseQKNormRoPE.apply(q_raw, k_raw, cos, sin, float(eps), float(qk_scale))


# ---------------------------------------------------------------------------
# 4. Frozen-base LoRA combine with native F.dropout outside custom autograd
# ---------------------------------------------------------------------------


class _FusedFrozenBaseLoraLinear(torch.autograd.Function):
    """Computes ``F.linear(x, W, b) + scaling * (z @ A.T @ B.T)`` with in-place ``addmm_`` and scaled low-rank bwd."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        z: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        same_input: bool,
    ) -> torch.Tensor:
        x_shape = x.shape
        in_features = x_shape[-1]
        x_2d = _ensure_contig(x).reshape(-1, in_features)
        z_2d = x_2d if same_input else _ensure_contig(z).reshape(-1, in_features)
        out = F.linear(x_2d, base_w, base_b)
        h = torch.mm(z_2d, lora_a.t())
        out.addmm_(h, lora_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(z_2d, h, base_w, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.x_shape = x_shape
        ctx.same_input = same_input
        return out.view(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        z_2d, h, base_w, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        x_shape = ctx.x_shape
        g = _ensure_contig(grad_out).reshape(-1, base_w.shape[0])

        need_dx = ctx.needs_input_grad[0]
        need_dz = ctx.needs_input_grad[1]
        need_da = ctx.needs_input_grad[4]
        need_db = ctx.needs_input_grad[5]

        dx = torch.mm(g, base_w) if need_dx else None
        dh_scaled = None
        if need_dz or need_da:
            dh_scaled = torch.mm(g, lora_b) * scaling

        if ctx.same_input:
            if dx is not None and dh_scaled is not None:
                dx.addmm_(dh_scaled, lora_a)
            elif dx is None and need_dz and dh_scaled is not None:
                dx = torch.mm(dh_scaled, lora_a)
            dz = None
        else:
            dz = torch.mm(dh_scaled, lora_a).view(x_shape) if (need_dz and dh_scaled is not None) else None

        da = torch.mm(dh_scaled.t(), z_2d) if (need_da and dh_scaled is not None) else None
        db = torch.mm(g.t(), h * scaling) if need_db else None
        return (
            dx.view(x_shape) if dx is not None else None,
            dz,
            None,
            None,
            da,
            db,
            None,
            None,
        )


def _extract_eligible_lora(module: nn.Module, x: torch.Tensor):
    """Return ``(base_w, base_b, lora_a_w, lora_b_w, dropout_p, scaling)`` if ``module`` fits the fused path."""
    if (
        not muse_glimmer_fast_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not x.is_cuda
        or not _is_plain_tensor(x)
        or x.dtype not in _SUPPORTED_DTYPES
    ):
        return None
    if not (
        hasattr(module, "base_layer")
        and hasattr(module, "active_adapters")
        and hasattr(module, "lora_A")
        and hasattr(module, "lora_B")
        and hasattr(module, "lora_dropout")
        and hasattr(module, "scaling")
    ):
        return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return None
    active_adapters = module.active_adapters
    if len(active_adapters) != 1:
        return None
    active = active_adapters[0]
    if active not in module.lora_A or active not in module.lora_B:
        return None
    if getattr(module, "use_dora", {}).get(active, False):
        return None
    if getattr(module, "lora_variant", {}).get(active, None) is not None:
        return None
    base_layer = module.base_layer
    lora_a = module.lora_A[active]
    lora_b = module.lora_B[active]
    dropout_mod = module.lora_dropout[active]
    if (
        type(base_layer) is not nn.Linear
        or type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
    ):
        return None
    if isinstance(dropout_mod, nn.Identity):
        dropout_p = 0.0
    elif type(dropout_mod) is nn.Dropout and not dropout_mod.inplace:
        dropout_p = float(dropout_mod.p)
    else:
        return None
    base_w = base_layer.weight
    base_b = base_layer.bias
    a_w = lora_a.weight
    b_w = lora_b.weight
    if base_w.requires_grad or (base_b is not None and base_b.requires_grad):
        return None
    if not (
        _is_plain_tensor(base_w)
        and (base_b is None or _is_plain_tensor(base_b))
        and _is_plain_tensor(a_w)
        and _is_plain_tensor(b_w)
    ):
        return None
    if not (
        base_w.device == x.device
        and a_w.device == x.device
        and b_w.device == x.device
        and base_w.dtype == x.dtype
        and a_w.dtype == x.dtype
        and b_w.dtype == x.dtype
        and (base_b is None or (base_b.device == x.device and base_b.dtype == x.dtype))
    ):
        return None
    if not (
        _has_no_module_hooks(module)
        and _has_no_module_hooks(base_layer)
        and _has_no_module_hooks(lora_a)
        and _has_no_module_hooks(lora_b)
        and _has_no_module_hooks(dropout_mod)
    ):
        return None
    return base_w, base_b, a_w, b_w, dropout_p, float(module.scaling[active])


def fused_muse_lora_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast frozen-base LoRA projection preserving native ``F.dropout`` RNG and exact adjoint; falls back cleanly."""
    extracted = _extract_eligible_lora(module, x)
    if extracted is None:
        return module(x)
    base_w, base_b, a_w, b_w, dropout_p, scaling = extracted
    if dropout_p > 0.0 and module.training:
        z = F.dropout(x, p=dropout_p, training=True)
        same_input = False
    else:
        z = x
        same_input = True
    return _FusedFrozenBaseLoraLinear.apply(x, z, base_w, base_b, a_w, b_w, scaling, same_input)


def warm_muse_ops_kernels(
    *,
    device: torch.device,
    head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Compile SwiGLU, sigmoid gate, and QK-Norm+RoPE/NoPE Triton kernels (fwd + bwd) without touching RNG."""
    if device.type != "cuda" or not muse_glimmer_fast_enabled():
        return
    with (
        torch.cuda.device(device),
        torch.autocast("cuda", enabled=False),
        torch.inference_mode(False),
        torch.enable_grad(),
    ):
        g = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        u = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        fused_muse_swiglu(g, u).sum().backward()

        a = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        gr = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        fused_muse_sigmoid_gate(a, gr).sum().backward()
        # Also warm frozen-gate backward (NEED_DG=False) since self_attn.gate_proj is frozen under LoRA.
        a2 = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        gr2 = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=False)
        fused_muse_sigmoid_gate(a2, gr2).sum().backward()

        if head_dim in _SUPPORTED_HEAD_DIMS:
            cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
            sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
            for use_rope in (True, False):
                q = torch.zeros((1, 2, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
                k = torch.zeros((1, 2, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
                oq, ok = fused_muse_qk_norm_rope(
                    q, k, cos if use_rope else None, sin if use_rope else None, eps=1e-5, qk_scale=3.87
                )
                (oq.sum() + ok.sum()).backward()
