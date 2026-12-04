"""Fused Triton ops and zero-z native-dropout LoRA combine for Muse Glimmer: exact-bf16 SwiGLU,
attention sigmoid output gate, lean QK-Norm + Q-scale + RoPE/NoPE, and addmm LoRA combine."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.muse_norms import is_plain_tensor, muse_glimmer_fast_enabled

_ELEM_BLOCK = 4096
_ELEM_WARPS = 8
_MAX_GRID_X = (1 << 31) - 1
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_LORA_DTYPES = (torch.bfloat16, torch.float32)
_QK_HEADS_PER_BLOCK = 4
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128, 256)

try:
    from peft.tuners.lora.layer import Linear as _PeftLoraLinear
except ImportError:
    _PeftLoraLinear = None


def _has_no_global_hooks() -> bool:
    nn_mod = torch.nn.modules.module
    return not (
        nn_mod._global_forward_hooks
        or nn_mod._global_forward_pre_hooks
        or nn_mod._global_backward_hooks
        or nn_mod._global_backward_pre_hooks
    )


def has_no_module_hooks(mod: nn.Module) -> bool:
    return (
        not (mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks or mod._backward_pre_hooks)
        and _has_no_global_hooks()
    )


def _ensure_contig(t: torch.Tensor) -> torch.Tensor:
    if t.is_neg():
        t = t.resolve_neg()
    return t if t.is_contiguous() else t.contiguous()


# ---------------------------------------------------------------------------
# 1. Exact-rounding SwiGLU: silu(gate).to(dtype) * up
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elem"])
def _muse_swiglu_fwd_kernel(
    gate_ptr, up_ptr, out_ptr, n_elem: tl.int64, BLOCK: tl.constexpr, IS_ALIGNED: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if IS_ALIGNED:
        g = tl.load(gate_ptr + offs).to(tl.float32)
        u = tl.load(up_ptr + offs).to(tl.float32)
    else:
        mask = offs < n_elem
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = (g * tl.sigmoid(g)).to(out_ptr.dtype.element_ty).to(tl.float32)
    out = (a * u).to(out_ptr.dtype.element_ty)
    if IS_ALIGNED:
        tl.store(out_ptr + offs, out)
    else:
        tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _muse_swiglu_bwd_kernel(
    gate_ptr, up_ptr, dout_ptr, dgate_ptr, dup_ptr, n_elem: tl.int64, BLOCK: tl.constexpr, IS_ALIGNED: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if IS_ALIGNED:
        g = tl.load(gate_ptr + offs).to(tl.float32)
        u = tl.load(up_ptr + offs).to(tl.float32)
        dout = tl.load(dout_ptr + offs).to(tl.float32)
    else:
        mask = offs < n_elem
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    a = (g * sig).to(dgate_ptr.dtype.element_ty).to(tl.float32)
    dup = (dout * a).to(dup_ptr.dtype.element_ty)
    da = (dout * u).to(dgate_ptr.dtype.element_ty).to(tl.float32)
    dgate = (da * (sig * (1.0 + g * (1.0 - sig)))).to(dgate_ptr.dtype.element_ty)
    if IS_ALIGNED:
        tl.store(dgate_ptr + offs, dgate)
        tl.store(dup_ptr + offs, dup)
    else:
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
            _muse_swiglu_fwd_kernel[(triton.cdiv(n_elem, _ELEM_BLOCK),)](
                g, u, out, n_elem, BLOCK=_ELEM_BLOCK, IS_ALIGNED=(n_elem % _ELEM_BLOCK == 0), num_warps=_ELEM_WARPS
            )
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
            _muse_swiglu_bwd_kernel[(triton.cdiv(n_elem, _ELEM_BLOCK),)](
                g,
                u,
                dout,
                dgate,
                dup,
                n_elem,
                BLOCK=_ELEM_BLOCK,
                IS_ALIGNED=(n_elem % _ELEM_BLOCK == 0),
                num_warps=_ELEM_WARPS,
            )
        return (
            dgate if ctx.needs_input_grad[0] else None,
            dup if ctx.needs_input_grad[1] else None,
        )


def fused_muse_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused ``F.silu(gate) * up`` preserving eager bf16/fp16 rounding and saving only ``(gate, up)``."""
    if (
        not muse_glimmer_fast_enabled()
        or not fused_glu_enabled()
        or not gate.is_cuda
        or up.device != gate.device
        or gate.dtype != up.dtype
        or gate.dtype not in _SUPPORTED_DTYPES
        or gate.shape != up.shape
        or not (is_plain_tensor(gate) and is_plain_tensor(up))
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or triton.cdiv(gate.numel(), _ELEM_BLOCK) > _MAX_GRID_X
    ):
        return F.silu(gate) * up
    return _FusedMuseSwiGLU.apply(gate, up)


# ---------------------------------------------------------------------------
# 2. Exact-rounding attention sigmoid gate: attn_output * sigmoid(gate_raw)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elem"])
def _muse_sigmoid_gate_fwd_kernel(
    a_ptr, g_ptr, out_ptr, sig_ptr, n_elem: tl.int64, BLOCK: tl.constexpr, IS_ALIGNED: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if IS_ALIGNED:
        a = tl.load(a_ptr + offs).to(tl.float32)
        g = tl.load(g_ptr + offs).to(tl.float32)
    else:
        mask = offs < n_elem
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s_cast = tl.sigmoid(g).to(sig_ptr.dtype.element_ty)
    out = (a * s_cast.to(tl.float32)).to(out_ptr.dtype.element_ty)
    if IS_ALIGNED:
        tl.store(sig_ptr + offs, s_cast)
        tl.store(out_ptr + offs, out)
    else:
        tl.store(sig_ptr + offs, s_cast, mask=mask)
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
    IS_ALIGNED: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if IS_ALIGNED:
        s = tl.load(sig_ptr + offs).to(tl.float32)
        dout = tl.load(dout_ptr + offs).to(tl.float32)
    else:
        mask = offs < n_elem
        s = tl.load(sig_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if NEED_DA:
        da = (dout * s).to(da_ptr.dtype.element_ty)
        if IS_ALIGNED:
            tl.store(da_ptr + offs, da)
        else:
            tl.store(da_ptr + offs, da, mask=mask)
    if NEED_DG:
        a = tl.load(a_ptr + offs).to(tl.float32) if IS_ALIGNED else tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ds = (dout * a).to(dg_ptr.dtype.element_ty).to(tl.float32)
        dg = (ds * (s * (1.0 - s))).to(dg_ptr.dtype.element_ty)
        if IS_ALIGNED:
            tl.store(dg_ptr + offs, dg)
        else:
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
            _muse_sigmoid_gate_fwd_kernel[(triton.cdiv(n_elem, _ELEM_BLOCK),)](
                a, g, out, sig, n_elem, BLOCK=_ELEM_BLOCK, IS_ALIGNED=(n_elem % _ELEM_BLOCK == 0), num_warps=_ELEM_WARPS
            )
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
            _muse_sigmoid_gate_bwd_kernel[(triton.cdiv(n_elem, _ELEM_BLOCK),)](
                a,
                sig,
                dout,
                da,
                dg,
                n_elem,
                NEED_DA=need_da,
                NEED_DG=need_dg,
                BLOCK=_ELEM_BLOCK,
                IS_ALIGNED=(n_elem % _ELEM_BLOCK == 0),
                num_warps=_ELEM_WARPS,
            )
        return da if need_da else None, dg if need_dg else None


def fused_muse_sigmoid_gate(attn_output: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
    """Fused ``attn_output * torch.sigmoid(gate_raw)`` preserving eager bf16/fp16 rounding."""
    if (
        not muse_glimmer_fast_enabled()
        or not attn_output.is_cuda
        or gate_raw.device != attn_output.device
        or attn_output.dtype != gate_raw.dtype
        or attn_output.dtype not in _SUPPORTED_DTYPES
        or attn_output.shape != gate_raw.shape
        or not (is_plain_tensor(attn_output) and is_plain_tensor(gate_raw))
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or triton.cdiv(attn_output.numel(), _ELEM_BLOCK) > _MAX_GRID_X
    ):
        return attn_output * torch.sigmoid(gate_raw)
    return _FusedMuseSigmoidGate.apply(attn_output, gate_raw)


# ---------------------------------------------------------------------------
# 3. Lean Fused QK-Norm + Q-scale + RoPE/NoPE on contiguous [B, S, H, D]
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["batch_size", "seq_len", "cos_batch"])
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

    dim: tl.constexpr = 2 * HALF_D
    is_q = grp < q_groups
    d_offs = tl.arange(0, HALF_D).to(tl.int64)
    h_local = tl.arange(0, BLOCK_H).to(tl.int64)

    if is_q:
        h_idx = grp * BLOCK_H + h_local
        h_mask = h_idx < num_q_heads
        base = (tok * num_q_heads + h_idx[:, None]) * dim
        x1 = tl.load(q_ptr + base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) / dim + eps)
        tl.store(qrstd_ptr + tok * num_q_heads + h_idx, rstd, mask=h_mask)
        n1 = (x1 * rstd[:, None]).to(oq_ptr.dtype.element_ty).to(tl.float32)
        n2 = (x2 * rstd[:, None]).to(oq_ptr.dtype.element_ty).to(tl.float32)
        n1 = (n1 * qk_scale).to(oq_ptr.dtype.element_ty).to(tl.float32)
        n2 = (n2 * qk_scale).to(oq_ptr.dtype.element_ty).to(tl.float32)
        if HAS_ROPE:
            b_c = tl.where(cos_batch > 1, b, tl.full((), 0, dtype=tl.int64))
            cs_base = (b_c * seq_len + s) * dim
            c1 = tl.load(cos_ptr + cs_base + d_offs).to(tl.float32)
            c2 = tl.load(cos_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
            s1 = tl.load(sin_ptr + cs_base + d_offs).to(tl.float32)
            s2 = tl.load(sin_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
            p1a = (n1 * c1[None, :]).to(oq_ptr.dtype.element_ty).to(tl.float32)
            p1b = ((-n2) * s1[None, :]).to(oq_ptr.dtype.element_ty).to(tl.float32)
            p2a = (n2 * c2[None, :]).to(oq_ptr.dtype.element_ty).to(tl.float32)
            p2b = (n1 * s2[None, :]).to(oq_ptr.dtype.element_ty).to(tl.float32)
            y1 = (p1a + p1b).to(oq_ptr.dtype.element_ty)
            y2 = (p2a + p2b).to(oq_ptr.dtype.element_ty)
        else:
            y1 = n1.to(oq_ptr.dtype.element_ty)
            y2 = n2.to(oq_ptr.dtype.element_ty)
        tl.store(oq_ptr + base + d_offs[None, :], y1, mask=h_mask[:, None])
        tl.store(oq_ptr + base + (HALF_D + d_offs)[None, :], y2, mask=h_mask[:, None])
    else:
        h_idx = (grp - q_groups) * BLOCK_H + h_local
        h_mask = h_idx < num_kv_heads
        base = (tok * num_kv_heads + h_idx[:, None]) * dim
        x1 = tl.load(k_ptr + base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) / dim + eps)
        tl.store(krstd_ptr + tok * num_kv_heads + h_idx, rstd, mask=h_mask)
        n1 = (x1 * rstd[:, None]).to(ok_ptr.dtype.element_ty).to(tl.float32)
        n2 = (x2 * rstd[:, None]).to(ok_ptr.dtype.element_ty).to(tl.float32)
        if HAS_ROPE:
            b_c = tl.where(cos_batch > 1, b, tl.full((), 0, dtype=tl.int64))
            cs_base = (b_c * seq_len + s) * dim
            c1 = tl.load(cos_ptr + cs_base + d_offs).to(tl.float32)
            c2 = tl.load(cos_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
            s1 = tl.load(sin_ptr + cs_base + d_offs).to(tl.float32)
            s2 = tl.load(sin_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
            p1a = (n1 * c1[None, :]).to(ok_ptr.dtype.element_ty).to(tl.float32)
            p1b = ((-n2) * s1[None, :]).to(ok_ptr.dtype.element_ty).to(tl.float32)
            p2a = (n2 * c2[None, :]).to(ok_ptr.dtype.element_ty).to(tl.float32)
            p2b = (n1 * s2[None, :]).to(ok_ptr.dtype.element_ty).to(tl.float32)
            y1 = (p1a + p1b).to(ok_ptr.dtype.element_ty)
            y2 = (p2a + p2b).to(ok_ptr.dtype.element_ty)
        else:
            y1 = n1.to(ok_ptr.dtype.element_ty)
            y2 = n2.to(ok_ptr.dtype.element_ty)
        tl.store(ok_ptr + base + d_offs[None, :], y1, mask=h_mask[:, None])
        tl.store(ok_ptr + base + (HALF_D + d_offs)[None, :], y2, mask=h_mask[:, None])


@triton.jit(
    do_not_specialize=["batch_size", "seq_len", "cos_batch", "sdq_b", "sdq_s", "sdq_h", "sdk_b", "sdk_s", "sdk_h"]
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
    sdq_b: tl.int64,
    sdq_s: tl.int64,
    sdq_h: tl.int64,
    sdk_b: tl.int64,
    sdk_s: tl.int64,
    sdk_h: tl.int64,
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

    dim: tl.constexpr = 2 * HALF_D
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
            cs_base = (b_c * seq_len + s) * dim
            c1 = tl.load(cos_ptr + cs_base + d_offs).to(tl.float32)
            c2 = tl.load(cos_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
            s1 = tl.load(sin_ptr + cs_base + d_offs).to(tl.float32)
            s2 = tl.load(sin_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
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
        base = (tok * num_q_heads + h_idx[:, None]) * dim
        x1 = tl.load(q_ptr + base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(qrstd_ptr + tok * num_q_heads + h_idx, mask=h_mask, other=0.0).to(tl.float32)
        coeff = (tl.sum(dn1 * x1 + dn2 * x2, axis=1) / dim) * (rstd * rstd)
        dx1 = (rstd[:, None] * (dn1 - coeff[:, None] * x1)).to(dxq_ptr.dtype.element_ty)
        dx2 = (rstd[:, None] * (dn2 - coeff[:, None] * x2)).to(dxq_ptr.dtype.element_ty)
        tl.store(dxq_ptr + base + d_offs[None, :], dx1, mask=h_mask[:, None])
        tl.store(dxq_ptr + base + (HALF_D + d_offs)[None, :], dx2, mask=h_mask[:, None])
    else:
        h_idx = (grp - q_groups) * BLOCK_H + h_local
        h_mask = h_idx < num_kv_heads
        dy_base = b * sdk_b + s * sdk_s + h_idx[:, None] * sdk_h
        dy1 = tl.load(dk_ptr + dy_base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        dy2 = tl.load(dk_ptr + dy_base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        if HAS_ROPE:
            b_c = tl.where(cos_batch > 1, b, tl.full((), 0, dtype=tl.int64))
            cs_base = (b_c * seq_len + s) * dim
            c1 = tl.load(cos_ptr + cs_base + d_offs).to(tl.float32)
            c2 = tl.load(cos_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
            s1 = tl.load(sin_ptr + cs_base + d_offs).to(tl.float32)
            s2 = tl.load(sin_ptr + cs_base + HALF_D + d_offs).to(tl.float32)
            a1 = (dy1 * c1[None, :]).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            b1 = (dy2 * s2[None, :]).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            a2 = (dy2 * c2[None, :]).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            b2 = ((-dy1) * s1[None, :]).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            dn1 = (a1 + b1).to(dxk_ptr.dtype.element_ty).to(tl.float32)
            dn2 = (a2 + b2).to(dxk_ptr.dtype.element_ty).to(tl.float32)
        else:
            dn1 = dy1
            dn2 = dy2
        base = (tok * num_kv_heads + h_idx[:, None]) * dim
        x1 = tl.load(k_ptr + base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + base + (HALF_D + d_offs)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(krstd_ptr + tok * num_kv_heads + h_idx, mask=h_mask, other=0.0).to(tl.float32)
        coeff = (tl.sum(dn1 * x1 + dn2 * x2, axis=1) / dim) * (rstd * rstd)
        dx1 = (rstd[:, None] * (dn1 - coeff[:, None] * x1)).to(dxk_ptr.dtype.element_ty)
        dx2 = (rstd[:, None] * (dn2 - coeff[:, None] * x2)).to(dxk_ptr.dtype.element_ty)
        tl.store(dxk_ptr + base + d_offs[None, :], dx1, mask=h_mask[:, None])
        tl.store(dxk_ptr + base + (HALF_D + d_offs)[None, :], dx2, mask=h_mask[:, None])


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
        ctx.set_materialize_grads(False)
        q = _ensure_contig(q_raw)
        k = _ensure_contig(k_raw)
        batch_size, seq_len, num_q_heads, head_dim = q.shape
        num_kv_heads = k.shape[2]
        oq = torch.empty_like(q)
        ok = torch.empty_like(k)
        qrstd = torch.empty((batch_size, seq_len, num_q_heads), device=q.device, dtype=torch.float32)
        krstd = torch.empty((batch_size, seq_len, num_kv_heads), device=k.device, dtype=torch.float32)
        has_rope = cos is not None and sin is not None
        if has_rope:
            cos_t = _ensure_contig(cos)
            sin_t = _ensure_contig(sin)
            cos_batch = cos_t.shape[0]
        else:
            cos_t = q
            sin_t = q
            cos_batch = 1

        q_groups = triton.cdiv(num_q_heads, _QK_HEADS_PER_BLOCK)
        kv_groups = triton.cdiv(num_kv_heads, _QK_HEADS_PER_BLOCK)
        n_tokens = batch_size * seq_len
        if n_tokens > 0:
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
        need_dq = grad_q is not None and ctx.needs_input_grad[0]
        need_dk = grad_k is not None and ctx.needs_input_grad[1]
        if not need_dq and not need_dk:
            return None, None, None, None, None, None

        def _prep_grad(g: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor:
            if g is None:
                return torch.zeros_like(ref)
            if g.is_neg():
                g = g.resolve_neg()
            return g.contiguous() if g.stride(-1) != 1 else g

        dq = _prep_grad(grad_q if need_dq else None, q)
        dk = _prep_grad(grad_k if need_dk else None, k)
        batch_size, seq_len, num_q_heads, head_dim = q.shape
        num_kv_heads = k.shape[2]
        dxq = torch.empty_like(q)
        dxk = torch.empty_like(k)
        has_rope = ctx.has_rope
        if has_rope:
            cos_batch = cos_t.shape[0]
        else:
            cos_t = q
            sin_t = q
            cos_batch = 1

        q_groups = triton.cdiv(num_q_heads, _QK_HEADS_PER_BLOCK)
        kv_groups = triton.cdiv(num_kv_heads, _QK_HEADS_PER_BLOCK)
        n_tokens = batch_size * seq_len
        if n_tokens > 0:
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
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                ctx.qk_scale,
                HAS_ROPE=has_rope,
                BLOCK_H=_QK_HEADS_PER_BLOCK,
                HALF_D=head_dim // 2,
                num_warps=4,
            )
        return (
            dxq if need_dq else None,
            dxk if need_dk else None,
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
        or not q_raw.is_cuda
        or k_raw.device != q_raw.device
        or q_raw.ndim != 4
        or k_raw.ndim != 4
        or q_raw.dtype != k_raw.dtype
        or q_raw.dtype not in _SUPPORTED_DTYPES
        or q_raw.shape[:2] != k_raw.shape[:2]
        or q_raw.shape[3] != k_raw.shape[3]
        or q_raw.shape[3] not in _SUPPORTED_HEAD_DIMS
        or not (is_plain_tensor(q_raw) and is_plain_tensor(k_raw))
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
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
            or cos.dtype != q_raw.dtype
            or sin.dtype != q_raw.dtype
            or cos.ndim != 3
            or sin.ndim != 3
            or cos.shape != sin.shape
            or cos.shape[0] not in (1, q_raw.shape[0])
            or cos.shape[1] != q_raw.shape[1]
            or cos.shape[2] != q_raw.shape[3]
            or not (is_plain_tensor(cos) and is_plain_tensor(sin))
            or cos.requires_grad
            or sin.requires_grad
        ):
            return False
    return True


def _eager_qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _norm(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        return (tf * torch.pow(tf.pow(2).mean(-1, keepdim=True) + eps, -0.5)).type_as(t)

    q_out = _norm(q_raw) * qk_scale
    k_out = _norm(k_raw)
    if cos is not None and sin is not None:
        c = cos.unsqueeze(2)
        s = sin.unsqueeze(2)
        half = q_out.shape[-1] // 2
        q_rot = torch.cat((-q_out[..., half:], q_out[..., :half]), dim=-1)
        k_rot = torch.cat((-k_out[..., half:], k_out[..., :half]), dim=-1)
        q_out = (q_out * c) + (q_rot * s)
        k_out = (k_out * c) + (k_rot * s)
    return q_out, k_out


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
    if not can_use_fused_qk_norm_rope(q_raw, k_raw, cos, sin):
        return _eager_qk_norm_rope(q_raw, k_raw, cos, sin, eps=eps, qk_scale=qk_scale)
    return _FusedMuseQKNormRoPE.apply(q_raw, k_raw, cos, sin, float(eps), float(qk_scale))


# ---------------------------------------------------------------------------
# 4. Zero-z Native-Dropout Frozen-Base LoRA Combine
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elem"])
def _masked_scale_kernel(
    x_ptr, mask_ptr, out_ptr, inv_keep, n_elem: tl.int64, BLOCK: tl.constexpr, IS_ALIGNED: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if IS_ALIGNED:
        m = tl.load(mask_ptr + offs) != 0
        x = tl.load(x_ptr + offs).to(tl.float32)
    else:
        valid = offs < n_elem
        m = tl.load(mask_ptr + offs, mask=valid, other=0) != 0
        x = tl.load(x_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    z = tl.where(m, (x * inv_keep).to(out_ptr.dtype.element_ty), tl.zeros([BLOCK], dtype=out_ptr.dtype.element_ty))
    if IS_ALIGNED:
        tl.store(out_ptr + offs, z)
    else:
        tl.store(out_ptr + offs, z, mask=valid)


@triton.jit(do_not_specialize=["n_elem"])
def _masked_scale_add_inplace_kernel(
    dx_ptr, dz_ptr, mask_ptr, inv_keep, n_elem: tl.int64, BLOCK: tl.constexpr, IS_ALIGNED: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if IS_ALIGNED:
        m = tl.load(mask_ptr + offs) != 0
        dx = tl.load(dx_ptr + offs).to(tl.float32)
        dz = tl.load(dz_ptr + offs).to(tl.float32)
    else:
        valid = offs < n_elem
        m = tl.load(mask_ptr + offs, mask=valid, other=0) != 0
        dx = tl.load(dx_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        dz = tl.load(dz_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    dz_scaled = tl.where(m, (dz * inv_keep).to(dx_ptr.dtype.element_ty).to(tl.float32), 0.0)
    out = (dx + dz_scaled).to(dx_ptr.dtype.element_ty)
    if IS_ALIGNED:
        tl.store(dx_ptr + offs, out)
    else:
        tl.store(dx_ptr + offs, out, mask=valid)


class _FusedFrozenBaseLoraLinear(torch.autograd.Function):
    """Frozen-base LoRA linear with native ``aten::native_dropout`` RNG and zero saved ``z`` copy:
    saves shared ``x_2d`` + 1-byte ``mask`` instead of duplicating ``z`` across Q/K/V and gate/up."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        dropout_p: float,
        scaling: float,
        training: bool,
    ) -> torch.Tensor:
        x_shape = x.shape
        in_features = x_shape[-1]
        x_2d = _ensure_contig(x).reshape(-1, in_features)
        out = F.linear(x_2d, base_w, base_b)
        if dropout_p > 0.0 and training:
            # Exact same ATen CUDA kernel & Philox RNG advance as F.dropout(x, p, training=True).
            z_2d, mask = torch.ops.aten.native_dropout(x_2d, dropout_p, True)
            h = torch.mm(z_2d, lora_a.t())
            del z_2d
        else:
            mask = None
            h = torch.mm(x_2d, lora_a.t())
        out.addmm_(h, lora_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, mask, h, base_w, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.inv_keep = (1.0 / (1.0 - dropout_p)) if (mask is not None) else 1.0
        ctx.x_shape = x_shape
        return out.view(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, mask, h, base_w, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        x_shape = ctx.x_shape
        g = _ensure_contig(grad_out).reshape(-1, base_w.shape[0])

        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[3]
        need_db = ctx.needs_input_grad[4]

        dx = torch.mm(g, base_w) if need_dx else None
        dh_scaled = torch.mm(g, lora_b) * scaling if (need_dx or need_da) else None

        if need_dx and dh_scaled is not None:
            assert dx is not None
            if mask is None:
                dx.addmm_(dh_scaled, lora_a)
            else:
                dz = torch.mm(dh_scaled, lora_a)
                n_elem = dx.numel()
                if n_elem > 0:
                    _masked_scale_add_inplace_kernel[(triton.cdiv(n_elem, _ELEM_BLOCK),)](
                        dx,
                        dz,
                        mask,
                        ctx.inv_keep,
                        n_elem,
                        BLOCK=_ELEM_BLOCK,
                        IS_ALIGNED=(n_elem % _ELEM_BLOCK == 0),
                        num_warps=_ELEM_WARPS,
                    )
                del dz

        if need_da and dh_scaled is not None:
            if mask is None:
                da = torch.mm(dh_scaled.t(), x_2d)
            else:
                z_2d = torch.empty_like(x_2d)
                n_elem = x_2d.numel()
                if n_elem > 0:
                    _masked_scale_kernel[(triton.cdiv(n_elem, _ELEM_BLOCK),)](
                        x_2d,
                        mask,
                        z_2d,
                        ctx.inv_keep,
                        n_elem,
                        BLOCK=_ELEM_BLOCK,
                        IS_ALIGNED=(n_elem % _ELEM_BLOCK == 0),
                        num_warps=_ELEM_WARPS,
                    )
                da = torch.mm(dh_scaled.t(), z_2d)
                del z_2d
        else:
            da = None

        db = torch.mm(g.t(), h * scaling) if need_db else None
        return (
            dx.view(x_shape) if dx is not None else None,
            None,
            None,
            da,
            db,
            None,
            None,
            None,
        )


def _extract_eligible_lora(module: nn.Module, x: torch.Tensor):
    """Fast check returning ``(base_w, base_b, lora_a_w, lora_b_w, dropout_p, dropout_training, scaling)``."""
    if _PeftLoraLinear is None or type(module) is not _PeftLoraLinear:
        return None
    if module.disable_adapters or module.merged:
        return None
    active_adapters = module.active_adapters
    if len(active_adapters) != 1:
        return None
    active = active_adapters[0]
    if active not in module.lora_A or active not in module.lora_B:
        return None
    if module.use_dora.get(active, False) or getattr(module, "lora_variant", {}).get(active, None) is not None:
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
    t_drop = type(dropout_mod)
    if t_drop is nn.Identity:
        dropout_p = 0.0
        dropout_training = False
    elif t_drop is nn.Dropout and not dropout_mod.inplace and dropout_mod.p < 1.0:
        dropout_p = float(dropout_mod.p)
        dropout_training = bool(dropout_mod.training)
    else:
        return None
    # Preserve exact ATen Philox element mapping for stochastic dropout by requiring contiguous input layout.
    if dropout_p > 0.0 and dropout_training and (not x.is_contiguous() or x.is_neg()):
        return None
    base_w = base_layer.weight
    base_b = base_layer.bias
    a_w = lora_a.weight
    b_w = lora_b.weight
    if base_w.requires_grad or (base_b is not None and base_b.requires_grad):
        return None
    if not (
        is_plain_tensor(base_w)
        and (base_b is None or is_plain_tensor(base_b))
        and is_plain_tensor(a_w)
        and is_plain_tensor(b_w)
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
    if not _has_no_global_hooks() or any(
        "forward" in m.__dict__
        or m._forward_hooks
        or m._forward_pre_hooks
        or m._backward_hooks
        or m._backward_pre_hooks
        for m in (module, base_layer, lora_a, lora_b, dropout_mod)
    ):
        return None
    return base_w, base_b, a_w, b_w, dropout_p, dropout_training, float(module.scaling[active])


def fused_muse_lora_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast frozen-base LoRA projection preserving native ``aten::native_dropout`` RNG and exact adjoint."""
    if (
        not muse_glimmer_fast_enabled()
        or not x.is_cuda
        or not is_plain_tensor(x)
        or x.dtype not in _LORA_DTYPES
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
    ):
        return module(x)
    extracted = _extract_eligible_lora(module, x)
    if extracted is None:
        return module(x)
    base_w, base_b, a_w, b_w, dropout_p, dropout_training, scaling = extracted
    return _FusedFrozenBaseLoraLinear.apply(x, base_w, base_b, a_w, b_w, dropout_p, scaling, dropout_training)


def warm_muse_ops_kernels(
    *,
    device: torch.device,
    head_dim: int = 128,
    num_q_heads: int = 32,
    num_kv_heads: int = 2,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Compile SwiGLU, sigmoid gate, masked-scale LoRA, and QK-Norm+RoPE/NoPE Triton kernels without touching RNG."""
    if device.type != "cuda" or not muse_glimmer_fast_enabled():
        return
    warm_glu = fused_glu_enabled()
    with (
        torch.cuda.device(device),
        torch.autocast("cuda", enabled=False),
        torch.inference_mode(False),
        torch.enable_grad(),
    ):
        # Warm both aligned (multiple of _ELEM_BLOCK) and tail variants for all 1D Triton ops without touching RNG.
        for n_el in (32, _ELEM_BLOCK):
            if warm_glu:
                g = torch.zeros((n_el,), device=device, dtype=dtype, requires_grad=True)
                u = torch.zeros((n_el,), device=device, dtype=dtype, requires_grad=True)
                fused_muse_swiglu(g, u).sum().backward()

            a = torch.zeros((n_el,), device=device, dtype=dtype, requires_grad=True)
            gr = torch.zeros((n_el,), device=device, dtype=dtype, requires_grad=True)
            fused_muse_sigmoid_gate(a, gr).sum().backward()
            a2 = torch.zeros((n_el,), device=device, dtype=dtype, requires_grad=True)
            gr2 = torch.zeros((n_el,), device=device, dtype=dtype, requires_grad=False)
            fused_muse_sigmoid_gate(a2, gr2).sum().backward()

            buf_x = torch.zeros((n_el,), device=device, dtype=dtype)
            buf_out = torch.zeros((n_el,), device=device, dtype=dtype)
            buf_m = torch.ones((n_el,), device=device, dtype=torch.bool)
            is_aligned = n_el % _ELEM_BLOCK == 0
            _masked_scale_kernel[(1,)](
                buf_x, buf_m, buf_out, 1.0 / 0.95, n_el, BLOCK=_ELEM_BLOCK, IS_ALIGNED=is_aligned, num_warps=_ELEM_WARPS
            )
            _masked_scale_add_inplace_kernel[(1,)](
                buf_out,
                buf_x,
                buf_m,
                1.0 / 0.95,
                n_el,
                BLOCK=_ELEM_BLOCK,
                IS_ALIGNED=is_aligned,
                num_warps=_ELEM_WARPS,
            )

        if head_dim in _SUPPORTED_HEAD_DIMS and num_q_heads > 0 and num_kv_heads > 0:
            cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
            sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
            for use_rope in (True, False):
                q = torch.zeros((1, 2, num_q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
                k = torch.zeros((1, 2, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
                oq, ok = fused_muse_qk_norm_rope(
                    q, k, cos if use_rope else None, sin if use_rope else None, eps=1e-5, qk_scale=3.87
                )
                (oq.sum() + ok.sum()).backward()
