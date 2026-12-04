"""Host-sync-free chunked linear cross-entropy with optional logit scale, softcap, and exact on-device accuracy/entropy.
Processes hidden states in row chunks through a two-pass Triton kernel without materializing full ``[N, V]`` logits."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# 1024 rows × 200k–262k vocab × 2 B (bf16) = 391–512 MiB peak working tile, saturating SM90/SM100 CTAs.
DEFAULT_CHUNK_SIZE = 1024
HALO_CHUNKED_CE_MARKER = "_halo_chunked_head_ce"
_BLOCK_V = 4096
# Chunk rows when scaling an fp16 gradient in fp32 so GradScaler (e.g. 65536.0) never overflows fp16 or spikes VRAM.
_FP16_SCALE_ROWS = 4096


def chunked_head_ce_enabled() -> bool:
    """Read per call (and at load warm-up) so ``HALO_CHUNKED_HEAD_CE=0`` disables the fused composite head path."""
    return env_flag("HALO_CHUNKED_HEAD_CE", True)


class ChunkedHeadCEResult(NamedTuple):
    """Scalar loss plus optional 0-D on-device sufficient statistics (zero host reads)."""

    loss: torch.Tensor
    correct_tokens: torch.Tensor | None
    entropy_sum: torch.Tensor | None
    valid_tokens: torch.Tensor | None


@triton.jit
def _softcap_transform(
    x_raw,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    SOFTCAP_IN_INPUT_DTYPE: tl.constexpr,
):
    """Apply optional logit scale and softcap, returning ``(z_fp32, tanh_fp32)``."""
    z = x_raw.to(tl.float32)
    if HAS_LOGIT_SCALE:
        z = z * logit_scale
        if SOFTCAP_IN_INPUT_DTYPE:
            z = z.to(x_raw.dtype).to(tl.float32)
    if HAS_SOFTCAP:
        if SOFTCAP_IN_INPUT_DTYPE:
            scaled = (z * inv_softcap).to(x_raw.dtype).to(tl.float32)
            t = tanh(scaled).to(x_raw.dtype).to(tl.float32)
            z = (t * softcap).to(x_raw.dtype).to(tl.float32)
        else:
            t = tanh(z * inv_softcap)
            z = t * softcap
    else:
        t = z
    return z, t


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_raw"])
def _chunk_softcap_ce_fwd_bwd_kernel(
    raw_ptr,
    targets_ptr,
    inv_denom_ptr,
    loss_ptr,
    correct_ptr,
    entropy_ptr,
    n_rows,
    vocab_size,
    stride_raw,
    ignore_index,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    SOFTCAP_IN_INPUT_DTYPE: tl.constexpr,
    COMPUTE_METRICS: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_base = row * stride_raw

    if target == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        if COMPUTE_METRICS:
            tl.store(correct_ptr + row, 0)
            tl.store(entropy_ptr + row, 0.0)
        if COMPUTE_GRAD:
            v0 = 0
            while v0 < vocab_size:
                cols = v0 + tl.arange(0, BLOCK_V)
                mask = cols < vocab_size
                tl.store(raw_ptr + row_base + cols, 0.0, mask=mask)
                v0 += BLOCK_V
        return

    in_range = (target >= 0) & (target < vocab_size)
    tl.device_assert(in_range, "Target index out of bounds for vocab_size")

    # Pass 1: centered online log-sum-exp, target logit, exact Shannon entropy, and post-softcap first-index argmax.
    # Centering around m keeps loss, probabilities, and entropy accurate even at large logit offsets (e.g. 1e8).
    m = -float("inf")
    d = 0.0
    ez_shifted = 0.0
    target_z = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), 0, dtype=tl.int64)

    v0 = 0
    while v0 < vocab_size:
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        x_raw = tl.load(raw_ptr + row_base + cols, mask=mask, other=0.0)
        z, _ = _softcap_transform(
            x_raw,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            SOFTCAP_IN_INPUT_DTYPE,
        )
        z_masked = tl.where(mask, z, -float("inf"))
        bm = tl.max(z_masked, axis=0)
        m_new = tl.maximum(m, bm)
        # Guard the first tile where m == -inf and d == 0 so 0 * (-inf) never turns into NaN.
        has_prev = d > 0.0
        m_diff = tl.where(has_prev, m - m_new, 0.0)
        alpha = tl.where(has_prev, tl.exp(m_diff), 0.0)
        shifted = tl.where(mask, z_masked - m_new, -float("inf"))
        p_unnorm = tl.where(mask, tl.exp(shifted), 0.0)
        if COMPUTE_METRICS:
            ez_shifted = alpha * (ez_shifted + d * m_diff) + tl.sum(tl.where(mask, p_unnorm * shifted, 0.0), axis=0)
            is_bm = mask & (z_masked == bm)
            b_idx = tl.min(tl.where(is_bm, cols.to(tl.int64), vocab_size), axis=0)
            take = bm > best_val
            best_idx = tl.where(take, b_idx, best_idx)
            best_val = tl.where(take, bm, best_val)
        d = d * alpha + tl.sum(p_unnorm, axis=0)
        target_z = target_z + tl.sum(tl.where(mask & (cols == target), z, 0.0), axis=0)
        m = m_new
        v0 += BLOCK_V

    log_d = tl.log(d)
    row_loss = tl.where(in_range, (m - target_z) + log_d, float("nan"))
    tl.store(loss_ptr + row, row_loss)
    if COMPUTE_METRICS:
        tl.store(correct_ptr + row, (in_range & (best_idx == target)).to(tl.int64))
        tl.store(entropy_ptr + row, tl.where(in_range, log_d - ez_shifted / d, float("nan")))

    if not COMPUTE_GRAD:
        return

    # Pass 2: compute d_raw in fp32 and overwrite raw in place (cast to raw_ptr's dtype on store).
    inv_denom = tl.load(inv_denom_ptr).to(tl.float32)
    inv_d = 1.0 / d
    v0 = 0
    while v0 < vocab_size:
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        x_raw = tl.load(raw_ptr + row_base + cols, mask=mask, other=0.0)
        z, t = _softcap_transform(
            x_raw,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            SOFTCAP_IN_INPUT_DTYPE,
        )
        p = tl.exp(z - m) * inv_d
        dz = (p - tl.where(cols == target, 1.0, 0.0)) * inv_denom
        dz = tl.where(in_range, dz, float("nan"))
        if SOFTCAP_IN_INPUT_DTYPE:
            # Match stock Gemma4 backward: ForCausalLMLoss casts logits.float() -> input dtype before softcap bwd.
            dz = dz.to(x_raw.dtype).to(tl.float32)
            if HAS_SOFTCAP:
                dz = (dz * softcap).to(x_raw.dtype).to(tl.float32)
                dz = (dz * (1.0 - t * t)).to(x_raw.dtype).to(tl.float32)
                dz = (dz * inv_softcap).to(x_raw.dtype).to(tl.float32)
            if HAS_LOGIT_SCALE:
                dz = (dz * logit_scale).to(x_raw.dtype).to(tl.float32)
        else:
            if HAS_SOFTCAP:
                # Preserve ATen CUDA cap-multiply + reciprocal-multiply order.
                dz = ((dz * softcap) * (1.0 - t * t)) * inv_softcap
            if HAS_LOGIT_SCALE:
                dz = dz * logit_scale
        tl.store(raw_ptr + row_base + cols, dz, mask=mask)
        v0 += BLOCK_V


def _chunk_ce_eager_reference(
    raw: torch.Tensor,
    targets: torch.Tensor,
    inv_denom: torch.Tensor,
    *,
    logit_scale: float | None,
    softcap: float | None,
    softcap_in_input_dtype: bool,
    ignore_index: int,
    compute_metrics: bool,
    compute_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Exact CPU / non-CUDA reference for one chunk, returning ``(loss_sum, correct_sum, entropy_sum, d_raw)``."""
    vocab_size = raw.shape[-1]
    valid = targets != ignore_index
    if bool(valid.any()):
        if vocab_size == 0:
            raise IndexError("Target out of range for empty vocabulary (vocab_size=0).")
        valid_targets = targets[valid]
        if bool((valid_targets < 0).any() or (valid_targets >= vocab_size).any()):
            raise IndexError(f"Target index out of bounds for vocab_size={vocab_size}.")

    raw_dtype = raw.dtype
    if softcap_in_input_dtype:
        z = raw
        if logit_scale is not None:
            z = z * logit_scale
        if softcap is not None:
            t = torch.tanh(z / softcap)
            z_out = t * softcap
        else:
            t = None
            z_out = z
        z_f32 = z_out.float()
    else:
        z_f32 = raw.float()
        if logit_scale is not None:
            z_f32 = z_f32 * logit_scale
        if softcap is not None:
            t = torch.tanh(z_f32 / softcap)
            z_f32 = t * softcap
        else:
            t = None

    max_z = z_f32.amax(dim=-1, keepdim=True)
    shifted = z_f32 - max_z
    exps = torch.exp(shifted)
    sum_exp = exps.sum(dim=-1, keepdim=True)
    log_sum_exp_shifted = torch.log(sum_exp)
    safe_targets = torch.where(valid, targets, 0)
    target_z = z_f32.gather(1, safe_targets.unsqueeze(-1)).squeeze(-1)
    row_loss = torch.where(valid, (max_z.squeeze(-1) - target_z) + log_sum_exp_shifted.squeeze(-1), 0.0)
    loss_sum = row_loss.sum()

    correct_sum = entropy_sum = None
    if compute_metrics:
        preds = z_f32.argmax(dim=-1)
        correct_sum = ((preds == targets) & valid).sum()
        ez_shifted = (exps * shifted).sum(dim=-1, keepdim=True)
        row_ent = torch.where(valid, (log_sum_exp_shifted - ez_shifted / sum_exp).squeeze(-1), 0.0)
        entropy_sum = row_ent.sum()

    d_raw = None
    if compute_grad:
        probs = exps / sum_exp
        probs.scatter_add_(1, safe_targets.unsqueeze(-1), torch.where(valid, -1.0, 0.0).unsqueeze(-1))
        dz = probs * (inv_denom * valid.to(torch.float32)).unsqueeze(-1)
        if softcap_in_input_dtype:
            dz = dz.to(raw_dtype).float()
            if softcap is not None:
                assert t is not None
                t_f32 = t.float()
                dz = (dz * softcap).to(raw_dtype).float()
                dz = (dz * (1.0 - t_f32 * t_f32)).to(raw_dtype).float()
                dz = (dz / softcap).to(raw_dtype).float()
            if logit_scale is not None:
                dz = (dz * logit_scale).to(raw_dtype).float()
        else:
            if softcap is not None:
                assert t is not None
                dz = (dz * softcap) * (1.0 - t * t) / softcap
            if logit_scale is not None:
                dz = dz * logit_scale
        d_raw = dz.to(raw_dtype)

    return loss_sum, correct_sum, entropy_sum, d_raw


def _scale_saved_grad(grad: torch.Tensor | None, scale_f32: torch.Tensor, target_dtype: torch.dtype | None = None) -> torch.Tensor | None:
    """Scale a saved gradient by ``grad_loss`` without fp16 overflow under GradScaler (e.g. scale=65536)."""
    if grad is None:
        return None
    out_dtype = grad.dtype if target_dtype is None else target_dtype
    if out_dtype == torch.float16:
        src = grad.contiguous()
        out = torch.empty(src.shape, device=src.device, dtype=torch.float16)
        flat_in = src.reshape(-1)
        flat_out = out.reshape(-1)
        step = _FP16_SCALE_ROWS * max(src.shape[-1] if src.ndim >= 2 else 1, 1)
        for start in range(0, flat_in.numel(), step):
            end = min(start + step, flat_in.numel())
            flat_out[start:end].copy_(flat_in[start:end].float() * scale_f32)
        return out
    return (grad.float() * scale_f32).to(out_dtype) if grad.dtype != out_dtype else grad * scale_f32.to(out_dtype)


class _ChunkedSoftcappedLinearCE(torch.autograd.Function):
    """Forward computes loss, optional metrics, and gradients per chunk; backward scales saved grads by ``grad_loss``."""

    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_1d: torch.Tensor,
        denom_tensor: torch.Tensor,
        softcap: float | None,
        logit_scale: float | None,
        softcap_in_input_dtype: bool,
        ignore_index: int,
        return_metrics: bool,
        chunk_size: int,
        grad_enabled: bool,
    ):
        n_rows, _hidden_dim = hidden_2d.shape
        vocab_size = weight.shape[0]
        device = hidden_2d.device
        input_dtype = hidden_2d.dtype

        needs_hidden = grad_enabled and ctx.needs_input_grad[0]
        needs_weight = grad_enabled and ctx.needs_input_grad[1]
        needs_bias = grad_enabled and bias is not None and ctx.needs_input_grad[2]
        needs_any_grad = needs_hidden or needs_weight or needs_bias

        inv_denom = (1.0 / denom_tensor.to(torch.float32)).reshape(())
        grad_hidden = torch.empty_like(hidden_2d) if needs_hidden else None
        grad_weight_acc = torch.zeros(weight.shape, device=device, dtype=torch.float32) if needs_weight else None
        grad_bias_acc = torch.zeros(bias.shape, device=device, dtype=torch.float32) if needs_bias else None

        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=device, dtype=torch.int64) if return_metrics else None
        entropy_sum = torch.zeros((), device=device, dtype=torch.float32) if return_metrics else None

        use_triton = hidden_2d.is_cuda and weight.is_cuda and targets_1d.is_cuda
        has_softcap = softcap is not None
        has_logit_scale = logit_scale is not None
        softcap_val = float(softcap) if has_softcap else 1.0
        inv_softcap_val = 1.0 / softcap_val
        logit_scale_val = float(logit_scale) if has_logit_scale else 1.0

        # Resolve the linear projection dtype once (honoring active AMP autocast without mid-loop dtype mismatches).
        if torch.is_autocast_enabled(device.type) and input_dtype != torch.float64 and weight.dtype != torch.float64:
            proj_dtype = torch.get_autocast_dtype(device.type)
        else:
            proj_dtype = input_dtype

        # Pre-allocate per-chunk scalar output buffers once (at most chunk_size elements).
        max_c = min(chunk_size, n_rows)
        loss_buf = torch.empty((max_c,), device=device, dtype=torch.float32) if use_triton else None
        correct_buf = (
            torch.empty((max_c,), device=device, dtype=torch.int64) if (use_triton and return_metrics) else None
        )
        entropy_buf = (
            torch.empty((max_c,), device=device, dtype=torch.float32) if (use_triton and return_metrics) else None
        )
        dummy_i64 = (
            torch.empty((1,), device=device, dtype=torch.int64) if (use_triton and not return_metrics) else None
        )
        dummy_f32 = (
            torch.empty((1,), device=device, dtype=torch.float32) if (use_triton and not return_metrics) else None
        )

        # For fp16 projections, keep chunk d_raw unnormalized (scale 1.0) during forward and apply inv_denom in
        # backward alongside grad_loss so GradScaler's scale prevents tiny non-target fp16 gradients from underflowing.
        defer_inv_denom = proj_dtype == torch.float16
        chunk_grad_scale = torch.ones_like(inv_denom) if defer_inv_denom else inv_denom

        with torch.amp.autocast(device.type, enabled=False):
            w_proj = weight if weight.dtype == proj_dtype else weight.to(proj_dtype)
            b_proj = None if bias is None else (bias if bias.dtype == proj_dtype else bias.to(proj_dtype))
            # Split unaligned half-precision vocab projections (e.g. Inkling 2's V=200,058) into a 16-aligned main
            # slice plus tiny tail into one reused padded buffer so cuBLASLt stays on Blackwell SM100 Tensor Cores.
            use_aligned_split = (
                use_triton
                and proj_dtype in (torch.bfloat16, torch.float16)
                and vocab_size >= 64
                and vocab_size % GEMM_ALIGNMENT != 0
            )
            if use_aligned_split:
                v_main = (vocab_size // 16) * 16
                v_pad = ((vocab_size + 15) // 16) * 16
                w_main = w_proj[:v_main]
                w_tail = w_proj[v_main:]
                raw_buf = torch.empty((min(chunk_size, n_rows), v_pad), device=device, dtype=proj_dtype)
            else:
                v_main = vocab_size
                w_main = w_tail = raw_buf = None

            for start in range(0, n_rows, chunk_size):
                end = min(start + chunk_size, n_rows)
                c_rows = end - start
                h_c = hidden_2d[start:end]
                h_c_proj = h_c if h_c.dtype == proj_dtype else h_c.to(proj_dtype)
                t_c = targets_1d[start:end]
                if use_aligned_split:
                    assert raw_buf is not None and w_main is not None and w_tail is not None
                    buf = raw_buf[:c_rows]
                    if b_proj is not None:
                        torch.addmm(b_proj[:v_main], h_c_proj, w_main.t(), out=buf[:, :v_main])
                        torch.addmm(b_proj[v_main:], h_c_proj, w_tail.t(), out=buf[:, v_main:vocab_size])
                    else:
                        torch.mm(h_c_proj, w_main.t(), out=buf[:, :v_main])
                        torch.mm(h_c_proj, w_tail.t(), out=buf[:, v_main:vocab_size])
                    raw = buf[:, :vocab_size]
                else:
                    raw = F.linear(h_c_proj, w_proj, b_proj)
                    if not raw.is_contiguous():
                        raw = raw.contiguous()

                if use_triton:
                    assert loss_buf is not None
                    l_slice = loss_buf[:c_rows]
                    c_slice = correct_buf[:c_rows] if return_metrics else dummy_i64
                    e_slice = entropy_buf[:c_rows] if return_metrics else dummy_f32
                    with torch.cuda.device(device):
                        _chunk_softcap_ce_fwd_bwd_kernel[(c_rows,)](
                            raw,
                            t_c,
                            chunk_grad_scale,
                            l_slice,
                            c_slice,
                            e_slice,
                            c_rows,
                            vocab_size,
                            raw.stride(0),
                            ignore_index,
                            logit_scale_val,
                            softcap_val,
                            inv_softcap_val,
                            HAS_LOGIT_SCALE=has_logit_scale,
                            HAS_SOFTCAP=has_softcap,
                            SOFTCAP_IN_INPUT_DTYPE=softcap_in_input_dtype,
                            COMPUTE_METRICS=return_metrics,
                            COMPUTE_GRAD=needs_any_grad,
                            BLOCK_V=_BLOCK_V,
                        )
                    loss_sum = loss_sum + l_slice.sum()
                    if return_metrics:
                        assert correct_sum is not None and entropy_sum is not None
                        correct_sum = correct_sum + c_slice.sum()
                        entropy_sum = entropy_sum + e_slice.sum()
                    d_raw = raw if needs_any_grad else None
                else:
                    c_loss, c_corr, c_ent, d_raw = _chunk_ce_eager_reference(
                        raw,
                        t_c,
                        chunk_grad_scale,
                        logit_scale=logit_scale,
                        softcap=softcap,
                        softcap_in_input_dtype=softcap_in_input_dtype,
                        ignore_index=ignore_index,
                        compute_metrics=return_metrics,
                        compute_grad=needs_any_grad,
                    )
                    loss_sum = loss_sum + c_loss
                    if return_metrics:
                        assert correct_sum is not None and entropy_sum is not None
                        assert c_corr is not None and c_ent is not None
                        correct_sum = correct_sum + c_corr
                        entropy_sum = entropy_sum + c_ent

                if needs_any_grad:
                    assert d_raw is not None
                    if use_aligned_split:
                        assert w_main is not None and w_tail is not None
                        d_main = d_raw[:, :v_main]
                        d_tail = d_raw[:, v_main:vocab_size]
                        if needs_hidden:
                            assert grad_hidden is not None
                            dh_f32 = mm_fp32(d_main, w_main)
                            mm_fp32(d_tail, w_tail, out=dh_f32)
                            grad_hidden[start:end].copy_(dh_f32.to(proj_dtype))
                        if needs_weight:
                            assert grad_weight_acc is not None
                            mm_fp32(d_main.t(), h_c_proj, out=grad_weight_acc[:v_main])
                            mm_fp32(d_tail.t(), h_c_proj, out=grad_weight_acc[v_main:])
                        if needs_bias:
                            assert grad_bias_acc is not None
                            grad_bias_acc.add_(d_raw.float().sum(dim=0))
                    else:
                        if needs_hidden:
                            assert grad_hidden is not None
                            if proj_dtype == input_dtype:
                                torch.mm(d_raw, w_proj, out=grad_hidden[start:end])
                            else:
                                grad_hidden[start:end].copy_(torch.mm(d_raw, w_proj))
                        if needs_weight:
                            assert grad_weight_acc is not None
                            mm_fp32(d_raw.t(), h_c_proj, out=grad_weight_acc)
                        if needs_bias:
                            assert grad_bias_acc is not None
                            grad_bias_acc.add_(d_raw.float().sum(dim=0))

        loss = loss_sum * inv_denom
        # Under fp16 deferred normalization, keep summed dW/dB in fp32 until backward divides by denom (avoids >65504 overflow).
        grad_weight = (
            grad_weight_acc
            if (grad_weight_acc is not None and defer_inv_denom)
            else (grad_weight_acc.to(weight.dtype) if grad_weight_acc is not None else None)
        )
        grad_bias = (
            grad_bias_acc
            if (grad_bias_acc is not None and defer_inv_denom)
            else (grad_bias_acc.to(bias.dtype) if grad_bias_acc is not None else None)
        )
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(grad_hidden, grad_weight, grad_bias, inv_denom if defer_inv_denom else None)
        if return_metrics:
            ctx.mark_non_differentiable(correct_sum, entropy_sum)
            return loss, correct_sum, entropy_sum
        return loss, None, None

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_correct, _grad_entropy):
        grad_hidden, grad_weight, grad_bias, deferred_inv_denom = ctx.saved_tensors
        scale = grad_loss.reshape(()).to(torch.float32)
        if deferred_inv_denom is not None:
            scale = scale * deferred_inv_denom.reshape(()).to(torch.float32)
        gh = _scale_saved_grad(grad_hidden, scale)
        gw = _scale_saved_grad(grad_weight, scale, target_dtype=ctx.weight_dtype)
        gb = _scale_saved_grad(grad_bias, scale, target_dtype=ctx.bias_dtype)
        return gh, gw, gb, None, None, None, None, None, None, None, None, None


def chunked_softcapped_linear_ce(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    *,
    softcap: float | None = None,
    logit_scale: float | None = None,
    softcap_in_input_dtype: bool = False,
    ignore_index: int = LABEL_IGNORE_INDEX,
    denom: torch.Tensor | int | float | None = None,
    return_metrics: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    clamp_empty_denom: bool = True,
) -> ChunkedHeadCEResult:
    """Chunked linear cross-entropy with optional logit scale & softcap.

    Zero host-GPU synchronization when ``denom`` is ``None`` or a same-device tensor (a CPU tensor or Python scalar
    moves the scalar to the compute device).

    ``denom`` matches Halo's Liger / HF ``ForCausalLMLoss`` contract: when ``None``, normalizes by the count of locally
    supervised tokens (clamped to at least 1, yielding exact ``0.0`` loss and zero grad when all tokens are ignored);
    when given (e.g. ``num_items_in_batch``), divides the summed CE by ``denom``.
    """
    if softcap is not None and (not math.isfinite(softcap) or softcap <= 0):
        raise ValueError(f"softcap must be positive and finite, got {softcap!r}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size!r}.")
    if targets.is_floating_point() or targets.is_complex() or targets.dtype == torch.bool:
        raise TypeError(f"targets must be an integer tensor, got {targets.dtype}.")
    if targets.shape != hidden_states.shape[:-1]:
        raise ValueError(
            f"targets shape {tuple(targets.shape)} must match hidden_states leading dims {tuple(hidden_states.shape[:-1])}."
        )
    if weight.ndim != 2 or weight.shape[1] != hidden_states.shape[-1]:
        raise ValueError(f"weight shape {tuple(weight.shape)} must be [vocab_size, {hidden_states.shape[-1]}].")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"bias shape {tuple(bias.shape)} must match weight vocab size {weight.shape[0]}.")

    device = hidden_states.device
    hidden_dim = hidden_states.shape[-1]
    vocab_size = weight.shape[0]
    n_rows = math.prod(targets.shape)
    hidden_2d = hidden_states.reshape(n_rows, hidden_dim)
    targets_1d = targets.reshape(n_rows).to(device=device, dtype=torch.long).contiguous()

    valid_tokens = (targets_1d != ignore_index).sum()
    if denom is None:
        denom_tensor = (
            valid_tokens.clamp_min(1).to(torch.float32) if clamp_empty_denom else valid_tokens.to(torch.float32)
        )
    elif isinstance(denom, torch.Tensor):
        denom_tensor = denom.to(device=device, dtype=torch.float32).reshape(())
    else:
        denom_tensor = torch.tensor(float(denom), device=device, dtype=torch.float32)

    if vocab_size == 0 and n_rows > 0 and bool(valid_tokens.item()):
        raise IndexError("Target out of range for empty vocabulary (vocab_size=0).")

    if n_rows == 0 or vocab_size == 0:
        loss = (hidden_2d.sum() * 0.0).float()
        if weight.requires_grad:
            loss = loss + (weight.sum() * 0.0).float()
        if bias is not None and bias.requires_grad:
            loss = loss + (bias.sum() * 0.0).float()
        loss = loss * (1.0 / denom_tensor)
        if return_metrics:
            return ChunkedHeadCEResult(
                loss=loss,
                correct_tokens=torch.zeros((), device=device, dtype=torch.int64),
                entropy_sum=torch.zeros((), device=device, dtype=torch.float32),
                valid_tokens=valid_tokens,
            )
        return ChunkedHeadCEResult(loss=loss, correct_tokens=None, entropy_sum=None, valid_tokens=None)

    loss, correct_sum, entropy_sum = _ChunkedSoftcappedLinearCE.apply(
        hidden_2d,
        weight,
        bias,
        targets_1d,
        denom_tensor,
        softcap,
        logit_scale,
        softcap_in_input_dtype,
        ignore_index,
        return_metrics,
        chunk_size,
        torch.is_grad_enabled(),
    )
    return ChunkedHeadCEResult(
        loss=loss,
        correct_tokens=correct_sum,
        entropy_sum=entropy_sum,
        valid_tokens=valid_tokens if return_metrics else None,
    )


def warm_chunked_head_ce_kernel(
    *,
    device: torch.device,
    dtype: torch.dtype,
    softcap: float | None,
    logit_scale: float | None,
    softcap_in_input_dtype: bool,
) -> None:
    """Compile the Triton variants (train + eval, with metrics) on a tiny shape at load time."""
    if device.type != "cuda" or not chunked_head_ce_enabled():
        return
    with torch.cuda.device(device), torch.autocast("cuda", enabled=False), torch.inference_mode(False):
        hidden = torch.zeros((2, 8), device=device, dtype=dtype, requires_grad=True)
        weight = torch.zeros((74, 8), device=device, dtype=dtype)
        # Cover both 16-byte aligned and 8-byte shifted targets (batch-1 SFT slices labels[:, 1:]).
        targets_aligned = torch.tensor([0, LABEL_IGNORE_INDEX], device=device, dtype=torch.long)
        targets_shifted = torch.tensor([0, 0, LABEL_IGNORE_INDEX], device=device, dtype=torch.long)[1:]
        for targets in (targets_aligned, targets_shifted):
            for return_metrics in (True, False):
                for grad_on in (True, False):
                    with torch.set_grad_enabled(grad_on):
                        res = chunked_softcapped_linear_ce(
                            hidden,
                            weight,
                            None,
                            targets,
                            softcap=softcap,
                            logit_scale=logit_scale,
                            softcap_in_input_dtype=softcap_in_input_dtype,
                            return_metrics=return_metrics,
                            chunk_size=2,
                        )
                        if grad_on:
                            res.loss.backward()
                            hidden.grad = None
