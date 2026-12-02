"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.attention_residual import (
    MAX_FUSED_QUERIES,
    attn_residual_kernel_enabled,
    fused_attention_residual,
    warm_attention_residual_kernels,
)
from halo.kernels.inkling2_attention import (
    SUPPORTED_FUSED_HEAD_DIMS,
    ReversedCompactBias,
    inkling2_fused_attn_enabled,
    warm_inkling2_attention_kernels,
)
from halo.kernels.l2_clip import (
    fused_l2_clip,
    fused_sigmoid_mul,
    fused_unweighted_rms_norm,
    l2_clip_kernel_enabled,
    warm_l2_clip_kernels,
)
from halo.kernels.message_gate import (
    can_use_fused_message_gate,
    fused_message_gate_blend,
    fused_message_gate_norm_cat,
    message_gate_kernel_enabled,
    warm_message_gate_kernels,
)
from halo.kernels.short_conv import (
    can_use_fused_short_conv as _can_launch_short_conv_kernel,
)
from halo.kernels.short_conv import (
    fused_dynamic_short_conv,
    fused_static_short_conv,
    short_conv_kernel_enabled,
    warm_short_conv_kernels,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_batched_flex_enabled,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


_UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARDS = {
    inkling2_modeling.Inkling2UnweightedRMSNorm: inkling2_modeling.Inkling2UnweightedRMSNorm.forward,
    inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm: inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm.forward,
}
_UPSTREAM_L2_CLIP_FORWARDS = {
    inkling2_modeling.Inkling2L2Clip: inkling2_modeling.Inkling2L2Clip.forward,
    inkling2_loop_modeling.Inkling2LoopL2Clip: inkling2_loop_modeling.Inkling2LoopL2Clip.forward,
}
_UPSTREAM_LOG_SCALE_FORWARDS = {
    inkling2_modeling.Inkling2LogScale: inkling2_modeling.Inkling2LogScale.forward,
    inkling2_loop_modeling.Inkling2LoopLogScale: inkling2_loop_modeling.Inkling2LoopLogScale.forward,
}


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


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused Triton unweighted RMSNorm on CUDA; exact upstream FP32 fallback elsewhere."""
    return fused_unweighted_rms_norm(hidden_states, eps=self.eps)


def _l2_clip_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused Triton ``Inkling2[Loop]L2Clip`` on CUDA; exact upstream fallback elsewhere."""
    return fused_l2_clip(hidden_states, threshold=self.threshold)


def _scaled_l2_clip_forward(
    self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Fused Triton ``Inkling2[Loop]ScaledL2Clip`` on CUDA; exact upstream fallback elsewhere."""
    return fused_l2_clip(hidden_states, threshold=self.threshold, scale=self.scale)


def _is_stock_l2_clip(mod: nn.Module) -> bool:
    cls = type(mod)
    expected = _UPSTREAM_L2_CLIP_FORWARDS.get(cls)
    return (
        expected is not None
        and cls.forward in (expected, _l2_clip_forward)
        and "forward" not in mod.__dict__
        and not mod._parameters
        and not mod._buffers
        and _has_no_module_hooks(mod)
    )


def _is_stock_log_scale(mod: nn.Module) -> bool:
    cls = type(mod)
    expected = _UPSTREAM_LOG_SCALE_FORWARDS.get(cls)
    return (
        expected is not None
        and cls.forward is expected
        and "forward" not in mod.__dict__
        and not mod._parameters
        and not mod._buffers
        and _has_no_module_hooks(mod)
    )


def _log_scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Fused Triton ``Inkling2[Loop]LogScaledL2Clip`` preserving the intermediate input-dtype cast."""
    if position_ids is not None and _is_stock_l2_clip(self.l2_clip) and _is_stock_log_scale(self.log_scale):
        return fused_l2_clip(
            hidden_states,
            threshold=self.l2_clip.threshold,
            scale=self.scale,
            position_ids=position_ids,
            log_scaling_alpha=self.log_scale.log_scaling_alpha,
            log_scaling_n_floor=self.log_scale.log_scaling_n_floor,
        )
    input_dtype = hidden_states.dtype
    hidden_states = self.l2_clip(hidden_states.float() * self.scale.float()).to(input_dtype)
    return self.log_scale(hidden_states, position_ids)


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused ``sigmoid(gate_proj(hidden_states)) * attn_output`` around unchanged ``gate_proj`` and ``linear`` calls."""
    gate_raw = self.gate_proj(hidden_states)
    attn_output = fused_sigmoid_mul(attn_output, gate_raw)
    return self.linear(attn_output)


def _is_stock_unweighted_rms_norm(norm: nn.Module) -> bool:
    """True only for an unmodified stock Inkling 2 unweighted RMSNorm with no class/instance override or hooks."""
    cls = type(norm)
    expected_forward = _UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARDS.get(cls)
    return (
        expected_forward is not None
        and cls.forward in (expected_forward, _unweighted_rms_norm_forward)
        and "forward" not in norm.__dict__
        and not norm._parameters
        and not norm._buffers
        and _has_no_module_hooks(norm)
    )


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    t = type(tensor)
    if t is torch.Tensor:
        return True
    return t is nn.Parameter and type(tensor.data) is torch.Tensor


def _can_use_fused_attention_residual(
    norm: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
) -> bool:
    if (
        not attn_residual_kernel_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
        or not block_states.is_cuda
        or partial_block_states.device != block_states.device
        or queries.device != block_states.device
        or not (
            _is_plain_tensor(block_states) and _is_plain_tensor(partial_block_states) and _is_plain_tensor(queries)
        )
        or not _is_stock_unweighted_rms_norm(norm)
    ):
        return False
    hidden_size = partial_block_states.shape[-1]
    if hidden_size <= 0 or queries.numel() % hidden_size != 0:
        return False
    num_queries = queries.numel() // hidden_size
    return 1 <= num_queries <= MAX_FUSED_QUERIES


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states. On CUDA runs the streaming Triton kernel (reading native
    ``block_states`` and ``partial_block_states`` directly without materializing a 4D FP32 stack); elsewhere runs
    two plain matmuls and a softmax over the blocks."""
    if _can_use_fused_attention_residual(self.norm, block_states, partial_block_states, self.query):
        return fused_attention_residual(block_states, partial_block_states, self.query, eps=self.norm.eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA runs streaming Triton kernels around the
    three unchanged projection modules (preserving PEFT/FSDP2 hooks); elsewhere runs the eager FP32 path."""
    down_w = getattr(self.down_proj, "weight", None)
    forget_w = getattr(self.forget_gate_proj, "weight", None)
    msg_w = getattr(self.message_gate_proj, "weight", None)
    if (
        isinstance(down_w, torch.Tensor)
        and isinstance(forget_w, torch.Tensor)
        and isinstance(msg_w, torch.Tensor)
        and _is_stock_unweighted_rms_norm(self.norm)
        and can_use_fused_message_gate(hidden_states, message, down_w.dtype)
    ):
        # Preserve shared FP32 autograd nodes when state inputs are lower precision (no-op when already FP32 on Mini).
        if hidden_states.dtype != torch.float32:
            hidden_states = hidden_states.float()
        if message.dtype != torch.float32:
            message = message.float()
        gate_in = fused_message_gate_norm_cat(hidden_states, message, eps=self.norm.eps, out_dtype=down_w.dtype)
        gate_hidden = self.down_proj(gate_in)
        if forget_w.dtype == msg_w.dtype:
            proj_in = gate_hidden if gate_hidden.dtype == forget_w.dtype else gate_hidden.to(forget_w.dtype)
            forget_raw = self.forget_gate_proj(proj_in)
            message_raw = self.message_gate_proj(proj_in)
        else:
            forget_in = gate_hidden if gate_hidden.dtype == forget_w.dtype else gate_hidden.to(forget_w.dtype)
            message_in = gate_hidden if gate_hidden.dtype == msg_w.dtype else gate_hidden.to(msg_w.dtype)
            forget_raw = self.forget_gate_proj(forget_in)
            message_raw = self.message_gate_proj(message_in)
        return fused_message_gate_blend(forget_raw, message_raw, hidden_states, message)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


# Per-forward cache stack for ``Inkling2LoopMessageAttentionResidual``: in each looped pass all looped layers attend
# over the exact same ``(block_states, partial_block_states)``, so the normalized fp32 stack is built once per pass
# and released as soon as ``Inkling2LoopTextModel.forward`` returns.
_message_norm_local = threading.local()
_MESSAGE_MEMO_WRAPPED_ATTR = "_halo_message_memo_wrapped"


def _message_norm_stack() -> list[dict[int, tuple]]:
    stack = getattr(_message_norm_local, "stack", None)
    if stack is None:
        stack = _message_norm_local.stack = []
    return stack


def _is_reusable_message_norm(norm: nn.Module) -> bool:
    """True only for an unmodified stock ``Inkling2LoopUnweightedRMSNorm`` with no class/instance override or hooks."""
    return type(norm) is inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm and _is_stock_unweighted_rms_norm(norm)


def _message_residual_memo_scope(upstream):
    """Scope the per-pass normalized-state cache to one ``Inkling2LoopTextModel.forward`` call."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if torch.compiler.is_compiling():
            return upstream(self, *args, **kwargs)
        stack = _message_norm_stack()
        memo: dict[int, tuple] = {}
        stack.append(memo)
        try:
            return upstream(self, *args, **kwargs)
        finally:
            memo.clear()
            stack.pop()

    setattr(forward, _MESSAGE_MEMO_WRAPPED_ATTR, True)
    return forward


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. On CUDA runs the streaming Triton kernel with
    zero 4D FP32 materialization; on CPU/fallback reuses the normalized FP32 stack once per looped pass."""
    layer_queries = self.query[loop_layer_idx]
    if _can_use_fused_attention_residual(self.norm, block_states, partial_block_states, layer_queries):
        return fused_attention_residual(block_states, partial_block_states, layer_queries, eps=self.norm.eps)
    memo = None
    if (
        not torch.compiler.is_compiling()
        and not block_states.is_inference()
        and not partial_block_states.is_inference()
        and _is_reusable_message_norm(self.norm)
    ):
        stack = _message_norm_stack()
        memo = stack[-1] if stack else None
    stacked_states: torch.Tensor | None = None
    if memo is not None:
        entry = memo.get(id(self))
        grad_on = torch.is_grad_enabled()
        eps = getattr(self.norm, "eps", None)
        if (
            entry is not None
            and entry[0] is block_states
            and entry[1] is partial_block_states
            and entry[2] == block_states._version
            and entry[3] == partial_block_states._version
            and entry[4] is grad_on
            and entry[5] is self.norm
            and entry[6] == eps
        ):
            stacked_states = entry[7]
    if stacked_states is None:
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        stacked_states = self.norm(stacked_states)
        if memo is not None:
            memo[id(self)] = (
                block_states,
                partial_block_states,
                block_states._version,
                partial_block_states._version,
                torch.is_grad_enabled(),
                self.norm,
                getattr(self.norm, "eps", None),
                stacked_states,
            )
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        if (
            getattr(self, "_halo_emit_reversed_compact", False)
            and relative_states.is_cuda
            and relative_states.dtype == torch.bfloat16
            and self.proj.dtype == relative_states.dtype
            and self.proj.device == relative_states.device
            and _is_plain_tensor(relative_states)
            and _is_plain_tensor(self.proj)
            and not torch.compiler.is_compiling()
            and not (torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled())
            and (relative_states.shape[0] == 1 or inkling2_batched_flex_enabled())
        ):
            return ReversedCompactBias(relative_states.transpose(1, 2).contiguous() @ self.proj.flip(-1))
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        emit_compact = attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        rpb = attention.relative_position_bias
        rpb.emits_compact_logits = emit_compact
        uncached = kwargs.get("cache") is None
        rpb._halo_emit_reversed_compact = (
            emit_compact
            and uncached
            and inkling2_fused_attn_enabled()
            and not torch.compiler.is_compiling()
            and not (torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled())
            and attention.head_dim in SUPPORTED_FUSED_HEAD_DIMS
            and attention.num_heads % attention.num_key_value_heads == 0
            and not (attention.training and attention.attention_dropout)
            and _has_no_module_hooks(rpb)
        )
        positions = kwargs.get("position_ids") if uncached else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            rpb._halo_emit_reversed_compact = False
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _is_stock_depthwise_conv1d(conv1d: nn.Module, hidden_size: int, kernel_size: int) -> bool:
    """True only for an unmodified bias-free depthwise ``nn.Conv1d`` with no hooks or custom forward."""
    nn_mod = torch.nn.modules.module
    return (
        type(conv1d) is nn.Conv1d
        and type(conv1d).forward is nn.Conv1d.forward
        and "forward" not in conv1d.__dict__
        and conv1d.bias is None
        and conv1d.groups == hidden_size
        and conv1d.stride == (1,)
        and conv1d.dilation == (1,)
        and conv1d.weight.shape == (hidden_size, 1, kernel_size)
        and not conv1d._forward_hooks
        and not conv1d._forward_pre_hooks
        and not conv1d._backward_hooks
        and not conv1d._backward_pre_hooks
        and not nn_mod._global_forward_hooks
        and not nn_mod._global_forward_pre_hooks
        and not nn_mod._global_backward_hooks
        and not nn_mod._global_backward_pre_hooks
    )


def _short_convolution_forward(upstream):
    """On CUDA (without KV cache), runs the fused streaming Triton short convolution directly in ``[B, S, H]`` with
    zero FP32 transposes while honoring ``conv_mask``, packed ``document_positions``, and ``seq_idx``. Elsewhere keeps
    the upstream / packed-row fallback."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and hidden_states.dim() == 3:
            hidden_size = hidden_states.shape[-1]
            doc_positions = self.document_positions if taps else None
            seq_idx = kwargs.get("seq_idx")
            if _is_stock_depthwise_conv1d(self.conv1d, hidden_size, self.conv_kernel_size):
                weight_hk = self.conv1d.weight.squeeze(1)
                if _can_launch_short_conv_kernel(
                    hidden_states,
                    weight_hk,
                    None,
                    conv_mask,
                    doc_positions,
                    seq_idx,
                    self.conv_kernel_size,
                    weight_reversed=True,
                ):
                    return fused_static_short_conv(
                        hidden_states,
                        weight_hk,
                        conv_mask=conv_mask,
                        document_positions=doc_positions,
                        seq_idx=seq_idx,
                        _validated=True,
                    )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA (without KV cache), runs the fused streaming Triton dynamic short convolution without materializing the
    5D FP32 ``[B, S, num_heads, head_dim, K]`` window/weight tensors, honoring ``conv_mask``, packed documents, and
    ``seq_idx``. Elsewhere keeps the upstream / packed-row fallback."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and hidden_states.dim() == 3:
            batch_size, seq_len, hidden_size = hidden_states.shape
            doc_positions = self.document_positions if taps else None
            seq_idx = kwargs.get("seq_idx")
            if (
                self.num_heads > 0
                and hidden_size % self.num_heads == 0
                and _can_launch_short_conv_kernel(
                    hidden_states,
                    self.static_weight,
                    None,
                    conv_mask,
                    doc_positions,
                    seq_idx,
                    self.conv_kernel_size,
                )
            ):
                dyn_weights = self.weight_proj(dynamic_input).reshape(
                    batch_size, seq_len, self.num_heads, self.conv_kernel_size
                )
                return fused_dynamic_short_conv(
                    hidden_states,
                    self.static_weight,
                    dyn_weights,
                    conv_mask=conv_mask,
                    document_positions=doc_positions,
                    seq_idx=seq_idx,
                    _base_validated=True,
                )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        cls("UnweightedRMSNorm").forward, ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(cls("L2Clip").forward, ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        cls("ScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("LogScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward)
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward)
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward)
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_projection_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


_RESIDUAL_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)


def _warm_inkling2_attention_residual(model: nn.Module) -> None:
    """Compile the attention-residual Triton kernels at load time for each query count present on ``model``."""
    if not attn_residual_kernel_enabled() or not torch.cuda.is_available():
        return
    device: torch.device | None = None
    query_counts: set[int] = set()
    for module in model.modules():
        if not isinstance(module, _RESIDUAL_CLASSES):
            continue
        q = getattr(module, "query", None)
        if not isinstance(q, torch.Tensor):
            continue
        if q.is_cuda:
            device = q.device
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual):
            query_counts.add(int(q.shape[1]))
        else:
            query_counts.add(1 if q.ndim == 1 else int(q.shape[0]))
    if not query_counts:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    warm_attention_residual_kernels(device=device, query_counts=tuple(sorted(query_counts)))


_STATIC_SHORT_CONV_CLASSES = (
    inkling2_modeling.Inkling2ShortConvolution,
    inkling2_loop_modeling.Inkling2LoopShortConvolution,
)
_DYNAMIC_SHORT_CONV_CLASSES = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)


def _warm_inkling2_short_conv(model: nn.Module) -> None:
    """Compile the short-convolution Triton kernels at load time for each signature present on ``model``, grouped by
    device and covering both the model's activation dtype and each layer's weight dtype."""
    if not short_conv_kernel_enabled() or not torch.cuda.is_available():
        return
    act_dtypes: set[torch.dtype] = set()
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.Linear)):
            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
                act_dtypes.add(weight.dtype)
                if len(act_dtypes) >= 2:
                    break
    by_device: dict[torch.device, list[tuple[bool, int, int, int, torch.dtype, torch.dtype, torch.dtype, bool]]] = {}
    default_device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for module in model.modules():
        if isinstance(module, _STATIC_SHORT_CONV_CLASSES):
            w = module.conv1d.weight
            dev = w.device if w.is_cuda else default_device
            for x_dtype in act_dtypes | {w.dtype}:
                by_device.setdefault(dev, []).append(
                    (
                        False,
                        int(module.conv_kernel_size),
                        int(w.shape[0]),
                        1,
                        x_dtype,
                        w.dtype,
                        x_dtype,
                        bool(w.requires_grad),
                    )
                )
        elif isinstance(module, _DYNAMIC_SHORT_CONV_CLASSES):
            w = module.static_weight
            dev = w.device if w.is_cuda else default_device
            proj_w = getattr(module.weight_proj, "weight", None)
            dyn_dtype = proj_w.dtype if isinstance(proj_w, torch.Tensor) else w.dtype
            for x_dtype in act_dtypes | {dyn_dtype}:
                by_device.setdefault(dev, []).append(
                    (
                        True,
                        int(module.conv_kernel_size),
                        int(w.shape[1]),
                        int(module.num_heads),
                        x_dtype,
                        w.dtype,
                        dyn_dtype,
                        bool(w.requires_grad),
                    )
                )
    for dev, specs in by_device.items():
        warm_short_conv_kernels(specs, device=dev)


def _warm_inkling2_message_gate(model: nn.Module) -> None:
    """Compile the message-gate Triton kernels at load time for each device and projection dtype on ``model``."""
    if not message_gate_kernel_enabled() or not torch.cuda.is_available():
        return
    default_device = torch.device(f"cuda:{torch.cuda.current_device()}")
    by_device: dict[torch.device, set[torch.dtype]] = {}
    for module in model.modules():
        if not isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            continue
        for proj in (module.down_proj, module.forget_gate_proj, module.message_gate_proj):
            w = getattr(proj, "weight", None)
            if isinstance(w, torch.Tensor) and w.dtype in (torch.bfloat16, torch.float16, torch.float32):
                dev = w.device if w.is_cuda else default_device
                by_device.setdefault(dev, set()).add(w.dtype)
    for dev, proj_dtypes in by_device.items():
        warm_message_gate_kernels(device=dev, proj_dtypes=tuple(sorted(proj_dtypes, key=str)))


_CLIP_NORM_CLASSES = (
    inkling2_modeling.Inkling2UnweightedRMSNorm,
    inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,
    inkling2_modeling.Inkling2L2Clip,
    inkling2_loop_modeling.Inkling2LoopL2Clip,
    inkling2_modeling.Inkling2ScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
    inkling2_modeling.Inkling2GatedOutputProjection,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
)


def _warm_inkling2_l2_clip(model: nn.Module) -> None:
    """Compile the L2Clip, UnweightedRMSNorm, and GatedOutputProjection Triton kernels at load time."""
    if not l2_clip_kernel_enabled() or not torch.cuda.is_available():
        return
    default_device = torch.device(f"cuda:{torch.cuda.current_device()}")
    has_clip = False
    has_fp32_norm_site = False
    act_dtypes: set[torch.dtype] = set()
    scale_dtypes: set[torch.dtype] = set()
    fast_dims: set[int] = {16, 128}
    devices: set[torch.device] = set()
    cfg = getattr(model, "config", None)
    for attr in ("head_dim", "hidden_size"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            fast_dims.add(val)
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.Linear)):
            w = getattr(module, "weight", None)
            if isinstance(w, torch.Tensor) and w.dtype in (torch.bfloat16, torch.float16, torch.float32):
                act_dtypes.add(w.dtype)
                if w.is_cuda:
                    devices.add(w.device)
        elif isinstance(module, (*_RESIDUAL_CLASSES, inkling2_loop_modeling.Inkling2LoopMessageGate)):
            has_fp32_norm_site = True
        elif isinstance(module, _CLIP_NORM_CLASSES):
            has_clip = True
            sc = getattr(module, "scale", None)
            if isinstance(sc, torch.Tensor) and sc.dtype in (torch.bfloat16, torch.float16, torch.float32):
                scale_dtypes.add(sc.dtype)
                if sc.ndim >= 1:
                    fast_dims.add(int(sc.shape[-1]))
                if sc.is_cuda:
                    devices.add(sc.device)
    if not has_clip:
        return
    if not devices:
        devices.add(default_device)
    if not act_dtypes:
        act_dtypes.add(torch.bfloat16)
    if not scale_dtypes:
        scale_dtypes.update(act_dtypes)
    norm_dtypes = tuple(sorted(act_dtypes | ({torch.float32} if has_fp32_norm_site else set()), key=str))
    for dev in devices:
        warm_l2_clip_kernels(
            device=dev,
            dtypes=tuple(sorted(act_dtypes, key=str)),
            scale_dtypes=tuple(sorted(scale_dtypes, key=str)),
            fast_dims=tuple(sorted(fast_dims)),
            norm_dtypes=norm_dtypes,
        )


def _warm_inkling2_attention(model: nn.Module) -> None:
    """Compile Inkling 2's fused Triton attention kernels at load time for each active CUDA device."""
    if not inkling2_fused_attn_enabled() or not torch.cuda.is_available():
        return
    default_device = torch.device(f"cuda:{torch.cuda.current_device()}")
    devices: set[torch.device] = set()
    for module in model.modules():
        if (
            isinstance(
                module,
                (
                    inkling2_modeling.Inkling2SlidingAttention,
                    inkling2_modeling.Inkling2FullAttention,
                    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
                    inkling2_loop_modeling.Inkling2LoopFullAttention,
                ),
            )
            and getattr(module.config, "_attn_implementation", None) == INKLING2_RELATIVE_FLEX
            and module.head_dim in SUPPORTED_FUSED_HEAD_DIMS
        ):
            w = getattr(module.q_proj.linear, "weight", None)
            dev = w.device if isinstance(w, torch.Tensor) and w.is_cuda else default_device
            devices.add(dev)
    for dev in sorted(devices, key=str):
        # Always warm BF16 (including FSDP2 FP32-master + BF16-compute runs).
        warm_inkling2_attention_kernels(model, dtype=torch.bfloat16, device=dev)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    register_kernel_warmup(_warm_inkling2_attention_residual)
    register_kernel_warmup(_warm_inkling2_short_conv)
    register_kernel_warmup(_warm_inkling2_message_gate)
    register_kernel_warmup(_warm_inkling2_l2_clip)
    register_kernel_warmup(_warm_inkling2_attention)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    loop_text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    if not getattr(loop_text_model.forward, _MESSAGE_MEMO_WRAPPED_ATTR, False):
        patch_layer_forward(loop_text_model, _message_residual_memo_scope(loop_text_model.forward))
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
