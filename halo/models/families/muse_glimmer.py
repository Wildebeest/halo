"""Muse Glimmer fast CUDA paths: fused Triton RMSNorm + residual sandwich, exact-bf16 SwiGLU,
QK-Norm + Q-scale + RoPE/NoPE, sigmoid output gate, zero-z native-dropout LoRA combine, opt-in
chunked softcapped linear CE, and adaptive whole/selective-MLP gradient checkpointing."""

from __future__ import annotations

import functools
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers.activations import SiLUActivation
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.chunked_head_ce import (
    HALO_CHUNKED_CE_MARKER,
    chunked_head_ce_enabled,
    chunked_softcapped_linear_ce,
    warm_chunked_head_ce_kernel,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_norms import (
    fused_centered_rms_norm,
    fused_muse_rms_norm,
    fused_post_norm_res_add,
    fused_post_norm_res_pre_norm,
    is_plain_tensor,
    muse_glimmer_fast_enabled,
    warm_muse_norm_kernels,
)
from halo.kernels.muse_ops import (
    can_use_fused_qk_norm_rope,
    fused_muse_lora_linear,
    fused_muse_qk_norm_rope,
    fused_muse_sigmoid_gate,
    fused_muse_swiglu,
    has_no_module_hooks,
    warm_muse_ops_kernels,
)
from halo.models.gradient_checkpointing import declares_non_reentrant, patch_layer_forward
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

_UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
_UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
_UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
_UPSTREAM_ATTN_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
_UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
_UPSTREAM_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerModel.forward
_UPSTREAM_CAUSAL_LM_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward

_SILU_TYPES = (nn.SiLU, SiLUActivation)
_GC_TARGET_FRACTION = 0.90
_GC_HARD_CAP_FRACTION = 0.92
_GC_SAFETY_MULT = 1.08
_GC_FIXED_CUSHION_BYTES = 2 * (1024**3)

_patched = False
_tls = threading.local()


@dataclass
class MuseGlimmerChunkedCausalLMOutput(modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast):
    """Declared subclass so ``ModelOutput`` reconstruction (e.g. Accelerate fp16) preserves ``halo_loss_metrics``."""

    halo_loss_metrics: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


@contextmanager
def _chunked_ce_scope(active: bool):
    prev = getattr(_tls, "chunked_ce_active", False)
    _tls.chunked_ce_active = active
    try:
        yield
    finally:
        _tls.chunked_ce_active = prev


def muse_glimmer_adaptive_gc_enabled() -> bool:
    """Whether single-GPU Muse Glimmer dynamically relaxes gradient checkpointing using live CUDA memory."""
    return env_flag("HALO_MUSE_GLIMMER_ADAPTIVE_GC", True)


def _normalize_legacy_cache(cache, kwargs: dict):
    if "past_key_values" in kwargs:
        pkv = kwargs.pop("past_key_values")
        if cache is None:
            cache = pkv
    return cache


def _use_return_dict(model, kwargs: dict) -> bool:
    rd = kwargs.get("return_dict")
    if rd is not None:
        return bool(rd)
    return bool(getattr(model.config, "use_return_dict", True))


def _is_stock_centered_norm(mod: nn.Module) -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    return (
        type(mod) is cls
        and "forward" not in mod.__dict__
        and has_no_module_hooks(mod)
        and is_plain_tensor(mod.weight)
    )


def _is_stock_weightless_qk_norm(mod: nn.Module) -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    return (
        type(mod) is cls
        and not mod.with_scale
        and "forward" not in mod.__dict__
        and has_no_module_hooks(mod)
    )


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not muse_glimmer_fast_enabled() or not x.is_cuda:
        return _UPSTREAM_CENTERED_NORM_FORWARD(self, x)
    return fused_centered_rms_norm(x, self.weight, self.eps)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not muse_glimmer_fast_enabled() or not hidden_states.is_cuda:
        return _UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    weight = self.weight if self.with_scale else None
    return fused_muse_rms_norm(hidden_states, weight, self.eps)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if (
        not muse_glimmer_fast_enabled()
        or not x.is_cuda
        or type(self.act_fn) not in _SILU_TYPES
        or "forward" in self.act_fn.__dict__
        or not has_no_module_hooks(self.act_fn)
    ):
        return _UPSTREAM_MLP_FORWARD(self, x)
    gate = fused_muse_lora_linear(self.gate_proj, x)
    up = fused_muse_lora_linear(self.up_proj, x)
    hidden = fused_muse_swiglu(gate, up)
    return fused_muse_lora_linear(self.down_proj, hidden)


def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    cache = _normalize_legacy_cache(cache, kwargs)
    if not muse_glimmer_fast_enabled() or not hidden_states.is_cuda:
        return _UPSTREAM_ATTN_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_raw = fused_muse_lora_linear(self.q_proj, hidden_states).view(hidden_shape)
    k_raw = fused_muse_lora_linear(self.k_proj, hidden_states).view(hidden_shape)
    value_states = fused_muse_lora_linear(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    if _is_stock_weightless_qk_norm(self.qk_norm) and can_use_fused_qk_norm_rope(q_raw, k_raw, cos, sin):
        q_out, k_out = fused_muse_qk_norm_rope(
            q_raw,
            k_raw,
            cos,
            sin,
            eps=self.qk_norm.eps,
            qk_scale=self.qk_scale_factor,
        )
        query_states = q_out.transpose(1, 2)
        key_states = k_out.transpose(1, 2)
    else:
        query_states = self.qk_norm(q_raw.transpose(1, 2)) * self.qk_scale_factor
        key_states = self.qk_norm(k_raw.transpose(1, 2))
        if position_embeddings is not None:
            query_states, key_states = modeling_muse_glimmer.apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    gate_raw = fused_muse_lora_linear(self.gate_proj, hidden_states)
    attn_output = fused_muse_sigmoid_gate(attn_output, gate_raw)
    attn_output = fused_muse_lora_linear(self.o_proj, attn_output)
    return attn_output, attn_weights


def _run_decoder_layer_body(
    layer,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    kwargs: dict,
    *,
    checkpoint_attn_only: bool,
) -> torch.Tensor:
    residual = hidden_states

    if checkpoint_attn_only:
        ckpt_fn = layer._gradient_checkpointing_func

        def _attn_sublayer(h: torch.Tensor) -> torch.Tensor:
            normed = layer.input_layernorm(h)
            attn_out, _ = layer.self_attn(
                hidden_states=normed,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
            return attn_out

        hidden_states = ckpt_fn(_attn_sublayer, hidden_states)
    else:
        hidden_states = layer.input_layernorm(hidden_states)
        hidden_states, _ = layer.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    if _is_stock_centered_norm(layer.post_attention_layernorm) and _is_stock_centered_norm(
        layer.pre_feedforward_layernorm
    ):
        residual, hidden_states = fused_post_norm_res_pre_norm(
            residual,
            hidden_states,
            layer.post_attention_layernorm.weight,
            layer.pre_feedforward_layernorm.weight,
            layer.post_attention_layernorm.eps,
            layer.pre_feedforward_layernorm.eps,
        )
    else:
        hidden_states = layer.post_attention_layernorm(hidden_states)
        residual = residual + hidden_states
        hidden_states = layer.pre_feedforward_layernorm(residual)

    hidden_states = layer.mlp(hidden_states)

    if _is_stock_centered_norm(layer.post_feedforward_layernorm):
        hidden_states = fused_post_norm_res_add(
            residual,
            hidden_states,
            layer.post_feedforward_layernorm.weight,
            layer.post_feedforward_layernorm.eps,
        )
    else:
        hidden_states = layer.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

    return hidden_states


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    cache = _normalize_legacy_cache(cache, kwargs)
    if not muse_glimmer_fast_enabled() or not hidden_states.is_cuda:
        return _UPSTREAM_DECODER_LAYER_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    submode = getattr(self, "_halo_gc_submode", None)
    if submode is not None and self.training and torch.is_grad_enabled():
        hard_cap = getattr(self, "_halo_gc_hard_cap", 0)
        est_bytes = getattr(self, "_halo_gc_est_bytes", 0)
        if hard_cap > 0 and torch.cuda.memory_allocated(hidden_states.device) + est_bytes > hard_cap:
            ckpt_fn = self._gradient_checkpointing_func
            return ckpt_fn(
                lambda h: _run_decoder_layer_body(
                    self,
                    h,
                    position_embeddings,
                    attention_mask,
                    position_ids,
                    cache,
                    kwargs,
                    checkpoint_attn_only=False,
                ),
                hidden_states,
            )
        return _run_decoder_layer_body(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids,
            cache,
            kwargs,
            checkpoint_attn_only=(submode == "ckpt_attn_only"),
        )

    return _run_decoder_layer_body(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        position_ids,
        cache,
        kwargs,
        checkpoint_attn_only=False,
    )


def _is_plain_non_reentrant_gc(layer: nn.Module) -> bool:
    """True only for stock non-reentrant ``torch.utils.checkpoint.checkpoint`` (declines offload and StepMemoryProbe)."""
    if not getattr(layer, "gradient_checkpointing", False):
        return False
    ckpt_fn = getattr(layer, "_gradient_checkpointing_func", None)
    if ckpt_fn is None or not declares_non_reentrant(ckpt_fn):
        return False
    # Unwrap only Halo's scoped_checkpoint_func; any other wrapper (save_on_cpu offload, StepMemoryProbe._measuring)
    # is preserved untouched.
    fn = ckpt_fn
    if getattr(fn, "_ep_scoped", False) and hasattr(fn, "__wrapped__"):
        # StepMemoryProbe._measuring uses functools.wraps so it inherits _ep_scoped; decline bound methods.
        if getattr(fn, "__self__", None) is not None or ".<locals>.measuring" in getattr(fn, "__qualname__", ""):
            return False
        fn = fn.__wrapped__
    return (
        isinstance(fn, functools.partial)
        and fn.func is torch.utils.checkpoint.checkpoint
        and fn.keywords.get("use_reentrant") is False
        and fn.keywords.get("context_fn") is None
    )


def _plan_adaptive_gc_modes(
    model, inputs_embeds: torch.Tensor, *, cache=None, use_cache: bool | None = None
) -> tuple[list[str], int, list[int]] | None:
    """Compute per-layer GC modes (``'none'``, ``'ckpt_attn_only'``, or ``'full'``) from available device memory.

    Only activates on single-GPU bf16 chunked-CE training forwards with no cache and stock non-reentrant GC.
    """
    if (
        not model.training
        or not torch.is_grad_enabled()
        or not muse_glimmer_adaptive_gc_enabled()
        or not getattr(_tls, "chunked_ce_active", False)
        or cache is not None
        or use_cache
        or not inputs_embeds.is_cuda
        or not is_plain_tensor(inputs_embeds)
        or inputs_embeds.dtype != torch.bfloat16
        or get_global_world_size() != 1
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cuda")
    ):
        return None

    lm = getattr(model, "language_model", None)
    layers = getattr(lm, "layers", None)
    if not layers:
        return None
    n_layers = len(layers)
    decoder_cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if not all(type(layer) is decoder_cls and _is_plain_non_reentrant_gc(layer) for layer in layers):
        return None

    device = inputs_embeds.device
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    reserved_bytes = torch.cuda.memory_reserved(device)
    non_torch_bytes = max(0, (total_bytes - free_bytes) - reserved_bytes)
    target_cap = max(0, int(total_bytes * _GC_TARGET_FRACTION) - non_torch_bytes)
    hard_cap = max(0, int(total_bytes * _GC_HARD_CAP_FRACTION) - non_torch_bytes)

    train_p_bytes = getattr(model, "_halo_train_param_bytes", None)
    if train_p_bytes is None:
        train_p_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        model._halo_train_param_bytes = train_p_bytes

    live_alloc = torch.cuda.memory_allocated(device)
    # On the first training forward (before step-1 optimizer moments exist), reserve ~6x trainable bf16 bytes.
    opt_reserve = 0 if getattr(model, "_halo_gc_step_seen", False) else (6 * train_p_bytes)
    model._halo_gc_step_seen = True

    n_tokens = int(inputs_embeds.shape[0] * inputs_embeds.shape[1])
    text_cfg = model.config.text_config
    hidden = int(text_cfg.hidden_size)
    inter = int(text_cfg.intermediate_size)
    num_q = int(text_cfg.num_attention_heads)
    num_kv = int(text_cfg.num_key_value_heads)
    head_dim = int(getattr(text_cfg, "head_dim", hidden // num_q))
    q_dim = num_q * head_dim
    kv_dim = num_kv * head_dim

    # Base checkpointed-step overhead: N boundary inputs + chunked-head & 1-layer backward working tile.
    boundary_bytes = n_layers * n_tokens * hidden * 2
    working_bytes = int(0.48 * (n_tokens / 1024.0) * (1024**3)) + _GC_FIXED_CUSHION_BYTES
    base_est = live_alloc + opt_reserve + boundary_bytes + working_bytes
    avail = max(0, target_cap - base_est)

    attn_bytes_per_tok = 9 * hidden + 13 * q_dim + 8 * kv_dim + 4 * num_q
    mlp_bytes_per_tok = 6 * hidden + 7 * inter
    cost_attn = int(_GC_SAFETY_MULT * n_tokens * attn_bytes_per_tok)
    cost_mlp = int(_GC_SAFETY_MULT * n_tokens * mlp_bytes_per_tok)
    cost_full = cost_attn + cost_mlp

    if cost_full <= 0 or cost_mlp <= 0:
        return None

    if n_layers * cost_full <= avail:
        return ["none"] * n_layers, hard_cap, [cost_full] * n_layers

    if n_layers * cost_mlp <= avail:
        modes = ["ckpt_attn_only"] * n_layers
        est = [cost_mlp] * n_layers
        surplus = avail - n_layers * cost_mlp
        n_full = min(n_layers, surplus // max(cost_attn, 1))
        if n_full > 0:
            layer_types = getattr(text_cfg, "layer_types", ())
            priority = [i for i in range(n_layers) if i < len(layer_types) and layer_types[i] == "full_attention"]
            priority += [i for i in range(n_layers) if i not in set(priority)]
            for idx in priority[:n_full]:
                modes[idx] = "none"
                est[idx] = cost_full
        return modes, hard_cap, est

    n_mlp = min(n_layers, avail // cost_mlp)
    modes = ["full"] * n_layers
    est = [0] * n_layers
    for idx in range(n_mlp):
        modes[idx] = "ckpt_attn_only"
        est[idx] = cost_mlp
    return modes, hard_cap, est


def _model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    mm_encoder_outputs=None,
    **kwargs,
):
    cache = _normalize_legacy_cache(cache, kwargs)
    if (
        muse_glimmer_fast_enabled()
        and inputs_embeds is None
        and input_ids is not None
        and input_ids.is_cuda
        and pixel_values is None
        and pixel_values_videos is None
        and mm_encoder_outputs is None
        and _use_return_dict(self, kwargs)
    ):
        multimodal_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
        llm_input_ids = torch.where(multimodal_mask, 0, input_ids)
        inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        gc_plan = _plan_adaptive_gc_modes(self, inputs_embeds, cache=cache, use_cache=use_cache)
        if gc_plan is not None:
            modes, hard_cap, est_list = gc_plan
            layers = self.language_model.layers
            try:
                for layer, mode, est in zip(layers, modes, est_list, strict=True):
                    if mode == "full":
                        layer.gradient_checkpointing = True
                        layer._halo_gc_submode = None
                    else:
                        layer.gradient_checkpointing = False
                        layer._halo_gc_submode = mode
                        layer._halo_gc_hard_cap = hard_cap
                        layer._halo_gc_est_bytes = est
                outputs = self.language_model(
                    input_ids=None,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **kwargs,
                )
            finally:
                for layer in layers:
                    layer.gradient_checkpointing = True
                    layer._halo_gc_submode = None
                    layer._halo_gc_hard_cap = 0
                    layer._halo_gc_est_bytes = 0
        else:
            outputs = self.language_model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        return modeling_muse_glimmer.MuseGlimmerModelOutputWithPast(
            **outputs, image_outputs=None, video_outputs=None
        )
    return _UPSTREAM_MODEL_FORWARD(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )


def _has_stock_loss_and_head(model, logits_to_keep, kwargs: dict) -> bool:
    if not chunked_head_ce_enabled() or torch.compiler.is_compiling():
        return False
    if type(logits_to_keep) is not int or logits_to_keep != 0:
        return False
    if "shift_labels" in kwargs or kwargs.get("ignore_index", LABEL_IGNORE_INDEX) != LABEL_IGNORE_INDEX:
        return False
    if (
        "loss_function" in model.__dict__
        or type(model).loss_function is not modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.loss_function
    ):
        return False
    head = model.lm_head
    return (
        type(head) is nn.Linear
        and "forward" not in head.__dict__
        and has_no_module_hooks(head)
        and is_plain_tensor(head.weight)
        and (head.bias is None or is_plain_tensor(head.bias))
    )


def _can_use_chunked_head_ce(model, hidden_states: torch.Tensor, labels: torch.Tensor, logits_to_keep, kwargs: dict) -> bool:
    if not _has_stock_loss_and_head(model, logits_to_keep, kwargs):
        return False
    head = model.lm_head
    return (
        hidden_states.is_cuda
        and is_plain_tensor(hidden_states)
        and hidden_states.device == head.weight.device
        and hidden_states.ndim == 3
        and labels.ndim == 2
        and hidden_states.shape[:2] == labels.shape
        and hidden_states.shape[1] >= 2
    )


def _causal_lm_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs=None,
    skip_logits: bool = False,
    return_token_accuracy: bool = False,
    **kwargs,
):
    cache = _normalize_legacy_cache(cache, kwargs)
    if (
        not skip_logits
        or labels is None
        or not _use_return_dict(self, kwargs)
        or kwargs.get("output_logits", False)
        or not _has_stock_loss_and_head(self, logits_to_keep, kwargs)
    ):
        return _UPSTREAM_CAUSAL_LM_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    chunked_eligible_head = (
        labels.ndim == 2
        and labels.shape[1] >= 2
        and self.lm_head.weight.is_cuda
    )
    with _chunked_ce_scope(chunked_eligible_head):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
    hidden_states = outputs.last_hidden_state

    if _can_use_chunked_head_ce(self, hidden_states, labels, logits_to_keep, kwargs):
        text_cfg = self.config.text_config
        shift_hidden = hidden_states[:, :-1, :]
        shift_labels = labels[:, 1:]
        res = chunked_softcapped_linear_ce(
            shift_hidden,
            self.lm_head.weight,
            self.lm_head.bias,
            shift_labels,
            softcap=text_cfg.final_logit_softcapping,
            logit_scale=text_cfg.output_multiplier,
            softcap_in_input_dtype=True,
            denom=num_items_in_batch,
            return_metrics=return_token_accuracy,
            clamp_empty_denom=(num_items_in_batch is not None),
        )
        return MuseGlimmerChunkedCausalLMOutput(
            loss=res.loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            halo_loss_metrics=(
                (res.correct_tokens, res.entropy_sum, res.valid_tokens) if return_token_accuracy else None
            ),
        )

    hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
    logits = self.lm_head(hidden_states)
    logits = logits * self.config.text_config.output_multiplier
    logits = logits / self.config.text_config.final_logit_softcapping
    logits = torch.tanh(logits)
    logits = logits * self.config.text_config.final_logit_softcapping
    loss_kwargs = dict(kwargs)
    if num_items_in_batch is not None:
        loss_kwargs["num_items_in_batch"] = num_items_in_batch
    loss = self.loss_function(logits, labels, self.config.text_config.vocab_size, **loss_kwargs)
    return modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )


setattr(_causal_lm_forward, HALO_CHUNKED_CE_MARKER, True)


def _warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile all Muse Glimmer Triton kernels at load time on the model's exact dims without advancing RNG."""
    base = base_transformers_model(model)
    if not isinstance(base, modeling_muse_glimmer.MuseGlimmerPreTrainedModel):
        return
    try:
        param = next(base.parameters())
    except StopIteration:
        return
    device = param.device
    if device.type != "cuda":
        return
    dtype = param.dtype
    text_cfg = text_config(base.config)
    hidden_size = int(text_cfg.hidden_size)
    num_q_heads = int(text_cfg.num_attention_heads)
    num_kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(getattr(text_cfg, "head_dim", hidden_size // num_q_heads))

    # Warm BOTH frozen (LoRA) and trainable (full FT) norm backward kernels because warm-up runs before PEFT freezing.
    warm_muse_norm_kernels(
        device=device,
        hidden_size=hidden_size,
        head_dim=head_dim,
        dtype=dtype,
        weight_requires_grad=None,
    )
    warm_muse_ops_kernels(
        device=device,
        head_dim=head_dim,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        dtype=dtype,
    )
    if hasattr(base, "lm_head"):
        warm_chunked_head_ce_kernel(
            device=device,
            dtype=dtype,
            softcap=text_cfg.final_logit_softcapping,
            logit_scale=text_cfg.output_multiplier,
            softcap_in_input_dtype=True,
        )


def apply_muse_glimmer_patches() -> None:
    """Idempotently install Muse Glimmer's fused Triton forward paths and register load-time warm-ups."""
    global _patched
    if _patched:
        return
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, _centered_rms_norm_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerRMSNorm, _rms_norm_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextMLP, _mlp_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextAttention, _attention_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextDecoderLayer, _decoder_layer_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerModel, _model_forward)
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerForConditionalGeneration, _causal_lm_forward)
    register_kernel_warmup(_warm_muse_glimmer_kernels)
    _patched = True
