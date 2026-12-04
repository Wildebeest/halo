"""Muse Glimmer fast CUDA paths: fused Triton RMSNorm + residual sandwich, exact-bf16 SwiGLU,
QK-Norm + Q-scale + RoPE/NoPE, sigmoid output gate, frozen-base LoRA addmm combine, and opt-in
chunked softcapped linear cross-entropy with load-time kernel warm-up."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.chunked_head_ce import (
    HALO_CHUNKED_CE_MARKER,
    chunked_head_ce_enabled,
    chunked_softcapped_linear_ce,
    warm_chunked_head_ce_kernel,
)
from halo.kernels.muse_norms import (
    _is_plain_tensor,
    fused_centered_rms_norm,
    fused_muse_rms_norm,
    fused_post_norm_res_add,
    fused_post_norm_res_pre_norm,
    muse_glimmer_fast_enabled,
    warm_muse_norm_kernels,
)
from halo.kernels.muse_ops import (
    _has_no_module_hooks,
    can_use_fused_qk_norm_rope,
    fused_muse_lora_linear,
    fused_muse_qk_norm_rope,
    fused_muse_sigmoid_gate,
    fused_muse_swiglu,
    warm_muse_ops_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup

logger = logging.getLogger(__name__)

_UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
_UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
_UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
_UPSTREAM_ATTN_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
_UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
_UPSTREAM_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerModel.forward
_UPSTREAM_CAUSAL_LM_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward

_patched = False


def _is_stock_centered_norm(mod: nn.Module) -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    return (
        type(mod) is cls
        and "forward" not in mod.__dict__
        and _has_no_module_hooks(mod)
        and _is_plain_tensor(mod.weight)
    )


def _is_stock_weightless_qk_norm(mod: nn.Module) -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    return (
        type(mod) is cls
        and not mod.with_scale
        and "forward" not in mod.__dict__
        and _has_no_module_hooks(mod)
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
        or type(self.act_fn) is not nn.SiLU
        or not _has_no_module_hooks(self.act_fn)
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
    if "past_key_values" in kwargs or not muse_glimmer_fast_enabled() or not hidden_states.is_cuda:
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

    cos, sin = (position_embeddings if position_embeddings is not None else (None, None))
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


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if "past_key_values" in kwargs or not muse_glimmer_fast_enabled() or not hidden_states.is_cuda:
        return _UPSTREAM_DECODER_LAYER_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )

    if _is_stock_centered_norm(self.post_attention_layernorm) and _is_stock_centered_norm(
        self.pre_feedforward_layernorm
    ):
        residual, hidden_states = fused_post_norm_res_pre_norm(
            residual,
            hidden_states,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.eps,
        )
    else:
        hidden_states = self.post_attention_layernorm(hidden_states)
        residual = residual + hidden_states
        hidden_states = self.pre_feedforward_layernorm(residual)

    hidden_states = self.mlp(hidden_states)

    if _is_stock_centered_norm(self.post_feedforward_layernorm):
        hidden_states = fused_post_norm_res_add(
            residual,
            hidden_states,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )
    else:
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

    return hidden_states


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
    # Pure-text CUDA fast path: avoid cloning input_ids + masked index_put_ by using torch.where.
    if (
        muse_glimmer_fast_enabled()
        and inputs_embeds is None
        and input_ids is not None
        and input_ids.is_cuda
        and pixel_values is None
        and pixel_values_videos is None
        and mm_encoder_outputs is None
        and "past_key_values" not in kwargs
        and kwargs.get("return_dict", True) is not False
    ):
        multimodal_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
        llm_input_ids = torch.where(multimodal_mask, 0, input_ids)
        inputs_embeds = self.get_input_embeddings()(llm_input_ids)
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


def _can_use_chunked_head_ce(model, hidden_states: torch.Tensor, labels: torch.Tensor, logits_to_keep) -> bool:
    if not chunked_head_ce_enabled() or torch.compiler.is_compiling():
        return False
    if type(logits_to_keep) is not int or logits_to_keep != 0:
        return False
    head = model.lm_head
    if (
        type(head) is not nn.Linear
        or not _has_no_module_hooks(head)
        or not _is_plain_tensor(head.weight)
        or (head.bias is not None and not _is_plain_tensor(head.bias))
    ):
        return False
    return (
        hidden_states.is_cuda
        and _is_plain_tensor(hidden_states)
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
    if (
        not skip_logits
        or labels is None
        or not chunked_head_ce_enabled()
        or kwargs.get("return_dict", True) is False
        or kwargs.get("output_logits", False)
        or "past_key_values" in kwargs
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

    if _can_use_chunked_head_ce(self, hidden_states, labels, logits_to_keep):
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
        )
        out = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
            loss=res.loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        if return_token_accuracy:
            out.halo_loss_metrics = (res.correct_tokens, res.entropy_sum, res.valid_tokens)
        return out

    # Fallback without re-running the backbone if the head or hidden states are ineligible.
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
    """Compile all Muse Glimmer Triton kernels at load time on the model's device/dtype without advancing RNG."""
    base = base_transformers_model(model)
    if not isinstance(base, modeling_muse_glimmer.MuseGlimmerForConditionalGeneration):
        return
    try:
        param = next(base.parameters())
    except StopIteration:
        return
    device = param.device
    if device.type != "cuda":
        return
    dtype = param.dtype
    text_cfg = base.config.text_config
    hidden_size = int(text_cfg.hidden_size)
    head_dim = int(getattr(text_cfg, "head_dim", hidden_size // text_cfg.num_attention_heads))
    # Check whether any norm weight is trainable (full fine-tuning vs frozen LoRA).
    norm_trainable = any(
        p.requires_grad
        for m in base.modules()
        if isinstance(
            m, (modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, modeling_muse_glimmer.MuseGlimmerRMSNorm)
        )
        for p in m.parameters(recurse=False)
    )
    warm_muse_norm_kernels(
        device=device,
        hidden_size=hidden_size,
        head_dim=head_dim,
        dtype=dtype,
        weight_requires_grad=norm_trainable,
    )
    warm_muse_ops_kernels(device=device, head_dim=head_dim, dtype=dtype)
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
