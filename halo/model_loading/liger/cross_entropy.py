"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import sys
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.chunked_head_ce import (
    chunked_head_ce_enabled,
    chunked_softcapped_linear_ce,
    warm_chunked_head_ce_kernel,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score


COMPOSITE_CE_MARKER = "_halo_composite_ce_forward"
_COMPOSITE_CE_IN_DTYPE_ATTR = "_halo_composite_ce_softcap_in_input_dtype"
_LOSS_ONLY_KWARGS = frozenset(
    {
        "labels",
        "shift_labels",
        "num_items_in_batch",
        "ignore_index",
        "skip_logits",
        "return_token_accuracy",
        "use_token_scaling",
    }
)
_UNSUPPORTED_LOSS_KWARGS = frozenset({"label_smoothing", "z_loss"})
_STOCK_SOFTCAP_NAMES = frozenset({"Inkling2Softcap", "Inkling2LoopSoftcap"})


def _module_has_hooks(module: nn.Module) -> bool:
    nn_mod = torch.nn.modules.module
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or nn_mod._global_forward_hooks
        or nn_mod._global_forward_pre_hooks
        or nn_mod._global_backward_hooks
        or nn_mod._global_backward_pre_hooks
    )


def _is_stock_softcap(softcap_mod: nn.Module, expected_softcap: float | None) -> bool:
    cls = type(softcap_mod)
    return (
        cls.__name__ in _STOCK_SOFTCAP_NAMES
        and cls.__module__.startswith("transformers.models.inkling2")
        and "forward" not in softcap_mod.__dict__
        and not softcap_mod._parameters
        and not softcap_mod._buffers
        and not _module_has_hooks(softcap_mod)
        and getattr(softcap_mod, "softcap", None) == expected_softcap
    )


def _head_is_chunkable(model: nn.Module, transform: HeadTransform) -> bool:
    """True only when ``lm_head``, optional ``logit_softcap``, and ``loss_function`` are unmodified stock objects
    carrying plain dense tensors (no PEFT tuner, DTensor shard, quantized subclass, custom loss, or hooks)."""
    head = getattr(model, "lm_head", None)
    if (
        type(head) is not nn.Linear
        or "forward" in head.__dict__
        or type(head).forward is not nn.Linear.forward
        or _module_has_hooks(head)
        or type(head.weight) is not nn.Parameter
        or type(head.weight.data) is not torch.Tensor
    ):
        return False
    if head.bias is not None and (type(head.bias) is not nn.Parameter or type(head.bias.data) is not torch.Tensor):
        return False
    softcap_mod = getattr(model, "logit_softcap", None)
    if softcap_mod is not None and not _is_stock_softcap(softcap_mod, transform.softcap):
        return False
    return getattr(model, "loss_function", None) is loss_utils.ForCausalLMLoss


@functools.lru_cache(maxsize=16)
def _composite_output_with_metrics(output_cls: type) -> type:
    """Subclass ``output_cls`` with declared ``token_accuracy`` and ``halo_loss_metrics`` fields so HF/Accelerate
    mapping reconstructions (e.g. native fp16 output conversion) preserve both metrics."""
    existing = {f.name for f in dataclasses.fields(output_cls)}
    extra_fields = []
    if "token_accuracy" not in existing:
        extra_fields.append(("token_accuracy", torch.Tensor | None, dataclasses.field(default=None)))
    if "halo_loss_metrics" not in existing:
        extra_fields.append(
            (
                "halo_loss_metrics",
                tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
                dataclasses.field(default=None),
            )
        )
    if not extra_fields:
        return output_cls
    return dataclasses.make_dataclass(
        f"_HaloChunkedCE{output_cls.__name__}",
        extra_fields,
        bases=(output_cls,),
        namespace={"__module__": output_cls.__module__},
    )


def _resolve_composite_output_class(model_cls: type) -> type:
    module = sys.modules[model_cls.__module__]
    out_name = model_cls.__name__.replace("ForConditionalGeneration", "CausalLMOutputWithPast")
    out_cls = getattr(module, out_name, None)
    if out_cls is None or not dataclasses.is_dataclass(out_cls):
        raise AttributeError(
            f"{model_cls.__name__} declares composite_lm chunked CE, but {model_cls.__module__} has no dataclass "
            f"{out_name!r}."
        )
    return _composite_output_with_metrics(out_cls)


def _warm_composite_chunked_head_ce(model: nn.Module) -> None:
    """Load-time warm-up registered in :mod:`halo.models.kernel_warmups` so no rank JIT-compiles mid-run."""
    if not chunked_head_ce_enabled() or not torch.cuda.is_available():
        return
    base = base_transformers_model(model)
    fwd = getattr(base, "forward", None)
    if not getattr(fwd, COMPOSITE_CE_MARKER, False):
        return
    head = getattr(base, "lm_head", None)
    weight = getattr(head, "weight", None)
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda:
        return
    transform = resolve_head_transform_spec(type(base)).transform(base.config)
    warm_chunked_head_ce_kernel(
        device=weight.device,
        dtype=weight.dtype,
        softcap=transform.softcap,
        logit_scale=transform.logit_scale,
        softcap_in_input_dtype=bool(getattr(fwd, _COMPOSITE_CE_IN_DTYPE_ATTR, False)),
    )


def build_composite_ce_forward(
    model_cls: type, orig_forward: Callable, *, softcap_in_input_dtype: bool = False
) -> Callable:
    """Wrap a composite ``*ForConditionalGeneration.forward`` so labeled ``skip_logits=True`` SFT calls compute loss,
    accuracy and entropy through :func:`chunked_softcapped_linear_ce` without materializing ``[B, S, V]`` logits.
    Every other call (generation, logits-reading eval, PEFT-adapted head, custom loss, hooks) runs ``orig_forward``."""
    register_kernel_warmup(_warm_composite_chunked_head_ce)
    output_cls = _resolve_composite_output_class(model_cls)
    output_fields = tuple(
        f.name for f in dataclasses.fields(output_cls) if f.name not in ("token_accuracy", "halo_loss_metrics")
    )
    orig_sig = inspect.signature(orig_forward)
    var_kw_name = next(
        (name for name, p in orig_sig.parameters.items() if p.kind is inspect.Parameter.VAR_KEYWORD), None
    )
    backbone_sig_cache: dict[type, tuple[frozenset[str], bool]] = {}

    def _backbone_signature(backbone: nn.Module) -> tuple[frozenset[str], bool]:
        b_cls = type(backbone)
        if "forward" not in backbone.__dict__ and b_cls in backbone_sig_cache:
            return backbone_sig_cache[b_cls]
        params = inspect.signature(backbone.forward).parameters
        names = frozenset(params)
        takes_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "forward" not in backbone.__dict__:
            backbone_sig_cache[b_cls] = (names, takes_var_kw)
        return names, takes_var_kw

    @functools.wraps(orig_forward)
    def composite_ce_forward(
        self,
        *args,
        skip_logits: bool | None = None,
        return_token_accuracy: bool = False,
        use_token_scaling: bool = False,
        **kwargs,
    ):
        if (
            not chunked_head_ce_enabled()
            or skip_logits is not True
            or use_token_scaling
            or torch.compiler.is_compiling()
        ):
            return orig_forward(self, *args, **kwargs)

        try:
            bound = orig_sig.bind(self, *args, **kwargs)
        except TypeError:
            return orig_forward(self, *args, **kwargs)
        explicit = dict(bound.arguments)
        explicit.pop("self", None)
        extra = dict(explicit.pop(var_kw_name, {})) if var_kw_name is not None else {}

        labels = explicit.get("labels", extra.get("labels"))
        shift_labels = explicit.get("shift_labels", extra.get("shift_labels"))
        logits_to_keep = explicit.get("logits_to_keep", extra.get("logits_to_keep", 0))
        return_dict = explicit.get("return_dict", extra.get("return_dict", None))
        if (
            labels is None
            or shift_labels is not None
            or not isinstance(labels, torch.Tensor)
            or labels.ndim != 2
            or not (isinstance(logits_to_keep, int) and not isinstance(logits_to_keep, bool) and logits_to_keep == 0)
            or return_dict is False
            or getattr(self.config, "use_return_dict", True) is False
            or any(extra.get(k) not in (None, 0, 0.0, False) for k in _UNSUPPORTED_LOSS_KWARGS)
        ):
            return orig_forward(self, *args, **kwargs)

        # Verify label shape matches input sequence shape BEFORE running the backbone so mismatched labels never
        # execute the backbone twice or advance a mutable cache.
        input_ids = explicit.get("input_ids", extra.get("input_ids"))
        inputs_embeds = explicit.get("inputs_embeds", extra.get("inputs_embeds"))
        seq_source = input_ids if input_ids is not None else inputs_embeds
        if seq_source is None or seq_source.shape[:2] != labels.shape:
            return orig_forward(self, *args, **kwargs)

        transform = resolve_head_transform_spec(type(self)).transform(self.config)
        if not _head_is_chunkable(self, transform):
            return orig_forward(self, *args, **kwargs)

        # Resolve legacy past_key_values -> cache without clobbering it with a default cache=None.
        if "past_key_values" in extra and "cache" not in explicit and "cache" in orig_sig.parameters:
            explicit["cache"] = extra.pop("past_key_values")

        num_items_in_batch = explicit.get("num_items_in_batch", extra.get("num_items_in_batch"))
        ignore_index = explicit.get("ignore_index", extra.get("ignore_index", LABEL_IGNORE_INDEX))

        backbone_params, backbone_takes_var_kw = _backbone_signature(self.model)
        model_kwargs = {}
        for key, value in explicit.items():
            if key in _LOSS_ONLY_KWARGS:
                continue
            if backbone_takes_var_kw or key in backbone_params:
                model_kwargs[key] = value
        for key, value in extra.items():
            if key in _LOSS_ONLY_KWARGS:
                continue
            if backbone_takes_var_kw or key in backbone_params:
                model_kwargs[key] = value
        if "return_dict" in backbone_params:
            model_kwargs["return_dict"] = True

        outputs = self.model(**model_kwargs)
        hidden_states = outputs.last_hidden_state
        hidden_states = transform.scale_hidden(hidden_states)
        # Use the live lm_head weight/bias directly: pinned Inkling/Gemma composite forwards project all live output
        # rows (including after grow_vocabulary / resize_token_embeddings).
        weight, bias = self.lm_head.weight, self.lm_head.bias

        shift_hidden = hidden_states[:, :-1, :]
        targets = labels[:, 1:]

        res = chunked_softcapped_linear_ce(
            shift_hidden,
            weight,
            bias,
            targets,
            softcap=transform.softcap,
            logit_scale=transform.logit_scale,
            softcap_in_input_dtype=softcap_in_input_dtype,
            ignore_index=ignore_index,
            denom=num_items_in_batch,
            return_metrics=bool(return_token_accuracy),
        )

        field_values = {}
        for field_name in output_fields:
            if field_name == "loss":
                field_values[field_name] = res.loss
            elif field_name == "logits":
                field_values[field_name] = None
            else:
                field_values[field_name] = getattr(outputs, field_name, None)
        if return_token_accuracy:
            field_values["halo_loss_metrics"] = (res.correct_tokens, res.entropy_sum, res.valid_tokens)
            field_values["token_accuracy"] = res.correct_tokens.to(torch.float32) / res.valid_tokens.clamp_min(1).to(
                torch.float32
            )
        return output_cls(**field_values)

    # Expose skip_logits in inspect.signature so DistributedSFTTrainer._forward_accepts_skip_logits sees it.
    params = list(orig_sig.parameters.values())
    existing = set(orig_sig.parameters)
    insert_at = len(params) - 1 if var_kw_name is not None else len(params)
    extra_params = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default)
        for name, default in (
            ("skip_logits", None),
            ("return_token_accuracy", False),
            ("use_token_scaling", False),
        )
        if name not in existing
    ]
    composite_ce_forward.__signature__ = orig_sig.replace(
        parameters=[*params[:insert_at], *extra_params, *params[insert_at:]]
    )
    setattr(composite_ce_forward, COMPOSITE_CE_MARKER, True)
    setattr(composite_ce_forward, _COMPOSITE_CE_IN_DTYPE_ATTR, softcap_in_input_dtype)
    return composite_ce_forward
