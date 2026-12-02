"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in an analytical block mask per forward. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import contextlib
import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.inkling2_attention import (
    ReversedCompactBias,
    can_use_fused_inkling2_attention,
    fused_inkling2_attention,
)

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_CHUNK_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_chunk_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call runs over more than one tile (shorter rows pad to this length);
# batch size 1 and batch size >= 2 each compile one dynamic-shape graph per attention signature at warm-up.
_MIN_ROW_LENGTH = _TILE + 1
# Maximum elements in one chunk's ``position_bias`` ([chunk, heads, padded_len, extent]): 512M elements stays 4x below
# signed int32 addressing in Inductor's Flex score_mod backward atomic-add and caps the FP32 bias-grad scratch at 2 GiB.
_MAX_BATCHED_BIAS_ELEMENTS = 512 * 1024 * 1024

# Every call has one shape family per (batch-regime, attention signature, grad-mode), so it compiles training and
# forward-only graphs at warm-up for B=1 and (when batched flex is enabled) B>=2. Dynamic, so each micro-batch's
# batch size (>= 2) and sequence length reuse the warmed graphs with zero recompiles.
_compiled_flex = torch.compile(flex_attention, dynamic=True)


def inkling2_batched_flex_enabled() -> bool:
    """Whether ``batch >= 2`` calls run as one batched FlexAttention launch instead of looping row-by-row."""
    return env_flag("HALO_INKLING2_BATCHED_FLEX", default=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later. Always monotonic with
    ``0 <= first[b, q] <= q``."""
    if window is not None and window < 1:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} sliding_window must be >= 1, got {window}.")
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, length) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        clamped_window = min(window, length)
        first = torch.maximum(first, index - (clamped_window - 1))
    return first


def _mask_bounds(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build contiguous ``[batch, max(length, _MIN_ROW_LENGTH)]`` int32 ``(first, valid)`` bounds."""
    if padding_mask is not None and (padding_mask.dim() != 2 or padding_mask.shape != (batch, length)):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask of shape {(batch, length)}, "
            f"got shape {tuple(padding_mask.shape)}."
        )
    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.to(device=first.device).bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    return first.contiguous(), valid.contiguous()


def _make_mask_mod(first: torch.Tensor, valid: torch.Tensor):
    """Top-level closure factory capturing only ``first`` and ``valid`` (int32 ``[B, L]``). ``valid`` is no bool
    tensor: with one captured, the fp32 kernel's products round to about 1e-3 on a row of several tiles."""

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    return mask_mod


def _to_sparse_blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    counts = selected.sum(dim=-1, dtype=torch.int32)
    indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
    return counts[:, None], indices[:, None]


def _analytical_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """Exact ``BlockMask`` for ``(kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)`` built in
    ``O(B * (L / _TILE)^2)`` instead of scanning ``B * L^2`` pairs (whose element count reaches ``2^31`` at
    ``B=2, L=32768``). Requires ``first[b, q]`` monotonically non-decreasing in ``q`` with ``0 <= first[b, q] <= q``."""
    first = first.contiguous()
    valid = valid.contiguous()
    batch, length = first.shape
    pad = (-length) % _TILE
    padded = length + pad
    num_blocks = padded // _TILE

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        first_tiles = torch.nn.functional.pad(first, (0, pad), value=padded).view(batch, num_blocks, _TILE)
        tile_first_min = first_tiles.amin(dim=-1)
        tile_first_max = first_tiles.amax(dim=-1)

        valid_bool = torch.nn.functional.pad(valid > 0, (0, pad), value=False).view(batch, num_blocks, _TILE)
        tile_valid_all = valid_bool.all(dim=-1)
        kv_indices = torch.arange(padded, device=first.device, dtype=torch.int32).view(1, num_blocks, _TILE)
        tile_valid_max_idx = torch.where(valid_bool, kv_indices, -1).amax(dim=-1)

        blocks_idx = torch.arange(num_blocks, device=first.device, dtype=torch.int32)
        kb_start = blocks_idx * _TILE
        strictly_lower = blocks_idx[:, None] > blocks_idx[None, :]
        diag = blocks_idx[:, None] == blocks_idx[None, :]

        full = (
            strictly_lower[None] & tile_valid_all[:, None, :] & (tile_first_max[:, :, None] <= kb_start[None, None, :])
        )
        reached_lower = strictly_lower[None] & (tile_valid_max_idx[:, None, :] >= tile_first_min[:, :, None])
        reached_diag = diag[None] & (tile_valid_max_idx[:, None, :] >= 0)
        partial = (reached_lower | reached_diag) & ~full

        return BlockMask.from_kv_blocks(
            *_to_sparse_blocks(partial),
            *_to_sparse_blocks(full),
            BLOCK_SIZE=_TILE,
            mask_mod=_make_mask_mod(first, valid),
            seq_lengths=(length, length),
        )


def _can_cache_mask(position_ids: torch.Tensor, padding_mask: torch.Tensor | None) -> bool:
    """Skip cache reads/writes under ``torch.compile`` or inference mode (inference tensors lack ``_version`` and must
    never leak into a later training forward's saved tensors)."""
    return (
        not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not position_ids.is_inference()
        and (padding_mask is None or not padding_mask.is_inference())
    )


def _cache_token(position_ids: torch.Tensor, padding_mask: torch.Tensor | None) -> tuple:
    return (
        position_ids._version,
        padding_mask,
        None if padding_mask is None else padding_mask._version,
    )


def _batch_chunk_size(batch: int, heads: int, padded_length: int, extent: int) -> int:
    """Balanced chunk size ``<= batch`` keeping each chunk's ``position_bias`` within ``_MAX_BATCHED_BIAS_ELEMENTS``."""
    if batch == 1 or not inkling2_batched_flex_enabled():
        return 1
    row_bias_numel = max(1, heads * padded_length * extent)
    max_rows = max(1, _MAX_BATCHED_BIAS_ELEMENTS // row_bias_numel)
    if batch <= max_rows:
        return batch
    num_chunks = (batch + max_rows - 1) // max_rows
    return (batch + num_chunks - 1) // num_chunks


def _chunk_block_masks(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    chunk_size: int,
) -> list[BlockMask]:
    """One analytical ``BlockMask`` per batch chunk of up to ``chunk_size`` rows, cached on ``position_ids``."""
    cacheable = _can_cache_mask(position_ids, padding_mask)
    key = (window, batch, length, chunk_size)
    cache = None
    token = None
    if cacheable:
        token = _cache_token(position_ids, padding_mask)
        cache = getattr(position_ids, _CHUNK_BLOCK_MASKS_ATTR, None)
        if cache is not None:
            entry = cache.get(key)
            if entry is not None and entry[0] == token[0] and entry[1] is token[1] and entry[2] == token[2]:
                return entry[3]
        else:
            cache = {}
            setattr(position_ids, _CHUNK_BLOCK_MASKS_ATTR, cache)

    first, valid = _mask_bounds(position_ids, padding_mask, window, batch, length)
    if chunk_size >= batch:
        block_masks = [_analytical_block_mask(first, valid)]
    else:
        # Each chunk's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
        block_masks = [
            _analytical_block_mask(
                first[start : start + chunk_size].clone(), valid[start : start + chunk_size].clone()
            )
            for start in range(0, batch, chunk_size)
        ]
    if cache is not None and token is not None:
        cache[key] = (*token, block_masks)
    return block_masks


def _batch_block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """One batched ``BlockMask`` over all ``batch`` rows, cached on ``position_ids`` for the forward."""
    return _chunk_block_masks(position_ids, padding_mask, window, batch, length, chunk_size=batch)[0]


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cacheable = _can_cache_mask(position_ids, padding_mask)
    key = (window, batch, length)
    cache = None
    token = None
    if cacheable:
        token = _cache_token(position_ids, padding_mask)
        cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
        if cache is not None:
            entry = cache.get(key)
            if entry is not None and entry[0] == token[0] and entry[1] is token[1] and entry[2] == token[2]:
                return entry[3]
        else:
            cache = {}
            setattr(position_ids, _BLOCK_MASKS_ATTR, cache)

    first, valid = _mask_bounds(position_ids, padding_mask, window, batch, length)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _analytical_block_mask(row_first.unsqueeze(0).clone(), row_valid.unsqueeze(0).clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    if cache is not None and token is not None:
        cache[key] = (*token, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | ReversedCompactBias | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    _allow_fused: bool = True,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    bias_reversed = isinstance(position_bias, ReversedCompactBias)
    bias_tensor = position_bias.tensor if bias_reversed else position_bias
    extent = bias_tensor.shape[-1]
    if bias_tensor.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(bias_tensor.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and (attention_mask.dim() != 2 or attention_mask.shape != (batch, length)):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask of shape {(batch, length)}, "
            f"got shape {tuple(attention_mask.shape)}."
        )
    if (
        _allow_fused
        and (batch == 1 or inkling2_batched_flex_enabled())
        and can_use_fused_inkling2_attention(query, key, value, bias_tensor, sinks, dropout=dropout)
    ):
        return (
            fused_inkling2_attention(
                query,
                key,
                value,
                bias_tensor,
                sinks,
                scaling=scaling,
                position_ids=position_ids,
                padding_mask=attention_mask,
                sliding_window=sliding_window,
                bias_reversed=bias_reversed,
            ),
            None,
        )
    position_bias = bias_tensor.flip(-1) if bias_reversed else bias_tensor
    padding = max(_MIN_ROW_LENGTH - length, 0)
    padded_length = length + padding
    chunk_size = _batch_chunk_size(batch, query.shape[1], padded_length, extent)
    block_masks = _chunk_block_masks(position_ids, attention_mask, sliding_window, batch, length, chunk_size)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        if not position_bias.transpose(1, 2).is_contiguous() and not position_bias.is_contiguous():
            position_bias = position_bias.transpose(1, 2).contiguous().transpose(1, 2)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    enable_gqa = key.shape[1] != query.shape[1]
    kernel_options = None if query.dtype == torch.float32 else _KERNEL_OPTIONS
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        if len(block_masks) == 1:
            out, aux = _compiled_flex(
                query,
                key,
                value,
                score_mod=_relative_score_mod(position_bias),
                block_mask=block_masks[0],
                scale=scaling,
                enable_gqa=enable_gqa,
                return_aux=AuxRequest(lse=True),
                kernel_options=kernel_options,
            )
            lse = aux.lse
        else:
            outputs, normalizers = [], []
            for chunk_idx, chunk_mask in enumerate(block_masks):
                start = chunk_idx * chunk_size
                end = min(start + chunk_size, batch)
                chunk_out, chunk_aux = _compiled_flex(
                    query[start:end],
                    key[start:end],
                    value[start:end],
                    score_mod=_relative_score_mod(position_bias[start:end]),
                    block_mask=chunk_mask,
                    scale=scaling,
                    enable_gqa=enable_gqa,
                    return_aux=AuxRequest(lse=True),
                    kernel_options=kernel_options,
                )
                outputs.append(chunk_out)
                normalizers.append(chunk_aux.lse)
            out = torch.cat(outputs)
            lse = torch.cat(normalizers)
    if padding:
        out = out[:, :, :length]
        lse = lse[:, :, :length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks "
            "(fused Triton kernel on eligible BF16 CUDA runs, compiled block-sparse FlexAttention fallback)."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def _warm_one_call(
    call: _WarmupCall,
    *,
    batch: int,
    seq: int,
    position_ids: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    records_grad: bool,
) -> None:
    with torch.inference_mode(False), torch.set_grad_enabled(records_grad):

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

        out, _ = inkling2_relative_flex_attention(
            None,
            zeros(batch, call.heads, seq, call.head_dim),
            zeros(batch, call.kv_heads, seq, call.head_dim),
            zeros(batch, call.kv_heads, seq, call.head_dim),
            None,
            call.scaling,
            # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
            position_bias=zeros(batch, seq, call.heads, call.extent).transpose(1, 2),
            sinks=zeros(batch, call.heads, seq, 1),
            position_ids=position_ids,
            _allow_fused=False,
        )
        if records_grad:
            out.sum().backward()


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile per attention signature of the model the training and forward-only FlexAttention graphs for ``B=1`` and
    (when batched flex is enabled) ``B>=2``, so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    batches = (1, 2) if inkling2_batched_flex_enabled() else (1,)
    device_ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with device_ctx, torch.inference_mode(False):
        for call in sorted(calls, key=str):
            span = max(call.extent, _TILE)
            seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
            position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
            for batch in batches:
                for records_grad in (True, False):
                    _warm_one_call(
                        call,
                        batch=batch,
                        seq=seq,
                        position_ids=position_ids,
                        dtype=dtype,
                        device=device,
                        records_grad=records_grad,
                    )
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) "
        f"(batches={batches}, training and forward-only)"
    )
