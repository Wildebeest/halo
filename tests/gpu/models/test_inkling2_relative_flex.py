#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager; and
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's."""

import os
import time
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {}
    for name in a:
        assert torch.isfinite(a[name]).all(), f"{name} contains non-finite values"
        assert torch.isfinite(b[name]).all(), f"reference {name} contains non-finite values"
        gaps[name] = ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item()
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(), query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"flex {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes ``_KERNEL_OPTIONS``, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


def check_batched_parity_and_speed() -> None:
    """Eight rows of 1,024 tokens at Inkling-2-Small's head shape (including a fully masked row, left padding, and
    right padding): batched FlexAttention matches row-by-row outputs and finite gradients and runs faster."""
    batch, heads, kv_heads, head_dim, extent, length = 8, 48, 8, 128, 1024, 1024
    generator = torch.Generator(device=DEV).manual_seed(5)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator)

    base = {
        "query": tensor(batch, heads, length, head_dim),
        "key": tensor(batch, kv_heads, length, head_dim),
        "value": tensor(batch, kv_heads, length, head_dim),
        "relative": tensor(batch, length, heads, extent).transpose(1, 2),
        "sinks": tensor(batch, heads, length, 1),
    }
    mask = torch.ones(batch, length, device=DEV, dtype=torch.long)
    mask[0, :] = 0  # fully masked row
    mask[1, :37] = 0
    mask[3, -150:] = 0
    position_ids = torch.arange(length, device=DEV).unsqueeze(0)
    layer = _Layer()

    def run_once(batched_flag: str):
        inputs = {k: v.detach().clone().requires_grad_() for k, v in base.items()}
        with mock.patch.dict(
            os.environ, {"HALO_INKLING2_BATCHED_FLEX": batched_flag, "HALO_INKLING2_FUSED_ATTN": "0"}
        ):
            out, _ = inkling2_relative_flex_attention(
                layer,
                inputs["query"],
                inputs["key"],
                inputs["value"],
                mask,
                scaling=head_dim**-0.5,
                position_bias=inputs["relative"],
                sinks=inputs["sinks"],
                position_ids=position_ids,
            )
            (out.float().square().mean(-1) * mask.to(torch.float32).unsqueeze(-1)).sum().backward()
        return out.detach(), {k: v.grad.detach() for k, v in inputs.items()}

    batched_out, batched_grads = run_once("1")
    row_out, row_grads = run_once("0")
    assert torch.isfinite(batched_out).all(), "batched output contains non-finite values"
    assert torch.isfinite(row_out).all(), "row-by-row output contains non-finite values"
    real = mask.bool()
    out_gap = ((batched_out - row_out)[real].abs().max() / row_out[real].abs().max()).item()
    worst_name, grad_gap = _max_gap(batched_grads, row_grads)
    log(f"  8x1024 batched vs row-by-row: out gap {out_gap:.2e}, worst grad gap {grad_gap:.2e} ({worst_name})")
    assert out_gap < 2e-2, f"batched output differs from row-by-row by {out_gap:.2e}"
    assert grad_gap < 2e-2, f"batched {worst_name} grad differs from row-by-row by {grad_gap:.2e}"

    q, k, v = (base[n].detach().requires_grad_() for n in ("query", "key", "value"))
    rel = base["relative"].detach().requires_grad_()
    sinks = base["sinks"].detach().requires_grad_()

    def bench(flag: str):
        with mock.patch.dict(os.environ, {"HALO_INKLING2_BATCHED_FLEX": flag, "HALO_INKLING2_FUSED_ATTN": "0"}):

            def step():
                q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
                out, _ = inkling2_relative_flex_attention(
                    layer,
                    q,
                    k,
                    v,
                    mask,
                    scaling=head_dim**-0.5,
                    position_bias=rel,
                    sinks=sinks,
                    position_ids=position_ids,
                )
                out.float().square().mean().backward()

            res = _time_and_peak(step)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
        return res

    t_row, mem_row = bench("0")
    t_batched, mem_batched = bench("1")
    log(
        f"  8x1024 fwd+bwd: row-by-row {t_row:.1f} ms / {mem_row:.2f} GiB, "
        f"batched {t_batched:.1f} ms / {mem_batched:.2f} GiB ({t_row / t_batched:.2f}x)"
    )
    assert t_batched < t_row, f"batched ({t_batched:.1f} ms) is not faster than row-by-row ({t_row:.1f} ms)"


def check_batched_zero_recompile() -> None:
    """After ``warm_inkling2_relative_flex_kernels`` on CUDA, Inductor executes B=1 packed, B=3/4 padded, and short
    rows in both train and eval modes with zero recompiles under ``error_on_recompile=True``."""
    torch._dynamo.reset()
    model = _model("inkling2_loop_text").to(torch.bfloat16).train()
    _use(model, INKLING2_RELATIVE_FLEX)
    warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device(DEV))
    generator = torch.Generator(device=DEV).manual_seed(6)

    def ids(*shape):
        return torch.randint(3, model.config.vocab_size, shape, device=DEV, generator=generator)

    b3_mask = torch.ones(3, 200, device=DEV, dtype=torch.long)
    b3_mask[1, :9] = 0
    b4_mask = torch.ones(4, 256, device=DEV, dtype=torch.long)
    b4_mask[2, -13:] = 0
    rows = (
        {
            "input_ids": ids(1, 301),
            "position_ids": torch.cat([torch.arange(n, device=DEV) for n in (150, 111, 40)]).unsqueeze(0),
        },
        {"input_ids": ids(3, 200), "attention_mask": b3_mask},
        {"input_ids": ids(4, 256), "attention_mask": b4_mask},
        {"input_ids": ids(1, 77)},
    )
    with (
        mock.patch.dict(os.environ, {"HALO_INKLING2_FUSED_ATTN": "0"}),
        mock.patch.object(torch._dynamo.config, "error_on_recompile", True),
    ):
        for row in rows:
            for train in (True, False):
                model.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(train):
                    logits = model(**row, use_cache=False).logits
                if train:
                    logits.float().square().mean().backward()


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "batched_parity_and_speed", check_batched_parity_and_speed)
    record_check(checks, "batched_zero_recompile", check_batched_zero_recompile)
    return {"checks": checks}


if __name__ == "__main__":
    run()
