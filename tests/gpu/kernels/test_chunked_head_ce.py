#!/usr/bin/env python
"""CUDA/Triton verification for chunked softcapped linear cross-entropy: parity vs full logits across Inkling-2
(FP32 softcap) and Gemma-4 (BF16 softcap), rounding/stability/AMP/FP16-GradScaler/strided-targets/retain-graph edge
cases, zero host-GPU sync, and peak-memory reduction at Inkling-2-Mini's 200k vocab."""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from trl.trainer.utils import entropy_from_logits

from halo.kernels.chunked_head_ce import chunked_softcapped_linear_ce
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"


def _reference_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    *,
    softcap: float | None,
    softcap_in_input_dtype: bool,
    denom: torch.Tensor | None = None,
):
    logits = F.linear(hidden, weight, bias)
    if softcap_in_input_dtype:
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        logits_f32 = logits.float()
    else:
        logits_f32 = logits.float()
        if softcap is not None:
            logits_f32 = torch.tanh(logits_f32 / softcap) * softcap
    valid = targets != LABEL_IGNORE_INDEX
    loss_sum = F.cross_entropy(logits_f32, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    norm = valid.sum().clamp_min(1).to(torch.float32) if denom is None else denom.to(torch.float32)
    loss = loss_sum / norm
    correct = ((logits_f32.argmax(dim=-1) == targets) & valid).sum()
    ent_sum = (entropy_from_logits(logits_f32) * valid).sum()
    return loss, correct, ent_sum, valid.sum()


def check_triton_parity(*, softcap_in_input_dtype: bool, dtype: torch.dtype, train_weight: bool, train_bias: bool):
    gen = torch.Generator(device=DEV).manual_seed(17)
    n_rows, hidden_dim, vocab = 2051, 256, 8203  # non-multiple of chunk_size and BLOCK_V=4096
    h_base = torch.randn(n_rows, hidden_dim, device=DEV, dtype=dtype, generator=gen)
    w_base = torch.randn(vocab, hidden_dim, device=DEV, dtype=dtype, generator=gen) * 0.1
    b_base = torch.randn(vocab, device=DEV, dtype=dtype, generator=gen) * 0.05
    targets = torch.randint(0, vocab, (n_rows,), device=DEV, generator=gen)
    targets[::17] = LABEL_IGNORE_INDEX

    h_ref = h_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(train_weight)
    b_ref = b_base.clone().requires_grad_(train_bias)
    ref_loss, ref_corr, ref_ent, ref_valid = _reference_ce(
        h_ref, w_ref, b_ref, targets, softcap=30.0, softcap_in_input_dtype=softcap_in_input_dtype
    )
    ref_loss.backward(torch.tensor(0.5, device=DEV))

    h_got = h_base.clone().requires_grad_(True)
    w_got = w_base.clone().requires_grad_(train_weight)
    b_got = b_base.clone().requires_grad_(train_bias)
    res = chunked_softcapped_linear_ce(
        h_got,
        w_got,
        b_got,
        targets,
        softcap=30.0,
        softcap_in_input_dtype=softcap_in_input_dtype,
        return_metrics=True,
        chunk_size=1024,
    )
    res.loss.backward(torch.tensor(0.5, device=DEV))

    atol = 1e-4 if dtype == torch.float32 else 2e-3
    rtol = 1e-4 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(res.loss, ref_loss, atol=atol, rtol=rtol)
    assert torch.equal(res.correct_tokens, ref_corr)
    assert torch.equal(res.valid_tokens, ref_valid)
    torch.testing.assert_close(res.entropy_sum, ref_ent, atol=1e-2, rtol=1e-4)
    torch.testing.assert_close(h_got.grad, h_ref.grad, atol=atol, rtol=rtol)
    if train_weight:
        torch.testing.assert_close(w_got.grad, w_ref.grad, atol=atol, rtol=rtol)
    if train_bias:
        torch.testing.assert_close(b_got.grad, b_ref.grad, atol=atol, rtol=rtol)


def check_edge_cases():
    # 1. Exact Gemma BF16 backward rounding check.
    h = torch.zeros(1, 2, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w = torch.zeros(2, 2, device=DEV, dtype=torch.bfloat16)
    b_ref = torch.zeros(2, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    b_got = torch.zeros(2, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    t = torch.tensor([0], device=DEV, dtype=torch.long)
    denom = torch.tensor(9.0, device=DEV)
    _reference_ce(h, w, b_ref, t, softcap=30.0, softcap_in_input_dtype=True, denom=denom)[0].backward()
    chunked_softcapped_linear_ce(
        h, w, b_got, t, softcap=30.0, softcap_in_input_dtype=True, denom=denom
    ).loss.backward()
    assert b_got.grad[1].item() == b_ref.grad[1].item() == 0.0556640625

    # 2. Large-offset uncapped stability (1e8) + cross-block first-index tie-breaking (>4096 vocab).
    h_big = torch.ones(1, 2, device=DEV, dtype=torch.float32, requires_grad=True)
    w_big = torch.full((4200, 2), 5e7, device=DEV, dtype=torch.float32)  # logits = 1e8 everywhere
    res_big = chunked_softcapped_linear_ce(
        h_big, w_big, None, torch.tensor([0], device=DEV), softcap=None, return_metrics=True
    )
    assert abs(res_big.loss.item() - math.log(4200)) < 1e-4
    assert abs(res_big.entropy_sum.item() - math.log(4200)) < 1e-4
    assert res_big.correct_tokens.item() == 1

    # 3. Strided & expanded labels.
    backing = torch.randint(0, 100, (16,), device=DEV)
    h_s = torch.randn(8, 32, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w_s = torch.randn(100, 32, device=DEV, dtype=torch.bfloat16) * 0.1
    for lbl in (backing[::2], torch.tensor([7], device=DEV).expand(8)):
        r_opt = chunked_softcapped_linear_ce(h_s, w_s, None, lbl, softcap=30.0, return_metrics=True, chunk_size=4)
        r_ref = _reference_ce(h_s, w_s, None, lbl.contiguous(), softcap=30.0, softcap_in_input_dtype=False)
        torch.testing.assert_close(r_opt.loss, r_ref[0], atol=2e-3, rtol=2e-3)

    # 4. FP32 params under CUDA BF16 autocast + FP16 GradScaler (65536.0) + zero grad_output + retain_graph.
    h_f32 = torch.randn(8, 32, device=DEV, dtype=torch.float32, requires_grad=True)
    w_f32 = torch.randn(64, 32, device=DEV, dtype=torch.float32, requires_grad=True)
    lbl_8 = torch.randint(0, 64, (8,), device=DEV)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        r_amp = chunked_softcapped_linear_ce(h_f32, w_f32, None, lbl_8, softcap=30.0, chunk_size=4)
    r_amp.loss.backward(torch.tensor(0.0, device=DEV), retain_graph=True)
    assert torch.equal(h_f32.grad, torch.zeros_like(h_f32))
    h_f32.grad = w_f32.grad = None
    r_amp.loss.backward()
    assert torch.isfinite(h_f32.grad).all() and torch.isfinite(w_f32.grad).all()

    h_f16 = torch.randn(8, 32, device=DEV, dtype=torch.float16, requires_grad=True)
    w_f16 = torch.randn(64, 32, device=DEV, dtype=torch.float16, requires_grad=True)
    r_f16 = chunked_softcapped_linear_ce(h_f16, w_f16, None, lbl_8, softcap=30.0, chunk_size=4)
    r_f16.loss.backward(torch.tensor(65536.0, device=DEV))
    assert torch.isfinite(h_f16.grad).all() and torch.isfinite(w_f16.grad).all()


def check_zero_host_sync_and_peak_memory():
    # Inkling-2-Mini head shape at 4096 tokens: 4096 x 200058 full fp32 logits + bwd peaks > 9 GiB, chunked < 1 GiB.
    n_rows, hidden_dim, vocab = 4096, 2304, 200058
    h = torch.randn(n_rows, hidden_dim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(vocab, hidden_dim, device=DEV, dtype=torch.bfloat16) * 0.02
    targets = torch.randint(0, vocab, (n_rows,), device=DEV)

    # Warm up Triton compilation first.
    r0 = chunked_softcapped_linear_ce(h, w, None, targets, softcap=30.0, return_metrics=True)
    r0.loss.backward()
    h.grad = None

    # Verify zero host-GPU syncs under torch.cuda.set_sync_debug_mode("error").
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.set_sync_debug_mode("error")
    try:
        res = chunked_softcapped_linear_ce(h, w, None, targets, softcap=30.0, return_metrics=True)
        res.loss.backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    chunked_peak_gib = (torch.cuda.max_memory_allocated() - base_mem) / 2**30
    h.grad = None

    # Compare against full-logits peak memory.
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    ref_loss, *_ = _reference_ce(h, w, None, targets, softcap=30.0, softcap_in_input_dtype=False)
    ref_loss.backward()
    torch.cuda.synchronize()
    full_peak_gib = (torch.cuda.max_memory_allocated() - base_mem) / 2**30
    log(f"  4096 x 200,058 peak memory: full {full_peak_gib:.2f} GiB vs chunked {chunked_peak_gib:.2f} GiB")
    assert chunked_peak_gib < full_peak_gib * 0.25, (
        f"chunked peak {chunked_peak_gib:.2f} GiB is not <25% of full {full_peak_gib:.2f} GiB"
    )


def check_aligned_split_unaligned_vocab():
    """Verify aligned main+tail lm_head split on unaligned BF16 vocabs (V=74, V=136 control, and Inkling 2's 200,058)
    with targets on both sides of the split, trainable weight & bias, ignored rows, and real B200 head timing."""
    gen = torch.Generator(device=DEV).manual_seed(77)
    for vocab in (74, 136, 200058):
        n_rows = 37 if vocab < 1000 else 2048
        hidden_dim = 64 if vocab < 1000 else 2304
        train_wb = vocab < 1000
        h = torch.randn(n_rows, hidden_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
        w = torch.randn(vocab, hidden_dim, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.05
        b = torch.randn(vocab, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.1 if train_wb else None
        targets = torch.randint(0, vocab, (n_rows,), device=DEV, generator=gen)
        targets[0] = vocab - 1  # tail target
        targets[1] = 0  # main target
        targets[2] = LABEL_IGNORE_INDEX

        h_ref = h.clone().requires_grad_(True)
        w_ref = w.clone().requires_grad_(train_wb)
        b_ref = b.clone().requires_grad_(train_wb) if b is not None else None
        ref_loss, ref_corr, ref_ent, _ = _reference_ce(
            h_ref, w_ref, b_ref, targets, softcap=30.0, softcap_in_input_dtype=False
        )
        ref_loss.backward()

        h_got = h.clone().requires_grad_(True)
        w_got = w.clone().requires_grad_(train_wb)
        b_got = b.clone().requires_grad_(train_wb) if b is not None else None
        res = chunked_softcapped_linear_ce(
            h_got,
            w_got,
            b_got,
            targets,
            softcap=30.0,
            softcap_in_input_dtype=False,
            return_metrics=True,
            chunk_size=16 if vocab < 1000 else 1024,
        )
        res.loss.backward()

        torch.testing.assert_close(res.loss, ref_loss, rtol=2e-3, atol=2e-3)
        assert res.correct_tokens.item() == ref_corr.item()
        torch.testing.assert_close(res.entropy_sum, ref_ent, rtol=2e-3, atol=2e-2)
        h_gap = (
            (h_got.grad.float() - h_ref.grad.float()).abs().max() / h_ref.grad.float().abs().max().clamp(min=1e-6)
        ).item()
        assert h_gap < 2e-2, f"V={vocab} dH rel gap {h_gap:.3e}"
        if train_wb:
            w_gap = (
                (w_got.grad.float() - w_ref.grad.float()).abs().max() / w_ref.grad.float().abs().max().clamp(min=1e-6)
            ).item()
            assert b_got is not None and b_ref is not None
            b_gap = (
                (b_got.grad.float() - b_ref.grad.float()).abs().max() / b_ref.grad.float().abs().max().clamp(min=1e-6)
            ).item()
            assert w_gap < 2e-2 and b_gap < 2e-2, f"V={vocab} dW={w_gap:.3e} dB={b_gap:.3e}"
        if vocab == 200058:
            for _ in range(3):
                h_got.grad = None
                chunked_softcapped_linear_ce(
                    h_got, w_got, None, targets, softcap=30.0, return_metrics=True, chunk_size=1024
                ).loss.backward()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                h_got.grad = None
                chunked_softcapped_linear_ce(
                    h_got, w_got, None, targets, softcap=30.0, return_metrics=True, chunk_size=1024
                ).loss.backward()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / 10 * 1e3
            log(f"  aligned split 2048 x 200,058 fwd+bwd: {ms:.2f} ms (dH rel gap {h_gap:.2e})")


@gpu_test_main(exact_world_size=1, prefix="chunked_head_ce", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "inkling2_bf16_frozen_head",
        lambda: check_triton_parity(
            softcap_in_input_dtype=False, dtype=torch.bfloat16, train_weight=False, train_bias=False
        ),
    )
    record_check(
        checks,
        "inkling2_fp32_trainable_head",
        lambda: check_triton_parity(
            softcap_in_input_dtype=False, dtype=torch.float32, train_weight=True, train_bias=True
        ),
    )
    record_check(
        checks,
        "gemma4_bf16_trainable_weight_only",
        lambda: check_triton_parity(
            softcap_in_input_dtype=True, dtype=torch.bfloat16, train_weight=True, train_bias=False
        ),
    )
    record_check(checks, "edge_cases", check_edge_cases)
    record_check(checks, "zero_host_sync_and_peak_memory", check_zero_host_sync_and_peak_memory)
    record_check(checks, "aligned_split_unaligned_vocab", check_aligned_split_unaligned_vocab)
    return {"checks": checks}


if __name__ == "__main__":
    run()
