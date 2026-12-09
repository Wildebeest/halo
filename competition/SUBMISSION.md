# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @Wildebeest
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

Profiling `muse-glimmer-30b-sft-lora-1gpu` on 1× B200 showed that base Halo 1.3.0 was bottlenecked by full-vocabulary softcapped logit materialization, full-layer activation recomputation across all decoder layers even with large VRAM headroom, per-projection dropped activation copies across the seven LoRA linear projections per layer, and hundreds of small memory-bound RMSNorm, residual, QK-Norm/RoPE, sigmoid-gate, and SwiGLU launches per step. We replaced these hot paths with five modular, load-time-warmed Triton and model-layer passes: (1) 128-bit vectorized Triton `CenteredRMSNorm`, `MuseGlimmerRMSNorm`, and fused post-norm residual/pre-norm sandwich kernels preserving bf16 residual rounding (`halo/kernels/muse_norms.py`); (2) unpredicated 128-bit Triton exact-bf16 SwiGLU, attention sigmoid gate, fused QK-Norm + RoPE/NoPE, and zero-`z` `native_dropout` frozen-base LoRA combine sharing `x` and a 1-byte dropout mask (`halo/kernels/muse_ops.py`); (3) host-sync-free chunked softcapped linear cross-entropy (`halo/kernels/chunked_head_ce.py`, `halo/trainers/sft.py`); (4) adaptive whole/selective-MLP gradient checkpointing gated on live GPU memory headroom with a runtime safety valve (`halo/models/families/muse_glimmer.py`, `halo/models/gradient_checkpointing.py`); and (5) clean model-preparation wiring and load-time warmup (`halo/model_loading/model_preparation.py`). All optimizations preserve training semantics and pass all seven `compare.py` parity checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) on every repeat.

## Result

- **Headline (geometric mean over the 11 measured points both sides fit):** `3,848.6` → **`6,985.1` tokens/s/GPU** (**`1.8150×` / `+81.50%`**, all 11 points outside noise, zero slowdowns)
- **Conditions:** 1× NVIDIA B200, `meta-models/Muse-Glimmer-30B`, reference row `muse-glimmer-30b-sft-lora-1gpu` (`HuggingFaceH4/ultrachat_200k`, `train_sft`), 25 steps, 1 discarded warm-up launch per side, 3 interleaved repeats per side, seed `42`, base `2e91de0e3aab1387d608845ecc3ec119c7924775`

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak VRAM base / head (GiB) |
|---|---:|---:|---:|
| seq 1k, batch 1 | 2,714.2 | 6,454.4 | 61.0 / 73.0 |
| seq 1k, largest batch that fits (32) | 3,995.6 | 6,867.5 | 165.9 / 153.5 |
| seq 2k, batch 1 | 3,580.3 | 7,946.7 | 64.4 / 88.3 |
| seq 2k, largest batch that fits (16) | 3,941.8 | 6,776.9 | 165.9 / 153.5 |
| seq 4k, batch 1 | 3,903.2 | 8,518.6 | 71.2 / 118.2 |
| seq 4k, largest batch that fits (8) | 4,016.0 | 6,662.9 | 165.9 / 153.5 |
| seq 8k, batch 1 | 4,065.1 | 8,069.3 | 84.7 / 154.6 |
| seq 8k, largest batch that fits (4) | 4,164.6 | 6,560.3 | 165.9 / 153.5 |
| seq 16k, batch 1 | 4,109.4 | 6,855.9 | 111.8 / 159.2 |
| seq 16k, largest batch that fits (2) | 4,127.5 | 6,407.5 | 165.9 / 153.5 |
| seq 32k, batch 1 | 3,982.9 | 6,130.1 | 165.9 / 153.5 |
| seq 32k, largest batch that fits (1) | 3,982.9 | 6,130.1 | 165.9 / 153.5 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires **1× NVIDIA B200** inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`; takes **6 minutes** from an empty scratch root and HuggingFace cache (no HF token required). Full 12-point × 3-repeat results are committed in `competition/results/muse-glimmer-30b-sft-lora-1gpu/result.json`.

## What it builds on

Nothing beyond Halo 1.3.0 and its bundled PyTorch/Triton dependencies.

## Limits

Fused Triton kernels target CUDA tensors and fall back automatically to stock PyTorch on CPU or when deterministic algorithms are enabled with trainable RMSNorm weights. The zero-`z` frozen-base LoRA fast path applies to single-adapter contiguous BF16/FP32 LoRA linear layers with standard dropout and forward semantics and falls back cleanly otherwise. Adaptive whole/selective-MLP gradient checkpointing activates only when chunked CE is enabled without KV cache or CPU offload, guarded by a live memory safety valve. Multi-GPU FSDP2/TP2/CP2/PP and Hopper (H100/H200) or RTX 6000 PRO speedups were not benchmarked (CPU tests cover TP2, CP2, PP, and multimodal paths).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Wildebeest, 2026-12-01
