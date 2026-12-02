# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @Wildebeest
- Branch of the public fork that holds the final code: work

## What changed and why

Profiling `inkling2-mini-sft-lora-1gpu` on 1× B200 showed that base Halo 1.3.0 was dominated by full-vocabulary logit materialization, host-syncing cross-entropy, FlexAttention overhead for Inkling 2's relative position bias and sinks, unfused MoE `SoftcappedSwiGLU`, and hundreds of small memory-bound elementwise/conv/norm launches per step. We replaced these hot paths with seven modular, load-time-warmed Triton and model-layer passes: (1) host-sync-free chunked softcapped linear cross-entropy with zero-copy 16-aligned vocabulary splitting (`halo/kernels/chunked_head_ce.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/trainers/sft.py`); (2) custom Blackwell-tuned Triton FlashAttention with `ReversedCompactBias` and fused attention sinks, backed by exact batched FlexAttention fallback (`halo/kernels/inkling2_attention.py`, `halo/models/families/inkling2.py`); (3) fused packed `SoftcappedSwiGLU` for MoE experts (`halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`); (4) fused streaming `AttentionResidual` with fused backward prep and shared normalized block-state reuse (`halo/kernels/attention_residual.py`); (5) fused 16-aligned static/dynamic `ShortConv` (`halo/kernels/short_conv.py`); (6) fused streaming `Inkling2LoopMessageGate` (`halo/kernels/message_gate.py`); and (7) multi-row exact-D fused `L2Clip`, `UnweightedRMSNorm`, and `GatedOutputProjection` kernels (`halo/kernels/l2_clip.py`). All optimizations preserve training semantics and pass all seven `compare.py` parity checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) on every repeat.

## Result

- **Headline (geometric mean over the 9 points both sides fit):** `3,549.2` → **`8,840.0` tokens/s/GPU** (**`2.4907×` / `+149.07%`**, all 9 points outside noise, zero slowdowns)
- **Conditions:** 1× NVIDIA B200, `thinkingmachines/Inkling-2-Mini`, reference row `inkling2-mini-sft-lora-1gpu` (`HuggingFaceH4/ultrachat_200k`, `train_sft`), 25 steps, 1 discarded warm-up launch per side, 3 interleaved repeats per side, seed `42`, base `2ffbfc15639dc288163214618e17a2e76d63c1fa`

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak VRAM base / head (GiB) |
|---|---:|---:|---:|
| seq 1k, batch 1 | 2,344.1 | 2,925.2 | 53.6 / 50.8 |
| seq 1k, largest batch that fits (16) | 3,653.7 | 12,786.6 | 119.1 / 73.4 |
| seq 2k, batch 1 | 3,393.6 | 5,885.1 | 58.0 / 52.2 |
| seq 2k, largest batch that fits (12) | 3,823.9 | 12,264.9 | 154.1 / 85.5 |
| seq 4k, batch 1 | 3,797.5 | 8,975.8 | 66.7 / 55.3 |
| seq 4k, largest batch that fits (7) | 3,928.5 | 11,792.9 | 171.5 / 91.5 |
| seq 8k, batch 1 | 3,836.1 | 10,260.5 | 84.2 / 61.3 |
| seq 8k, largest batch that fits (3) | 3,879.6 | 11,130.2 | 154.1 / 85.5 |
| seq 16k, batch 1 | 3,621.8 | 10,101.3 | 119.1 / 73.4 |
| seq 16k, largest batch that fits (1) | 3,621.8 | 10,101.3 | 119.1 / 73.4 |
| seq 32k, batch 1 / largest batch (1) | OOM (does not fit) | 8,954.3 | - / 97.6 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x16
```

Requires **1× NVIDIA B200** inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`; takes **3 minutes** from an empty scratch root and HuggingFace cache (no HF token required). Full 12-point × 3-repeat results are committed in `competition/results/inkling2-mini-sft-lora-1gpu/result.json`.

## What it builds on

Nothing beyond Halo 1.3.0 and its bundled PyTorch/Triton/Liger dependencies.

## Limits

Custom Triton FlashAttention targets BF16 CUDA tensors on SM80+/Blackwell GPUs and falls back to exact batched FlexAttention on FP32, CPU, or deterministic backward mode. Specialized multi-row `L2Clip`/`UnweightedRMSNorm` fast kernels cover `D` in `{16, 32, 64, 128}` and 16-aligned `ShortConv` fast kernels cover `C % 16 == 0`, falling back to generic fused Triton kernels for other widths. End-to-end 4-GPU EP4 training on `inkling2-small-sft-lora-ep4` and Hopper (H100/H200) or RTX 6000 PRO GPUs were not benchmarked.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Wildebeest, 2026-12-01
