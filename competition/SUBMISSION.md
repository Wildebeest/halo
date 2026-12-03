# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @Wildebeest
- Branch of the public fork that holds the final code: opt-hf-data

## What changed and why

Profiling `qwen3-4b-data-processing-cpu16` on 16 pinned CPUs showed that base Halo 1.3.0 spent the majority of CPU time inside `datasets.map` forked-process serialization, Oniguruma regex pre-tokenization, single-threaded fallback under `TOKENIZERS_PARALLELISM=false`, and Python/TRL best-fit-decreasing (BFD) packing overhead. We added an in-memory, zero-copy PyArrow text preparation path (`halo/data/preprocessed/fast_text.py`) backed by a pure C11/pthreads ByteLevel-BPE encoder and zero-allocation counting-sort BFD packer (`halo/data/preprocessed/_fast_bpe.c`), wired into `halo/data/preprocessed/tokenization.py`, `halo/data/preprocessed/preparation.py`, `halo/data/preprocessed/prepare_dataset_tool.py`, and `halo/data/pipeline/coordinated_map.py`. We also added direct memory-mapped PyArrow Parquet loading (`halo/data/sources/loading.py`) and overlapped tokenizer loading, C11 library warm-up, and dataset loading for local text bakes. A strict runtime eligibility and equivalence guard routes non-ASCII/special-token rows through a load-balanced multi-threaded HuggingFace fallback and falls back unchanged to stock `Dataset.map` when disabled (`HALO_FAST_TEXT_PREP=0`) or ineligible, preserving bit-for-bit output identity across the full pinned sample and passing all four `compare.py` checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).

## Result

- **Headline (geometric mean over 1 of 1 points):** `2,392.6` → **`26,157.5` rows/s** (**`10.9328×` / `+993.28%`**, outside noise)
- **Conditions:** CPU only (16 map workers on CPUs 0-15, Modal), `Qwen/Qwen3-4B-Instruct-2507`, reference row `qwen3-4b-data-processing-cpu16` (`HuggingFaceFW/fineweb-edu`, `sample-10BT`), cold run of the whole sample per launch, 1 discarded warm-up launch per side, 3 interleaved repeats per side, seed `null`, base `2e91de0e3aab1387d608845ecc3ec119c7924775`
- **Launch-to-exit median (base / head, warm-up head):** `69.4 s` / `29.6 s` (`33.9 s` warm-up; saves `38.0 s` in the clock and `39.8 s` launch-to-exit; warm-up/median clock ratio `1.00`)

| Point | Base (rows/s) | Head (rows/s) |
|---|---:|---:|
| whole sample | 2,392.6 | 26,157.5 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Requires **1** slot (`run.gpus: 1` per the CPU preparation row rule; runs CPU-only on **16 cores, Modal**) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`; takes **2 minutes** from an empty scratch root and HuggingFace cache (no HF token required). Full 3-repeat results are committed in `competition/results/qwen3-4b-data-processing-cpu16/result.json`.

## What it builds on

Nothing beyond Halo 1.3.0 and its bundled PyArrow/HuggingFace dependencies.

## Limits

The native C11 ByteLevel-BPE path targets single-process text dataset preparation with unmodified HuggingFace fast ByteLevel-BPE tokenizers matching Qwen2/Qwen3 or Llama-3/Muse/Nemotron pre-tokenizer patterns (requiring a C11 compiler on `PATH` for the process-private build). Rows containing non-ASCII characters outside the BMP NFC-safe table, added/special token strings, or invalid UTF-8 route automatically to a parallel HuggingFace tokenizer fallback. Multi-rank distributed preparation, chat/preference/multimodal datasets, and SentencePiece/Unigram tokenizers fall back unchanged to stock `Dataset.map`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Wildebeest, 2026-12-01
