"""Parity and edge-case tests for fast raw-text offline tokenization and BFD packing."""

from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict
from tokenizers import AddedToken

from halo.data.preprocessed import fast_text
from halo.data.preprocessed.fast_text import can_use_fast_text_prep
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source, split_train_test
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_CORPUS = [
    "Hello, world! It's 2026 — don't stop; we've, they're, I'm, you'll, she'd, IT'S, WE'LL.",
    "'string 'hello 'r 'S 'RE 'VE 'LL 'D 'M 'T",
    "   leading spaces   and   123456   trailing   ",
    "line1\n   \nline2\r\n\r\n  line3\t\t  42\n",
    "punct!!!   ???...---   \r\n\n   end",
    "Curly \u201cquotes\u201d, apostrophe\u2019s, en\u2013dash, em\u2014dash, ellipsis\u2026",
    "Caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00fcber \u00e1\u00e9\u00ed\u00f3\u00fa \u0101 \u00b0C \u00a9 \u00a3100",
    "Combining e\u0301 and emoji \U0001f680\U0001f525 mixed with ASCII.",
    "Unicode 16 unassigned in Py3.12 \u1c89's and long-s casefold '\u017fx.",
    "Special token <|im_start|>user\nhello<|im_end|> triggers exact HF fallback.",
    "Short doc.",
    " ".join(f"token{i}" for i in range(400)),
    "",
    None,
    "Final line with trailing spaces   ",
]


def _run_with_flag(monkeypatch, enabled: bool, fn):
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1" if enabled else "0")
    return fn()


def test_native_c11_engine_activates_on_qwen3(monkeypatch):
    """Ensure the C11 native engine actually builds and passes equivalence probes (not silently falling back)."""
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    lib = fast_text._get_fast_bpe_lib()
    assert lib is not None, "Expected a working C11 compiler in the test environment"
    eng = fast_text._build_native_bpe_engine(lib, tokenizer)
    assert eng is not None, "Expected native C11 ByteLevel-BPE engine to activate for Qwen3"
    lib.bpe_destroy(eng)


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("num_proc", [1, 2])
def test_fast_tokenize_matches_baseline_bit_for_bit(monkeypatch, append_eos, pack_sequences, num_proc):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    ds = Dataset.from_dict({"text": _CORPUS, "extra_col": list(range(len(_CORPUS)))})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        max_length=64,
        pack_sequences=pack_sequences,
        append_eos=append_eos,
        num_proc=num_proc,
    )

    fast = _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(ds, tokenizer, config, "train"))
    base = _run_with_flag(monkeypatch, False, lambda: tokenize_dataset(ds, tokenizer, config, "train"))

    assert fast.column_names == base.column_names
    assert fast["input_ids"] == base["input_ids"]
    assert fast["attention_mask"] == base["attention_mask"]


def test_hf_fallback_handles_nulls_and_matches_baseline(monkeypatch):
    """Forcing the compilerless HF fallback must handle nullable masks and LPT ordering under TOKENIZERS_PARALLELISM=false."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    texts: list[str | None] = ["short", None, "", "medium length doc " * 5, "\u1c89's"] + [
        f"row {i} " + ("word " * ((i * 7) % 40)) for i in range(25)
    ]
    ds = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=4)

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setattr(fast_text, "_get_fast_bpe_lib", lambda: None)
    fast = _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(ds, tokenizer, config, "train"))
    base = _run_with_flag(monkeypatch, False, lambda: tokenize_dataset(ds, tokenizer, config, "train"))

    assert fast["input_ids"] == base["input_ids"]
    assert fast["attention_mask"] == base["attention_mask"]


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_fast_preprocess_packed_crosses_encode_and_pack_chunk_boundaries(monkeypatch, strategy):
    """Exercise >512 encode chunks and >1,000 accepted-row pack chunks with ties, nulls, and overflow."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    rows: list[str | None] = []
    for i in range(1180):
        if i % 37 == 0:
            rows.append(None)
        elif i % 41 == 0:
            rows.append("")
        elif i % 19 == 0:
            rows.append(" ".join(f"longword{i}_{j}" for j in range(90)))
        else:
            rows.append(f"Doc {i}: " + _CORPUS[i % 11])
    ds = DatasetDict({"train": Dataset.from_dict({"text": rows})})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        max_length=128,
        pack_sequences=True,
        packing_strategy=strategy,
        append_eos=True,
        num_proc=2,
    )

    fast = _run_with_flag(monkeypatch, True, lambda: preprocess_dataset(ds, tokenizer, config))["train"]
    base = _run_with_flag(monkeypatch, False, lambda: preprocess_dataset(ds, tokenizer, config))["train"]

    assert fast.column_names == base.column_names
    assert fast["input_ids"] == base["input_ids"]
    assert fast["seq_lengths"] == base["seq_lengths"]


def test_fast_text_respects_logical_views_split_shuffle_and_select(monkeypatch):
    """Index-mapped views (train_test_split / shuffle / select) must preserve exact logical rows and disjointness."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    raw = Dataset.from_dict({"text": [f"unique_row_marker_{i:04d} payload {i}" for i in range(60)]})
    split = split_train_test(raw, test_size=0.3)
    cfg = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=2)

    fast_res = _run_with_flag(monkeypatch, True, lambda: preprocess_dataset(split, tokenizer, cfg))
    base_res = _run_with_flag(monkeypatch, False, lambda: preprocess_dataset(split, tokenizer, cfg))

    assert fast_res["train"]["input_ids"] == base_res["train"]["input_ids"]
    assert fast_res["test"]["input_ids"] == base_res["test"]["input_ids"]
    train_set = {tuple(x) for x in fast_res["train"]["input_ids"]}
    test_set = {tuple(x) for x in fast_res["test"]["input_ids"]}
    assert train_set.isdisjoint(test_set)

    selected = raw.select([17, 3, 42, 0])
    fast_sel = _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(selected, tokenizer, cfg, "train"))
    base_sel = _run_with_flag(monkeypatch, False, lambda: tokenize_dataset(selected, tokenizer, cfg, "train"))
    assert fast_sel["input_ids"] == base_sel["input_ids"]


def test_normalized_added_token_matches_hf(monkeypatch):
    """An AddedToken with normalized=True in NFD form must match NFC precomposed input identically to HF."""
    tokenizer = copy.deepcopy(load_cached_tokenizer(QWEN3_0_6B))
    tokenizer.add_tokens([AddedToken("zz-e\u0301-zz", normalized=True)])
    ds = Dataset.from_dict({"text": ["before zz-\u00e9-zz after", "plain ascii line"]})
    cfg = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=1)

    fast = _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(ds, tokenizer, cfg, "train"))
    base = _run_with_flag(monkeypatch, False, lambda: tokenize_dataset(ds, tokenizer, cfg, "train"))
    assert fast["input_ids"] == base["input_ids"]


def test_zero_max_length_without_eos_drops_all_rows_like_baseline(monkeypatch):
    """max_length=0 with append_eos=False truncates every row to 0 tokens and raises like baseline."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    ds = Dataset.from_dict({"text": ["hello", "world"]})
    cfg = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=0, append_eos=False, num_proc=1)

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(ds, tokenizer, cfg, "train"))


def test_fast_text_handles_all_rejected_and_empty_datasets_like_baseline(monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    rejected_ds = Dataset.from_dict({"text": ["", None, ""]})
    config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(rejected_ds, tokenizer, config, "train"))

    empty_ds = Dataset(pa.table({"text": pa.array([], type=pa.string())}))
    fast_empty = _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(empty_ds, tokenizer, config, "train"))
    base_empty = _run_with_flag(monkeypatch, False, lambda: tokenize_dataset(empty_ds, tokenizer, config, "train"))
    assert len(fast_empty) == 0
    assert fast_empty.column_names == base_empty.column_names

    pack_cfg = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, pack_sequences=True, num_proc=1
    )
    with pytest.raises(ValueError, match="Cannot pack the train split: it has no rows"):
        _run_with_flag(
            monkeypatch, True, lambda: preprocess_dataset(DatasetDict({"train": empty_ds}), tokenizer, pack_cfg)
        )


def test_fast_text_eligibility_guards(monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    ds = Dataset.from_dict({"text": ["hello"]})
    cfg = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=1)

    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert can_use_fast_text_prep(ds, tokenizer, cfg)

    monkeypatch.setenv("WORLD_SIZE", "2")
    assert not can_use_fast_text_prep(ds, tokenizer, cfg)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "0")
    assert not can_use_fast_text_prep(ds, tokenizer, cfg)
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")

    chat_cfg = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="chat", max_length=64, num_proc=1)
    assert not can_use_fast_text_prep(ds, tokenizer, chat_cfg)

    class _CustomEncodePlus(type(tokenizer)):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    custom = _CustomEncodePlus.__new__(_CustomEncodePlus)
    custom.__dict__.update(tokenizer.__dict__)
    assert not can_use_fast_text_prep(ds, custom, cfg)


def test_fast_parquet_load_avoids_hive_inference_and_fingerprint_aliasing(tmp_path: Path, monkeypatch):
    hive_dir = tmp_path / "split=train"
    hive_dir.mkdir()
    p1 = hive_dir / "a.parquet"
    p2 = hive_dir / "b.parquet"
    Dataset.from_dict({"id": ["a", "b"], "text": ["hello", "world"]}).to_parquet(str(p1))
    Dataset.from_dict({"id": ["c", "d"], "text": ["foo", "bar"]}).to_parquet(str(p2))

    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    fast1 = load_dataset_from_source(str(p1))
    fast2 = load_dataset_from_source(str(p2))
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "0")
    base1 = load_dataset_from_source(str(p1))

    assert isinstance(fast1, DatasetDict) and "train" in fast1
    assert fast1["train"].column_names == base1["train"].column_names
    assert "split" not in fast1["train"].column_names
    assert fast1["train"]["text"] == ["hello", "world"]
    assert fast1["train"]._fingerprint != fast2["train"]._fingerprint

    bad = tmp_path / "corrupt.parquet"
    bad.write_bytes(b"not a parquet file")
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(bad))


def test_coalesce_string_chunks_respects_byte_budget_and_matches_baseline(monkeypatch):
    """Multi-chunk Parquet-like tables coalesce into super-chunks without overflowing 32-bit offsets."""
    c1 = pa.array(["alpha beta", "gamma delta"], type=pa.string())
    c2 = pa.array(["epsilon zeta", "eta theta"], type=pa.string())
    c3 = pa.array(["iota kappa", "lambda mu"], type=pa.string())
    merged = fast_text._coalesce_string_chunks([c1, c2, c3], max_bytes=10_000)
    assert len(merged) == 1 and len(merged[0]) == 6

    bounded = fast_text._coalesce_string_chunks([c1, c2, c3], max_bytes=30)
    assert len(bounded) >= 2 and sum(len(c) for c in bounded) == 6

    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    chunked_ds = Dataset(pa.table({"text": pa.chunked_array([c1, c2, c3])}))
    cfg = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=2)
    monkeypatch.setattr(fast_text, "_SUPER_CHUNK_MAX_BYTES", 30)
    fast = _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(chunked_ds, tokenizer, cfg, "train"))
    base = _run_with_flag(monkeypatch, False, lambda: tokenize_dataset(chunked_ds, tokenizer, cfg, "train"))
    assert fast["input_ids"] == base["input_ids"]


def test_no_temp_shared_object_left_behind(monkeypatch):
    """Compiling the C11 helper must unlink its temp .so immediately (no cross-launch cache)."""
    tmp_dir = Path(tempfile.gettempdir())
    before = {f for f in os.listdir(tmp_dir) if "halo_fast_bpe_" in f}
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    ds = Dataset.from_dict({"text": ["hello world"]})
    cfg = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=1)
    _run_with_flag(monkeypatch, True, lambda: tokenize_dataset(ds, tokenizer, cfg, "train"))
    after = {f for f in os.listdir(tmp_dir) if "halo_fast_bpe_" in f}
    assert after == before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
