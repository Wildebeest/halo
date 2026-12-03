"""Fast raw-text offline tokenization and BFD packing over zero-copy PyArrow buffers with native C11 BPE."""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    coordinated_pack,
    resolve_map_num_proc,
    run_load_rank_first,
)
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.env import env_flag
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.runtime.ranks import launcher_global_world_size

try:
    import orjson
except ImportError:
    orjson = None

logger = logging.getLogger(__name__)

_I32_MAX = (1 << 31) - 1
_CHUNK_TOKEN_LIMIT = 1 << 30
_SUPER_CHUNK_MAX_BYTES = 1_500_000_000
_NO_TRUNCATION = -1

# Exact pre-tokenizer regex patterns handled natively by the C11 UTF-8 scanner -> max_digit_run.
_SUPPORTED_BPE_REGEXES = {
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): 1,
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): 3,
}

# Unicode White_Space codepoints in the BMP, matching Oniguruma / fancy-regex `\s`.
_BMP_WHITESPACE_CPS = frozenset(
    {
        0x0009,
        0x000A,
        0x000B,
        0x000C,
        0x000D,
        0x0020,
        0x0085,
        0x00A0,
        0x1680,
        0x2000,
        0x2001,
        0x2002,
        0x2003,
        0x2004,
        0x2005,
        0x2006,
        0x2007,
        0x2008,
        0x2009,
        0x200A,
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
    }
)

_EQUIVALENCE_PROBES = (
    "Hello, world! It's 2026 — don't stop; we've, they're, I'm, you'll, she'd, IT'S, WE'LL.",
    "'string 'hello 'r 'S 'RE 'VE 'LL 'D 'M 'T",
    "   leading spaces   and   123456   trailing   ",
    "line1\n   \nline2\r\n\r\n  line3\t\t  42\n",
    "punct!!!   ???...---   \r\n\n   end",
    "Curly \u201cquotes\u201d, apostrophe\u2019s, en\u2013dash, em\u2014dash, ellipsis\u2026",
    "Caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00fcber \u00e1\u00e9\u00ed\u00f3\u00fa \u0101 \u00b0C \u00a9 \u00a3100",
    "Combining e\u0301 and emoji \U0001f680\U0001f525 mixed with ASCII.",
    "\u1c89's and '\u017fx Unicode version / casefold boundaries.",
    "def f(x):\n    return x * 2 + 1234567890  # comment\n",
    " ",
    "\n",
    "a",
)


class _BatchResult(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.POINTER(ctypes.c_int32)),
        ("num_ids", ctypes.c_int64),
        ("id_offs", ctypes.POINTER(ctypes.c_int64)),
        ("num_rows", ctypes.c_int64),
        ("seq_lens", ctypes.POINTER(ctypes.c_int32)),
        ("num_seq_lens", ctypes.c_int64),
        ("sl_offs", ctypes.POINTER(ctypes.c_int64)),
        ("fallback_indices", ctypes.POINTER(ctypes.c_int32)),
        ("num_fallbacks", ctypes.c_int64),
    ]


class _OwnedBatchResult:
    """Keeps a C-allocated ``_BatchResult`` alive while zero-copy PyArrow buffers reference it."""

    def __init__(self, lib: ctypes.CDLL, ptr: ctypes.POINTER(_BatchResult)) -> None:
        self._lib = lib
        self._ptr = ptr

    @property
    def contents(self) -> _BatchResult:
        return self._ptr.contents

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            self._lib.bpe_free_result(ptr)


_lib_lock = threading.Lock()
_lib_instance: ctypes.CDLL | None = None
_lib_done = False
_lib_thread: threading.Thread | None = None
_bmp_lock = threading.Lock()
_bmp_cls_table: np.ndarray | None = None


def fast_text_prep_enabled() -> bool:
    """Whether the accelerated raw-text preparation path is enabled (``HALO_FAST_TEXT_PREP``, default on)."""
    return env_flag("HALO_FAST_TEXT_PREP", default=True)


def _compile_fast_bpe_lib() -> ctypes.CDLL | None:
    """Compile ``_fast_bpe.c`` into a process-private shared object, load it, and unlink immediately."""
    compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not compiler:
        logger.debug("No C compiler found on PATH; fast text preparation will use HF tokenizers backend.")
        return None
    src = Path(__file__).with_name("_fast_bpe.c")
    if not src.is_file():
        return None
    so_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="halo_fast_bpe_", suffix=".so", delete=False) as tmp:
            so_path = tmp.name
        cmd = [compiler, "-O2", "-std=c11", "-shared", "-fPIC", "-pthread", str(src), "-o", so_path]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            logger.debug("Compiling _fast_bpe.c failed (rc=%d): %s", proc.returncode, proc.stderr[:400])
            return None
        lib = ctypes.CDLL(so_path)
        _configure_lib_signatures(lib)
        return lib
    except OSError as exc:
        logger.debug("Could not load compiled _fast_bpe.c: %s", exc)
        return None
    finally:
        if so_path:
            with contextlib.suppress(OSError):
                os.unlink(so_path)


def _configure_lib_signatures(lib: ctypes.CDLL) -> None:
    lib.bpe_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.bpe_create.restype = ctypes.c_void_p
    lib.bpe_destroy.argtypes = [ctypes.c_void_p]
    lib.bpe_destroy.restype = None
    lib.bpe_free_result.argtypes = [ctypes.POINTER(_BatchResult)]
    lib.bpe_free_result.restype = None
    lib.bpe_encode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_encode_batch.restype = ctypes.POINTER(_BatchResult)
    lib.bpe_splice_parallel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.bpe_splice_parallel.restype = None
    lib.bpe_parallel_fill_u8.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
    lib.bpe_parallel_fill_u8.restype = None
    lib.bpe_pack_bfd_chunks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_pack_bfd_chunks.restype = ctypes.POINTER(_BatchResult)


def _get_bmp_cls_table() -> np.ndarray:
    """65,536-byte BMP character-class + NFC-safety table, built once per process.

    Unassigned codepoints (``Cn``, which can be assigned in newer Unicode tables shipped by Oniguruma) and
    non-ASCII characters that case-fold to ASCII (such as ``U+017F`` long s) are left without the safe bit so
    any document containing them routes to exact HF ``tokenizers``.
    """
    global _bmp_cls_table
    if _bmp_cls_table is not None:
        return _bmp_cls_table
    with _bmp_lock:
        if _bmp_cls_table is not None:
            return _bmp_cls_table
        unsafe_starters: set[int] = set()
        for cp in range(0x10000):
            decomp = unicodedata.decomposition(chr(cp))
            if decomp and not decomp.startswith("<"):
                parts = [int(x, 16) for x in decomp.split()]
                if len(parts) == 2 and unicodedata.combining(chr(parts[1])) == 0:
                    unsafe_starters.add(parts[0])
                    unsafe_starters.add(parts[1])
        table = np.zeros(65536, dtype=np.uint8)
        for cp in range(65536):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            ch = chr(cp)
            cat = unicodedata.category(ch)
            flags = 0
            if cat[0] == "L":
                flags |= 1
            elif cat[0] == "N":
                flags |= 2
            if cp in _BMP_WHITESPACE_CPS:
                flags |= 4
            folds_to_ascii = cp >= 0x80 and ch.casefold().isascii()
            if (
                cat != "Cn"
                and not folds_to_ascii
                and unicodedata.combining(ch) == 0
                and unicodedata.normalize("NFC", ch) == ch
                and not (0x1100 <= cp <= 0x11FF)
                and cp not in unsafe_starters
            ):
                flags |= 8
            table[cp] = flags
        _bmp_cls_table = table
        return table


def _prewarm_worker() -> None:
    global _lib_instance, _lib_done
    lib = _compile_fast_bpe_lib()
    _get_bmp_cls_table()
    with _lib_lock:
        _lib_instance = lib
        _lib_done = True


def prewarm_fast_bpe_library() -> None:
    """Kick off C11 BPE library compilation and BMP table construction on a background thread."""
    global _lib_thread
    if not fast_text_prep_enabled() or _lib_done:
        return
    with _lib_lock:
        if _lib_done or _lib_thread is not None:
            return
        thread = threading.Thread(target=_prewarm_worker, name="halo-fast-bpe-init", daemon=True)
        _lib_thread = thread
        thread.start()


def _get_fast_bpe_lib() -> ctypes.CDLL | None:
    global _lib_instance, _lib_done
    if _lib_done:
        return _lib_instance
    with _lib_lock:
        thread = _lib_thread
    if thread is not None:
        thread.join()
        return _lib_instance
    lib = _compile_fast_bpe_lib()
    with _lib_lock:
        if not _lib_done:
            _lib_instance = lib
            _lib_done = True
        return _lib_instance


def _gpt2_byte_to_unicode_chars() -> list[str]:
    """256 single-character strings matching GPT-2 / HuggingFace ByteLevel byte-to-unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    out = [""] * 256
    for b, c in zip(bs, cs, strict=True):
        out[b] = chr(c)
    return out


def _extract_native_bpe_spec(tokenizer: PreTrainedTokenizer) -> tuple[dict[str, Any], int, bool] | None:
    """Return ``(parsed_json, max_digit_run, check_nfc)`` when ``tokenizer`` matches the native C11 ByteLevel-BPE
    contract, else None."""
    raw = tokenizer.backend_tokenizer.to_str()
    tj = orjson.loads(raw) if orjson is not None else json.loads(raw)

    model = tj.get("model") or {}
    if model.get("type") != "BPE":
        return None
    if model.get("dropout") is not None:
        return None
    if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix") or model.get("ignore_merges"):
        return None

    normalizer = tj.get("normalizer")
    if normalizer is None:
        check_nfc = False
    elif normalizer == {"type": "NFC"}:
        check_nfc = True
    else:
        return None

    pre_tok = tj.get("pre_tokenizer") or {}
    if pre_tok.get("type") != "Sequence":
        return None
    steps = pre_tok.get("pretokenizers") or []
    if len(steps) != 2:
        return None
    split_pt, byte_pt = steps
    if split_pt.get("type") != "Split" or split_pt.get("behavior") != "Isolated" or split_pt.get("invert"):
        return None
    pattern = split_pt.get("pattern") or {}
    regex = pattern.get("Regex")
    if regex not in _SUPPORTED_BPE_REGEXES:
        return None
    if byte_pt.get("type") != "ByteLevel" or byte_pt.get("add_prefix_space") or byte_pt.get("use_regex"):
        return None

    post_proc = tj.get("post_processor")
    if post_proc is not None and post_proc.get("type") != "ByteLevel":
        return None

    return tj, _SUPPORTED_BPE_REGEXES[regex], check_nfc


def _collect_added_token_bytes(added_tokens: list[dict[str, Any]], check_nfc: bool) -> list[bytes]:
    """Literal UTF-8 spellings plus NFC-normalized forms so normalized added tokens always trigger HF fallback."""
    seen: set[bytes] = set()
    out: list[bytes] = []
    for entry in added_tokens:
        content = entry.get("content")
        if not content:
            continue
        variants = (content, unicodedata.normalize("NFC", content)) if check_nfc else (content,)
        for text in variants:
            encoded = text.encode("utf-8")
            if encoded and encoded not in seen:
                seen.add(encoded)
                out.append(encoded)
    return out


def _build_native_bpe_engine(lib: ctypes.CDLL, tokenizer: PreTrainedTokenizer) -> int | None:
    """Create and equivalence-verify a C11 BPE engine for ``tokenizer``, or return None to fall back to HF."""
    spec = _extract_native_bpe_spec(tokenizer)
    if spec is None:
        return None
    tj, max_digit_run, check_nfc = spec
    model = tj["model"]
    vocab: dict[str, int] = model.get("vocab") or {}
    if not vocab or max(vocab.values()) >= _I32_MAX:
        return None

    byte_chars = _gpt2_byte_to_unicode_chars()
    try:
        byte_to_id = np.array([vocab[ch] for ch in byte_chars], dtype=np.int32)
    except KeyError:
        return None

    raw_merges = model.get("merges") or []
    n_merges = len(raw_merges)
    try:
        if n_merges > 0 and isinstance(raw_merges[0], str):
            pairs = [m.split(" ", 1) for m in raw_merges]
            m_left = np.fromiter((vocab[a] for a, _ in pairs), dtype=np.int32, count=n_merges)
            m_right = np.fromiter((vocab[b] for _, b in pairs), dtype=np.int32, count=n_merges)
            m_out = np.fromiter((vocab[a + b] for a, b in pairs), dtype=np.int32, count=n_merges)
        else:
            m_left = np.fromiter((vocab[m[0]] for m in raw_merges), dtype=np.int32, count=n_merges)
            m_right = np.fromiter((vocab[m[1]] for m in raw_merges), dtype=np.int32, count=n_merges)
            m_out = np.fromiter((vocab[m[0] + m[1]] for m in raw_merges), dtype=np.int32, count=n_merges)
    except (KeyError, ValueError, IndexError):
        return None

    added_list = _collect_added_token_bytes(tj.get("added_tokens") or [], check_nfc)
    added_bytes = b"".join(added_list)
    added_buf = np.frombuffer(added_bytes, dtype=np.uint8) if added_bytes else np.zeros(1, dtype=np.uint8)
    added_offs = np.zeros(len(added_list) + 1, dtype=np.int32)
    pos = 0
    for i, ab in enumerate(added_list):
        pos += len(ab)
        added_offs[i + 1] = pos

    bmp_cls = _get_bmp_cls_table()
    eng = lib.bpe_create(
        byte_to_id.ctypes.data,
        bmp_cls.ctypes.data,
        m_left.ctypes.data if n_merges > 0 else 0,
        m_right.ctypes.data if n_merges > 0 else 0,
        m_out.ctypes.data if n_merges > 0 else 0,
        n_merges,
        max_digit_run,
        1 if check_nfc else 0,
        added_buf.ctypes.data,
        added_offs.ctypes.data,
        len(added_list),
    )
    if not eng:
        return None

    if not _verify_native_engine_equivalence(lib, eng, tokenizer, added_list):
        lib.bpe_destroy(eng)
        return None
    return eng


def _verify_native_engine_equivalence(
    lib: ctypes.CDLL,
    eng: int,
    tokenizer: PreTrainedTokenizer,
    added_list: list[bytes],
) -> bool:
    """Confirm bit-identical token IDs against the public HF tokenizer call on a diverse probe set (<2 ms)."""
    probes = list(_EQUIVALENCE_PROBES)
    if added_list:
        sample_added = " ".join(ab.decode("utf-8", errors="ignore") for ab in added_list[:4])
        probes.append(f"prefix {sample_added} suffix")
    probe_arr = pa.array(probes, type=pa.string())
    ids_arr, offs_np, _owner = _encode_arrow_chunk_native(
        lib, eng, probe_arr, tokenizer.backend_tokenizer, eos_id=-1, max_length=_NO_TRUNCATION, num_threads=1
    )
    ids_np = ids_arr.to_numpy(zero_copy_only=False)
    for i, probe in enumerate(probes):
        expected = tokenizer(probe, add_special_tokens=False, truncation=False)["input_ids"]
        got = ids_np[int(offs_np[i]) : int(offs_np[i + 1])].tolist()
        if got != expected:
            logger.warning(
                "Native fast BPE probe mismatch on probe %d for %s; falling back to HF tokenizers.",
                i,
                getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
            )
            return False
    return True


def _foreign_i32_array(ptr: Any, length: int, owner: Any) -> pa.Array:
    if length == 0:
        return pa.array([], type=pa.int32())
    buf = pa.foreign_buffer(ctypes.addressof(ptr.contents), length * 4, base=owner)
    return pa.Array.from_buffers(pa.int32(), length, [None, buf])


def _build_list_array_i32(ids_arr: pa.Array, offs_i64: np.ndarray) -> pa.Array | pa.ChunkedArray:
    """Build ``list<int32>`` (single array when total tokens fit in int32 offsets, else safely chunked)."""
    n_rows = len(offs_i64) - 1
    if n_rows == 0:
        return pa.array([], type=pa.list_(pa.int32()))
    total = int(offs_i64[-1])
    if total <= _I32_MAX:
        return pa.ListArray.from_arrays(pa.array(offs_i64.astype(np.int32, copy=False)), ids_arr)
    chunks: list[pa.Array] = []
    start_row = 0
    while start_row < n_rows:
        base_tok = int(offs_i64[start_row])
        end_row = int(np.searchsorted(offs_i64, base_tok + _CHUNK_TOKEN_LIMIT, side="right")) - 1
        if end_row <= start_row:
            end_row = start_row + 1
        end_tok = int(offs_i64[end_row])
        local_offs = (offs_i64[start_row : end_row + 1] - base_tok).astype(np.int32, copy=False)
        chunks.append(pa.ListArray.from_arrays(pa.array(local_offs), ids_arr.slice(base_tok, end_tok - base_tok)))
        start_row = end_row
    return pa.chunked_array(chunks, type=pa.list_(pa.int32()))


def _build_mask_array_i8(
    lib: ctypes.CDLL | None,
    offs_i64: np.ndarray,
    num_threads: int,
) -> pa.Array | pa.ChunkedArray:
    """Build all-ones ``list<int8>`` ``attention_mask`` aligned to ``offs_i64``."""
    n_rows = len(offs_i64) - 1
    if n_rows == 0:
        return pa.array([], type=pa.list_(pa.int8()))
    total = int(offs_i64[-1])
    buf = pa.allocate_buffer(total)
    if total > 0:
        if lib is not None:
            lib.bpe_parallel_fill_u8(buf.address, total, 1, num_threads)
        else:
            np.frombuffer(buf, dtype=np.int8)[:] = 1
    vals_arr = pa.Array.from_buffers(pa.int8(), total, [None, buf])
    if total <= _I32_MAX:
        return pa.ListArray.from_arrays(pa.array(offs_i64.astype(np.int32, copy=False)), vals_arr)
    chunks: list[pa.Array] = []
    start_row = 0
    while start_row < n_rows:
        base_tok = int(offs_i64[start_row])
        end_row = int(np.searchsorted(offs_i64, base_tok + _CHUNK_TOKEN_LIMIT, side="right")) - 1
        if end_row <= start_row:
            end_row = start_row + 1
        end_tok = int(offs_i64[end_row])
        local_offs = (offs_i64[start_row : end_row + 1] - base_tok).astype(np.int32, copy=False)
        chunks.append(pa.ListArray.from_arrays(pa.array(local_offs), vals_arr.slice(base_tok, end_tok - base_tok)))
        start_row = end_row
    return pa.chunked_array(chunks, type=pa.list_(pa.int8()))


def _encode_batch_hf(fast_tok: Any, texts: list[str], num_threads: int) -> list[Any]:
    """Encode ``texts`` with HF ``tokenizers`` without mutating process-wide environment variables.

    When Rayon is disabled via ``TOKENIZERS_PARALLELISM=false`` (Halo's import-time default to keep ``fork()``
    safe), fan small sub-batches across a ``ThreadPoolExecutor`` so Rust releases the GIL across all
    ``num_threads`` pinned CPUs without touching process-wide env state.
    """
    if not texts:
        return []
    if num_threads <= 1 or len(texts) == 1:
        return [fast_tok.encode(text, add_special_tokens=False) for text in texts]
    rayon_off = os.environ.get("TOKENIZERS_PARALLELISM", "").strip().lower() in ("0", "false", "no", "off")
    if not rayon_off:
        return fast_tok.encode_batch_fast(texts, add_special_tokens=False)
    # Sort descending by UTF-8 length for LPT scheduling so long documents never create a tail straggler,
    # then scatter back to the exact original order.
    order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]), reverse=True)
    batch_size = 8
    batches = [[texts[idx] for idx in order[s : s + batch_size]] for s in range(0, len(order), batch_size)]
    workers = min(num_threads, len(batches))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        encoded_batches = list(pool.map(lambda b: fast_tok.encode_batch_fast(b, add_special_tokens=False), batches))
    results: list[Any] = [None] * len(texts)
    pos = 0
    for batch_res in encoded_batches:
        for enc in batch_res:
            results[order[pos]] = enc
            pos += 1
    return results


def _encode_arrow_chunk_native(
    lib: ctypes.CDLL,
    eng: int,
    text_arr: pa.Array,
    fast_tok: Any,
    *,
    eos_id: int,
    max_length: int,
    num_threads: int,
) -> tuple[pa.Array, np.ndarray, Any]:
    """Encode one Arrow string array with the C11 BPE engine, splicing HF fallback rows in parallel."""
    bufs = text_arr.buffers()
    null_ptr = bufs[0].address if bufs[0] is not None else 0
    off_ptr = bufs[1].address
    data_ptr = bufs[2].address if bufs[2] is not None else 0
    off_is_64 = 1 if pa.types.is_large_string(text_arr.type) else 0
    if text_arr.offset != 0:
        off_ptr += text_arr.offset * (8 if off_is_64 else 4)

    raw_ptr = lib.bpe_encode_batch(
        eng,
        data_ptr,
        off_ptr,
        off_is_64,
        null_ptr,
        text_arr.offset,
        len(text_arr),
        eos_id,
        max_length,
        num_threads,
    )
    if not raw_ptr:
        raise MemoryError("Native BPE encoder allocation failed")
    owned = _OwnedBatchResult(lib, raw_ptr)
    r = owned.contents
    n_rows = int(r.num_rows)
    n_ids = int(r.num_ids)
    n_fb = int(r.num_fallbacks)
    nat_offs = np.ctypeslib.as_array(r.id_offs, shape=(n_rows + 1,))

    if n_fb == 0:
        return _foreign_i32_array(r.ids, n_ids, owned), nat_offs.copy(), owned

    fb_idx = np.ctypeslib.as_array(r.fallback_indices, shape=(n_fb,)).copy()
    fb_texts = text_arr.take(pa.array(fb_idx, type=pa.int32())).to_pylist()
    fb_encs = _encode_batch_hf(fast_tok, fb_texts, num_threads)

    cap = max(0, max_length - 1 if eos_id >= 0 else max_length) if max_length >= 0 else 0
    fb_offs = np.empty(n_fb + 1, dtype=np.int64)
    fb_offs[0] = 0
    fb_slices: list[list[int]] = []
    total_fb_ids = 0
    for i, enc in enumerate(fb_encs):
        ids = enc.ids
        if max_length >= 0 and len(ids) > cap:
            ids = ids[:cap]
        fb_slices.append(ids)
        total_fb_ids += len(ids) + (1 if eos_id >= 0 else 0)
        fb_offs[i + 1] = total_fb_ids

    fb_flat = np.empty(max(1, total_fb_ids), dtype=np.int32)
    pos = 0
    for ids in fb_slices:
        k = len(ids)
        if k > 0:
            fb_flat[pos : pos + k] = ids
            pos += k
        if eos_id >= 0:
            fb_flat[pos] = eos_id
            pos += 1

    row_lens = np.diff(nat_offs)
    row_lens[fb_idx] = np.diff(fb_offs)
    new_offs = np.empty(n_rows + 1, dtype=np.int64)
    new_offs[0] = 0
    np.cumsum(row_lens, out=new_offs[1:])
    total_ids = int(new_offs[-1])

    out_buf = pa.allocate_buffer(total_ids * 4)
    if total_ids > 0:
        lib.bpe_splice_parallel(
            ctypes.addressof(r.ids.contents) if n_ids > 0 else 0,
            nat_offs.ctypes.data,
            fb_flat.ctypes.data,
            fb_offs.ctypes.data,
            fb_idx.ctypes.data,
            n_fb,
            new_offs.ctypes.data,
            n_rows,
            out_buf.address,
            num_threads,
        )
    out_arr = pa.Array.from_buffers(pa.int32(), total_ids, [None, out_buf])
    return out_arr, new_offs, out_buf


def _encode_arrow_chunk_hf(
    text_arr: pa.Array,
    fast_tok: Any,
    *,
    eos_id: int,
    max_length: int,
    num_threads: int,
) -> tuple[pa.Array, np.ndarray, Any]:
    """Fast HF ``tokenizers`` fallback for non-ByteLevel-BPE tokenizers or compilerless hosts."""
    valid_mask = pc.fill_null(pc.and_(pc.is_valid(text_arr), pc.greater(pc.utf8_length(text_arr), 0)), False)
    valid_texts = pc.filter(text_arr, valid_mask).to_pylist()
    if not valid_texts:
        return pa.array([], type=pa.int32()), np.zeros(len(text_arr) + 1, dtype=np.int64), None

    encs = _encode_batch_hf(fast_tok, valid_texts, num_threads)
    cap = max(0, max_length - 1 if eos_id >= 0 else max_length) if max_length >= 0 else 0
    valid_lens = np.empty(len(encs), dtype=np.int64)
    total = 0
    for i, e in enumerate(encs):
        k = len(e.ids)
        if max_length >= 0 and k > cap:
            k = cap
        row_len = k + (1 if eos_id >= 0 else 0)
        valid_lens[i] = row_len
        total += row_len

    out_buf = pa.allocate_buffer(total * 4)
    out_np = np.frombuffer(out_buf, dtype=np.int32) if total > 0 else np.empty(0, dtype=np.int32)
    pos = 0
    for e in encs:
        ids = e.ids
        if max_length >= 0 and len(ids) > cap:
            ids = ids[:cap]
        k = len(ids)
        if k > 0:
            out_np[pos : pos + k] = ids
            pos += k
        if eos_id >= 0:
            out_np[pos] = eos_id
            pos += 1

    mask_np = valid_mask.to_numpy(zero_copy_only=False)
    full_lens = np.zeros(len(text_arr), dtype=np.int64)
    full_lens[mask_np] = valid_lens
    offs = np.empty(len(text_arr) + 1, dtype=np.int64)
    offs[0] = 0
    np.cumsum(full_lens, out=offs[1:])
    return pa.Array.from_buffers(pa.int32(), total, [None, out_buf]), offs, out_buf


def _drop_empty_offsets(offs_i64: np.ndarray) -> np.ndarray:
    """Keep only rows with positive length, returning compact offsets into the same flat ``ids`` array."""
    row_lens = np.diff(offs_i64)
    if np.all(row_lens > 0):
        return offs_i64
    kept_lens = row_lens[row_lens > 0]
    compact = np.empty(len(kept_lens) + 1, dtype=np.int64)
    compact[0] = 0
    np.cumsum(kept_lens, out=compact[1:])
    return compact


def _coalesce_string_chunks(chunks: list[pa.Array], max_bytes: int | None = None) -> list[pa.Array]:
    """Coalesce small Arrow string chunks (such as 1,000-row Parquet row groups) into large super-chunks so all
    C11 worker threads stay saturated, while keeping every ``pa.string()`` super-chunk strictly below Arrow's 2 GiB
    32-bit offset limit and below ``INT32_MAX`` rows."""
    budget = _SUPER_CHUNK_MAX_BYTES if max_bytes is None else max_bytes
    non_empty = [chunk for chunk in chunks if len(chunk) > 0]
    if len(non_empty) <= 1:
        return non_empty
    is_large = pa.types.is_large_string(non_empty[0].type)
    groups: list[pa.Array] = []
    cur: list[pa.Array] = []
    cur_bytes = 0
    cur_rows = 0
    for chunk in non_empty:
        bufs = chunk.buffers()
        cbytes = bufs[2].size if (len(bufs) > 2 and bufs[2] is not None) else 0
        crows = len(chunk)
        too_big = cur and ((not is_large and cur_bytes + cbytes > budget) or (cur_rows + crows >= _I32_MAX))
        if too_big:
            groups.append(pa.concat_arrays(cur) if len(cur) > 1 else cur[0])
            cur = [chunk]
            cur_bytes = cbytes
            cur_rows = crows
        else:
            cur.append(chunk)
            cur_bytes += cbytes
            cur_rows += crows
    if cur:
        groups.append(pa.concat_arrays(cur) if len(cur) > 1 else cur[0])
    return groups


def _logical_text_chunks(dataset: Dataset, field: str) -> list[pa.Array]:
    """Return the logical text column as coalesced Arrow string super-chunks, applying any ``_indices`` view without
    overflowing 32-bit string offsets."""
    col = dataset.data.column(field)
    indices = getattr(dataset, "_indices", None)
    raw_chunks = list(col.chunks) if indices is None else list(pc.take(col, indices.column(0)).chunks)
    return _coalesce_string_chunks(raw_chunks)


def _concat_encoded_chunks(
    encoded: list[tuple[pa.Array, np.ndarray, Any]],
) -> tuple[pa.Array, np.ndarray, Any]:
    if len(encoded) == 1:
        return encoded[0]
    arrays = [item[0] for item in encoded]
    owners = [item[2] for item in encoded]
    total_rows = sum(len(item[1]) - 1 for item in encoded)
    merged_offs = np.empty(total_rows + 1, dtype=np.int64)
    merged_offs[0] = 0
    row_pos = 0
    tok_base = 0
    for _arr, offs, _own in encoded:
        n = len(offs) - 1
        merged_offs[row_pos + 1 : row_pos + 1 + n] = offs[1:] + tok_base
        row_pos += n
        tok_base += int(offs[-1])
    flat_ids = pa.concat_arrays(arrays) if arrays else pa.array([], type=pa.int32())
    return flat_ids, merged_offs, owners


def _tokenize_core(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    *,
    truncate: bool,
    num_proc: int,
) -> tuple[pa.Array, np.ndarray, Any, ctypes.CDLL | None]:
    """Tokenize ``dataset[config.text_field]`` to flat ``int32`` IDs and ``int64`` offsets with empty rows dropped."""
    original_len = len(dataset)
    text_chunks = _logical_text_chunks(dataset, config.text_field)
    eos_id = tokenizer.eos_token_id if (config.append_eos and tokenizer.eos_token_id is not None) else -1
    max_len = config.max_length if truncate else _NO_TRUNCATION

    lib = _get_fast_bpe_lib()
    eng = _build_native_bpe_engine(lib, tokenizer) if lib is not None else None
    encoded: list[tuple[pa.Array, np.ndarray, Any]] = []
    if eng is not None:
        try:
            for chunk in text_chunks:
                if len(chunk) == 0:
                    continue
                encoded.append(
                    _encode_arrow_chunk_native(
                        lib,
                        eng,
                        chunk,
                        tokenizer.backend_tokenizer,
                        eos_id=eos_id,
                        max_length=max_len,
                        num_threads=num_proc,
                    )
                )
        finally:
            lib.bpe_destroy(eng)
    else:
        for chunk in text_chunks:
            if len(chunk) == 0:
                continue
            encoded.append(
                _encode_arrow_chunk_hf(
                    chunk,
                    tokenizer.backend_tokenizer,
                    eos_id=eos_id,
                    max_length=max_len,
                    num_threads=num_proc,
                )
            )

    ids_arr, raw_offs, owner = _concat_encoded_chunks(encoded)
    compact_offs = _drop_empty_offsets(raw_offs)
    kept_len = len(compact_offs) - 1
    if original_len > 0 and kept_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} \u2192 0). The usual cause is a wrong field name (check conversation_field / "
            f"text_field) or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )
    report_rejected_rows(
        original_len,
        kept_len,
        f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    return ids_arr, compact_offs, owner, lib


def can_use_fast_text_prep(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
) -> bool:
    """Strict eligibility guard: single-process non-empty raw-text bake with an unmodified HF fast tokenizer."""
    if not fast_text_prep_enabled():
        return False
    if launcher_global_world_size() > 1:
        return False
    if config.is_vlm or config.mode != "text" or config.train_on_completions_only:
        return False
    if config.tokenizer_backend != "hf":
        return False
    n_rows = len(dataset)
    if n_rows == 0 or n_rows >= _I32_MAX:
        return False
    if getattr(dataset, "_transform", None) is not None:
        return False
    if dataset.format.get("type") not in (None, "arrow"):
        return False
    if config.text_field not in dataset.column_names:
        return False
    col_type = dataset.data.schema.field(config.text_field).type
    if not (pa.types.is_string(col_type) or pa.types.is_large_string(col_type)):
        return False
    if type(tokenizer) is GigatokenTokenizerProxy:
        return False
    if not getattr(tokenizer, "is_fast", False):
        return False
    tok_cls = type(tokenizer)
    for attr, base in (
        ("__call__", PreTrainedTokenizerBase),
        ("_call_one", PreTrainedTokenizerBase),
        ("_encode_plus", PreTrainedTokenizerFast),
        ("_batch_encode_plus", PreTrainedTokenizerFast),
    ):
        if hasattr(base, attr) and getattr(tok_cls, attr, None) is not getattr(base, attr):
            return False
    if getattr(tokenizer, "split_special_tokens", False):
        return False
    fast_tok = getattr(tokenizer, "backend_tokenizer", None)
    return fast_tok is not None and fast_tok.truncation is None and fast_tok.padding is None


def fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Fast raw-text tokenization producing ``input_ids`` (int32) and ``attention_mask`` (int8)."""
    num_proc = resolve_map_num_proc(config.num_proc)
    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")

    def _work() -> Dataset:
        ids_arr, offs_i64, _owner, lib = _tokenize_core(
            dataset,
            tokenizer,
            config,
            split_name,
            truncate=not config.pack_sequences,
            num_proc=num_proc,
        )
        ids_col = _build_list_array_i32(ids_arr, offs_i64)
        mask_col = _build_mask_array_i8(lib, offs_i64, num_proc)
        return Dataset(pa.table({"input_ids": ids_col, "attention_mask": mask_col}))

    return run_load_rank_first(_work, f"map operation (tokenizing {split_name})")


def fast_tokenize_and_pack_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Fused raw-text tokenization + exact TRL BFD/BFD-split packing without intermediate mask or disk round-trips."""
    num_proc = resolve_map_num_proc(config.num_proc)
    overflow_mode = 0 if config.packing_strategy == "bfd" else 1
    logger.info(f"Tokenizing and packing {split_name} split ({len(dataset)} examples)...")

    def _work() -> tuple[Dataset | None, Dataset | None]:
        ids_arr, offs_i64, _owner, lib = _tokenize_core(
            dataset,
            tokenizer,
            config,
            split_name,
            truncate=False,
            num_proc=num_proc,
        )
        num_docs = len(offs_i64) - 1
        if num_docs == 0:
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

        if lib is None:
            lib = _get_fast_bpe_lib()
        if lib is not None and 0 < config.max_length <= _I32_MAX - 64:
            ids_np = ids_arr.to_numpy(zero_copy_only=False)
            raw_ptr = lib.bpe_pack_bfd_chunks(
                ids_np.ctypes.data,
                offs_i64.ctypes.data,
                num_docs,
                PACK_BATCH_ROWS,
                config.max_length,
                overflow_mode,
                num_proc,
            )
            if raw_ptr:
                owned = _OwnedBatchResult(lib, raw_ptr)
                pr = owned.contents
                p_rows = int(pr.num_rows)
                p_ids = _foreign_i32_array(pr.ids, int(pr.num_ids), owned)
                p_id_offs = np.ctypeslib.as_array(pr.id_offs, shape=(p_rows + 1,)).copy()
                p_sls = _foreign_i32_array(pr.seq_lens, int(pr.num_seq_lens), owned)
                p_sl_offs = np.ctypeslib.as_array(pr.sl_offs, shape=(p_rows + 1,)).copy()
                packed = Dataset(
                    pa.table(
                        {
                            "input_ids": _build_list_array_i32(p_ids, p_id_offs),
                            "seq_lengths": _build_list_array_i32(p_sls, p_sl_offs),
                        }
                    )
                )
                return packed, None

        return None, Dataset(pa.table({"input_ids": _build_list_array_i32(ids_arr, offs_i64)}))

    packed, unpacked = run_load_rank_first(_work, f"tokenizing and packing {split_name}")
    if packed is not None:
        return packed
    # Compilerless or oversized-length fallback: delegate packing outside run_load_rank_first.
    assert unpacked is not None
    return coordinated_pack(
        unpacked,
        seq_length=config.max_length,
        strategy=config.packing_strategy,
        split=split_name,
        num_proc=num_proc,
    )
