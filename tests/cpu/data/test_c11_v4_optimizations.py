"""Unit tests for C11 v4 optimizations: arch-flag fallback, stack/ASCII BPE merge cache, parallel hash insert, and Parquet column pruning."""

from itertools import product
from string import ascii_lowercase

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import _native_c_runtime as rt
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources import _parquet_native as pn
from halo.data.sources.loading import load_dataset_from_source


def test_native_arch_flags_fallback_on_compiler_rejection(monkeypatch):
    """If the host compiler rejects -march=native / -mcpu=native, compilation retries cleanly without arch flags."""
    monkeypatch.setattr(rt, "_units", {})
    monkeypatch.setattr(rt, "_arch_flags_supported", True)
    seen_arch_flags: list[bool] = []
    real_start = rt._start_compile_unit

    def reject_arch_once(name, source, opt_level="-O2", extra_flags=(), *, use_native_arch=True):
        seen_arch_flags.append(use_native_arch)
        if use_native_arch and rt.native_arch_flags():
            return real_start(name, source, opt_level=opt_level, extra_flags=("-mdefinitely-not-a-real-flag",), use_native_arch=True)
        return real_start(name, source, opt_level=opt_level, extra_flags=extra_flags, use_native_arch=False)

    monkeypatch.setattr(rt, "_start_compile_unit", reject_arch_once)
    src = "int add_one(int x) { return x + 1; }\n"
    lib = rt.ensure_compiled_lib("test_arch_fallback", src, lambda _: None, opt_level="-O1")
    assert lib.add_one(41) == 42
    if seen_arch_flags[0]:
        assert False in seen_arch_flags
        assert rt.native_arch_flags() == ()


@pytest.mark.parametrize("family", ["bytelevel", "gemma"])
def test_stack_prank_and_ascii_pair_table_match_hf_on_ties_and_long_words(family, monkeypatch):
    """Verify L1 prank[24]/pnew[24], L2 ascii_pair_rank[128][128], and 16-way parallel hash insert match HF bit-for-bit."""
    gemma = family == "gemma"
    alphabet = list(ascii_lowercase + "é▁") + [f"<0x{b:02X}>" for b in range(256)] if gemma else sorted(ByteLevel.alphabet())
    merges = list(product(ascii_lowercase[:14], repeat=2))
    # Include multi-level merges plus repeated-char tie-breaking merges (e.g., 'aa' + 'aa' -> 'aaaa')
    extra_merges = [("aa", "a"), ("aa", "aa"), ("ab", "ab"), ("ba", "ba"), ("ab", "cd"), ("cd", "ef")]
    merges.extend(extra_merges)
    vocab_tokens = list(dict.fromkeys([*alphabet, *(a + b for a, b in merges)]))
    vocab = {tok: i for i, tok in enumerate(vocab_tokens)}
    backend = Tokenizer(BPE(vocab=vocab, merges=merges, byte_fallback=gemma))
    if gemma:
        backend.normalizer = Replace(" ", "▁")
        backend.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    else:
        backend.pre_tokenizer = Sequence(
            [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
        )
    fast = PreTrainedTokenizerFast(tokenizer_object=backend)

    # Mix n <= 24 (ties, repeated chars, 3-6 token short words for LongCache) and n > 24 (heap path) + UTF-8
    texts = [
        "a aa aaa aaaa aaaaa aaaaaa aaaaaaa",
        "abababab cdcdcdcd abcdefghijklmn",
        " ".join(["a" * k for k in range(1, 32)]),
        "café " + ("ab" * 20) + " " + ("ba" * 18) + " 雪",
        "zzzzzzzzzz yyyyyyyyyy xxxxxxxxxx",
    ]
    expected = [enc.ids for enc in backend.encode_batch(texts, add_special_tokens=False)]

    monkeypatch.setattr(bake._runtime, "bpe_tables", {})
    monkeypatch.setattr(bake._runtime, "prebuilt", None)
    try:
        cfg = PreprocessingConfig(model_name_or_path="", mode="text", num_proc=16, append_eos=False)
        out = bake.tokenize_text_split_natively(Dataset.from_dict({"text": texts}), fast, cfg)
        assert list(out["input_ids"]) == expected
    finally:
        bake._runtime._cleanup_tables()


def test_parquet_column_pruning_skips_unused_columns_and_preserves_image_guard(tmp_path, monkeypatch):
    """Local Parquet load prunes unused columns when requested, but keeps image columns and full schema on default calls."""
    monkeypatch.setattr(pn, "_MIN_NATIVE_BYTES", 1)
    rows = [f"Row {i}: sample fineweb text payload {i % 19} café" for i in range(600)]
    pq_path = tmp_path / "docs.parquet"
    pq.write_table(
        pa.table({"id": [f"id_{i}" for i in range(600)], "text": pa.array(rows, type=pa.string())}),
        str(pq_path),
        compression="SNAPPY",
        data_page_size=4096,
    )

    pruned = load_dataset_from_source(str(pq_path), columns=("text",))
    assert pruned["train"].column_names == ["text"]
    assert pruned["train"]["text"] == rows

    full = load_dataset_from_source(str(pq_path))
    assert full["train"].column_names == ["id", "text"]
    assert full["train"]["id"] == [f"id_{i}" for i in range(600)]
    assert full["train"]["text"] == rows

    # If the file has an unconsumed image column, column pruning must not hide it from downstream guards.
    img_pq = tmp_path / "with_images.parquet"
    pq.write_table(
        pa.table({"text": rows[:10], "images": ["img.png"] * 10}),
        str(img_pq),
        compression="SNAPPY",
    )
    loaded_img = load_dataset_from_source(str(img_pq), columns=("text",))
    assert "images" in loaded_img["train"].column_names
