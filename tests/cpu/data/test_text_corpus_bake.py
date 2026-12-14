"""Bit-for-bit parity and guard tests for single-process raw-text preparation, tokenization, and Gemma U+2581 BPE."""

import gc
import json
import logging
import os
import threading
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from datasets.table import InMemoryTable
from huggingface_hub import try_to_load_from_cache
from tokenizers import Regex, Tokenizer
from tokenizers.decoders import Replace as ReplaceDecoder
from tokenizers.decoders import WordPiece as WordPieceDecoder
from tokenizers.models import BPE, WordLevel
from tokenizers.normalizers import NFC, Replace
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split, Whitespace
from tokenizers.processors import RobertaProcessing, TemplateProcessing
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack, resolve_map_num_proc
from halo.data.preprocessed import text_corpus_bake
from halo.data.preprocessed import tokenization as tok_mod
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.preprocessed.text_corpus_bake import (
    _CL100K_PAT,
    _O200K_PAT,
    _QWEN_PAT,
    _TEKKEN_PAT,
    LazyLocalFastTokenizer,
    _ensure_native_lib,
    _extract_native_spec,
    _load_c_lib,
    _resolve_bpe_tables,
    _runtime,
    _start_c_compile,
    abort_native_text_bake_compile,
    bake_packed_text_split,
    can_bake_packed_text_natively,
    can_tokenize_text_natively,
    start_native_text_bake_compile,
    tokenize_text_split_natively,
)
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import _parquet_native as pn
from halo.data.sources.loading import load_dataset_from_source, split_train_test
from scripts.benchmarks.reference.preparation import digest_rows


@pytest.fixture(scope="module")
def local_gemma4_dir():
    staged = Path("/tmp/tok_gemma4")
    if staged.is_dir():
        return staged
    cached = try_to_load_from_cache(
        "google/gemma-4-26B-A4B-it", "tokenizer.json", revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    )
    if isinstance(cached, str) and Path(cached).with_name("tokenizer_config.json").is_file():
        return Path(cached).parent
    pytest.skip("Gemma 4 tokenizer snapshot is unavailable locally")


def _build_bytelevel_bpe_tokenizer(pattern: str, *, use_nfc: bool) -> PreTrainedTokenizerFast:
    """Construct an offline GPT-2 ByteLevel BPE fast tokenizer matching the o200k, cl100k, or Qwen pre-tokenizer."""
    vocab: dict[str, int] = {ch: idx for idx, ch in enumerate(sorted(ByteLevel.alphabet()))}
    merges: list[tuple[str, str]] = []

    def add_merge(left: str, right: str) -> None:
        joined = left + right
        if left in vocab and right in vocab and joined not in vocab:
            vocab[joined] = len(vocab)
            merges.append((left, right))

    sp = "\u0120"
    for pair in (
        (sp, "w"),
        (f"{sp}w", "o"),
        (f"{sp}wo", "r"),
        (f"{sp}wor", "d"),
        ("w", "o"),
        ("wo", "r"),
        ("wor", "d"),
        ("a", "l"),
        ("p", "h"),
        ("al", "ph"),
        ("alph", "a"),
        (sp, "alpha"),
        ("'", "s"),
        ("'", "t"),
        ("'", "r"),
        ("'r", "e"),
        ("'", "l"),
        ("'l", "l"),
        ("m", "e"),
        ("r", "g"),
        ("e", "s"),
        ("me", "rg"),
        ("merg", "es"),
        ("v", "o"),
        ("c", "a"),
        ("vo", "ca"),
        ("voca", "b"),
        ("1", "2"),
        ("12", "3"),
        ("\u00e2", "\u0122"),
        ("\u00e2\u0122", "\u0136"),
    ):
        add_merge(*pair)

    tok_obj = Tokenizer(BPE(vocab=vocab, merges=merges))
    if use_nfc:
        tok_obj.normalizer = NFC()
    tok_obj.pre_tokenizer = Sequence(
        [
            Split(pattern=Regex(pattern), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok_obj, eos_token="<|endoftext|>")
    fast.add_special_tokens({"additional_special_tokens": ["<|fim_middle|>"]})
    return fast


def _build_gemma_u2581_bpe_tokenizer() -> PreTrainedTokenizerFast:
    """Construct an offline Gemma-4 style BPE fast tokenizer with Replace(' ' -> '▁') and byte fallback."""
    vocab: dict[str, int] = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
    }
    for byte_val in range(256):
        vocab[f"<0x{byte_val:02X}>"] = len(vocab)

    sp = "\u2581"
    vocab[sp] = len(vocab)
    vocab["\n"] = len(vocab)
    vocab["\t"] = len(vocab)
    for code in range(33, 127):
        ch = chr(code)
        if ch not in vocab:
            vocab[ch] = len(vocab)
    for extra in ("\u00e9", "\u2014"):
        vocab[extra] = len(vocab)

    merges: list[tuple[str, str]] = []

    def add_merge(left: str, right: str) -> None:
        joined = left + right
        if left in vocab and right in vocab and joined not in vocab:
            vocab[joined] = len(vocab)
            merges.append((left, right))

    for pair in (
        (sp, "w"),
        (f"{sp}w", "o"),
        (f"{sp}wo", "r"),
        (f"{sp}wor", "d"),
        ("w", "o"),
        ("wo", "r"),
        ("wor", "d"),
        ("a", "l"),
        ("p", "h"),
        ("al", "ph"),
        ("alph", "a"),
        (sp, "alpha"),
        ("m", "e"),
        ("r", "g"),
        ("e", "s"),
        ("me", "rg"),
        ("merg", "es"),
        ("v", "o"),
        ("c", "a"),
        ("vo", "ca"),
        ("voca", "b"),
        ("1", "2"),
        ("12", "3"),
        ("\n", "\n"),
        (sp, sp),
        (f"{sp}{sp}", sp),
        (">", sp),
        (f">{sp}", "<"),
        (f">{sp}<", "/"),
    ):
        add_merge(*pair)

    tok_obj = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok_obj.normalizer = Replace(" ", sp)
    tok_obj.pre_tokenizer = Split(pattern=" ", behavior="merged_with_previous", invert=False)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )
    fast.add_special_tokens({"additional_special_tokens": ["<start_of_turn>", "<end_of_turn>", "<|thought|>"]})
    return fast


_SPECS = {
    "o200k": (_O200K_PAT, False),
    "cl100k": (_CL100K_PAT, False),
    "qwen_nfc": (_QWEN_PAT, True),
    "tekken": (_TEKKEN_PAT, False),
}


def _reference_tokenized_split(
    dataset: Dataset, tokenizer, config: PreprocessingConfig, split: str = "train"
) -> Dataset:
    """Run the unaccelerated coordinated_map + coordinated_filter tokenize_dataset path for ground truth."""
    orig_is_map = tok_mod.is_default_coordinated_map
    tok_mod.is_default_coordinated_map = lambda: False
    try:
        return tokenize_dataset(dataset, tokenizer, config, split)
    finally:
        tok_mod.is_default_coordinated_map = orig_is_map


def _reference_packed_split(dataset: Dataset, tokenizer, config: PreprocessingConfig, split: str = "train") -> Dataset:
    """Run the unfused reference tokenize_dataset + coordinated_pack path for ground-truth comparison."""
    rows = _reference_tokenized_split(dataset, tokenizer, config, split)
    return coordinated_pack(
        rows,
        seq_length=config.max_length,
        strategy=config.packing_strategy,
        split=split,
        num_proc=resolve_map_num_proc(config.num_proc),
    )


def _assert_packed_equal(actual: Dataset, expected: Dataset) -> None:
    assert actual.column_names == ["input_ids", "seq_lengths"]
    assert actual.column_names == expected.column_names
    assert actual.features == expected.features
    assert len(actual) == len(expected)
    assert actual["input_ids"] == expected["input_ids"]
    assert actual["seq_lengths"] == expected["seq_lengths"]


def _assert_tokenized_equal(actual: Dataset, expected: Dataset) -> None:
    assert actual.column_names == expected.column_names
    assert actual.features == expected.features
    assert len(actual) == len(expected)
    assert actual["input_ids"] == expected["input_ids"]
    assert actual["attention_mask"] == expected["attention_mask"]
    if len(actual) > 0:
        assert (
            digest_rows(actual, ("input_ids",))["content_sha256"]
            == digest_rows(expected, ("input_ids",))["content_sha256"]
        )


def _build_adversarial_corpus(tokenizer, max_length: int) -> list[str]:
    special = tokenizer.eos_token or ""
    straddle_docs = [
        " ".join(["word"] * target)
        for target in (max_length - 2, max_length - 1, max_length, max_length + 1, max_length * 2 + 13)
    ]
    return [
        "",
        " ",
        "   ",
        "hello",
        "The quick brown fox jumps over the lazy dog. 0 7 42 123 987654321!",
        "don't I'll we've you're he's it'd I'm 'tis  's 'RE 'LL",
        "CamelCase HTMLParser simpleHTTPServer a1B2c3\nNextLine\r\nThirdLine\n\nFourth",
        "https://example.com/path/to/file?x=1&y=2//\n/root/path\r\ntrailing/slash///",
        "   leading   spaces   \t\t  \n\n\n   trailing   ",
        "<div> </p>  > \t </tag>",
        "John\u2019s \u2014 \u201csmart quotes\u201d \u2018single\u2019 \u2013 en-dash \u2022 bullet \u2026 ellipsis",
        "\u00dcn\u00efcod\u00e9 caf\u00e9 r\u00e9sum\u00e9 na\u00efve \U0001f680\U0001f525 \u4e2d\u6587 \u0627\u0644\u0639\u0631\u0628\u064a\u0629",
        "combining marks after space e\u0301 and a\u0308 then plain ascii words again",
        'vocab merges model added_tokens ["a", "b"] {"merges": 1}',
        f"document carrying special {special} and <|fim_middle|> inside raw text and more ascii after it",
        "non-special angle bracket pipe <|foo|> and a <| b without fallback",
        "a" * 200,
        " " * 200,
        "",
        "same length tie break alpha one",
        "same length tie break bravo two",
        "same length tie break delta six",
        *straddle_docs,
        "",
    ]


def _build_500_plus_diverse_strings(special_tokens: list[str]) -> list[str]:
    docs = [
        "",
        " ",
        "  ",
        "\n",
        "\r\n",
        "\t\t",
        "Hello world!",
        "don't I'll we've you're he's it'd I'm 'tis 's 'RE 'LL 'D 'VE 'T 'M",
        "CamelCase HTMLParser simpleHTTPServer a1B2c3\nNextLine\r\nThirdLine",
        "https://example.com/path/to/file?x=1&y=2//\n/root/path\r\ntrailing///",
        "1 12 123 1234 12345 123456 9999999999",
        "a" * 220,
        " " * 220,
        "!" * 220,
        "<div> <span>hello</span> </p>  > \n</tag>  >  </end>",
        "not special <|foo|> <| |> <|bar <table><tr><td>x</td></tr></table>",
        "\u00dcn\u00efcod\u00e9 caf\u00e9 r\u00e9sum\u00e9 na\u00efve \U0001f680\U0001f525 \u4e2d\u6587 \u65e5\u672c\u8a9e \u0627\u0644\u0639\u0631\u0628\u064a\u0629 e\u0301 a\u0308",
        "John\u2019s \u2014 \u201csmart quotes\u201d \u2018single\u2019 \u2013 en-dash \u2022 bullet \u2026 ellipsis",
        "mix \u2014 dash\nand\r\nmore... wait!?!///\n\n\n   ",
    ]
    if special_tokens:
        docs.append(" ".join(special_tokens[:6]))
        docs.append("prefix " + " ".join(special_tokens[:4]) + " suffix")
        docs.append("prefix" + "".join(special_tokens[:4]) + "suffix")
    for p in [
        "",
        " ",
        "  ",
        ".",
        ",",
        "!",
        "?",
        "'",
        '"',
        "-",
        "_",
        "/",
        "\n",
        "\r\n",
        "\t",
        "\u2014",
        "\u2019",
        "> ",
    ]:
        for w in [
            "word",
            "Word",
            "WORD",
            "a",
            "I",
            "123",
            "12345",
            "caf\u00e9",
            "\U0001f680",
            "a1B2",
            "'s",
            "'LL",
            "</tag>",
        ]:
            docs.append(f"{p}{w}{p}{w}{p}")
    sp0 = special_tokens[0] if special_tokens else "<eos>"
    for i in range(320):
        docs.append(
            f"Doc {i}: def fn_{i}(x): return x * {i} + {i * i}  # don't fail on \U0001f680 or \u2014 or {sp0}!\n"
        )
    assert len(docs) > 500
    return docs


@pytest.mark.parametrize("spec_name", ["o200k", "cl100k", "qwen_nfc"])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("append_eos", [True, False])
def test_packed_text_bake_matches_reference_bit_for_bit(tmp_path, monkeypatch, spec_name, strategy, append_eos):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    pat, use_nfc = _SPECS[spec_name]
    tokenizer = _build_bytelevel_bpe_tokenizer(pat, use_nfc=use_nfc)
    lib = _ensure_native_lib()
    assert lib is not None
    assert _resolve_bpe_tables(lib, tokenizer, tokenizer.backend_tokenizer.to_str().encode("utf-8")) is not None

    max_length = 64
    docs = _build_adversarial_corpus(tokenizer, max_length=max_length)
    dataset = Dataset.from_dict({"text": docs, "extra_col": list(range(len(docs)))})
    config = PreprocessingConfig(
        model_name_or_path=f"synthetic/{spec_name}",
        mode="text",
        text_field="text",
        append_eos=append_eos,
        max_length=max_length,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=1,
    )

    assert can_bake_packed_text_natively(dataset, tokenizer, config)
    expected = _reference_packed_split(dataset, tokenizer, config)
    out_dir = tmp_path / "baked"
    result = preprocess_dataset(dataset, tokenizer, config, output_dir=str(out_dir))
    gc.collect()

    _assert_packed_equal(result["train"], expected)
    reloaded = load_from_disk(str(out_dir))["train"]
    _assert_packed_equal(reloaded, expected)


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("append_eos", [True, False])
def test_gemma_u2581_byte_fallback_and_added_tokens_parity(tmp_path, monkeypatch, strategy, append_eos):
    """Verify exact parity for Gemma U+2581 Replace + ByteFallback + AddedTokens across packed strategies."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _build_gemma_u2581_bpe_tokenizer()
    lib = _ensure_native_lib()
    assert lib is not None
    assert _resolve_bpe_tables(lib, tokenizer, tokenizer.backend_tokenizer.to_str().encode("utf-8")) is not None

    max_length = 64
    docs = _build_adversarial_corpus(tokenizer, max_length=max_length)
    docs.extend(
        [
            "prefix <start_of_turn>user\nHello word!<end_of_turn>\n",
            "alpha   merges  >  </tag> \n\n\n vocab 123 🚀🔥",
            " ".join(tokenizer.all_special_tokens),
        ]
    )
    dataset = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        text_field="text",
        append_eos=append_eos,
        max_length=max_length,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=2,
    )

    expected = _reference_packed_split(dataset, tokenizer, config)
    actual = bake_packed_text_split(dataset, tokenizer, config)
    _assert_packed_equal(actual, expected)


@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("append_eos", [True, False])
def test_gemma_u2581_tokenize_dataset_parity(tmp_path, monkeypatch, pack_sequences, append_eos):
    """Verify tokenize_dataset parity for Gemma U+2581 + ByteFallback across 500+ diverse strings."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _build_gemma_u2581_bpe_tokenizer()
    docs = _build_500_plus_diverse_strings(list(tokenizer.all_special_tokens))
    dataset = Dataset.from_dict({"text": docs, "row_id": list(range(len(docs)))})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        text_field="text",
        append_eos=append_eos,
        max_length=32,
        pack_sequences=pack_sequences,
        num_proc=3,
    )

    assert can_tokenize_text_natively(dataset, tokenizer, config)
    expected = _reference_tokenized_split(dataset, tokenizer, config)
    actual = tokenize_dataset(dataset, tokenizer, config)
    _assert_tokenized_equal(actual, expected)
    out_dir = tmp_path / "gemma_tok_saved"
    actual.save_to_disk(str(out_dir))
    _assert_tokenized_equal(load_from_disk(str(out_dir)), expected)


@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("append_eos", [True, False])
def test_native_tokenize_dataset_matches_reference_bit_for_bit(tmp_path, monkeypatch, pack_sequences, append_eos):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _build_bytelevel_bpe_tokenizer(_O200K_PAT, use_nfc=False)
    docs = _build_500_plus_diverse_strings(list(tokenizer.all_special_tokens))
    dataset = Dataset.from_dict({"text": docs, "row_id": list(range(len(docs)))})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/o200k",
        mode="text",
        text_field="text",
        append_eos=append_eos,
        max_length=32,
        pack_sequences=pack_sequences,
        num_proc=3,
    )

    assert can_tokenize_text_natively(dataset, tokenizer, config)
    expected = _reference_tokenized_split(dataset, tokenizer, config)
    actual = tokenize_dataset(dataset, tokenizer, config)
    _assert_tokenized_equal(actual, expected)
    out_dir = tmp_path / "tok_saved"
    actual.save_to_disk(str(out_dir))
    _assert_tokenized_equal(load_from_disk(str(out_dir)), expected)


def test_native_tokenize_dataset_max_length_one_and_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _build_gemma_u2581_bpe_tokenizer()

    empty_ds = Dataset.from_dict({"text": pa.array([], type=pa.string())})
    cfg_empty = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581", mode="text", max_length=16, pack_sequences=False, num_proc=1
    )
    assert len(tokenize_dataset(empty_ds, tokenizer, cfg_empty)) == 0

    ds = Dataset.from_dict({"text": ["hello world", ""]})
    cfg_len1 = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        max_length=1,
        append_eos=True,
        pack_sequences=False,
        num_proc=1,
    )
    expected = _reference_tokenized_split(ds, tokenizer, cfg_len1)
    actual = tokenize_dataset(ds, tokenizer, cfg_len1)
    _assert_tokenized_equal(actual, expected)


def test_packed_text_bake_multi_batch_and_multi_worker_determinism(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _build_gemma_u2581_bpe_tokenizer()
    base_docs = _build_adversarial_corpus(tokenizer, max_length=48)
    docs = [base_docs[i % len(base_docs)] for i in range(2300)]
    chunked = pa.chunked_array([pa.array(docs[:700]), pa.array(docs[700:1550]), pa.array(docs[1550:])])
    dataset = Dataset(InMemoryTable(pa.Table.from_arrays([chunked], names=["text"])))

    cfg_1 = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        max_length=48,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    cfg_3 = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        max_length=48,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=3,
    )

    expected = _reference_packed_split(dataset, tokenizer, cfg_1)
    baked_1 = bake_packed_text_split(dataset, tokenizer, cfg_1)
    baked_3 = bake_packed_text_split(dataset, tokenizer, cfg_3)

    _assert_packed_equal(baked_1, expected)
    _assert_packed_equal(baked_3, expected)


def test_local_parquet_and_indexed_split_bake_match_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _build_gemma_u2581_bpe_tokenizer()
    docs = [f"Document number {i}: alpha word merges vocab {i * 17}." for i in range(120)]
    pq_path = tmp_path / "corpus.parquet"
    Dataset.from_dict({"text": docs, "id": list(range(len(docs)))}).to_parquet(str(pq_path))

    loaded = load_dataset_from_source(str(pq_path))
    assert isinstance(loaded, DatasetDict) and "train" in loaded
    split_dd = split_train_test(loaded["train"], test_size=0.25)

    config = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd_split",
        num_proc=2,
    )
    baked = preprocess_dataset(split_dd, tokenizer, config)
    for split_name in ("train", "test"):
        expected = _reference_packed_split(split_dd[split_name], tokenizer, config, split=split_name)
        _assert_packed_equal(baked[split_name], expected)


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_non_bpe_fast_tokenizer_uses_fast_fallback_cleanly(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    vocab = {"<unk>": 0, "<eos>": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, unk_token="<unk>", eos_token="<eos>")

    docs = ["", "alpha beta", "gamma delta alpha beta gamma delta alpha beta gamma", "delta", ""]
    dataset = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/wordlevel",
        mode="text",
        max_length=6,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=2,
    )

    assert can_bake_packed_text_natively(dataset, fast_tok, config)
    expected = _reference_packed_split(dataset, fast_tok, config)
    actual = bake_packed_text_split(dataset, fast_tok, config)
    _assert_packed_equal(actual, expected)


def test_empty_and_all_rejected_splits_fail_loud(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _build_gemma_u2581_bpe_tokenizer()
    config = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        max_length=32,
        pack_sequences=True,
        num_proc=1,
    )

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        preprocess_dataset(Dataset.from_dict({"text": ["", "", ""]}), tokenizer, config)

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        preprocess_dataset(Dataset.from_dict({"text": [None, None]}), tokenizer, config)

    empty_ds = Dataset.from_dict({"text": pa.array([], type=pa.string())})
    with pytest.raises(ValueError, match="Cannot pack the train split: it has no rows"):
        preprocess_dataset(empty_ds, tokenizer, config)


def test_operation_log_spans_and_env_restoration(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("RAYON_NUM_THREADS", "7")
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    tokenizer = _build_gemma_u2581_bpe_tokenizer()
    dataset = Dataset.from_dict({"text": ["hello word", "second alpha document here"]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        max_length=32,
        pack_sequences=True,
        num_proc=1,
    )

    with caplog.at_level(logging.INFO, logger="halo"):
        preprocess_dataset(dataset, tokenizer, config)

    records = [rec.getMessage() for rec in caplog.records]
    assert "[map operation (tokenizing train)] Main (rank 0)..." in records
    assert "[map operation (tokenizing train)] Main (rank 0) completed" in records
    assert "[packing the train split] Main (rank 0)..." in records
    assert "[packing the train split] Main (rank 0) completed" in records
    assert os.environ.get("RAYON_NUM_THREADS") == "7"
    assert "TOKENIZERS_PARALLELISM" not in os.environ


def test_failed_c_compilation_raises_loud_runtime_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(_runtime, "lib", None)
    tokenizer = _build_gemma_u2581_bpe_tokenizer()
    dataset = Dataset.from_dict({"text": ["hello word"]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581",
        mode="text",
        max_length=32,
        pack_sequences=True,
        num_proc=1,
    )

    class _FailedPopen:
        returncode = 1

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def communicate(self) -> tuple[bytes, bytes]:
            return b"", b"synthetic gcc syntax failure"

    monkeypatch.setattr("halo.data.preprocessed.text_corpus_bake.subprocess.Popen", _FailedPopen)
    with pytest.raises(RuntimeError, match="synthetic gcc syntax failure"):
        preprocess_dataset(dataset, tokenizer, config)

    monkeypatch.setattr("halo.data.preprocessed.text_corpus_bake.shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="requires 'gcc' or 'cc'"):
        _ensure_native_lib()


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_real_gemma4_26b_a4b_tokenizer_500_plus_strings_parity(tmp_path, monkeypatch, strategy, local_gemma4_dir):
    """Verify 100% bit-identical token IDs and batch digests against unmodified HF AutoTokenizer on google/gemma-4-26B-A4B-it."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = AutoTokenizer.from_pretrained(str(local_gemma4_dir))
    lib = _ensure_native_lib()
    assert _resolve_bpe_tables(lib, tok, tok.backend_tokenizer.to_str().encode("utf-8")) is not None

    docs = _build_500_plus_diverse_strings(list(tok.all_special_tokens))
    docs.extend([" ".join(["word"] * n) for n in (126, 127, 128, 129, 260)])
    dataset = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(
        model_name_or_path=str(local_gemma4_dir),
        mode="text",
        max_length=128,
        append_eos=True,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=4,
    )

    tok_expected = _reference_tokenized_split(dataset, tok, config)
    tok_actual = tokenize_dataset(dataset, tok, config)
    _assert_tokenized_equal(tok_actual, tok_expected)

    packed_expected = _reference_packed_split(dataset, tok, config)
    packed_actual = preprocess_dataset(dataset, tok, config)["train"]
    _assert_packed_equal(packed_actual, packed_expected)
    assert digest_rows(packed_actual, ("input_ids", "seq_lengths")) == digest_rows(
        packed_expected, ("input_ids", "seq_lengths")
    )


@pytest.mark.parametrize("append_eos", [True, False])
def test_real_gemma4_26b_a4b_unpacked_truncation_parity(tmp_path, monkeypatch, append_eos, local_gemma4_dir):
    """Verify 100% bit-identical unpacked truncation and attention masks on google/gemma-4-26B-A4B-it."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = AutoTokenizer.from_pretrained(str(local_gemma4_dir))
    docs = _build_500_plus_diverse_strings(list(tok.all_special_tokens))
    docs.extend([" ".join(["word"] * n) for n in (30, 31, 32, 33, 64)])
    dataset = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(
        model_name_or_path=str(local_gemma4_dir),
        mode="text",
        max_length=32,
        append_eos=append_eos,
        pack_sequences=False,
        num_proc=4,
    )

    expected = _reference_tokenized_split(dataset, tok, config)
    actual = tokenize_dataset(dataset, tok, config)
    _assert_tokenized_equal(actual, expected)


def test_background_compile_preload_and_abort(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(_runtime, "lib", None)
    monkeypatch.setattr(_runtime, "pending_cc", None)
    cfg = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581", mode="text", max_length=32, pack_sequences=True, num_proc=1
    )

    class _SlowTokenizerStub:
        is_fast = False

    start_native_text_bake_compile(cfg, _SlowTokenizerStub())
    assert _runtime.pending_cc is None

    fast_tok = _build_gemma_u2581_bpe_tokenizer()
    start_native_text_bake_compile(cfg, fast_tok)
    assert _runtime.pending_cc is not None
    abort_native_text_bake_compile()
    assert _runtime.pending_cc is None

    start_native_text_bake_compile(cfg, fast_tok)
    assert _runtime.pending_cc is not None
    monkeypatch.setattr(tok_mod, "is_default_coordinated_map", lambda: False)
    tokenize_dataset(Dataset.from_dict({"text": ["hello word"]}), fast_tok, cfg)
    assert _runtime.pending_cc is None
    monkeypatch.undo()

    monkeypatch.setattr(_runtime, "lib", None)
    start_native_text_bake_compile(cfg, fast_tok)
    assert _runtime.pending_cc is not None
    lib = _ensure_native_lib()
    assert lib is not None
    assert _runtime.pending_cc is None


def _saved_text_config(tmp_path, tokenizer):
    tokenizer.save_pretrained(str(tmp_path))
    return PreprocessingConfig(
        model_name_or_path=str(tmp_path), mode="text", max_length=64, pack_sequences=True, num_proc=2
    )


@pytest.mark.parametrize("family", ["bytelevel", "gemma"])
def test_prebuilt_tables_match_synchronous_encode(tmp_path, monkeypatch, family):
    fast = (
        _build_bytelevel_bpe_tokenizer(_O200K_PAT, use_nfc=False)
        if family == "bytelevel"
        else _build_gemma_u2581_bpe_tokenizer()
    )
    config = _saved_text_config(tmp_path, fast)
    dataset = Dataset.from_dict({"text": _build_adversarial_corpus(fast, config.max_length)})
    expected_rows = tokenize_dataset(dataset, fast, config)
    expected_packs = bake_packed_text_split(dataset, fast, config)
    resolve = text_corpus_bake._resolve_bpe_tables_with_mode
    builds = []

    def resolve_in_worker(lib, tokenizer, raw_json_bytes, *, num_threads):
        assert threading.current_thread() is not threading.main_thread()
        assert num_threads == 4
        tables = resolve(lib, tokenizer, raw_json_bytes, num_threads=num_threads)
        assert tables is not None
        builds.append(raw_json_bytes)
        return tables

    monkeypatch.setattr(text_corpus_bake, "_resolve_bpe_tables_with_mode", resolve_in_worker)
    lazy = load_tokenizer(config)
    try:
        _assert_packed_equal(bake_packed_text_split(dataset, lazy, config), expected_packs)
        _assert_tokenized_equal(tokenize_dataset(dataset, lazy, config), expected_rows)
        assert len(builds) == 1 and builds[0] is lazy._raw_json_bytes
    finally:
        abort_native_text_bake_compile()


def test_prebuild_error_propagates_at_encode(tmp_path, monkeypatch):
    config = _saved_text_config(tmp_path, _build_gemma_u2581_bpe_tokenizer())

    class BuildFailure(BaseException):
        pass

    failure = BuildFailure("injected BPE build failure")

    def fail(*args, **kwargs):
        assert threading.current_thread() is not threading.main_thread()
        raise failure

    monkeypatch.setattr(text_corpus_bake, "_resolve_bpe_tables_with_mode", fail)
    lazy = load_tokenizer(config)
    try:
        with pytest.raises(BuildFailure, match="injected BPE build failure") as caught:
            tokenize_dataset(Dataset.from_dict({"text": ["word"]}), lazy, config)
        assert caught.value is failure
        assert _runtime.prebuild is None and _runtime.prebuild_error is None
    finally:
        abort_native_text_bake_compile()


def test_abort_joins_active_prebuild(tmp_path, monkeypatch):
    config = _saved_text_config(tmp_path, _build_gemma_u2581_bpe_tokenizer())
    entered, release = threading.Event(), threading.Event()

    def blocked_build(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10)

    monkeypatch.setattr(text_corpus_bake, "_resolve_bpe_tables_with_mode", blocked_build)
    lazy = load_tokenizer(config)
    try:
        assert entered.wait(timeout=10)
        worker = _runtime.prebuild
        assert worker is not None and worker.is_alive() and not worker.daemon
        start_native_text_bake_compile(config, lazy)
        assert _runtime.prebuild is worker
        join = worker.join

        def release_on_join(*args, **kwargs):
            release.set()
            join(*args, **kwargs)

        monkeypatch.setattr(worker, "join", release_on_join)
        abort_native_text_bake_compile()
        assert release.is_set() and not worker.is_alive()
        assert _runtime.prebuild is None
    finally:
        release.set()
        abort_native_text_bake_compile()


def test_load_c_lib_supports_memfd_for_noexec_tmp():
    proc, so_path = _start_c_compile()
    _out, err = proc.communicate()
    assert proc.returncode == 0, err.decode("utf-8", "replace")
    lib = _load_c_lib(so_path)
    if hasattr(os, "memfd_create"):
        assert isinstance(getattr(lib, "_memfd", None), int)
        assert os.fstat(lib._memfd).st_size > 0
        assert not so_path.exists()
    assert lib is not None


def test_persisted_backend_truncation_and_padding_disabled_like_upstream(tmp_path, monkeypatch):
    """A fast WordLevel tokenizer with persisted enable_truncation(max_length=2) and enable_padding must still emit all 3 tokens for 'a b c'."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    vocab = {"<unk>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", pad_token="<unk>")
    tok.backend_tokenizer.enable_truncation(max_length=2)
    tok.backend_tokenizer.enable_padding(length=5, pad_id=0, pad_token="<unk>")
    assert tok.backend_tokenizer.truncation is not None and tok.backend_tokenizer.truncation["max_length"] == 2

    dataset = Dataset.from_dict({"text": ["a b c"]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/wordlevel_trunc",
        mode="text",
        max_length=8,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    actual = bake_packed_text_split(dataset, tok, config)
    assert actual[0]["input_ids"] == [2, 3, 4, 1]
    assert tok.backend_tokenizer.truncation is not None and tok.backend_tokenizer.truncation["max_length"] == 2
    assert tok.backend_tokenizer.padding is not None and tok.backend_tokenizer.padding["length"] == 5
    expected = _reference_packed_split(dataset, tok, config)
    _assert_packed_equal(actual, expected)


def test_unicode_o200k_tricky_cases_and_large_added_tokens_parity(tmp_path, monkeypatch):
    """Verify full BMP+Astral Unicode o200k pretokenization and >1800 added tokens match Rust bit-for-bit."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _build_bytelevel_bpe_tokenizer(_O200K_PAT, use_nfc=False)
    # Add 1,900 '<|...|>' added tokens including overlapping prefixes to exercise 4-byte bucketed LeftmostLongest.
    extra_specials = [f"<|tok_{i:04d}|>" for i in range(1898)] + ["<|pref|>", "<|pref|>extended"]
    tok.add_special_tokens({"additional_special_tokens": extra_specials})
    docs = [
        "中A A中 A中a 中a 中A中 e\u0301A \u0301A \u0301a  \u0301A",
        "foo'\u017f foo'S foo'RE '\u017f \u00a0\n \u00a0x \u00a0 x",
        "🚀🔥hello  🚀🔥 foo\u2019s 12345 ١٢٣٤٥ a\u0301\u0302b A\u0301B  \u0301 \u0301! !\u0301 \u0085x \u2028x",
        "prefix <|pref|>extended mid <|pref|> tail <|tok_1897|> <div>not special</div> <|tok_0000|>",
        "   \n  leading   spaces   x",
    ]
    dataset = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/o200k_unicode_many_added",
        mode="text",
        max_length=128,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )
    tok_expected = _reference_tokenized_split(dataset, tok, config)
    tok_actual = tokenize_dataset(dataset, tok, config)
    _assert_tokenized_equal(tok_actual, tok_expected)

    packed_expected = _reference_packed_split(dataset, tok, config)
    packed_actual = preprocess_dataset(dataset, tok, config)["train"]
    _assert_packed_equal(packed_actual, packed_expected)


def test_parallel_parquet_reader_and_fast_unsharded_save_roundtrip(tmp_path, monkeypatch):
    """Verify native C11 Snappy/Uncompressed Parquet reader and fast Arrow IPC writer round-trip identically."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(pn, "_MIN_NATIVE_BYTES", 1)

    rows = [
        None if i % 17 == 0 else ("" if i % 29 == 0 else f"Doc {i}: repeated {i % 13} café 🚀 — “quotes” 中A!")
        for i in range(4000)
    ]
    src_tbl = pa.table({"id": [f"id_{i}" for i in range(4000)], "text": pa.array(rows, type=pa.string())})
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(src_tbl, str(pq_path), compression="SNAPPY", use_dictionary=True, data_page_size=16384)

    loaded = load_dataset_from_source(str(pq_path))
    assert loaded["train"]["id"] == src_tbl.column("id").to_pylist()
    assert loaded["train"]["text"] == src_tbl.column("text").to_pylist()

    tok = _build_bytelevel_bpe_tokenizer(_O200K_PAT, use_nfc=False)
    tok_dir = tmp_path / "tok_snap"
    tok.save_pretrained(str(tok_dir))

    cfg = PreprocessingConfig(
        model_name_or_path=str(tok_dir),
        mode="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )
    lazy_tok = load_tokenizer(cfg)
    assert isinstance(lazy_tok, LazyLocalFastTokenizer)
    assert lazy_tok._hydrated is None

    out_dir = tmp_path / "baked_out"
    res = preprocess_dataset(loaded, lazy_tok, cfg, output_dir=str(out_dir))
    assert lazy_tok._hydrated is None
    assert len(lazy_tok) == len(tok)
    assert res["metadata"].tokenizer_vocab_size == len(tok)

    reloaded = load_from_disk(str(out_dir))["train"]
    expected = _reference_packed_split(loaded["train"], tok, cfg)
    _assert_packed_equal(reloaded, expected)

    # Accessing backend_tokenizer hydrates transparently and matches SHA-256!
    assert lazy_tok.backend_tokenizer.to_str() == tok.backend_tokenizer.to_str()


def test_gemma_u2581_raw_u2581_plus_ascii_space_merge_parity(tmp_path, monkeypatch):
    """Regression test: raw U+2581 followed by ASCII space ('▁ ') must merge identically to '▁▁' and '  '."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _build_gemma_u2581_bpe_tokenizer()
    u2581_pair_id = tok.get_vocab()["\u2581\u2581"]
    assert u2581_pair_id == 383
    docs = [
        "\u2581 ",
        " \u2581",
        "\u2581\u2581",
        "  ",
        "\u2581  ",
        " \u2581 ",
        "  \u2581",
        "\n  \t ",
        ">\u2581</",
        "> </",
        "alpha\u2581 alpha",
    ]
    dataset = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/gemma_u2581_space_edge",
        mode="text",
        max_length=64,
        append_eos=False,
        pack_sequences=False,
        num_proc=2,
    )
    actual = tokenize_text_split_natively(dataset, tok, config)
    expected = _reference_tokenized_split(dataset, tok, config)
    assert actual[0]["input_ids"] == [383]
    _assert_tokenized_equal(actual, expected)


def test_missing_c_compiler_falls_back_cleanly(tmp_path, monkeypatch):
    """When gcc/cc is unavailable, native capability queries return False and tokenize/bake fall back to HF."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(text_corpus_bake, "has_c_compiler", lambda: False)
    tok = _build_bytelevel_bpe_tokenizer(_TEKKEN_PAT, use_nfc=False)
    dataset = Dataset.from_dict({"text": ["don't split 12345 https://mistral.ai///\r\n", "alpha word merges 987"]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic/no_compiler_fallback",
        mode="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    assert can_tokenize_text_natively(dataset, tok, config) is False
    assert can_bake_packed_text_natively(dataset, tok, config) is False
    tok_actual = tokenize_dataset(dataset, tok, config)
    tok_expected = _reference_tokenized_split(dataset, tok, config)
    _assert_tokenized_equal(tok_actual, tok_expected)
    packed_actual = preprocess_dataset(dataset, tok, config)["train"]
    packed_expected = _reference_packed_split(dataset, tok, config)
    _assert_packed_equal(packed_actual, packed_expected)


def test_nonstandard_post_processor_and_decoder_rejected_by_native_spec(tmp_path, monkeypatch):
    """Custom post_processors (e.g. duplicating $A or Roberta) and mismatched decoders fall back to HF Rust."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))

    # 1. TemplateProcessing that duplicates $A even under add_special_tokens=False must NOT bypass Rust.
    dup_tok = _build_bytelevel_bpe_tokenizer(_O200K_PAT, use_nfc=False)
    dup_bt = Tokenizer.from_str(dup_tok.backend_tokenizer.to_str())
    dup_bt.post_processor = TemplateProcessing(single="$A $A", special_tokens=[])
    dup_fast = PreTrainedTokenizerFast(tokenizer_object=dup_bt, eos_token="<|endoftext|>")
    dup_hdr = json.loads(dup_fast.backend_tokenizer.to_str())
    assert _extract_native_spec(dup_hdr) is None

    dataset = Dataset.from_dict({"text": ["alpha word", "123 merges"]})
    cfg = PreprocessingConfig(
        model_name_or_path="synthetic/dup_post_processor",
        mode="text",
        max_length=64,
        append_eos=True,
        pack_sequences=False,
        num_proc=2,
    )
    actual_dup = tokenize_dataset(dataset, dup_fast, cfg)
    expected_dup = _reference_tokenized_split(dataset, dup_fast, cfg)
    _assert_tokenized_equal(actual_dup, expected_dup)

    # 2. RobertaProcessing post-processor and non-standard decoder types are rejected by _extract_native_spec.
    rob_bt = Tokenizer.from_str(dup_tok.backend_tokenizer.to_str())
    rob_bt.post_processor = RobertaProcessing(("</s>", 1), ("<s>", 2))
    assert _extract_native_spec(json.loads(rob_bt.to_str())) is None

    bad_dec_bt = Tokenizer.from_str(dup_tok.backend_tokenizer.to_str())
    bad_dec_bt.decoder = WordPieceDecoder()
    assert _extract_native_spec(json.loads(bad_dec_bt.to_str())) is None

    gemma_tok = _build_gemma_u2581_bpe_tokenizer()
    bad_gemma_bt = Tokenizer.from_str(gemma_tok.backend_tokenizer.to_str())
    bad_gemma_bt.decoder = ReplaceDecoder("a", "b")
    assert _extract_native_spec(json.loads(bad_gemma_bt.to_str())) is None


def test_dataset_fingerprint_includes_text_field_and_tokenizer_identity(tmp_path, monkeypatch):
    """Dataset fingerprints must differ across distinct text_field columns and distinct tokenizers."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok_o200k = _build_bytelevel_bpe_tokenizer(_O200K_PAT, use_nfc=False)
    tok_tekken = _build_bytelevel_bpe_tokenizer(_TEKKEN_PAT, use_nfc=False)
    dataset = Dataset.from_dict({"col_a": ["alpha", "word"], "col_b": ["vocab", "alpha"]})

    cfg_a = PreprocessingConfig(
        model_name_or_path="synthetic/fp_a",
        mode="text",
        text_field="col_a",
        max_length=32,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    cfg_b = PreprocessingConfig(
        model_name_or_path="synthetic/fp_a",
        mode="text",
        text_field="col_b",
        max_length=32,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    tok_ds_a = tokenize_text_split_natively(dataset, tok_o200k, cfg_a)
    tok_ds_b = tokenize_text_split_natively(dataset, tok_o200k, cfg_b)
    tok_ds_tekken = tokenize_text_split_natively(dataset, tok_tekken, cfg_a)
    assert len({tok_ds_a._fingerprint, tok_ds_b._fingerprint, tok_ds_tekken._fingerprint}) == 3

    pack_a = bake_packed_text_split(dataset, tok_o200k, cfg_a)
    pack_b = bake_packed_text_split(dataset, tok_o200k, cfg_b)
    pack_tekken = bake_packed_text_split(dataset, tok_tekken, cfg_a)
    assert len({pack_a._fingerprint, pack_b._fingerprint, pack_tekken._fingerprint}) == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
