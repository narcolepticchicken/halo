"""Bit-for-bit parity tests for Nemotron BPE pre-tokenization (`pat_kind = 4`) in C11 native tokenizer."""

import json
import random
from pathlib import Path

import pytest
from datasets import Dataset
from huggingface_hub import try_to_load_from_cache
from tokenizers import Regex, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.text_corpus_bake import (
    _MODE_BYTELEVEL,
    _NEMOTRON_PAT,
    LazyLocalFastTokenizer,
    _extract_native_spec,
    _get_raw_tokenizer_json_bytes,
    _resolve_bpe_tables_with_mode,
    bake_packed_text_split,
    can_bake_packed_text_natively,
    can_tokenize_text_natively,
    tokenize_text_split_natively,
    try_load_lazy_local_fast_tokenizer,
)


def _build_synthetic_nemotron_fast_tokenizer() -> PreTrainedTokenizerFast:
    vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2, "<|im_end|>": 3, "<think>": 4, "</think>": 5}
    byte_tok = ByteLevel.alphabet()
    for ch in sorted(byte_tok):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    # Add multi-char vocab items including contractions, whole words, and slash-punct combos
    merges = [
        ("d", "o"),
        ("do", "n"),
        ("'", "t"),
        ("'", "T"),
        ("'", "s"),
        ("D", "O"),
        ("DO", "N"),
        ("H", "e"),
        ("He", "l"),
        ("Hel", "l"),
        ("Hell", "o"),
        ("Ġ", "w"),
        ("Ġw", "o"),
        ("Ġwo", "r"),
        ("Ġwor", "l"),
        ("Ġworl", "d"),
        ("Ġ", "h"),
        ("Ġh", "e"),
        ("Ġhe", "l"),
        ("Ġhel", "l"),
        ("Ġhell", "o"),
        ("/", "b"),
        ("/", "c"),
        ("/", "/"),
        ("//", "/"),
        ("Ġ", "a"),
    ]
    for a, b in merges:
        ab = a + b
        if ab not in vocab:
            vocab[ab] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, ignore_merges=True))
    tok.pre_tokenizer = Sequence(
        [
            Split(Regex(_NEMOTRON_PAT), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )
    tok.post_processor = ByteLevelProcessor(add_prefix_space=True, trim_offsets=False, use_regex=True)
    tok.decoder = ByteLevelDecoder(add_prefix_space=True, trim_offsets=True, use_regex=True)
    tok.add_special_tokens(["<unk>", "<s>", "</s>", "<|im_end|>", "<think>", "</think>"])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="<|im_end|>",
        pad_token="<|im_end|>",
    )


def test_nemotron_pat_spec_extracted() -> None:
    fast = _build_synthetic_nemotron_fast_tokenizer()
    header = json.loads(fast.backend_tokenizer.to_str())
    assert _extract_native_spec(header) == (_MODE_BYTELEVEL, 4, 0)


def test_nemotron_synthetic_parity_contractions_digits_slashes_unicode() -> None:
    fast = _build_synthetic_nemotron_fast_tokenizer()
    texts = [
        "Hello world",
        " hello",
        "1234567890",
        "a1b23c456",
        "don't DON'T I'm you've they're it's we'll she'd",
        "a/b/c\nfoo///\r\nbar",
        "!a ! .. foo \n  \r\n   ",
        "café naïve 日本語 🚀 e\u0301",
        "<unk><s></s><think>hi</think><|im_end|><div>not</div>",
        "   \t   \n\n  ",
    ]
    ds = Dataset.from_dict({"text": texts})

    for max_len, app_eos in [(128, False), (20, True)]:
        cfg = PreprocessingConfig(
            model_name_or_path="synthetic/nemotron",
            mode="text",
            text_field="text",
            max_length=max_len,
            num_proc=2,
            append_eos=app_eos,
        )
        resolved = _resolve_bpe_tables_with_mode(cfg, fast, _get_raw_tokenizer_json_bytes(fast), num_threads=2)
        assert resolved is not None
        assert can_tokenize_text_natively(ds, fast, cfg)
        out = tokenize_text_split_natively(ds, fast, cfg, "train")
        assert len(out) == len(texts)
        cap = max_len - 1 if app_eos else max_len
        for idx, text in enumerate(texts):
            ref = fast(text, truncation=True, max_length=cap, add_special_tokens=False)["input_ids"]
            if app_eos:
                ref = [*ref, fast.eos_token_id]
            assert list(out[idx]["input_ids"]) == ref

    # Verify digits split 1-per-token (not 3-per-token) and contractions do not merge onto preceding words
    single_ds = Dataset.from_dict({"text": ["1234", "don't"]})
    cfg_no_eos = PreprocessingConfig(
        model_name_or_path="synthetic/nemotron",
        mode="text",
        text_field="text",
        max_length=64,
        num_proc=1,
        append_eos=False,
    )
    out_digits = tokenize_text_split_natively(single_ds, fast, cfg_no_eos, "train")
    assert len(out_digits[0]["input_ids"]) == 4
    assert list(out_digits[1]["input_ids"]) == fast("don", add_special_tokens=False)["input_ids"] + fast(
        "'t", add_special_tokens=False
    )["input_ids"]


def test_nemotron_cached_snapshot_parity_and_packing() -> None:
    cached = try_to_load_from_cache(
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "tokenizer.json",
        revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    )
    if not (isinstance(cached, str) and Path(cached).with_name("tokenizer_config.json").is_file()):
        pytest.skip("Nemotron 3.5 Lightning tokenizer snapshot is unavailable locally")

    snap_dir = str(Path(cached).parent)
    hf_tok = AutoTokenizer.from_pretrained(snap_dir)
    if hf_tok.pad_token is None:
        hf_tok.pad_token = hf_tok.eos_token

    rng = random.Random(42)
    pieces = [
        "hello",
        "World",
        "DON",
        "don",
        "'t",
        "'s",
        "'RE",
        "'ve",
        " ",
        "\n",
        "\r\n",
        "/",
        "///",
        "0",
        "123",
        "café",
        "🚀",
        "<s>",
        "<think>",
        "</think>",
        "<|im_end|>",
        "<SPECIAL_999>",
        "<div>",
    ]
    texts = ["".join(rng.choices(pieces, k=rng.randint(1, 20))) for _ in range(100)]
    ds = Dataset.from_dict({"text": texts})

    cfg = PreprocessingConfig(
        model_name_or_path=snap_dir,
        mode="text",
        text_field="text",
        max_length=32,
        num_proc=2,
        append_eos=True,
    )
    lazy = try_load_lazy_local_fast_tokenizer(cfg)
    assert isinstance(lazy, LazyLocalFastTokenizer)
    assert can_tokenize_text_natively(ds, lazy, cfg)
    out = tokenize_text_split_natively(ds, lazy, cfg, "train")
    for idx, text in enumerate(texts):
        ref = hf_tok(text, truncation=True, max_length=31, add_special_tokens=False)["input_ids"]
        ref = [*ref, hf_tok.eos_token_id]
        assert list(out[idx]["input_ids"]) == ref

    cfg_pack = PreprocessingConfig(
        model_name_or_path=snap_dir,
        mode="text",
        text_field="text",
        max_length=64,
        num_proc=2,
        append_eos=True,
        pack_sequences=True,
    )
    lazy_pack = try_load_lazy_local_fast_tokenizer(cfg_pack)
    assert can_bake_packed_text_natively(ds, lazy_pack, cfg_pack)
    packed = bake_packed_text_split(ds, lazy_pack, cfg_pack, "train")
    assert len(packed) > 0
    assert set(packed.column_names) >= {"input_ids", "seq_lengths"}
