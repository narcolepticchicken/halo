"""Native BPE parity under concurrent lookups, truncation and memo saturation."""

from itertools import islice, product
from string import ascii_lowercase

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import _TRL_PACKERS
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig


@pytest.fixture(scope="module")
def corpus():
    words = ["".join(chars) for chars in islice(product(ascii_lowercase, repeat=4), 50_000)]
    common = ["xy", "café", "planet", "bananabana"] * 2 + ["ab" * 16]
    docs = []
    for start in range(0, len(words), 100):
        distant = (start + len(words) // 2) % len(words)
        repeats = words[distant : distant + 20]
        for group in (words[start : start + 10], words[start + 10 : start + 100]):
            docs.append(" ".join(common + group + repeats))
    # 50k distinct eligible pieces contend for the minimum table, even with all repeats.
    assert sum(len(doc.encode()) for doc in docs) <= 4096 * 128
    return Dataset.from_dict({"text": docs})


@pytest.fixture(scope="module", params=["bytelevel", "u2581"])
def reference(request, corpus):
    gemma = request.param == "u2581"
    alphabet = list(ascii_lowercase + "é▁") + [f"<0x{b:02X}>" for b in range(256)] if gemma else ByteLevel.alphabet()
    # Every letter pair can join, so the native ▁ pretokenizer keeps each ASCII word whole.
    merges = list(product(ascii_lowercase, repeat=2))
    vocab = {token: i for i, token in enumerate([*sorted(alphabet), *(a + b for a, b in merges)])}
    backend = Tokenizer(BPE(vocab=vocab, merges=merges, byte_fallback=gemma))
    if gemma:
        backend.normalizer = Replace(" ", "▁")
        backend.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    else:
        backend.pre_tokenizer = Sequence(
            [Split(Regex(bake._CL100K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
        )
    ids = [encoding.ids for encoding in backend.encode_batch(list(corpus["text"]), add_special_tokens=False)]
    rows = pa.table({"input_ids": pa.array(ids, type=pa.list_(pa.int32()))})
    max_length = 223
    packed = {strategy: pack(rows, max_length) for strategy, pack in _TRL_PACKERS.items()}
    return PreTrainedTokenizerFast(tokenizer_object=backend), rows, max_length, packed


@pytest.mark.parametrize("num_proc", [1, 2, 16])
def test_repeated_pieces_match_hf(corpus, reference, num_proc, monkeypatch):
    tokenizer, expected, max_length, packed = reference

    def reject_fallback(*args, **kwargs):
        pytest.fail("The stress corpus must exercise the native encoder for every document")

    monkeypatch.setattr(bake, "_encode_split_python_fallback", reject_fallback)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", reject_fallback)
    config = PreprocessingConfig(
        model_name_or_path="",
        mode="text",
        append_eos=False,
        pack_sequences=True,
        max_length=max_length,
        num_proc=num_proc,
    )
    encoded = bake.tokenize_text_split_natively(corpus, tokenizer, config)
    ids = encoded.data.column("input_ids")
    assert ids.num_chunks == num_proc
    assert ids.equals(expected["input_ids"])

    for strategy in ("bfd", "bfd_split", "wrapped"):
        config.packing_strategy = strategy
        actual = bake.bake_packed_text_split(corpus, tokenizer, config)
        for column in ("input_ids", "seq_lengths"):
            assert actual.data.column(column).equals(packed[strategy][column]), (strategy, column)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
