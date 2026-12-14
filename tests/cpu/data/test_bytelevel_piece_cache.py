"""ByteLevel token identity across worker buffer growth, cache collisions and partial fallback."""

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFC
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig


def test_worker_slices_preserve_repeated_prefixes_and_short_tails():
    words = ["a" * size for size in range(2, 9)]
    words += ["abcdefgh" + suffix for suffix in ("i", "j", "k", "ijklmnop", "ijklmnox")]
    words += ["z" * size for size in (29, 30, 31)]
    tokens = [*sorted(ByteLevel.alphabet()), "ab", "bc", *words]
    vocab = {token: i for i, token in enumerate(tokens)}
    backend = Tokenizer(BPE(vocab=vocab, merges=[("a", "b"), ("b", "c")], ignore_merges=True))
    backend.normalizer = NFC()
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._TEKKEN_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    # Digits emit one token per byte, forcing allocations to grow across successive claims.
    docs = [f"{words[i % len(words)]}{i:016d}abc{words[i % 7]}" for i in range(4096)]
    docs[0] = "e\u0301"
    docs[17] = None
    docs[-len(words) :] = words
    expected = [item.ids for item in backend.encode_batch([d for d in docs if d], add_special_tokens=False)]
    cfg = PreprocessingConfig(model_name_or_path="", mode="text", num_proc=2, pack_sequences=True, append_eos=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    ids = bake.tokenize_text_split_natively(Dataset.from_dict({"text": docs}), tokenizer, cfg).data.column("input_ids")
    # One shard is rebuilt for NFC. The remaining Arrow slices share at most two exact-size buffers.
    slices = [chunk.values.buffers()[1] for chunk in ids.chunks[1:]]
    assert len(slices) > cfg.num_proc
    parents = {buf.parent.address: buf.parent.size for buf in slices}
    assert len(parents) <= cfg.num_proc
    assert ids.equals(pa.chunked_array([pa.array(expected, type=pa.list_(pa.int32()))]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
