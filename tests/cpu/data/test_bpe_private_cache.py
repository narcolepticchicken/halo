"""Exact ByteLevel IDs under dictionary collisions, piece evictions and truncated repeats."""

from itertools import product
from string import ascii_lowercase

import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig


def test_whole_pieces_and_partial_merges_survive_evictions(monkeypatch):
    # Every other triple is a whole token with no producing merge. Near misses must
    # still merge by rank, even after a previous occurrence ran out of output space.
    words = ["".join(chars) for chars in product(ascii_lowercase, repeat=3)]
    tokens = [*sorted(ByteLevel.alphabet()), "ab", *words[::2], "a" * 28, "a" * 29]
    vocab = {token: i for i, token in enumerate(tokens)}
    backend = Tokenizer(BPE(vocab=vocab, merges=[("a", "b")], ignore_merges=True))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._TEKKEN_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    backend.add_special_tokens(["<stop>", "[stop]", "{stop}"])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    words.extend(["a" * 28, "a" * 29, "ab" * 12, "ab" * 13])
    docs = ["12345" + word + "[stop]" + word for word in words]
    docs += [word + "<stop>" + word + "{stop}" for word in reversed(words)]
    cfg = PreprocessingConfig(
        model_name_or_path="", mode="text", append_eos=False, num_proc=1, pack_sequences=False, max_length=6
    )

    def reject_fallback(*args, **kwargs):
        pytest.fail("ByteLevel vocabulary lookup unexpectedly fell back")

    monkeypatch.setattr(bake, "_encode_split_python_fallback", reject_fallback)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", reject_fallback)
    actual = bake.tokenize_text_split_natively(Dataset.from_dict({"text": docs}), tok, cfg)
    expected = [item.ids[: cfg.max_length] for item in backend.encode_batch(docs, add_special_tokens=False)]
    assert list(actual["input_ids"]) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
