"""Exact ByteLevel token ids across direct-map collisions and capped pair copies."""

import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig


@pytest.mark.parametrize("append_eos", [False, True])
def test_piece_collisions_and_final_pair_with_one_slot_left(append_eos, monkeypatch):
    # The short pair shares slot 41806. The wide pair shares slot 2365 and the first eight bytes.
    words = ["aaod", "aoaa", "abcdefghaaqa", "abcdefghaark"]
    vocab = [*sorted(ByteLevel.alphabet()), *words, "xy", "ĀĀ", "ĀĀĀ"]
    backend = Tokenizer(BPE(vocab={word: i for i, word in enumerate(vocab)}, merges=[("x", "y")], ignore_merges=True))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")
    config = PreprocessingConfig(
        model_name_or_path="", mode="text", num_proc=1, max_length=2 + int(append_eos), append_eos=append_eos
    )

    def reject_fallback(*args, **kwargs):
        pytest.fail("The ByteLevel input must run through the native encoder")

    monkeypatch.setattr(bake, "_encode_split_python_fallback", reject_fallback)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", reject_fallback)
    # xya produces two ids, but a preceding numeral leaves room for only one.
    pieces = [*words, "\x00\x00", "\x00\x00\x00", "xya", "0xya", "xya"]
    texts = [piece + suffix for suffix in (" longer tail", " other tail", "") for piece in pieces * 3]
    actual = bake.tokenize_text_split_natively(Dataset.from_dict({"text": texts}), tokenizer, config)
    eos = [tokenizer.eos_token_id] if append_eos else []
    expected = [row.ids[:2] + eos for row in backend.encode_batch(texts, add_special_tokens=False)]
    assert actual.data.column("input_ids").to_pylist() == expected
    assert actual.data.column("attention_mask").to_pylist() == [[1] * len(row) for row in expected]


def test_raw_library_can_precede_packing_in_one_process(monkeypatch):
    monkeypatch.setattr(bake, "_runtime", bake._NativeBakeRuntime())
    backend = Tokenizer(BPE(vocab={c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))}, merges=[]))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")
    cfg = PreprocessingConfig(model_name_or_path="", mode="text", num_proc=2, max_length=4, append_eos=True)
    data = Dataset.from_dict({"text": ["a", "a"]})
    with bake.native_text_bake_scope():
        raw = bake.tokenize_text_split_natively(data, tokenizer, cfg)
        encoder = bake._ensure_encoder_lib(bake._MODE_BYTELEVEL)
        assert not hasattr(encoder, "pack_shards_parallel")
        cfg.pack_sequences = True
        packed = bake.bake_packed_text_split(data, tokenizer, cfg)
    assert packed.data.column("input_ids").to_pylist() == [raw.data.column("input_ids")[0].as_py() * 2]
    assert packed.data.column("seq_lengths").to_pylist() == [[2, 2]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
