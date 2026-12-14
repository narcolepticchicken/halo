"""ByteLevel word boundaries around vector loads, special tokens and capped output."""

import tempfile
from itertools import product
from threading import Event

import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import _native_c_runtime as runtime
from halo.data.preprocessed import prepare_dataset_tool as tool
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig


@pytest.mark.parametrize("limit", [9, 256])
def test_ascii_runs_end_at_exact_byte_boundaries(limit):
    # A crossing merge makes a missed boundary observable in the ids.
    pairs = list(product("abxzABZĠĊ0.'Ã©", repeat=2))
    pairs.extend([("aa", "aa"), ("aaaa", "aaaa"), ("ab", "ab")])
    vocab = [*sorted(ByteLevel.alphabet()), *(a + b for a, b in pairs)]
    backend = Tokenizer(BPE(vocab={token: i for i, token in enumerate(vocab)}, merges=pairs))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    backend.add_special_tokens(["<end>", "<end>extra"])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")
    config = PreprocessingConfig(model_name_or_path="", mode="text", num_proc=4, max_length=limit, append_eos=True)
    boundaries = [" ", "  ", "A", ".", "0", "'s", "'RE", "'ſ", "\r\n", "\x00", "é", "́", "雪", "<end>extra"]
    texts = [
        " ab a xyz " + "a" * n + boundary + "abab Zz aaa ab " * 4 for n, boundary in product(range(68), boundaries)
    ]
    texts.extend(" ab " + "a" * n for n in range(131))
    actual = bake.tokenize_text_split_natively(Dataset.from_dict({"text": texts}), tokenizer, config)
    expected = [
        row.ids[: limit - 1] + [tokenizer.eos_token_id]
        for row in backend.encode_batch(texts, add_special_tokens=False)
    ]
    assert actual.data.column("input_ids").to_pylist() == expected
    assert actual.data.column("attention_mask").to_pylist() == [[1] * len(ids) for ids in expected]


def test_concurrent_library_failure_is_joined_and_delivered(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(runtime, "_units", {})
    monkeypatch.setattr(bake, "_runtime", bake._NativeBakeRuntime())
    backend = Tokenizer(BPE(vocab={s: i for i, s in enumerate(sorted(ByteLevel.alphabet()))}, merges=[]))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>").save_pretrained(tmp_path)
    cfg = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", pack_sequences=True, num_proc=2)
    building = Event()
    binding = Event()
    build_tables = bake._build_bpe_tables
    plan_tables = bake._plan_bpe_tables

    def plan_while_loading(*args, **kwargs):
        assert binding.wait(30)
        return plan_tables(*args, **kwargs)

    def wait_for_encoder(plan, lib):
        building.set()
        assert binding.wait(10)
        return build_tables(plan, lib)

    def fail_bind(lib):
        binding.set()
        assert building.wait(30)
        raise RuntimeError("encoder binding failed")

    monkeypatch.setattr(bake, "_plan_bpe_tables", plan_while_loading)
    monkeypatch.setattr(bake, "_build_bpe_tables", wait_for_encoder)
    monkeypatch.setattr(bake, "_bind_encode_signatures", fail_bind)
    with pytest.raises(RuntimeError, match="encoder binding failed"), bake.native_text_bake_scope():
        bake.start_native_text_bake_compile(cfg, include_pack=True)
        tokenizer = tool.load_tokenizer(cfg)
        bake.bake_packed_text_split(Dataset.from_dict({"text": ["one word"]}), tokenizer, cfg)
    assert binding.is_set() and building.is_set()
    assert bake._runtime.prebuild is None
    assert not bake._runtime.sub_pending
    assert not list(tmp_path.glob("halo_c11_*"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
