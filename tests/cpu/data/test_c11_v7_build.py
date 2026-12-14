"""Ordered BPE table construction from overlapping vocabulary and merge keys."""

import json
from itertools import product
from string import ascii_letters, digits

import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig


@pytest.mark.parametrize(("workers", "indent"), [(1, None), (7, 0), (16, 2)])
def test_repeated_keys_preserve_tokenizer_order(tmp_path, workers, indent):
    # Separate the two occurrences across partitions and keep a competing merge between them.
    pairs = list(product(ascii_letters + digits + '!"\\[],', repeat=2))
    tokens = [*sorted(ByteLevel.alphabet()), *(a + b for a, b in pairs)]
    backend = Tokenizer(BPE(vocab={token: i for i, token in enumerate(tokens)}, merges=pairs))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    data = json.loads(backend.to_str())
    data["model"]["merges"].append(["a", "b"])
    # Direct JSON loading keeps duplicates that a tokenizer save would canonicalize.
    raw = json.dumps(data, indent=indent).replace('"vocab": {', '"vocab": {"ZZ": 0,', 1)
    (tmp_path / "tokenizer.json").write_text(raw, encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    expected = Tokenizer.from_str(raw)
    texts = ["abc", "ZZ", "!!", "abcabcabc", '"[],\\', *[a + b for a, b in pairs]]
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=workers, append_eos=False)
    with bake.native_text_bake_scope():
        tokenizer = bake.try_load_lazy_local_fast_tokenizer(config)
        rows = bake.tokenize_text_split_natively(Dataset.from_dict({"text": texts}), tokenizer, config)
    assert rows["input_ids"][:] == [entry.ids for entry in expected.encode_batch(texts, add_special_tokens=False)]
    assert len(tokenizer) == expected.get_vocab_size()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
