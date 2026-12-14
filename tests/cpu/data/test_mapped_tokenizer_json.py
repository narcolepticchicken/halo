"""The local BPE reader must preserve the tokenizer's special tokens, even when table contents are shared."""

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from tokenizers.processors import TemplateProcessing

from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.repo import REPO_ROOT


@pytest.fixture
def mapped(tmp_path):
    vocab = {word: i for i, word in enumerate([*sorted(ByteLevel.alphabet()), "ab", "xy", "xyz"])}
    tok = Tokenizer(BPE(vocab=vocab, merges=[("a", "b")], ignore_merges=True))
    tok.pre_tokenizer = Sequence(
        [Split(Regex(bake._TEKKEN_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tok.add_special_tokens(["<end>", "[other]", "<end>!"])
    tok.save(str(tmp_path / "tokenizer.json"), pretty=True)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<end>", "tokenizer_class": "PreTrainedTokenizerFast"})
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    cfg = PreprocessingConfig(
        model_name_or_path=str(tmp_path), mode="text", num_proc=2, max_length=64, append_eos=True, pack_sequences=False
    )
    try:
        yield tok, cfg
    finally:
        bake.abort_native_text_bake_compile()


def test_mapped_bytelevel_does_not_read_json_in_python(mapped, tmp_path, monkeypatch):
    backend, cfg = mapped
    read_bytes = Path.read_bytes

    def read_small(path):
        assert path.name != "tokenizer.json"
        return read_bytes(path)

    def no_skeleton(*args):
        pytest.fail("The ordinary ByteLevel header should be read directly from the mapping")

    monkeypatch.setattr(Path, "read_bytes", read_small)
    monkeypatch.setattr(bake, "_fallback_header", no_skeleton)
    docs = ["xy", "xyz", "a[other]b<end>!", "<not-added>雪", "abab"]
    source = Dataset.from_dict({"text": docs})
    for eos in ("<end>", "[other]"):
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": eos}))
        tokenizer = load_tokenizer(cfg)
        result = tokenize_dataset(source, tokenizer, cfg)
        assert tokenizer._hydrated is None
        assert tokenizer.eos_token_id == tokenizer.pad_token_id == backend.token_to_id(eos)
        assert len(tokenizer) == backend.get_vocab_size()
        assert result.data.schema.field("input_ids").type.value_type == pa.int32()
        expected = [backend.encode(text, add_special_tokens=False).ids + [backend.token_to_id(eos)] for text in docs]
        assert list(result["input_ids"]) == expected
        assert list(result["attention_mask"]) == [[1] * len(ids) for ids in expected]


def test_unusual_settings_cannot_reuse_a_valid_header(mapped, tmp_path):
    _, cfg = mapped
    tokenizer = load_tokenizer(cfg)
    assert tokenizer.eos_token == "<end>"
    settings = tmp_path / "tokenizer_config.json"
    settings.write_text(json.dumps({"split_special_tokens": True, "eos_token": "<end>"}))
    assert bake.try_load_lazy_local_fast_tokenizer(cfg) is None
    settings.write_text(json.dumps({"eos_token": "<missing>"}))
    second = bake.try_load_lazy_local_fast_tokenizer(cfg)
    bake._join_native_prebuild(raise_error=True)
    assert bake._runtime.prebuilt[1] is None
    assert bake._plan_bpe_tables(second, second._raw_json_bytes, num_threads=1) is None


def test_custom_postprocessor_preserves_repeated_sequence(mapped, tmp_path):
    backend, cfg = mapped
    backend.post_processor = TemplateProcessing(single="$A $A")
    backend.save(str(tmp_path / "tokenizer.json"))
    tok = load_tokenizer(cfg)
    rows = tokenize_dataset(Dataset.from_dict({"text": ["xyz"]}), tok, cfg)
    assert rows[0]["input_ids"] == backend.encode("xyz", add_special_tokens=False).ids + [backend.token_to_id("<end>")]


def test_fresh_process_prepares_text_without_training_imports(mapped, tmp_path):
    pq.write_table(pa.table({"text": ["xy", "[other]", "ab"]}), tmp_path / "rows.parquet")
    probe = """
import sys
from pathlib import Path
from datasets import load_from_disk
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from halo.data.preprocessed.metadata import PreprocessingConfig

root = Path(sys.argv[1])
args = PrepareDatasetArguments(input=str(root / "rows.parquet"), output=str(root / "baked"))
cfg = PreprocessingConfig(model_name_or_path=str(root), mode="text", num_proc=2, max_length=64,
                          append_eos=True, pack_sequences=True, packing_strategy="bfd")
run_dataset_preparation(args, cfg)
ds = load_from_disk(args.output)["train"]
assert sum(map(len, ds["input_ids"])) == 6
assert sorted(x for row in ds["seq_lengths"] for x in row) == [2, 2, 2]
loaded = set(sys.modules).intersection({"torch", "accelerate", "transformers", "triton", "fla",
                                        "halo.models", "halo.model_loading"})
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path)], cwd=REPO_ROOT, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
