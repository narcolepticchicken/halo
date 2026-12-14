"""Cold native bakes, short pieces and truncated output."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import _native_c_runtime as runtime
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources import _parquet_native as parquet


@pytest.fixture
def tokenizer():
    pairs = [(c * length, c * length) for c in "abc" for length in (1, 2, 4)]
    pairs.extend([("!", "!"), ("!!", "/"), ("Ġ", "!"), ("0", "0")])
    words = [*sorted(ByteLevel.alphabet()), *(left + right for left, right in pairs)]
    backend = Tokenizer(BPE(vocab={word: i for i, word in enumerate(words)}, merges=pairs))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")


def test_truncated_piece_does_not_poison_the_next_document(tokenizer):
    # The prefix leaves room for only the first id of a two-id piece.
    # The following document needs both, including when one half of the key changes.
    a, b, c = (letter * 8 for letter in "abc")
    texts = ["0" + a + b, a + b, a + c, b + c, a + b, "0" + a + b, a + b, a, a + "a", a + a + "a"]
    texts.extend(["!!/", " !!/", "!!/\r\n/", "!!/雪", "\x00!!", "00", "0", "0000", "a\x00", "ab"] * 4)
    config = PreprocessingConfig(model_name_or_path="", mode="text", num_proc=1, max_length=3, append_eos=True)
    actual = bake.tokenize_text_split_natively(Dataset.from_dict({"text": texts}), tokenizer, config)
    expected = [
        row.ids[:2] + [tokenizer.eos_token_id]
        for row in tokenizer.backend_tokenizer.encode_batch(texts, add_special_tokens=False)
    ]
    assert actual.data.column("input_ids").to_pylist() == expected
    assert actual.data.column("attention_mask").to_pylist() == [[1] * len(row) for row in expected]


def test_cold_local_bake_compiles_only_two_units(tmp_path, monkeypatch, tokenizer):
    monkeypatch.setattr(bake, "_runtime", bake._NativeBakeRuntime())
    monkeypatch.setattr(runtime, "_units", {})
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    tokenizer.save_pretrained(tmp_path)
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path), mode="text", pack_sequences=True, num_proc=2, max_length=4, append_eos=True
    )
    source = pa.table({"text": ["aaaaaaaa"] * 64})
    path = tmp_path / "input.parquet"
    pq.write_table(source, path, compression="snappy", use_dictionary=False)
    compiler = runtime._start_compile_unit
    levels = []

    def record(name, source, opt_level, *args, **kwargs):
        levels.append(opt_level)
        return compiler(name, source, opt_level, *args, **kwargs)

    monkeypatch.setattr(runtime, "_start_compile_unit", record)
    with bake.native_text_bake_scope():
        bake.start_native_text_bake_compile(config, include_pack=True)
        local = bake.try_load_lazy_local_fast_tokenizer(config)
        table = parquet.read_local_parquet_table_fast(str(path), 2)
        assert table.equals(source)
        packed = bake.bake_packed_text_split(Dataset(table), local, config)
    ids = tokenizer.backend_tokenizer.encode("aaaaaaaa", add_special_tokens=False).ids + [tokenizer.eos_token_id]
    assert packed.data.column("input_ids").to_pylist() == [ids * 2] * 32
    assert packed.data.column("seq_lengths").to_pylist() == [[2, 2]] * 32
    assert sorted(levels) == ["-O1", "-O3"]


def test_cold_hub_id_bake_compiles_only_two_units(tmp_path, monkeypatch, tokenizer):
    monkeypatch.setattr(bake, "_runtime", bake._NativeBakeRuntime())
    monkeypatch.setattr(runtime, "_units", {})
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    monkeypatch.setattr(bake, "_peek_local_encoder_mode", lambda _path: None)
    tokenizer.save_pretrained(tmp_path)
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path), mode="text", pack_sequences=True, num_proc=2, max_length=4, append_eos=True
    )
    source = pa.table({"text": ["aaaaaaaa"] * 64})
    path = tmp_path / "input.parquet"
    pq.write_table(source, path, compression="snappy", use_dictionary=False)
    compiler = runtime._start_compile_unit
    names = []

    def record(name, source, opt_level, *args, **kwargs):
        names.append(name)
        return compiler(name, source, opt_level, *args, **kwargs)

    monkeypatch.setattr(runtime, "_start_compile_unit", record)
    with bake.native_text_bake_scope():
        bake.start_native_text_bake_compile(config, include_pack=True)
        local = bake.try_load_lazy_local_fast_tokenizer(config)
        table = parquet.read_local_parquet_table_fast(str(path), 2)
        packed = bake.bake_packed_text_split(Dataset(table), local, config)
    assert packed.num_rows == 32
    assert sorted(names) == ["bpe_enc_bl", "json_scan"]


def test_failed_shared_load_is_retried_only_in_a_new_bake(monkeypatch):
    monkeypatch.setattr(bake, "_runtime", bake._NativeBakeRuntime())
    original = bake._bind_cold_signatures
    attempts = 0

    def fail_first(lib):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("cold library binding failed")
        original(lib)

    monkeypatch.setattr(bake, "_bind_cold_signatures", fail_first)
    with bake.native_text_bake_scope():
        bake.start_native_text_bake_compile(PreprocessingConfig(model_name_or_path="", mode="text", num_proc=2))
        for _ in range(2):
            with pytest.raises(RuntimeError, match="cold library binding failed"):
                bake._ensure_native_lib()
    with bake.native_text_bake_scope():
        bake._ensure_native_lib()
    assert attempts == 2


def test_standalone_compiler_error_does_not_survive_a_retry(monkeypatch):
    monkeypatch.setattr(bake, "_runtime", bake._NativeBakeRuntime())
    with monkeypatch.context() as missing:
        missing.setattr(runtime.shutil, "which", lambda name: None)
        with pytest.raises(RuntimeError, match="requires 'gcc' or 'cc'"):
            bake._ensure_native_lib()
    assert bake._ensure_native_lib().json_locate_and_plan_model is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
