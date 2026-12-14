"""Exact byte-level tokenization, ordered packing and direct Parquet decoding on local inputs."""

import gc
import tempfile
from itertools import product

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from datasets.table import InMemoryTable
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.preprocessed import _native_c_runtime as runtime
from halo.data.preprocessed import prepare_dataset_tool as tool
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import _parquet_native as parquet
from scripts.benchmarks.reference.preparation import PACKED_COLUMNS, TOKEN_COLUMNS, digest_rows, read_artifact


def _tokenizer(ignore_merges):
    alphabet = sorted(ByteLevel.alphabet())
    # Make an incorrect split observable even at punctuation, numeric or case boundaries.
    merges = list(product("ĠĊĉabcABC0123.'-!", repeat=2))
    merges.extend([("ab", "c"), ("abc", "abc"), ("abcabc", "ab")])
    # xy is deliberately in the vocabulary without a merge rule.
    vocab = {word: i for i, word in enumerate([*alphabet, *(a + b for a, b in merges), "xy"])}
    backend = Tokenizer(BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    backend.add_special_tokens(["<end>", "<end>more"])
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")


@pytest.mark.parametrize("ignore_merges", [False, True])
@pytest.mark.parametrize("limit", [2, 3, 9, 128])
def test_short_keys_truncation_and_boundaries(ignore_merges, limit):
    tok = _tokenizer(ignore_merges)
    texts = [
        "xy xy xy<end>morexy abcabcab!",
        "abcabcab abcabc abc ABC abcabcab",
        "aab abcabcab aab abcabcab",
        "a\x00a\x00aa\x00\x00 a'RE a'S a'ſ abc\u0301b",
        "abc中A.B.1! 2\tAa\nABcA 123٤٥ café.\r\n/",
        *[prefix + "abcABc'LL! a.b-abc 1234" for prefix in ("", " ", "-", "!", "\t", "\r", "\n", "'")],
        *["abcabcab" + "a" * tail for tail in range(10)],
    ] * 3
    config = PreprocessingConfig(model_name_or_path="", mode="text", max_length=limit, num_proc=1, append_eos=True)
    actual = bake.tokenize_text_split_natively(Dataset.from_dict({"text": texts}), tok, config)
    encoded = tok.backend_tokenizer.encode_batch(texts, add_special_tokens=False)
    expected = [[*item.ids[: limit - 1], tok.eos_token_id] for item in encoded]
    assert actual.data.column("input_ids").to_pylist() == expected
    assert actual.data.column("attention_mask").to_pylist() == [[1] * len(row) for row in expected]


def test_uneven_sliced_chunks_keep_order_through_ipc(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _tokenizer(False)
    rows = [f"{i}. " + "abcabcab " * (800 if i % 5 == 0 else 2) for i in range(2431)]
    rows[::61] = [None] * len(rows[::61])
    rows[::83] = [""] * len(rows[::83])
    src = pa.array(["discard", *rows, "discard"], type=pa.large_string())
    text = pa.chunked_array(
        [src.slice(1, 410), src.slice(411, 0), src.slice(411, 607), src.slice(1018, len(rows) - 1017)]
    )
    dataset = Dataset(InMemoryTable(pa.table({"text": text})))
    cfg = PreprocessingConfig(
        model_name_or_path="", mode="text", num_proc=3, pack_sequences=True, max_length=83, append_eos=True
    )
    ids = [tok.backend_tokenizer.encode(row, add_special_tokens=False).ids + [tok.eos_token_id] for row in rows if row]
    reference = Dataset.from_dict({"input_ids": ids})
    expected = coordinated_pack(reference, seq_length=cfg.max_length, num_proc=1)
    tokenized = tokenize_dataset(dataset, tok, cfg)
    assert digest_rows(tokenized, TOKEN_COLUMNS) == digest_rows(reference, TOKEN_COLUMNS)
    output = str(tmp_path / "baked")
    preprocess_dataset(dataset, tok, cfg, output_dir=output)
    assert digest_rows(read_artifact(output, cfg), PACKED_COLUMNS) == digest_rows(expected, PACKED_COLUMNS)


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize("compression", ["snappy", "none"])
def test_native_parquet_mixed_columns_and_tails(tmp_path, monkeypatch, version, dictionary, compression):
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    values = [None, "", "z" * 65, "ab" * 119, "abc" * 62, "café中", "abcdefghijklmno" * 7]
    values.extend(("0123456789abcdef" * 7)[:n] + str(n) for n in range(80))
    rows = [values[(i * 17) % len(values)] for i in range(3339)]
    table = pa.table({"text": rows, "index": range(len(rows)), "other": pa.array(rows[::-1], type=pa.large_string())})
    path = tmp_path / "mixed.parquet"
    pq.write_table(
        table,
        path,
        compression=compression,
        data_page_version=version,
        use_dictionary=dictionary,
        row_group_size=659,
        data_page_size=1024,
        write_batch_size=51,
    )
    cols = ("other", "index", "text")
    actual = parquet.read_local_parquet_table_fast(str(path), 4, columns=cols)
    assert actual is not None
    gc.collect()
    assert actual.equals(pq.read_table(path, columns=list(cols)), check_metadata=True)


def test_failed_config_drains_compilers_before_returning(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(runtime, "_units", {})
    monkeypatch.setattr(bake._runtime, "lib", None)
    monkeypatch.setattr(bake._runtime, "sub_libs", {})
    monkeypatch.setattr(bake._runtime, "sub_pending", {})
    _tokenizer(False).save_pretrained(tmp_path)
    cfg = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", pack_sequences=True)
    args = tool.PrepareDatasetArguments(input=str(tmp_path / "input"), output=str(tmp_path / "out"))
    workers = []

    def fail_config(*args, **kwargs):
        workers.extend(proc for proc, _ in bake._runtime.sub_pending.values())
        workers.extend(unit.pending[0] for unit in runtime._units.values() if unit.pending)
        raise ValueError("invalid input config")

    monkeypatch.setattr(tool.AutoConfig, "from_pretrained", fail_config)
    with pytest.raises(ValueError, match="invalid input config"):
        tool.run_dataset_preparation(args, cfg)
    assert workers and all(proc.returncode is not None for proc in workers)
    assert not list(tmp_path.glob("halo_c11_*"))


def test_parallel_compiler_target_retries_and_source_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(runtime, "_units", {})
    monkeypatch.setattr(runtime, "_arch_flags_supported", True)
    start = runtime._start_compile_unit

    def reject_native_target(name, source, opt_level, extra_flags, *, use_native_arch):
        if use_native_arch:
            extra_flags = ("-munsupported-test-target",)
        return start(name, source, opt_level, extra_flags, use_native_arch=use_native_arch)

    monkeypatch.setattr(runtime, "_start_compile_unit", reject_native_target)
    sources = {f"unit_{i}": f"int value(void) {{ return {i}; }}" for i in (1, 2)}
    for name, source in sources.items():
        runtime.start_background_compile(name, source)
    for i, (name, source) in enumerate(sources.items(), start=1):
        lib = runtime.ensure_compiled_lib(name, source, lambda _: None)
        assert lib.value() == i
    assert not list(tmp_path.glob("halo_c11_*"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
