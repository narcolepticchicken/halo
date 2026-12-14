"""Raw-text parity across native scan windows, Snappy pages and ordered IPC streams."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from datasets.table import InMemoryTable
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import Split
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import _TRL_PACKERS
from halo.data.preprocessed import _native_c_runtime as native
from halo.data.preprocessed import preparation
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.sources import _parquet_native as parquet
from scripts.benchmarks.reference.preparation import PACKED_COLUMNS, digest_rows, read_artifact


def _tokenizer():
    tokens = [*'abx"\\[]{}▁é雪', "<end>", *(f"<0x{i:02X}>" for i in range(256))]
    vocab = {t: i for i, t in enumerate(tokens)}
    merges = []
    for word in ["a" * 10, "ab", "é雪", *("a" * i + '\\"[]{}' for i in range(8))]:
        for i in range(1, len(word)):
            if word[: i + 1] not in vocab:
                vocab[word[: i + 1]] = len(vocab)
                merges.append((word[:i], word[i]))
    backend = Tokenizer(BPE(vocab=vocab, merges=merges, byte_fallback=True))
    backend.normalizer = Replace(" ", "▁")
    backend.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    backend.add_special_tokens(["<tag>", "<tag>xx"])
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")


@pytest.mark.parametrize("indent", [None, 8])
def test_json_escapes_and_short_pieces_across_scan_windows(tmp_path, monkeypatch, indent):
    _tokenizer().save_pretrained(tmp_path)
    source = tmp_path / "tokenizer.json"
    header = json.loads(source.read_bytes())
    source.write_text(json.dumps(header, indent=indent, ensure_ascii=indent is None, separators=(",", ":")))
    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    docs = [
        "x" * shift + " " + "a" * length + suffix
        for shift in range(34)
        for length in range(1, 10)
        for suffix in ('\\"[]{}', "\x00ab", "é雪🚀", "<tag>xxa", " a ab", "")
    ]
    expected = tokenizer(docs, add_special_tokens=False, truncation=False)["input_ids"]
    for row in expected:
        row.append(tokenizer.eos_token_id)

    def reject_fallback(*args, **kwargs):
        pytest.fail("The supported tokenizer must encode every span natively")

    monkeypatch.setattr(bake, "_encode_split_python_fallback", reject_fallback)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", reject_fallback)
    cfg = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=4, pack_sequences=True)
    lazy = load_tokenizer(cfg)
    encoded = bake.tokenize_text_split_natively(Dataset.from_dict({"text": docs}), lazy, cfg)
    assert encoded.data.column("input_ids").to_pylist() == expected
    assert encoded.data.column("attention_mask").to_pylist() == [[1] * len(row) for row in expected]
    assert len(lazy) == len(tokenizer)
    assert lazy._hydrated is None


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("dictionary", [False, True])
def test_portable_snappy_orders_unequal_pages(tmp_path, monkeypatch, version, dictionary):
    texts = [
        None if i % 23 == 0 else ("ab雪é" * (12000 if i % 173 == 0 else i % 31)) + str(i % 67)
        for i in range(3091)
    ]
    table = pa.table(
        {"row": range(len(texts)), "text": texts, "large": pa.array(texts[::-1], type=pa.large_string())},
        metadata={b"source": b"mixed-pages"},
    )
    path = tmp_path / "rows.parquet"
    pq.write_table(
        table,
        path,
        compression="snappy",
        row_group_size=771,
        data_page_size=512,
        write_batch_size=19,
        use_dictionary=dictionary,
        dictionary_pagesize_limit=4096,
        data_page_version=version,
    )
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    monkeypatch.setattr(parquet, "_system_snappy", lambda: None)
    monkeypatch.setattr(native, "_units", {})
    decoded = parquet.read_local_parquet_table_fast(str(path), num_threads=3)
    assert decoded is not None
    decoded.validate(full=True)
    assert decoded.equals(pq.read_table(path), check_metadata=True)
    assert decoded.column("text").num_chunks > 3


@pytest.mark.parametrize("workers", [1, 3, 8])
def test_ipc_reload_keeps_packed_order_and_lengths(tmp_path, monkeypatch, workers):
    monkeypatch.setattr(preparation, "_MIN_IPC_PART_BYTES", 1)
    tokenizer = _tokenizer()
    docs = [("ab " * (i % 19 + 1)) + ("a" * (i % 11)) for i in range(8 * bake._PACK_BATCH_ROWS + 17)]
    cfg = PreprocessingConfig(
        model_name_or_path="", mode="text", num_proc=workers, max_length=53, pack_sequences=True, packing_strategy="bfd"
    )
    rows = tokenizer(docs, add_special_tokens=False, truncation=False)["input_ids"]
    for row in rows:
        row.append(tokenizer.eos_token_id)
    raw = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
    reference = pa.concat_tables(
        [
            _TRL_PACKERS["bfd"](raw.slice(i, bake._PACK_BATCH_ROWS), cfg.max_length)
            for i in range(0, len(raw), bake._PACK_BATCH_ROWS)
        ]
    )
    expected = Dataset(InMemoryTable(reference))
    output = str(tmp_path / "packed")
    result = preparation.preprocess_dataset(Dataset.from_dict({"text": docs}), tokenizer, cfg, output_dir=output)
    actual = read_artifact(output, cfg)
    assert len(actual.cache_files) == workers
    assert actual.features == result["train"].features
    assert digest_rows(actual, PACKED_COLUMNS) == digest_rows(expected, PACKED_COLUMNS)


def test_ipc_streams_handle_misaligned_chunks_and_empty_splits(tmp_path, monkeypatch):
    monkeypatch.setattr(preparation, "_MIN_IPC_PART_BYTES", 1)
    words = pa.chunked_array([["a"], ["b", "c", "d", "e"], ["f"]])
    numbers = pa.chunked_array([[1, 2], [3], [4, 5, 6]])
    dataset = Dataset(InMemoryTable(pa.table({"word": words, "number": numbers})))
    splits = {"train": dataset, "test": Dataset(InMemoryTable(dataset.data.table.slice(0, 0)))}
    assert preparation._save_unsharded_in_memory_fast(splits, str(tmp_path), workers=3)
    restored = load_from_disk(str(tmp_path))
    for name, ds in splits.items():
        assert restored[name].data.table.equals(ds.data.table, check_metadata=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
