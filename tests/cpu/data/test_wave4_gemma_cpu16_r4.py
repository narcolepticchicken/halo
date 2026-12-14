"""Parity for short BPE keys, borrowed Snappy pages and the packed artifact's lifetime."""

import ctypes
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import Split
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import _TRL_PACKERS
from halo.data.preprocessed import preparation
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import _parquet_native as parquet
from scripts.benchmarks.reference.preparation import PACKED_COLUMNS, digest_rows, read_artifact


@pytest.fixture
def tokenizer_dir(tmp_path):
    directory = tmp_path / "model"
    alphabet = [*"abcxyé雪▁", "\x00", "<end>", *(f"<0x{i:02X}>" for i in range(256))]
    vocab = {symbol: index for index, symbol in enumerate(alphabet)}
    merges = []
    for word in ["a" * 16, "a" * 8 + "bcxya", "a" * 8 + "bcxyb", "▁ab", "é雪", "a\x00", "a\x00b"]:
        for end in range(2, len(word) + 1):
            if word[:end] not in vocab:
                vocab[word[:end]] = len(vocab)
                merges.append((word[: end - 1], word[end - 1]))
    backend = Tokenizer(BPE(vocab=vocab, merges=merges, byte_fallback=True))
    backend.normalizer = Replace(" ", "▁")
    backend.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    backend.add_special_tokens(["<tag>", "<tag>ab"])
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>").save_pretrained(directory)
    return directory


@pytest.mark.parametrize("max_length", [2, 4, 128])
def test_indexed_short_pieces_and_terminal_bytes(tokenizer_dir, max_length, monkeypatch):
    docs = [
        prefix + "a" * n + ending
        for n in range(1, 18)
        for prefix in ("", "ab ", "é雪", "a\x00", "a\x00b ", "a<tag>ab", "🚲")
        for ending in ("", "bcxya", "bcxyb", "é雪", " " + "x" * 12, "<tag>🏠")
    ]
    data = Dataset.from_dict({"text": [None, "", *docs]})
    selected = list(range(len(data) - 1, -1, -2)) + list(range(len(data))) + [4, 4, 3]
    data = data.select(selected)
    reference = AutoTokenizer.from_pretrained(tokenizer_dir)
    expected = reference([s for s in data["text"] if s], add_special_tokens=False, truncation=False)["input_ids"]
    expected = [row[: max_length - 1] + [reference.eos_token_id] for row in expected]
    cfg = PreprocessingConfig(model_name_or_path=str(tokenizer_dir), mode="text", num_proc=4, max_length=max_length)

    def reject_fallback(*args, **kwargs):
        pytest.fail("Supported short pieces must remain on the native path")

    monkeypatch.setattr(bake, "_encode_split_python_fallback", reject_fallback)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", reject_fallback)
    lazy = load_tokenizer(cfg)
    actual = tokenize_dataset(data, lazy, cfg)
    assert actual.data.column("input_ids").to_pylist() == expected
    assert actual.data.column("attention_mask").to_pylist() == [[1] * len(row) for row in expected]
    assert lazy._hydrated is None


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_borrowed_pages_are_owned_after_next_decode(tmp_path, monkeypatch, version):
    texts = [None if i % 11 == 0 else f"雪{i:04d}" * (175 + i % 68) for i in range(2403)]
    table = pa.table(
        {"item": range(len(texts)), "text": texts, "other": pa.array(texts[::-1], type=pa.large_string())}
    )
    path = tmp_path / "pages.parquet"
    pq.write_table(
        table,
        path,
        use_dictionary=False,
        compression="snappy",
        data_page_size=65536,
        data_page_version=version,
        row_group_size=777,
        write_batch_size=97,
    )
    decoded_sizes = []
    original = parquet._arrow_snappy

    def observe_pages():
        decode = original()

        @type(decode)
        def observed(src, length, size, out):
            decode(src, length, size, out)
            if out[0]:
                decoded_sizes.append(size)

        return observed

    monkeypatch.setattr(parquet, "_arrow_snappy", observe_pages)
    monkeypatch.setattr(parquet, "_system_snappy", lambda: None)
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    decoded = parquet.read_local_parquet_table_fast(str(path), num_threads=3)
    assert decoded is not None
    assert len(decoded_sizes) > 3 and min(decoded_sizes) >= 65536
    decoded.validate(full=True)
    assert decoded.equals(pq.read_table(path), check_metadata=True)


def test_arrow_snappy_rejects_damaged_payload():
    payload = b"abcdefg" * 16384
    compressed = pa.Codec("snappy").compress(payload)
    decode = parquet._arrow_snappy()
    out = ctypes.c_void_p()
    decode(compressed.address, len(compressed) - 1, len(payload), ctypes.byref(out))
    assert out.value is None
    decode(compressed.address, len(compressed), len(payload), ctypes.byref(out))
    assert ctypes.string_at(out, len(payload)) == payload


def test_large_header_and_multiple_packed_streams(tokenizer_dir, tmp_path, monkeypatch):
    path = tokenizer_dir / "tokenizer.json"
    path.write_bytes(b" " * (bake._TOKENIZER_PROBE_BYTES + 1) + path.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    cfg = PreprocessingConfig(
        model_name_or_path=str(tokenizer_dir), mode="text", pack_sequences=True, max_length=47, num_proc=4
    )
    docs = [("abcé雪" * (i % 23 + 1)) + "a" * (i % 17) for i in range(5 * bake._PACK_BATCH_ROWS + 1)]
    rows = tokenizer(docs, add_special_tokens=False, truncation=False)["input_ids"]
    ids = pa.array([row + [tokenizer.eos_token_id] for row in rows], type=pa.list_(pa.int32()))
    raw = pa.table({"input_ids": ids})
    expected = pa.concat_tables(
        [
            _TRL_PACKERS[cfg.packing_strategy](raw.slice(start, bake._PACK_BATCH_ROWS), cfg.max_length)
            for start in range(0, len(raw), bake._PACK_BATCH_ROWS)
        ]
    )
    monkeypatch.setattr(preparation, "_MIN_IPC_PART_BYTES", 1)
    output = tmp_path / "baked"
    data = Dataset.from_dict({"text": docs})
    lazy = load_tokenizer(cfg)
    result = preparation.preprocess_dataset(data, lazy, cfg, output_dir=str(output))
    assert result["train"].data.table.equals(expected)
    assert lazy._hydrated is None
    state = json.loads((output / "train" / "state.json").read_text())
    assert [x["filename"] for x in state["_data_files"]] == [f"data-{i:05d}-of-00004.arrow" for i in range(4)]
    reloaded = read_artifact(str(output), cfg)
    assert digest_rows(reloaded, PACKED_COLUMNS) == digest_rows(result["train"], PACKED_COLUMNS)


def test_failed_write_waits_for_shard_release(tokenizer_dir, tmp_path, monkeypatch):
    cfg = PreprocessingConfig(
        model_name_or_path=str(tokenizer_dir), mode="text", pack_sequences=True, max_length=32, num_proc=4
    )
    started, writing, released = Event(), Event(), Event()

    class ObservedPool(ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            if getattr(fn, "__name__", "") != "clear":
                return super().submit(fn, *args, **kwargs)

            def release():
                started.set()
                if writing.wait(timeout=10):
                    fn()
                    released.set()

            return super().submit(release)

    def fail_write(*args, **kwargs):
        assert started.wait(timeout=10)
        writing.set()
        raise OSError("injected IPC failure")

    monkeypatch.setattr(preparation, "ThreadPoolExecutor", ObservedPool)
    monkeypatch.setattr(preparation, "_write_arrow_streams", fail_write)
    output = tmp_path / "broken"
    data = Dataset.from_dict({"text": ["abc abc"] * 2001})
    with pytest.raises(OSError, match="injected IPC failure"):
        preparation.preprocess_dataset(data, load_tokenizer(cfg), cfg, output_dir=str(output))
    assert released.is_set()
    assert not (output / "metadata.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
