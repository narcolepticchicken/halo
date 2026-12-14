"""The mapped local reader preserves schema, projection, row order and fallback behavior."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.sources._parquet_native import read_local_parquet_table_fast, read_local_parquet_text_fast
from halo.data.sources.loading import load_dataset_from_source, load_local_parquet_text


def test_decode_small_and_large_columns_without_parquet_reader(tmp_path, monkeypatch):
    path = tmp_path / "corpus.parquet"
    rows = 4096
    ids = [f"row-{i}" for i in range(rows)]
    texts = [None if i % 31 == 0 else f"{i} " + "café 🚀 " * 240 for i in range(rows)]
    table = pa.table({"id": ids, "text": texts})
    pq.write_table(table, path, compression="NONE", use_dictionary=False, row_group_size=911, data_page_size=8192)

    def unexpected_reader(*args, **kwargs):
        raise AssertionError("flat UTF-8 input should not need the PyArrow Parquet reader")

    monkeypatch.setattr(pq, "ParquetFile", unexpected_reader)
    loaded = load_dataset_from_source(str(path))["train"]
    assert loaded.column_names == ["id", "text"]
    assert list(loaded["id"]) == ids
    assert list(loaded["text"]) == texts
    raw = load_local_parquet_text(str(path), "text", 4)
    assert raw is not None
    assert pa.chunked_array([chunk.as_arrow_array() for chunk in raw.chunks]).equals(table.column("text"))


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_reordered_projection_preserves_arrow_schema_and_dictionary_data(tmp_path, version):
    path = tmp_path / "fields.parquet"
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("é", pa.large_string(), metadata={b"units": b"word"}),
            pa.field("other", pa.int64()),
        ],
        metadata={b"source": b"example"},
    )
    table = pa.table([["a", "b", "a"] * 80, ["aé", "", None] * 80, range(240)], schema=schema)
    pq.write_table(
        table, path, row_group_size=19, use_dictionary=True, compression="snappy", data_page_version=version
    )
    actual = read_local_parquet_table_fast(str(path), 4, columns=["é", "id", "é"])
    assert actual is not None
    assert actual.equals(pq.read_table(path, columns=["é", "id"]), check_metadata=True)
    assert read_local_parquet_table_fast(str(path), 4) is None
    assert read_local_parquet_text_fast(str(path), 4, column="é", exclude_columns=("other",)) is None
    assert read_local_parquet_text_fast(str(path), 4, column="absent") is None


def test_plain_utf8_without_embedded_arrow_schema(tmp_path):
    path = tmp_path / "plain.parquet"
    table = pa.table({"one": ["", "Δ", "Ω"], "two": ["🍵", None, "end"]})
    pq.write_table(table, path, store_schema=False, compression="snappy", use_dictionary=False)
    actual = read_local_parquet_table_fast(str(path), 4)
    assert actual is not None
    assert actual.equals(table, check_metadata=True)


def test_projection_ignores_unselected_codecs_and_logical_types(tmp_path):
    path = tmp_path / "events.parquet"
    events = pa.array(["{}", "{}", None], type=pa.json_())
    table = pa.table({"text": ["alpha", None, "β"], "event": events, "extra": ["a", "b", "c"]})
    pq.write_table(table, path, compression={"text": "snappy", "event": "NONE", "extra": "gzip"})
    actual = read_local_parquet_table_fast(str(path), 4, columns=["text"])
    assert actual is not None
    assert actual.equals(pq.read_table(path, columns=["text"]), check_metadata=True)
    assert read_local_parquet_table_fast(str(path), 4, columns=["event"]) is None
    assert read_local_parquet_table_fast(str(path), 4, columns=["extra"]) is None


def test_highly_compressible_pages_still_split_across_workers(tmp_path):
    path = tmp_path / "compressible.parquet"
    table = pa.table({"text": ["word " * 512] * 4096})
    pq.write_table(table, path, compression="snappy", use_dictionary=False, data_page_size=8192, write_batch_size=64)
    serial = read_local_parquet_text_fast(str(path), 1, column="text")
    parallel = read_local_parquet_text_fast(str(path), 4, column="text")
    assert serial and parallel and len(parallel) > len(serial)
    assert pa.chunked_array([part.as_arrow_array() for part in parallel]).equals(table.column("text"))


def test_v2_header_must_match_row_count_and_decoded_nulls(tmp_path):
    path = tmp_path / "nullable.parquet"
    table = pa.table({"text": ["one", None, "two"]})
    pq.write_table(
        table, path, data_page_version="2.0", compression="NONE", use_dictionary=False, write_statistics=False
    )
    assert read_local_parquet_table_fast(str(path), 4).equals(table)
    original = path.read_bytes()
    # Compact Thrift V2 header with 3 values, 1 null, 3 rows and PLAIN encoding.
    start = original.index(b"\x5c\x15\x06\x15\x02\x15\x06\x15\x00")
    for offset, value in ((4, 0), (4, 8), (6, 2), (5, 0x14), (11, 0x14)):
        broken = bytearray(original)
        broken[start + offset] = value
        path.write_bytes(broken)
        assert read_local_parquet_table_fast(str(path), 4) is None


def test_decline_unsupported_types_and_codecs(tmp_path):
    path = tmp_path / "other.parquet"
    for values, compression in (([["nested"]], "snappy"), ([b"bytes"], "snappy"), (["word"], "gzip")):
        pq.write_table(pa.table({"text": values}), path, compression=compression)
        assert read_local_parquet_table_fast(str(path), 4) is None
        assert read_local_parquet_text_fast(str(path), 4, column="text") is None
        assert list(load_dataset_from_source(str(path))["train"]["text"]) == values


def test_malformed_footer_or_page_declines_native_read(tmp_path):
    path = tmp_path / "broken.parquet"
    pq.write_table(pa.table({"text": ["hello", "world"]}), path)
    original = path.read_bytes()
    start = len(original) - 8 - int.from_bytes(original[-8:-4], "little")
    for broken in (
        original[:9],
        b"bad!" + original[4:],
        original[:-4] + b"bad!",
        original[:-8] + b"\xff" * 4 + original[-4:],
        original[:start] + b"\0" + original[start + 1 :],
        original[:4] + b"\0" + original[5:],
    ):
        path.write_bytes(broken)
        assert read_local_parquet_table_fast(str(path), 4) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
