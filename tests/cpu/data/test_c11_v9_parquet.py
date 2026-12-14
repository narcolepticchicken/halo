"""Parallel reading of mixed Parquet pages, dictionary fallbacks and corrupt streams."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.sources import _parquet_native as parquet


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_zstd_and_binary_pages_across_row_groups(tmp_path, monkeypatch, version):
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    rows = 853
    schema = pa.schema(
        [
            pa.field("body", pa.large_string(), metadata={b"language": b"mixed"}),
            pa.field("blob", pa.large_binary(), nullable=False),
            pa.field("number", pa.int32()),
            pa.field("plain", pa.binary()),
        ],
        metadata={b"split": b"train"},
    )
    table = pa.Table.from_arrays(
        [
            [None if i < 100 or i % 7 == 0 else f"{i}: café雪\0" * (i % 31) for i in range(rows)],
            [bytes([i % 256, 0, 255]) * (i % 37) for i in range(rows)],
            range(rows),
            [None if i % 3 else bytes([255, i % 256, 0]) for i in range(rows)],
        ],
        schema=schema,
    )
    path = tmp_path / "mixed.parquet"
    pq.write_table(
        table,
        path,
        compression={"body": "zstd", "blob": "snappy", "plain": "none"},
        use_dictionary=["body"],
        data_page_version=version,
        row_group_size=100,
        write_batch_size=11,
        data_page_size=256,
        dictionary_pagesize_limit=512,
    )
    before = path.read_bytes()
    columns = ("plain", "number", "blob", "body")
    result = parquet.read_local_parquet_table_fast(str(path), 4, columns=columns)
    assert result is not None
    result.validate(full=True)
    assert result.equals(table.select(columns), check_metadata=True)
    for batch in result.column("plain").chunks:
        assert batch.buffers()[2].size == sum(len(value) for value in batch.to_pylist() if value is not None)
    assert path.read_bytes() == before


@pytest.mark.parametrize("codec", ["snappy", "zstd", "none"])
def test_corrupt_page_does_not_yield_partial_values(tmp_path, monkeypatch, codec):
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    path = tmp_path / "bad.parquet"
    value = "payload" * 100
    table = pa.Table.from_arrays([[value]], schema=pa.schema([pa.field("text", pa.string(), nullable=False)]))
    pq.write_table(table, path, compression=codec, use_dictionary=False, write_statistics=False)
    chunk = pq.read_metadata(path).row_group(0).column(0)
    # One required PLAIN value. Corrupt the Snappy length, Zstd magic, or PLAIN byte count.
    start = chunk.data_page_offset + chunk.total_uncompressed_size - 4 - len(value)
    data = bytearray(path.read_bytes())
    data[start] ^= 1
    path.write_bytes(data)
    assert parquet.read_local_parquet_table_fast(str(path), 3) is None


@pytest.mark.parametrize("codec", ["SNAPPY", "ZSTD"])
@pytest.mark.parametrize("size", [5, 7])
def test_reject_incorrect_uncompressed_length(codec, size):
    payload = pa.compress(b"sample", codec=codec.lower())
    with pytest.raises(parquet._InvalidPage):
        parquet._decompress(codec, payload, size)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
