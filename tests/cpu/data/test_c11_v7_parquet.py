"""Ordered Parquet page scheduling and in-place PLAIN string compaction."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.sources import _parquet_native as parquet


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("dictionary", [True, False])
def test_uneven_pages_outnumber_workers(tmp_path, monkeypatch, version, dictionary):
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    rows = [
        f"{i}\x00雪 " + "ab" * (i % 65) + "0123456789abcdefg" * (700 if i % 43 == 0 else i % 31) for i in range(1427)
    ]
    rows[::19] = [None] * len(rows[::19])
    rows[::23] = [""] * len(rows[::23])
    original = pa.table({"body": pa.array(rows, type=pa.large_string()), "number": range(len(rows))})
    path = tmp_path / "body.parquet"
    pq.write_table(
        original,
        path,
        data_page_version=version,
        compression="snappy",
        data_page_size=1024,
        write_batch_size=17,
        use_dictionary=dictionary,
        dictionary_pagesize_limit=4096,
    )
    assert pq.read_metadata(path).num_row_groups == 1
    result = parquet.read_local_parquet_table_fast(str(path), 4, columns=("body",))
    assert result is not None
    assert result.column("body").num_chunks > 4
    result.validate(full=True)
    assert result.equals(original.select(["body"]), check_metadata=True)


def test_invalid_snappy_tail_discards_all_ranges(tmp_path, monkeypatch):
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    path = tmp_path / "strings.parquet"
    table = pa.table({"text": [f"row {i:06d} " + "test " * 16 for i in range(2048)]})
    pq.write_table(
        table,
        path,
        compression="snappy",
        use_dictionary=False,
        data_page_size=2048,
        write_batch_size=128,
    )
    column = pq.read_metadata(path).row_group(0).column(0)
    end = column.data_page_offset + column.total_compressed_size
    # After at most one literal or copy the decoder meets a copy with offset zero.
    with path.open("r+b") as stream:
        stream.seek(end - 384)
        stream.write(b"\x02\x00\x00" * 128)
    assert parquet.read_local_parquet_table_fast(str(path), 4) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
