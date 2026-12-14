"""Packed Arrow IPC streams have the same schema, batch messages and padding as PyArrow."""

import errno

import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from halo.data.preprocessed import preparation
from halo.data.preprocessed._native_c_runtime import has_c_compiler
from halo.data.preprocessed.text_corpus_bake import write_packed_arrow_streams


@pytest.mark.skipif(not has_c_compiler(), reason="Native packed streams require a C compiler")
@pytest.mark.parametrize("kind", [pa.list_(pa.int32()), pa.large_list(pa.int32())])
def test_native_stream_matches_arrow_bytes(tmp_path, kind):
    ids = [pa.array(rows, type=kind) for rows in ([[1, 2, 3], [4, 5]], [[0]], [[], [], []])]
    sizes = [pa.array(rows, type=kind) for rows in ([[1, 2], [2]], [[1]], [[], [], []])]
    table = pa.table({"input_ids": pa.chunked_array(ids), "seq_lengths": pa.chunked_array(sizes)})
    table = table.replace_schema_metadata({b"source": b"packed", b"extra": b"\x00\xff"})
    filename = tmp_path / "packed.arrow"
    assert write_packed_arrow_streams(table, [str(filename)])
    with pa.BufferOutputStream() as expected:
        with ipc.new_stream(expected, table.schema) as writer:
            writer.write_table(table)
        assert filename.read_bytes() == expected.getvalue().to_pybytes()
    with ipc.open_stream(str(filename)) as reader:
        assert reader.schema.equals(table.schema, check_metadata=True)
        assert list(reader) == table.to_batches()


@pytest.mark.skipif(not has_c_compiler(), reason="Native packed streams require a C compiler")
def test_packed_files_write_directly_and_preserve_chunk_order(tmp_path, monkeypatch):
    def unexpected_stream(*args, **kwargs):
        pytest.fail("Packed batches should write their owned buffers directly")

    monkeypatch.setattr(ipc, "new_stream", unexpected_stream)
    monkeypatch.setattr(preparation, "_MIN_IPC_FILE_BYTES", 1)
    kind = pa.list_(pa.int32())
    ids = pa.chunked_array([pa.array([[i, i + 1]], type=kind) for i in range(16)])
    sizes = pa.chunked_array([pa.array([[2]], type=kind) for _ in range(16)])
    table = pa.table({"input_ids": ids, "seq_lengths": sizes})
    files = preparation._write_arrow_files(table, str(tmp_path), 8)
    assert len(files) == 8
    batches = []
    for item in files:
        with ipc.open_stream(str(tmp_path / item["filename"])) as reader:
            batches.extend(reader)
    assert batches == table.to_batches()


@pytest.mark.skipif(not has_c_compiler(), reason="Native packed streams require a C compiler")
def test_native_stream_reports_open_error(tmp_path):
    values = pa.array([[3, 1]], type=pa.list_(pa.int32()))
    table = pa.table({"input_ids": values, "seq_lengths": values})
    filename = str(tmp_path / "missing" / "stream.arrow")
    with pytest.raises(OSError) as exc:
        write_packed_arrow_streams(table, [filename])
    assert exc.value.errno == errno.ENOENT
    assert exc.value.filename == filename


@pytest.mark.skipif(not has_c_compiler(), reason="Native packed streams require a C compiler")
def test_native_stream_rejects_ambiguous_destinations(tmp_path):
    chunk = pa.array([[3, 1]], type=pa.list_(pa.int32()))
    values = pa.chunked_array([chunk, chunk])
    table = pa.table({"input_ids": values, "seq_lengths": values})
    path = tmp_path / "packed.arrow"
    with pytest.raises(ValueError, match="distinct filenames"):
        write_packed_arrow_streams(table, [str(path), str(path)])
    with pytest.raises(ValueError, match="embedded null"):
        write_packed_arrow_streams(table, [str(path) + "\x00tail"])
    assert not path.exists()


@pytest.mark.parametrize(("rows", "offset"), [([[1], None], 0), ([[1], [None]], 0), ([[1], [2]], 1)])
def test_ineligible_packed_streams_use_arrow(tmp_path, rows, offset):
    values = pa.array(rows, type=pa.list_(pa.int32()))
    table = pa.table({"input_ids": values, "seq_lengths": values}).slice(offset)
    path = tmp_path / "unsupported.arrow"
    assert not write_packed_arrow_streams(table, [str(path)])
    assert not path.exists()
    files = preparation._write_arrow_files(table, str(tmp_path), 1)
    assert len(files) == 1
    with ipc.open_stream(str(tmp_path / files[0]["filename"])) as reader:
        assert reader.read_all().equals(table)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
