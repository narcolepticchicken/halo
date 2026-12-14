"""Native IPC respects the logical span of each packed column and distinct file destinations."""

import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from halo.data.preprocessed._native_c_runtime import has_c_compiler
from halo.data.preprocessed.text_corpus_bake import write_packed_arrow_streams


@pytest.mark.skipif(not has_c_compiler(), reason="Native packed streams require a C compiler")
def test_mixed_list_widths_ignore_offset_buffer_tail(tmp_path):
    ids = pa.array([[1, 2], [3], []], type=pa.list_(pa.int32())).slice(0, 2)
    lengths = pa.array([[2], [1]], type=pa.large_list(pa.int32()))
    table = pa.table({"input_ids": ids, "seq_lengths": lengths})
    path = tmp_path / "packed.arrow"
    path.write_bytes(b"stale" * 4096)
    assert write_packed_arrow_streams(table, [str(path)])
    with pa.BufferOutputStream() as expected:
        with ipc.new_stream(expected, table.schema) as writer:
            writer.write_table(table)
        assert path.read_bytes() == expected.getvalue().to_pybytes()


def test_prefix_with_sibling_values_needs_arrow(tmp_path):
    ids = pa.array([[1, 2], [3]], type=pa.list_(pa.int32())).slice(0, 1)
    lengths = pa.array([[2]], type=pa.list_(pa.int32()))
    table = pa.table({"input_ids": ids, "seq_lengths": lengths})
    path = tmp_path / "packed.arrow"
    assert not write_packed_arrow_streams(table, [str(path)])
    assert not path.exists()


@pytest.mark.skipif(not has_c_compiler(), reason="Native packed streams require a C compiler")
def test_writers_reject_two_names_for_the_same_file(tmp_path):
    chunk = pa.array([[1]], type=pa.list_(pa.int32()))
    values = pa.chunked_array([chunk, chunk])
    table = pa.table({"input_ids": values, "seq_lengths": values})
    path = tmp_path / "packed.arrow"
    with pytest.raises(ValueError, match="distinct filenames"):
        write_packed_arrow_streams(table, [str(path), f"{tmp_path}/./packed.arrow"])
    assert not path.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
