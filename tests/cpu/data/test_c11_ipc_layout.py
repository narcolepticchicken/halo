"""Byte-balanced Arrow output for packed splits with unequal token counts."""

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetInfo, Features, List, Value, load_from_disk
from datasets.table import InMemoryTable

from halo.data.preprocessed import preparation


def test_uneven_packed_batches_balance_bytes_in_file_order(tmp_path, monkeypatch):
    """The long first batch fills one file alone. The other three batches fill the second."""
    features = Features({"input_ids": List(Value("int32")), "seq_lengths": List(Value("int32"))})
    batches = []
    for index, length in enumerate((300, 100, 100, 100)):
        rows = [{"input_ids": [-1], "seq_lengths": [1]}, {"input_ids": [index] * length, "seq_lengths": [length]}]
        batches.append(pa.RecordBatch.from_pylist(rows, schema=features.arrow_schema).slice(1))
    table = pa.Table.from_batches(batches)
    data = Dataset(InMemoryTable(table), info=DatasetInfo(features=features))
    monkeypatch.setattr(preparation, "_MIN_ARROW_FILE_BYTES", 1)
    assert preparation._save_unsharded_in_memory_fast({"train": data}, str(tmp_path), 2)

    saved = load_from_disk(str(tmp_path))["train"]
    assert saved.features == features
    assert saved.data.table.equals(table)
    files = sorted((tmp_path / "train").glob("*.arrow"))
    assert len(files) == 2
    for path, expected in zip(files, (batches[:1], batches[1:]), strict=True):
        with pa.ipc.open_stream(str(path)) as reader:
            assert reader.read_all().equals(pa.Table.from_batches(expected))


def test_second_split_failure_does_not_publish_dataset_dict(tmp_path):
    data = Dataset.from_dict({"input_ids": [[1, 2]], "seq_lengths": [[2]]})
    (tmp_path / "test").write_text("occupied")
    with pytest.raises(FileExistsError):
        preparation._save_unsharded_in_memory_fast({"train": data, "test": data}, str(tmp_path))
    assert (tmp_path / "train" / "state.json").is_file()
    assert not (tmp_path / "dataset_dict.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
