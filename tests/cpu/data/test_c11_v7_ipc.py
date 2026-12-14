"""HF dataset readback after writing independent native Arrow batches."""

import json

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetInfo, Features, List, Value, load_from_disk
from datasets.table import InMemoryTable

from halo.data.preprocessed import preparation


def _packed():
    features = Features({"input_ids": List(Value("int32")), "seq_lengths": List(Value("int32"))})
    batches = []
    for n in (1, 8, 2, 17, 5, 3, 1):
        rows = [{"input_ids": [len(batches), i, n], "seq_lengths": [2, 1] if i % 2 else [3]} for i in range(n)]
        batches.append(pa.RecordBatch.from_pylist(rows, schema=features.arrow_schema))
    return Dataset(InMemoryTable(pa.Table.from_batches(batches)), info=DatasetInfo(features=features))


@pytest.mark.parametrize(("workers", "threshold", "files"), [(1, 1, 1), (8, 1 << 20, 1), (3, 1, 3), (16, 1, 4)])
def test_packed_streams_round_trip_in_batch_order(tmp_path, monkeypatch, workers, threshold, files):
    data = _packed()
    monkeypatch.setattr(preparation, "_MIN_ARROW_FILE_BYTES", threshold)
    assert preparation._save_unsharded_in_memory_fast({"train": data}, str(tmp_path), workers)
    saved = load_from_disk(str(tmp_path))["train"]
    assert saved.data.table.equals(data.data.table)
    assert saved.features == data.features
    assert len(saved.cache_files) == files
    state = json.loads((tmp_path / "train" / "state.json").read_text())
    assert state["_fingerprint"] == data._fingerprint
    reference = tmp_path / "single"
    reference.mkdir()
    assert preparation._save_unsharded_in_memory_fast({"train": data}, str(reference), 1)
    assert saved._fingerprint == load_from_disk(str(reference))["train"]._fingerprint
    assert [entry["filename"] for entry in state["_data_files"]] == [
        f"data-{i:05d}-of-{files:05d}.arrow" for i in range(files)
    ]


def test_stream_error_prevents_split_state(tmp_path, monkeypatch):
    data = _packed()
    monkeypatch.setattr(preparation, "_MIN_ARROW_FILE_BYTES", 1)
    original = preparation.pa.OSFile

    def fail_middle_file(path, mode):
        if path.endswith("data-00001-of-00003.arrow"):
            raise OSError("write failed")
        return original(path, mode)

    monkeypatch.setattr(preparation.pa, "OSFile", fail_middle_file)
    with pytest.raises(OSError, match="write failed"):
        preparation._save_unsharded_in_memory_fast({"train": data}, str(tmp_path), 3)
    assert not (tmp_path / "train" / "state.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
