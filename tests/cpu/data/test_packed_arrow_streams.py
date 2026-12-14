"""The packed split's Arrow files preserve row order, widths and batch boundaries."""

import pyarrow as pa
import pytest
from datasets import Dataset, load_from_disk

from halo.data.preprocessed import preparation
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from scripts.benchmarks.reference.preparation import read_artifact


@pytest.mark.parametrize(("workers", "list_type"), [(16, pa.list_), (3, pa.large_list)])
def test_packed_streams_round_trip_unequal_batches(tmp_path, monkeypatch, workers, list_type):
    monkeypatch.setattr(preparation, "_MIN_IPC_FILE_BYTES", 1)
    kind = list_type(pa.int32())
    ids, lengths = [], []
    for i in range(16):
        rows = [[i, j, i + j] for j in range(i + 1)]
        ids.append(pa.array(rows, type=kind))
        lengths.append(pa.array([[1, 2]] * len(rows), type=kind))
    train = Dataset(pa.table({"input_ids": pa.chunked_array(ids), "seq_lengths": pa.chunked_array(lengths)}))
    config = PreprocessingConfig(model_name_or_path="", mode="text", pack_sequences=True, num_proc=workers)
    stamp = PreprocessedDatasetMetadata(max_length=config.max_length, packed=True, total_train_examples=len(train))
    preparation._write_artifact({"train": train}, stamp, config, str(tmp_path))

    restored = read_artifact(str(tmp_path), config)
    assert len(list((tmp_path / "train").glob("*.arrow"))) == workers
    assert restored.features == train.features
    assert restored.data.table.equals(train.data.table)
    assert [len(batch) for batch in restored.data.table.to_batches()] == [len(chunk) for chunk in ids]
    assert load_from_disk(str(tmp_path / "train"))[:] == train[:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
