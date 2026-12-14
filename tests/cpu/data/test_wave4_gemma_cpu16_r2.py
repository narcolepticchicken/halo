"""Parity at vocabulary collisions, truncation, packing and Parquet page boundaries."""

import subprocess
from string import ascii_letters

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from datasets.table import InMemoryTable
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import _TRL_PACKERS
from halo.data.preprocessed import _native_c_runtime as native
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.sources import _parquet_native as parquet


@pytest.fixture(scope="module")
def tokenizer():
    # These two four-byte words share the same low 32 hash bits. Both also
    # appear as operands, so an incorrect lookup changes subsequent merges.
    words = ["ardT", "ayDZ", "ardTx", "ayDZy", " xy", "▁xyz", 'a"b', "é雪"]
    tokens = [*ascii_letters, "▁", " ", "é", "雪", '"', "<end>", *(f"<0x{b:02X}>" for b in range(256))]
    merges = []
    for word in words:
        for i in range(1, len(word)):
            if word[: i + 1] not in tokens:
                tokens.append(word[: i + 1])
                merges.append((word[:i], word[i]))
    backend = Tokenizer(BPE(vocab={t: i for i, t in enumerate(tokens)}, merges=merges, byte_fallback=True))
    backend.normalizer = Replace(" ", "▁")
    backend.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    backend.add_special_tokens(["<tag>", "<tag>xx"])
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")


@pytest.mark.parametrize("limit", [1, 3, 8, 33, 129])
def test_sliced_chunks_preserve_truncation_masks_and_eos(tokenizer, limit, monkeypatch):
    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Supported BPE rows should encode natively")

    monkeypatch.setattr(bake, "_encode_split_python_fallback", unexpected_fallback)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", unexpected_fallback)
    samples = ["ardT", "ayDZ", "ardTx ayDZy", " xyz", "▁xyz", 'a"b', "é雪🚀", "ab<tag>xxé雪", "", None]
    docs = [samples[i % len(samples)] for i in range(703)]
    docs += ["ardTx ayDZy🚀" * n + "<tag>xx!" for n in range(1, 70)]
    chunks = [
        pa.array([None, "", "ignored", *part, "ignored"], type=pa.large_string()).slice(3, len(part))
        for part in (docs[:385], docs[385:])
    ]
    dataset = Dataset(InMemoryTable(pa.table({"text": pa.chunked_array(chunks)})))
    config = PreprocessingConfig(model_name_or_path="", mode="text", max_length=limit, num_proc=4)
    expected = [
        [*item.ids[: limit - 1], tokenizer.eos_token_id]
        for item in tokenizer.backend_tokenizer.encode_batch([s for s in docs if s], add_special_tokens=False)
    ]
    result = bake.tokenize_text_split_natively(dataset, tokenizer, config)
    assert result.data.column("input_ids").num_chunks == config.num_proc
    assert result.data.column("input_ids").to_pylist() == expected
    assert result.data.column("attention_mask").to_pylist() == [[1] * len(row) for row in expected]


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_pack_ties_and_batch_boundaries_survive_reload(tmp_path, tokenizer, strategy):
    limit = 17
    sizes = [17, 9, 8, 8, 9, 1, 16, 7, 10, 18, 27, 34, 35, 2, 6]
    docs = [
        ascii_letters[i % len(ascii_letters)] * sizes[i % len(sizes)] for i in range(2 * bake._PACK_BATCH_ROWS + 7)
    ]
    raw = Dataset.from_dict({"text": [None, *docs[:53], "", *docs[53:]]})
    config = PreprocessingConfig(
        model_name_or_path="",
        mode="text",
        max_length=limit,
        pack_sequences=True,
        packing_strategy=strategy,
        append_eos=False,
        num_proc=4,
    )
    ids = [item.ids for item in tokenizer.backend_tokenizer.encode_batch(docs, add_special_tokens=False)]
    table = pa.table({"input_ids": pa.array(ids, type=pa.list_(pa.int32()))})
    expected = pa.concat_tables(
        [
            _TRL_PACKERS[strategy](table.slice(i, bake._PACK_BATCH_ROWS), limit)
            for i in range(0, len(table), bake._PACK_BATCH_ROWS)
        ]
    )
    destination = str(tmp_path / "artifact")
    result = preprocess_dataset(raw, tokenizer, config, output_dir=destination)["train"]
    restored = load_from_disk(destination)["train"]
    for name in ("input_ids", "seq_lengths"):
        assert result.data.column(name).equals(expected.column(name))
        assert restored.data.column(name).equals(expected.column(name))


@pytest.mark.parametrize("limit", [0, -1, 1 << 31])
def test_pack_length_fits_native_fragment_type(tokenizer, limit):
    config = PreprocessingConfig(model_name_or_path="", mode="text", max_length=limit, pack_sequences=True)
    with pytest.raises(ValueError, match="max_length"):
        bake.bake_packed_text_split(Dataset.from_dict({"text": ["one"]}), tokenizer, config)


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_dictionary_to_plain_compaction_preserves_schema_and_values(tmp_path, monkeypatch, version):
    words = [None if i % 17 == 0 else "" if i % 13 == 0 else f"{i} 雪é" * (1 + i % 93) for i in range(2039)]
    table = pa.table(
        {"row": range(len(words)), "text": words, "other": pa.array(words[::-1], type=pa.large_string())},
        metadata={b"origin": b"test"},
    )
    path = tmp_path / "mixed.parquet"
    pq.write_table(
        table,
        path,
        compression="snappy",
        use_dictionary=True,
        data_page_version=version,
        row_group_size=257,
        write_batch_size=32,
        dictionary_pagesize_limit=512,
        data_page_size=4096,
    )
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    for codec in (parquet._system_snappy(), None):
        monkeypatch.setattr(native, "_units", {})
        monkeypatch.setattr(parquet, "_system_snappy", lambda codec=codec: codec)
        decoded = parquet.read_local_parquet_table_fast(str(path), num_threads=3)
        assert decoded is not None
        decoded.validate(full=True)
        assert decoded.equals(table, check_metadata=True)


def test_cold_native_compile_uses_one_driver_and_reaps_it(monkeypatch):
    original = subprocess.Popen
    children = []

    def record(*args, **kwargs):
        proc = original(*args, **kwargs)
        children.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", record)
    handle = native.start_compile_unit("small", "int answer(void) { return 42; }")
    lib = native.finish_compile_unit(handle, lambda lib: None)
    assert lib.answer() == 42
    assert children == [handle[0]]
    assert handle[0].returncode == 0 and not handle[1].parent.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
