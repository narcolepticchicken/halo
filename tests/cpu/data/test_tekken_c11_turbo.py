"""Parity and failure paths for the local raw-text bake, from Parquet to packed token IDs."""

import ctypes
import json
from itertools import product
from string import ascii_letters, digits

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import _TRL_PACKERS
from halo.data.preprocessed import _native_c_runtime as runtime
from halo.data.preprocessed import prepare_dataset_tool as tool
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources import _parquet_native as parquet
from halo.data.sources.loading import load_dataset_from_source
from scripts.benchmarks.reference.preparation import digest_rows


def _bytelevel(pattern, first_bytes, *, ignore_merges=False):
    # Merges across a potential split make an incorrect regex boundary observable in the token IDs.
    symbols = ascii_letters + digits + ".,!?:'/<>[]ĠĊčĉ"
    pairs = list(product(symbols, repeat=2))
    alphabet = sorted(ByteLevel.alphabet())
    tokens = [*alphabet, *(a + b for a, b in pairs), "abc", "abcd", "Ġabc"]
    # "abc" exists in the vocabulary but has no merge producing it.
    backend = Tokenizer(BPE(vocab={v: i for i, v in enumerate(tokens)}, merges=pairs, ignore_merges=ignore_merges))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(pattern), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    backend.add_special_tokens([prefix + suffix for prefix in first_bytes for suffix in ("x", "x>", "x>long")])
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _native_only(*args, **kwargs):
    pytest.fail("Supported inputs must be encoded natively")


@pytest.mark.parametrize(
    ("pattern", "prefixes", "ignore_merges"),
    [
        (bake._TEKKEN_PAT, "<[", True),
        (bake._TEKKEN_PAT, "<[{", False),
        (bake._O200K_PAT, "<[{!", False),
        (bake._O200K_PAT, "<[{!%", True),
    ],
)
def test_native_boundaries_match_hf_and_trl(monkeypatch, pattern, prefixes, ignore_merges):
    tok = _bytelevel(pattern, prefixes, ignore_merges=ignore_merges)
    documents = [
        "a" * i + prefix + suffix + " abc abcd 12345"
        for i in range(70)
        for prefix in prefixes
        for suffix in ("x>long", "x>", "y")
    ]
    documents += [
        "!?/\r\n//a 1x   !?xyz\na\n  b \r\n\n\n/?a" + "!" * 48,
        "ABCdefGHIJK xI'm I'VE we're isn't abc'ſ 漢字 \n1²Ⅳ éི́",
        "  «x»\u00a0世界😃\tfoo\r\t\t\t \r\n /!\v\f  ",
        "abc",
        " abc",
        "ab" * 355,
        "⛅ 23𝟘./α¡ Ä’\u0301ac\t\r\n   ",
        "\x00\x00\x00",
        *prefixes,
    ]
    expected = [item.ids for item in tok.backend_tokenizer.encode_batch(documents, add_special_tokens=False)]
    source = Dataset.from_dict({"body": documents})
    cfg = PreprocessingConfig(
        model_name_or_path="",
        mode="text",
        text_field="body",
        num_proc=16,
        append_eos=False,
        pack_sequences=True,
        max_length=113,
        packing_strategy="bfd",
    )
    monkeypatch.setattr(bake, "_encode_split_python_fallback", _native_only)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", _native_only)
    actual = bake.tokenize_text_split_natively(source, tok, cfg)
    reference = Dataset.from_dict({"input_ids": expected})
    assert digest_rows(actual, ["input_ids"]) == digest_rows(reference, ["input_ids"])
    assert list(actual["attention_mask"]) == [[1] * len(row) for row in expected]
    packed = bake.bake_packed_text_split(source, tok, cfg)
    batches = reference.with_format("arrow").iter(batch_size=bake._PACK_BATCH_ROWS)
    expected_packs = Dataset(pa.concat_tables([_TRL_PACKERS["bfd"](b, cfg.max_length) for b in batches]))
    columns = ["input_ids", "seq_lengths"]
    assert digest_rows(packed, columns) == digest_rows(expected_packs, columns)


def test_uneven_shards_keep_document_and_batch_order(monkeypatch):
    tok = _bytelevel(bake._TEKKEN_PAT, "<[", ignore_merges=True)
    docs = [f"{i} abc abcd <x>long " + ("x" * (500 if i % 31 == 0 else 2)) for i in range(2107)]
    expected = [item.ids for item in tok.backend_tokenizer.encode_batch(docs, add_special_tokens=False)]
    dataset = Dataset.from_dict({"text": docs})
    cfg = PreprocessingConfig(model_name_or_path="", mode="text", pack_sequences=True, append_eos=False, num_proc=2)
    monkeypatch.setattr(bake, "_encode_split_python_fallback", _native_only)
    for workers in (2, 1, 4):
        cfg.num_proc = workers
        rows = bake.tokenize_text_split_natively(dataset, tok, cfg)
        assert list(rows["input_ids"]) == expected


def test_duplicate_vocab_and_merges_follow_last_entry_across_partitions(monkeypatch):
    tok = _bytelevel(bake._TEKKEN_PAT, "<[")
    raw = json.loads(tok.backend_tokenizer.to_str())
    # Later copies of a+b must lose to b+c. Swapping the final duplicate reverses the result.
    raw["model"]["merges"].extend([["a", "b"], ["b", "c"]] * 2500)
    cfg = PreprocessingConfig(model_name_or_path="", mode="text", num_proc=16, append_eos=False)
    source = Dataset.from_dict({"text": ["abc", "abcabc", "abc" * 99]})
    monkeypatch.setattr(bake, "_encode_split_python_fallback", _native_only)
    outcomes = []
    for i in range(4):
        extra = ["a", "b"] if i % 2 == 0 else ["b", "c"]
        raw["model"]["merges"].append(extra)
        encoded = json.dumps(raw, ensure_ascii=i % 2 == 0).encode()
        encoded = encoded.replace(b'"vocab": {', b'"vocab": {"ab": 999,', 1)
        backend = Tokenizer.from_str(encoded.decode())
        expected = [item.ids for item in backend.encode_batch(list(source["text"]), add_special_tokens=False)]
        monkeypatch.setattr(bake, "_get_raw_tokenizer_json_bytes", lambda _, encoded=encoded: encoded)
        rows = bake.tokenize_text_split_natively(source, tok, cfg)
        assert list(rows["input_ids"]) == expected
        outcomes.append(expected[0])
    assert outcomes[0] != outcomes[1]
    assert outcomes[:2] == outcomes[2:]


def test_oversized_merge_preserves_full_token():
    alphabet = sorted(ByteLevel.alphabet())
    words = ["a" * (1 << i) for i in range(1, 13)]
    vocab = {v: i for i, v in enumerate([*alphabet, *words])}
    backend = Tokenizer(BPE(vocab=vocab, merges=[(w, w) for w in ["a", *words[:-1]]]))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._TEKKEN_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    cfg = PreprocessingConfig(model_name_or_path="", mode="text", append_eos=False, num_proc=1)
    source = Dataset.from_dict({"text": [words[-1]]})
    actual = bake.tokenize_text_split_natively(source, tok, cfg)
    assert list(actual["input_ids"]) == [[vocab[words[-1]]]]


@pytest.mark.parametrize(("dictionary", "version"), [(True, "1.0"), (False, "2.0"), (True, "2.0")])
def test_projected_snappy_groups_match_arrow(tmp_path, monkeypatch, dictionary, version):
    text = [None, "", "12345678" * 200, "short", "naïve🙂" * 20, "x" * 300, "0123456789abcdef" * 32]
    path = tmp_path / "groups.parquet"
    rows = pa.table({"unused": range(len(text) * 50), "body": text * 50, "tail": [""] * (len(text) * 50)})
    pq.write_table(
        rows,
        path,
        compression="snappy",
        row_group_size=17,
        use_dictionary=dictionary,
        data_page_version=version,
        data_page_size=512,
    )
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    actual = parquet.read_local_parquet_table_fast(str(path), num_threads=4, columns=["body"])
    assert actual is not None
    assert actual.equals(pq.read_table(path, columns=["body"]), check_metadata=True)
    projected = load_dataset_from_source(str(path), columns=["body"])["train"]
    assert projected.column_names == ["body"]
    assert list(projected["body"]) == text * 50
    assert projected._fingerprint != load_dataset_from_source(str(path))["train"]._fingerprint


def test_projection_keeps_image_refusal_and_missing_field_diagnostics(tmp_path):
    path = tmp_path / "images.parquet"
    pq.write_table(pa.table({"body": ["a"], "image": [b"image"]}), path)
    args = tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "baked"))
    data = tool.load_input_dataset(args, columns=["body"])
    assert "image" in data["train"].column_names
    cfg = PreprocessingConfig(model_name_or_path="", mode="text", text_field="absent")
    with pytest.raises(ValueError, match="absent"):
        tool.require_declared_columns(data, cfg, str(path))


def test_text_preparation_projects_only_the_declared_column(tmp_path, monkeypatch):
    path = tmp_path / "articles.parquet"
    pq.write_table(pa.table({"unused": [1, 2], "body": ["first", "second"]}), path)
    args = tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "baked"))
    cfg = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", text_field="body")
    monkeypatch.setattr(tool, "load_tokenizer", lambda _: object())
    observed = []

    def inspect_input(dataset, *_):
        observed.append(dataset["train"].to_dict())

    monkeypatch.setattr(tool, "bake", inspect_input)
    monkeypatch.setattr(tool, "publish_local_output", lambda *_: None)
    tool.run_dataset_preparation(args, cfg)
    assert observed == [{"body": ["first", "second"]}]
    # An independent, unprojected read must still see all columns.
    assert tool.load_input_dataset(args)["train"].column_names == ["unused", "body"]


def test_local_packing_keeps_unknowns_and_overrides_on_full_path(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    cfg = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", pack_sequences=True)
    args = tool.PrepareDatasetArguments(input="unused", output=str(tmp_path / "baked"), dry_run=True)
    safe = {"model_type": "mistral3", "text_config": {"model_type": "mistral4"}}
    path.write_text(json.dumps(safe))
    with monkeypatch.context() as patch:
        patch.setattr(tool, "reject_unpackable_family", _native_only)
        tool.run_dataset_preparation(args, cfg)
    for level in (
        {"model_type": "unknown"},
        {"model_type": "llama", "layer_group_size": 2},
        {"model_type": "mistral4", "per_layer_config": {"0": {"layer_group_size": 2}}},
        {"model_type": "mistral4", "layer_types": ["linear_attention"]},
        {"model_type": "mistral4", "layer_types": ["compressed_sparse_attention"]},
        {"model_type": "mistral4", "layer_types": ["heavily_compressed_attention"]},
        {"model_type": "mistral4", "auto_map": {}},
    ):
        path.write_text(json.dumps({**safe, "text_config": {"num_hidden_layers": 1, **level}}))
        assert not tool._is_packable_local_config(cfg)
    path.write_text(json.dumps(safe))
    cfg.trust_remote_code = True
    assert not tool._is_packable_local_config(cfg)
    cfg.trust_remote_code = False

    def reject(*args, **kwargs):
        raise ValueError("custom AutoConfig")

    monkeypatch.setattr(tool.AutoConfig, "from_pretrained", reject)
    with pytest.raises(ValueError, match="custom AutoConfig"):
        tool.run_dataset_preparation(args, cfg)


def test_host_tuning_retry_preserves_other_flags(monkeypatch):
    monkeypatch.setattr(runtime, "native_arch_flags", lambda: ("-funsupported-architecture-test",))
    proc, path = runtime.start_compile_unit("probe", "int answer(void) { return VALUE; }", extra_flags=("-DVALUE=37",))
    lib = runtime.load_shared_lib(runtime.finish_compile_unit(proc, path))
    lib.answer.restype = ctypes.c_int
    assert lib.answer() == 37


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
