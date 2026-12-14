"""Full row and digest parity for local raw-text tokenization and packed Arrow output."""

import json
from dataclasses import replace
from itertools import product

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.preprocessed import prepare_dataset_tool as tool
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.sources import _parquet_native as parquet
from halo.data.sources import loading
from scripts.benchmarks.reference.preparation import PACKED_COLUMNS, TOKEN_COLUMNS, digest_rows, read_artifact

# With a leading space these share their first eight bytes and the low 32 hash bits (0x34de641a).
_COLLISION = ("testingozwcaaaa", "testingnbvaaaaa")


def _tokenizer(ignore_merges):
    # The vocabulary contains xy without a merge, so ignoring merges changes the output.
    merges = list(product('ĠabcABC"\\[]{}012.Ċĉ', repeat=2))
    merges.extend([("ab", "c"), ("abc", "abc"), ("abcabc", "abc"), ("abcabcabc", "abc")])
    tokens = [*sorted(ByteLevel.alphabet()), *(a + b for a, b in merges), "xy"]
    tokens.extend("Ġ" + "q" * n for n in (14, 15, 16))
    tokens.extend("Ġ" + piece for piece in _COLLISION)
    backend = Tokenizer(BPE(vocab={s: i for i, s in enumerate(tokens)}, merges=merges, ignore_merges=ignore_merges))
    backend.pre_tokenizer = Sequence(
        [Split(Regex(bake._O200K_PAT), behavior="isolated"), ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    backend.add_special_tokens(["<eos>", "<mark>", "<mark>long", "🪐", "雪花"])
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


@pytest.mark.parametrize("ignore_merges", [True, False])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_local_text_matches_slow_map_and_pack(tmp_path, monkeypatch, request, ignore_merges, strategy):
    previous_cpus = pa.cpu_count()
    request.addfinalizer(lambda: pa.set_cpu_count(previous_cpus))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 4)
    tok = _tokenizer(ignore_merges)
    tok.save_pretrained(tmp_path)
    # Exercise both literal UTF-8 and JSON escapes for the byte alphabet.
    path = tmp_path / "tokenizer.json"
    raw = json.loads(path.read_bytes())
    if strategy == "wrapped":
        raw["model"]["merges"] = [" ".join(pair) for pair in raw["model"]["merges"]]
    path.write_text(json.dumps(raw, ensure_ascii=ignore_merges), encoding="utf-8")
    texts = [
        "xy<mark>longxy<mark>xy",
        " abcabcabcabc abcabcabc abcabcab abcabc abc",
        " abc'RE abc'll ab'S abc'ſ aBccAB abc\u0301d abc中a",
        "雪花雪 𠀀🪐🚀👨‍👩‍👧‍👦 汉字カナ Ελληνικά",
        'a\x00bc \x00ab "{[]}" \\\\ abc\t \r\nABC 0123٤5',
        " abc" * 70,
        " a",
        " abcdefghij",
        " ".join(["q" * 14, "q" * 15, "q" * 16] * 3),
        " ".join(_COLLISION * 3),
    ]
    rows = [f"{i} {texts[i % len(texts)]}" for i in range(2217)]
    rows[::43] = [None] * len(rows[::43])
    rows[::61] = [""] * len(rows[::61])
    data = tmp_path / "rows.parquet"
    pq.write_table(
        pa.table({"body": rows, "index": range(len(rows))}),
        data,
        row_group_size=173,
        use_dictionary=ignore_merges,
        compression="snappy",
        data_page_size=2048,
        write_batch_size=40,
    )
    args = tool.PrepareDatasetArguments(input=str(data), output=str(tmp_path / "packed"))
    cfg = PreprocessingConfig(
        model_name_or_path=str(tmp_path),
        mode="text",
        text_field="body",
        max_length=64,
        num_proc=4,
        append_eos=True,
        pack_sequences=True,
        packing_strategy=strategy,
    )
    with monkeypatch.context() as slow:
        slow.setattr(tokenization, "is_default_coordinated_map", lambda: False)
        expected = tokenization.tokenize_dataset(Dataset.from_dict({"body": rows}), tok, replace(cfg, num_proc=1))
    packed = coordinated_pack(expected, seq_length=cfg.max_length, strategy=strategy, num_proc=1)
    assert len(expected) > 2000
    assert any(len(ids) > cfg.max_length for ids in expected[:20]["input_ids"])

    def reject_fallback(*args, **kwargs):
        pytest.fail("A supported text bake bypassed the native reader or encoder")

    monkeypatch.setattr(bake, "_encode_split_python_fallback", reject_fallback)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", reject_fallback)
    monkeypatch.setattr(loading.pq, "read_table", reject_fallback)
    with bake.native_text_bake_scope():
        tokenizer = tool.load_tokenizer(cfg)
        assert isinstance(tokenizer, bake.LazyLocalFastTokenizer)
        dataset = tool.load_input_dataset(args)
        actual = tokenization.tokenize_dataset(dataset["train"], tokenizer, cfg)
        assert actual["input_ids"][:] == expected["input_ids"][:]
        assert actual["attention_mask"][:] == expected["attention_mask"][:]
        assert digest_rows(actual, TOKEN_COLUMNS) == digest_rows(expected, TOKEN_COLUMNS)
        projected = tool.load_input_dataset(args, columns=("body",))
        preprocess_dataset(projected, tokenizer, cfg, output_dir=args.output)
    saved = read_artifact(args.output, cfg)
    assert saved["input_ids"][:] == packed["input_ids"][:]
    assert saved["seq_lengths"][:] == packed["seq_lengths"][:]
    assert digest_rows(saved, PACKED_COLUMNS) == digest_rows(packed, PACKED_COLUMNS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
