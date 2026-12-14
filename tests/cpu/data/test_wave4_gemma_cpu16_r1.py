"""Cold native table construction, encoding, scheduling and page decoder parity."""

import ctypes
import hashlib
import json
from itertools import product
from string import ascii_letters, digits
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from filelock import FileLock
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import _native_c_runtime as native
from halo.data.preprocessed import prepare_dataset_tool as prep
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources import _parquet_native as parquet
from halo.data.sources import loading


def _gemma(*, byte_merges=False):
    tokens = [chr(i) for i in range(33, 127)] + ["▁", "é", "abcabc"]
    tokens.extend(f"<0x{i:02X}>" for i in range(256))
    merges = [
        ("a", "a"),
        ("aa", "aa"),
        ("aaaa", "aaaa"),
        ("aaaaaaaa", "aaaaaaaa"),
        ("b", "c"),
        ("a", "b"),
        ("a", "bc"),
        ("ab", "c"),
        ("c", "a"),
        ("▁", "▁"),
        ("▁▁", "▁"),
        ("▁", "a"),
        (">", "▁"),
        (">▁", "<"),
        ("a", "!"),
        ("a!", "b"),
        ("é", "▁"),
        ("▁", "é"),
    ]
    if byte_merges:
        merges.extend([("<", "0"), ("<0", "x"), ("<0x", "4"), ("<0x4", "1"), ("<0x41", ">")])
        merges.extend([("<0xE2>", "<0x98>"), ("<0xE2><0x98>", "<0x83>"), ("<0xE2><0x98><0x83>", "▁")])
    vocab = dict.fromkeys(tokens + [a + b for a, b in merges])
    backend = Tokenizer(BPE(vocab={token: i for i, token in enumerate(vocab)}, merges=merges, byte_fallback=True))
    backend.normalizer = Replace(" ", "▁")
    backend.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    backend.add_special_tokens(["<x>", "<x>abc", "[é]"])
    return PreTrainedTokenizerFast(tokenizer_object=backend)


# Probe the same structs and static functions as the production encoder without
# exporting test-only symbols from the runtime or mirroring its layout in Python.
_PROBES = r"""
void capacities(const BpeTables *t, size_t *out) {
    out[0] = (size_t)t->vocab_mask + 1;
    out[1] = (size_t)t->merge_mask + 1;
}

uint32_t pair_rank(const BpeTables *t, int left, int right) {
    return merge_lookup(t, left, right).rank;
}

int cache_roundtrip(const uint8_t *p, size_t len, int n, int promote) {
    ThreadCache *tc = calloc(1, sizeof(*tc));
    if (!tc) return -1;
    int32_t ids[] = {21, 13, 8, 5, 3, 2, 1}, out[7] = {0};
    MemoSlot slots[MEMO_PROBES] = {0};
    SharedMemo memo = {slots, MEMO_PROBES - 1};
    uint64_t h = fast_hash(p, len);
    int result = -2;
    if (promote) {
        tc->shared = &memo;
        memo_publish(&memo, p, len, h, ids, n);
        if (piece_cache_find(tc, p, len, h, out, 1) != n || out[0] != ids[0] || out[1]) goto done;
        tc->shared = NULL;
    } else piece_cache_store(tc, p, len, h, ids, n);
    int found = piece_cache_find(tc, p, len, h, out, 7);
    if (found == -1) { result = 0; goto done; }
    if (found != n || memcmp(out, ids, n * sizeof(*out))) goto done;
    uint8_t other[32];
    memcpy(other, p, len);
    other[0] ^= 1;
    if (piece_cache_find(tc, other, len, h, out, 7) != -1) goto done;
    result = tc->hot[h & HOT_MASK].hash == h ? 1 : 2;
done:
    free_thread_cache(tc);
    return result;
}
"""


@pytest.fixture(scope="module")
def scalar():
    def bind(lib):
        bake._bind_encode_signatures(lib)
        lib.capacities.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.capacities.restype = None
        lib.pair_rank.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.pair_rank.restype = ctypes.c_uint32
        lib.cache_roundtrip.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
        lib.cache_roundtrip.restype = ctypes.c_int

    return native.ensure_compiled_lib(
        "scalar_bpe_probe", bake._C_ENCODE_GEMMA_SRC + _PROBES, bind, extra_flags=("-U__AVX2__",)
    )


def test_capacity_power_boundaries_and_overflow():
    capacity = bake._ensure_native_lib().table_capacity
    for power in range(3, 24):
        count = 1 << power
        assert capacity(count - 1) == capacity(count) == count * 2
        assert capacity(count + 1) == count * 4
    assert capacity(0) == 16
    assert capacity(ctypes.c_size_t(-1).value // 2) == 0
    assert capacity(ctypes.c_size_t(-1).value) == 0


@pytest.mark.parametrize("strings", [True, False])
def test_parallel_duplicate_ranks_and_exact_table_sizes(scalar, strings, monkeypatch):
    tokenizer = _gemma()
    doc = json.loads(tokenizer.backend_tokenizer.to_str())
    model = doc["model"]
    vocab = model.pop("vocab")
    alphabet = ascii_letters + digits + '"\\[],{}'
    pairs = list(product(alphabet, repeat=2))
    for a, b in pairs:
        vocab.setdefault(a + b, len(vocab))
    # The first rule recurs in the last partition. Missing
    # operands still consume rank positions but shouldn't reserve table slots.
    rules = [("a", "b"), ("absent", "x"), *pairs, ("a", "b")]
    model["merges"] = [" ".join(row) for row in rules] if strings else rules
    model["vocab"] = vocab
    doc = {"nested": [{"model": {"vocab": {}, "merges": ["} ] ,"]}}], **doc}
    raw = json.dumps(doc, indent=4).encode()
    monkeypatch.setattr(bake._runtime, "bpe_tables", {})
    try:
        plan = bake._plan_bpe_tables(tokenizer, raw, num_threads=4)
        assert plan.vocab.parts == plan.merges.parts == 4
        assert sum(plan.vocab.counts) == len(vocab)
        assert sum(plan.merges.counts) == len(rules)
        ptr, _ = bake._build_bpe_tables(plan, bake._ensure_native_lib())
        sizes = (ctypes.c_size_t * 2)()
        scalar.capacities(ptr, sizes)
        # Single-byte fallback IDs live in the direct byte table.
        expected = [len(vocab) - 256, len(rules) - 1]
        assert list(sizes) == [1 << (2 * n - 1).bit_length() for n in expected]
        for rank, (a, b) in enumerate(pairs, 3):
            assert scalar.pair_rank(ptr, vocab[a], vocab[b]) == (1 if (a, b) == ("a", "b") else rank)
    finally:
        bake._runtime._cleanup_tables()


def test_model_tables_cannot_come_from_different_objects():
    raw = b'{"model":{"vocab":{}},"model":{"merges":[]}}'
    scan = bake._ensure_sub_unit("json_scan", bake._C_SCAN_SRC, "-O1", bake._bind_scan_signatures)
    vocab, merges = bake._JsonSplitPlan(), bake._JsonSplitPlan()
    assert scan.json_locate_and_plan_model(raw, len(raw), 4, ctypes.byref(vocab), ctypes.byref(merges)) != 0


def test_private_cache_admission_and_shared_promotion(scalar):
    for length, n_ids, tier in ((5, 2, 1), (6, 3, 2), (14, 6, 2), (15, 1, 2), (28, 6, 2), (29, 6, 0)):
        for promote in (False, True):
            assert scalar.cache_roundtrip(b"x" * length, length, n_ids, promote) == tier
    assert scalar.cache_roundtrip(b"abcdefg", 7, 7, False) == 0


@pytest.mark.parametrize("byte_merges", [False, True])
def test_edges_heap_and_native_vs_scalar_boundaries(scalar, byte_merges, monkeypatch):
    tokenizer = _gemma(byte_merges=byte_merges)
    suffixes = ["a!b", " > </", "▁ ", " ▁", "  ▁ ", "☃ ☃", "é é", "<x>abc", "[é]", "\n\t", "😀"]
    docs = ["<0x41>", "a<0x41>☃", "☃ "]
    docs += ["a" * n for n in (1, 2, 23, 24, 25, 31, 32, 33, 255, 256, 257, 4097)]
    docs += [("abcabcabca" * 7)[:i] + s + "abcabc" * 9 for i, s in product(range(65), suffixes)]
    expected = [e.ids for e in tokenizer.backend_tokenizer.encode_batch(docs, add_special_tokens=False)]
    data = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(model_name_or_path="", mode="text", append_eos=False, pack_sequences=True, num_proc=4)

    def reject_fallback(*args, **kwargs):
        pytest.fail("The synthetic tokenizer must encode the whole corpus natively")

    monkeypatch.setattr(bake, "_encode_split_python_fallback", reject_fallback)
    monkeypatch.setattr(bake, "_splice_fallbacks_into_shards", reject_fallback)
    # The host build selects AVX2 on capable CPUs. The second library always uses the scalar scanner.
    actual = bake.tokenize_text_split_natively(data, tokenizer, config).data.column("input_ids")
    assert actual.num_chunks == config.num_proc
    assert actual.to_pylist() == expected
    monkeypatch.setattr(bake, "_ensure_encoder_lib", lambda mode: scalar)
    portable = bake.tokenize_text_split_natively(data, tokenizer, config).data.column("input_ids")
    assert portable.equals(actual)


def test_normalized_added_token_fallback_with_stolen_tiles():
    tokenizer = _gemma()
    tokenizer.backend_tokenizer.add_tokens([AddedToken("▁foo", normalized=True), AddedToken("b▁!", normalized=True)])
    words = ["foo", " foo", "▁foo", "b▁!", "b !", "abcabc", "x<x>abc"]
    texts = [f"{words[i % len(words)]}{i}" for i in range(800)]
    data = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(model_name_or_path="", mode="text", append_eos=False, pack_sequences=True, num_proc=4)
    expected = [e.ids for e in tokenizer.backend_tokenizer.encode_batch(texts, add_special_tokens=False)]
    actual = bake.tokenize_text_split_natively(data, tokenizer, config).data.column("input_ids")
    assert actual.num_chunks == config.num_proc
    assert actual.to_pylist() == expected


def test_lazy_digest_reused_for_fingerprint(tmp_path, monkeypatch):
    _gemma().save_pretrained(tmp_path)
    raw = (tmp_path / "tokenizer.json").read_bytes()
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=2, append_eos=False)
    original = hashlib.blake2b
    hashes = []

    def observe(data=b"", **kwargs):
        if data == raw:
            hashes.append(data)
        return original(data, **kwargs)

    dataset = Dataset.from_dict({"text": ["abcabc", "a!b  é"]})
    monkeypatch.setattr(hashlib, "blake2b", observe)
    lazy = prep.load_tokenizer(config)
    first = bake.tokenize_text_split_natively(dataset, lazy, config)
    second = bake.tokenize_text_split_natively(dataset, lazy, config)
    assert hashes == [raw]
    assert lazy._json_digest == original(raw, digest_size=16).digest()
    token_count = sum(map(len, first["input_ids"]))
    seed = (
        f"{dataset._fingerprint}|train|text|{lazy._json_digest.hex()}|tok|"
        f"{config.pack_sequences}|{config.max_length}|False|0|{token_count}"
    )
    assert first._fingerprint == second._fingerprint == hashlib.md5(seed.encode()).hexdigest()[:16]
    assert lazy._hydrated is None


@pytest.mark.parametrize("failure", ["config", "lock"])
def test_early_failure_reaps_compilers(failure, tmp_path, monkeypatch):
    monkeypatch.setattr(bake._runtime, "lib", None)
    monkeypatch.setattr(bake._runtime, "sub_libs", {})
    monkeypatch.setattr(native, "_units", {})
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", pack_sequences=failure == "config")
    args = prep.PrepareDatasetArguments(input=str(tmp_path), output=str(tmp_path / "out"))
    started = []

    def capture(*args, **kwargs):
        started.append(bake._runtime.pending_cc)
        started.extend(bake._runtime.sub_pending.values())
        started.extend(unit.pending for unit in native._units.values() if unit.pending)
        if failure == "config":
            raise ValueError("invalid configuration")
        return str(tmp_path / "scratch")

    monkeypatch.setattr(prep.AutoConfig, "from_pretrained", capture)
    monkeypatch.setattr(prep, "bake_scratch_path", capture)
    with FileLock(str(tmp_path / "scratch.lock")):
        with pytest.raises((ValueError, SystemExit), match="invalid configuration|Another prepare_dataset"):
            prep.run_dataset_preparation(args, config)
    assert started and all(proc.returncode is not None and not path.parent.exists() for proc, path in started)
    assert bake._runtime.pending_cc is None and not bake._runtime.sub_pending


@pytest.mark.parametrize(("version", "dictionary"), [("1.0", False), ("2.0", True)])
def test_snappy_dispatch_and_fallback(tmp_path, monkeypatch, version, dictionary):
    path = tmp_path / "columns.parquet"
    words = [None if i % 13 == 0 else f"é {i % 19} ☃" * 10 for i in range(1200)]
    table = pa.table({"text": words, "other": words[::-1], "idx": range(len(words))})
    pq.write_table(
        table,
        path,
        compression="snappy",
        use_dictionary=dictionary,
        data_page_version=version,
        row_group_size=300,
        data_page_size=1024,
    )
    monkeypatch.setattr(parquet, "_MIN_NATIVE_BYTES", 1)
    # Exercise the real system codec if installed, and force the portable implementation too.
    assert parquet.read_local_parquet_table_fast(str(path), 4).equals(table)
    resolve = parquet._system_snappy.__wrapped__
    monkeypatch.setattr(parquet, "_system_snappy", lambda: None)
    assert parquet.read_local_parquet_table_fast(str(path), 4).equals(table)

    calls = []
    codec = pa.Codec("snappy")
    short_output = False

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t))
    def uncompress(src, length, dest, capacity):
        calls.append(capacity[0])
        decoded = codec.decompress(ctypes.string_at(src, length), capacity[0], asbytes=True)
        ctypes.memmove(dest, decoded, len(decoded))
        capacity[0] = len(decoded) ^ int(short_output)
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_size_t)
    def bound(length):
        return 32 + length + length // 6

    library = SimpleNamespace(snappy_uncompress=uncompress)

    def load(soname):
        assert soname == "libsnappy.so.1"
        return library

    with monkeypatch.context() as patch:
        patch.setattr(ctypes, "CDLL", load)
        assert resolve() is None  # A partial C API is unusable.
        library.snappy_max_compressed_length = bound
        assert resolve() is library
    monkeypatch.setattr(parquet, "_system_snappy", lambda: library)
    assert parquet.read_local_parquet_table_fast(str(path), 4).equals(table)
    assert len(calls) >= 2
    short_output = True
    assert parquet.read_local_parquet_table_fast(str(path), 4) is None
    assert loading.load_dataset_from_source(str(path))["train"].data.table.equals(table)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
