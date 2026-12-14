"""Token IDs and worker bounds for partitioned native BPE table builds."""

import threading
from itertools import product
from string import ascii_letters, digits

import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import _native_c_runtime
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig


@pytest.fixture(scope="module", params=["bytelevel", "gemma"])
def tokenizer(request):
    gemma = request.param == "gemma"
    if gemma:
        tokens = [chr(c) for c in range(33, 127)] + ["▁"] + [f"<0x{b:02X}>" for b in range(256)]
    else:
        tokens = sorted(ByteLevel.alphabet())
    tokens.append('x"merges')
    # Both tables must exceed the scanner's small-input threshold to exercise every cut.
    symbols = ascii_letters + digits + '"\\{}[],'
    merges = list(product(symbols, repeat=2))
    tokens.extend(left + right for left, right in merges)
    vocab = {token: i for i, token in enumerate(tokens)}
    backend = Tokenizer(BPE(vocab=vocab, merges=merges, byte_fallback=gemma))
    if gemma:
        backend.normalizer = Replace(" ", "▁")
        backend.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    else:
        backend.pre_tokenizer = Sequence(
            [
                Split(Regex(bake._CL100K_PAT), behavior="isolated"),
                ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
    return PreTrainedTokenizerFast(tokenizer_object=backend)


@pytest.fixture
def cold_tables(monkeypatch):
    tables = {}
    monkeypatch.setattr(bake._runtime, "bpe_tables", tables)
    monkeypatch.setattr(bake._runtime, "prebuilt", None)
    yield tables
    bake._runtime._cleanup_tables()


@pytest.mark.parametrize("parts", range(1, 17))
def test_plan_preserves_token_ids(tokenizer, parts, cold_tables):
    # Each triple has competing left and right merges whose ranks can lie in different parts.
    texts = [a + b + "q" for a, b in product(ascii_letters[::5], repeat=2)]
    texts.extend(['x"merges', r'\\"', "[]{}[,]}", r'{"x":[",\\"]}', "ß 雪"])
    expected = [item.ids for item in tokenizer.backend_tokenizer.encode_batch(texts, add_special_tokens=False)]
    raw = tokenizer.backend_tokenizer.to_str().encode()
    plan = bake._plan_bpe_tables(tokenizer, raw, num_threads=parts)
    assert (plan.vocab.parts, plan.merges.parts) == (parts, parts)
    built = bake._build_bpe_tables(plan, bake._ensure_native_lib())
    assert built is not None

    config = PreprocessingConfig(model_name_or_path="", mode="text", num_proc=1, append_eos=False)
    rows = bake.tokenize_text_split_natively(Dataset.from_dict({"text": texts}), tokenizer, config)
    assert list(rows["input_ids"]) == expected
    (cached,) = cold_tables.values()
    assert cached[:2] == built
    assert cached[3] is raw


def test_num_proc_one_builds_one_part(tokenizer, cold_tables, monkeypatch, tmp_path):
    tokenizer.save_pretrained(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=1, append_eos=False)
    builds = []
    build = bake._build_bpe_tables

    def record_build(plan, lib):
        assert threading.current_thread() is not threading.main_thread()
        builds.append((plan.vocab.parts, plan.merges.parts))
        return build(plan, lib)

    monkeypatch.setattr(bake, "_build_bpe_tables", record_build)
    lazy = bake.try_load_lazy_local_fast_tokenizer(config)
    assert lazy is not None
    rows = bake.tokenize_text_split_natively(Dataset.from_dict({"text": ["xyz"]}), lazy, config)
    assert list(rows["input_ids"]) == [tokenizer.backend_tokenizer.encode("xyz").ids]
    assert builds == [(1, 1)]


def test_planner_failure_reaps_compilers(tokenizer, cold_tables, monkeypatch, tmp_path):
    tokenizer.save_pretrained(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=1)
    runtime = bake._runtime
    monkeypatch.setattr(runtime, "lib", None)
    monkeypatch.setattr(runtime, "sub_libs", {})
    monkeypatch.setattr(_native_c_runtime, "_units", {})
    error = RuntimeError("injected split planning failure")
    compilers = []

    def fail_plan(*args, **kwargs):
        assert threading.current_thread() is not threading.main_thread()
        assert runtime.pending_cc is not None and "json_scan" in runtime.sub_pending
        compilers.append(runtime.pending_cc[0])
        compilers.extend(proc for proc, _ in runtime.sub_pending.values())
        compilers.extend(unit.pending[0] for unit in _native_c_runtime._units.values() if unit.pending)
        raise error

    monkeypatch.setattr(bake, "_plan_bpe_tables", fail_plan)
    lazy = bake.try_load_lazy_local_fast_tokenizer(config)
    assert lazy is not None
    worker = runtime.prebuild
    assert worker is not None
    with pytest.raises(RuntimeError, match="injected split planning failure") as caught:
        bake.tokenize_text_split_natively(Dataset.from_dict({"text": ["xyz"]}), lazy, config)
    assert caught.value is error
    assert not worker.is_alive() and runtime.prebuild is None
    assert runtime.pending_cc is None and not runtime.sub_pending
    assert all(unit.pending is None for unit in _native_c_runtime._units.values())
    assert compilers and all(proc.returncode is not None for proc in compilers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
