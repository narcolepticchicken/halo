"""Cold packed ByteLevel bakes share compiler jobs across stages."""

import pytest

from halo.data.preprocessed import _native_c_runtime as native
from halo.data.preprocessed import text_corpus_bake as bake
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources import _parquet_native as parquet


@pytest.mark.skipif(not native.has_c_compiler(), reason="Native bakes require a C compiler")
def test_packed_bytelevel_cold_compile(monkeypatch, tmp_path):
    (tmp_path / "tokenizer.json").write_text('{"pre_tokenizer":{"type":"ByteLevel"}}')
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", pack_sequences=True)
    monkeypatch.setattr(native, "_units", {})
    monkeypatch.setattr(native, "native_arch_flags", lambda: ())  # Count a build without host-flag retries.
    monkeypatch.setattr(bake._runtime, "lib", None)
    monkeypatch.setattr(bake._runtime, "sub_libs", {})
    monkeypatch.setattr(bake._runtime, "sub_pending", {})
    commands = []
    spawn = native._spawn

    def record(cmd, directory):
        commands.append(cmd)
        return spawn(cmd, directory)

    monkeypatch.setattr(native, "_spawn", record)
    try:
        bake.start_native_text_bake_compile(config, pack=True)
        bake.start_native_encoder_compile(bake._MODE_BYTELEVEL)
        bake.start_native_pack_compile()
        assert sum("-c" in cmd for cmd in commands) == 7
        native.ensure_compiled_lib(
            parquet._UNIT_NAME, parquet._C_SOURCE, parquet._bind_signatures, parts=parquet._PARTS
        )
        builder = bake._ensure_native_lib()
        assert builder.json_plan_model and builder.bpe_create_from_json_plan
        assert bake._ensure_pack_lib() is bake._ensure_encoder_lib(bake._MODE_BYTELEVEL)
        assert sum("-shared" in cmd for cmd in commands) == 3
        assert not bake._runtime.sub_pending
    finally:
        bake.abort_native_text_bake_compile()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
