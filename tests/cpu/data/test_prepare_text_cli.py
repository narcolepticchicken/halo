"""Cold raw-text CLI parsing and flag compatibility."""

import subprocess
import sys

import pytest

from scripts.before_training.prepare_dataset import parse_args
from tests.common.repo import REPO_ROOT


def test_text_yaml_and_flags_need_no_training_imports(tmp_path):
    config = tmp_path / "raw.yaml"
    config.write_text("input: corpus\noutput: rows\nmodel_name_or_path: local\nmode: text\nnum_proc: 7\n")
    probe = """
import sys
from scripts.before_training.prepare_dataset import parse_args

sys.argv += ["--pack-sequences=true", "--append-eos=false", "--num-proc=3"]
yaml_args = parse_args()
sys.argv = ["prepare_dataset.py", "--input", "corpus", "--output", "rows", "--model-name-or-path", "local",
            "--mode", "text", "--num_proc", "3", "--pack_sequences", "--no-append-eos", "--no-trust_remote_code"]
assert parse_args() == yaml_args
_, config = yaml_args
assert config.num_proc == 3 and config.pack_sequences and not config.append_eos
assert not config.trust_remote_code and not config.train_on_completions_only
loaded = set(sys.modules).intersection({"torch", "transformers", "accelerate", "triton", "fla", "halo.model_loading"})
assert not loaded, loaded
"""
    result = subprocess.run([sys.executable, "-c", probe, str(config)], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_optional_numeric_flag_rejects_null(monkeypatch, capsys):
    argv = ["prepare_dataset.py", "--input", "corpus", "--output", "rows", "--model_name_or_path", "local"]
    monkeypatch.setattr(sys, "argv", [*argv, "--mode", "text", "--num_proc", "null"])
    with pytest.raises(SystemExit) as exc:
        parse_args()
    assert exc.value.code == 2
    assert "invalid int value: 'null'" in capsys.readouterr().err


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
