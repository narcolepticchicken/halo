"""Unit tests for Qwen3-8B 20-prompt general capability non-regression evaluator."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

ENTRY_ROOT = Path(__file__).resolve().parent.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

import scripts.eval_general_non_regression as gen_mod  # noqa: E402
from scripts.outbound_security_audit import scan_text_blob  # noqa: E402


def test_general_prompts_self_test_20_of_20() -> None:
    res = gen_mod.run_self_test()
    assert res == {"self_test": "passed", "num_prompts": 20}
    assert len(gen_mod.GENERAL_PROMPTS) == 20


def test_compare_adapter_applies_identical_qwen3_chat_template_and_no_5axis_schema(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    seen_calls: list[dict[str, Any]] = []
    synthetic_answers = [
        "18",
        "30,000 requests.",
        "- Zero configuration\n- Single file storage\n- ACID transactions",
        "Lunar gravity pulls coastal waters into rhythmic high and low tides.",
        "def is_pal(s: str) -> bool:\n    c = [x.lower() for x in s if x.isalnum()]\n    return c == c[::-1]",
        "def bsearch(arr, target):\n    lo, hi = 0, len(arr)-1\n    while lo <= hi:\n        m = (lo+hi)//2\n        if arr[m]==target: return m\n    return -1",
        '{"city": "Sapporo", "temperature_c": -4}',
        "SELECT customer_id, SUM(total_cents) FROM orders GROUP BY customer_id HAVING SUM(total_cents) > 50000;",
        "20 m/s",
        "O(n log n)",
        "^ anchors the start and $ anchors the end.",
        "429 means Too Many Requests (rate limit), using Retry-After.",
        "Git hashes content trees with SHA digests. That makes history IMMUTABLE against silent edits.",
        "name,role,years\nAda,Engineer,5",
        "35 ways.",
        "Owner rwx, group r-x, others ---.",
        "4 + (-3) + 7 = 8.",
        "6/36 = 1/6.",
        "64 total addresses.",
        "Source turns into trees\nPasses trim away dead paths\nFast machine code runs",
    ]

    class _FakeParam:
        device = "cpu"

    class _FakeModel:
        def __init__(self, tag: str = "base") -> None:
            self.tag = tag

        def parameters(self) -> Any:
            return iter([_FakeParam()])

        def to(self, *args: Any, **kwargs: Any) -> "_FakeModel":
            return self

        def eval(self) -> "_FakeModel":
            return self

    def _fake_load(
        model_name_or_path: str,
        *,
        revision: str | None = None,
        adapter_dir: str | None = None,
        **kwargs: Any,
    ) -> tuple[_FakeModel, object, list[int]]:
        return _FakeModel("base"), object(), [151645, 151643]

    def _fake_gen(
        model: _FakeModel,
        tokenizer: Any,
        stop_ids: list[int],
        conversations: list[list[dict[str, str]]],
        *,
        enable_thinking: bool = False,
        temperature: float = 0.0,
        max_new_tokens: int = 1024,
        seed: int = 42,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        assert all(len(conv) == 1 and conv[0]["role"] == "user" for conv in conversations)
        assert all("front_claims" not in conv[0]["content"] for conv in conversations)
        seen_calls.append(
            {
                "tag": model.tag,
                "enable_thinking": enable_thinking,
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "seed": seed,
                "count": len(conversations),
            }
        )
        return [
            {"raw_completion": ans, "content": ans, "num_generated_tokens": 12}
            for ans in synthetic_answers
        ]

    fake_peft = ModuleType("peft")
    fake_peft.PeftModel = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda base_m, adapter_id, is_trainable=False: _FakeModel(f"peft:{adapter_id}")
    )
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(gen_mod, "load_qwen3_for_inference", _fake_load)
    monkeypatch.setattr(gen_mod, "generate_qwen3_batch", _fake_gen)

    out_json = tmp_path / "eval_general_qwen3_v4.json"
    rc = gen_mod.main(
        [
            "--base-model",
            "Qwen/Qwen3-8B",
            "--compare-adapter",
            "narcolepticchicken/litil-clause-verifier-qwen3-8b",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert len(seen_calls) == 2
    assert seen_calls[0]["tag"] == "base"
    assert seen_calls[1]["tag"] == "peft:narcolepticchicken/litil-clause-verifier-qwen3-8b"
    assert seen_calls[0]["enable_thinking"] is False
    assert seen_calls[1]["enable_thinking"] is False
    assert seen_calls[0]["temperature"] == seen_calls[1]["temperature"] == 0.0
    assert seen_calls[0]["seed"] == seen_calls[1]["seed"] == 42

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["base"]["pass_rate"] == 1.0
    assert payload["post_trained"]["pass_rate"] == 1.0
    assert payload["delta_pass_rate"] == 0.0
    assert payload["num_prompts"] == 20


def test_security_hygiene_general_non_regression() -> None:
    for rel in ("scripts/eval_general_non_regression.py", "tests/test_general_non_regression.py"):
        text = (ENTRY_ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_blob(rel, text, []) == []
