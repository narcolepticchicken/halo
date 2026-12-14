"""CPU-only tests (with real Z3) for 5-axis multi-seed evaluation and blind OOD harness."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import carveout.policy_verifier as pv  # noqa: E402
from carveout.policy_verifier import CHECK_CATEGORIES  # noqa: E402
import scripts.eval_5axis_qwen3 as eval_mod  # noqa: E402
from scripts.eval_fast_zdr_shootout import load_dev_boxes  # noqa: E402
from scripts.outbound_security_audit import scan_text_blob  # noqa: E402

DEV_5AXIS = Path(os.environ.get("CARVEOUT_FT_HF_DATA_DIR", str(ROOT / "data"))) / "policy_boxes_5axis_dev.jsonl"


def _resolve_reproduce_eval_sh() -> Path | None:
    local = ROOT / "reproduce_eval.sh"
    if local.is_file() and "eval_5axis_qwen3.py" in local.read_text(encoding="utf-8"):
        return local
    sibling = ROOT.parent / "halo-ft-hf" / "ft_hf_entry" / "reproduce_eval.sh"
    if sibling.is_file():
        return sibling
    return None


REPRODUCE_EVAL_SH = _resolve_reproduce_eval_sh()


def _pick_balanced_5axis_items(per_cat: int = 2) -> list[dict[str, Any]]:
    if DEV_5AXIS.is_file():
        items = load_dev_boxes(DEV_5AXIS)
    else:
        from scripts.build_5axis_policy_boxes import DEV_VENDORS, build_split_items

        items = build_split_items(DEV_VENDORS, "dev", items_per_cat=12)
    chosen: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = {cat: [] for cat in CHECK_CATEGORIES}
    for item in items:
        cat = item["category"]
        if cat in by_cat and len(by_cat[cat]) < per_cat:
            by_cat[cat].append(item)
    for cat in CHECK_CATEGORIES:
        chosen.extend(by_cat[cat])
    assert len(chosen) == per_cat * len(CHECK_CATEGORIES)
    return chosen


def _gold_payload_json(item: dict[str, Any]) -> str:
    payload = {
        "category": item["category"],
        "front_claims": item["gold_front_claims"],
        "gov_obligations": item["gold_gov_obligations"],
    }
    return "<think>\nVerifying policy clauses.\n</think>\n" + json.dumps(payload)


def _wrong_but_grounded_renewal_json(item: dict[str, Any]) -> str:
    """Create a grounded JSON payload whose Z3 verdict intentionally differs from gold."""
    front = copy.deepcopy(item["gold_front_claims"])
    gov = copy.deepcopy(item["gold_gov_obligations"])
    if item["gold_verdict"] == "CONSISTENT":
        gov[0]["auto_renew_enabled"] = True
        gov[0]["notice_days"] = 90
        gov[0]["notice_days_direction"] = "ge"
        gov[0]["precedence_rank"] = 4
        gov[0]["overrides_explicitly"] = True
    else:
        # Match front normative values so Z3 proves CONSISTENT instead of CONTRADICTION/CARVE-OUT/UNKNOWN
        for key in (
            "auto_renew_enabled",
            "notice_days",
            "notice_days_direction",
            "lock_in_months",
            "lock_in_months_direction",
            "unilateral_term_change_without_notice",
        ):
            gov[0][key] = front[0].get(key)
        if gov[0].get("auto_renew_enabled") is None and gov[0].get("notice_days") is None:
            front[0]["auto_renew_enabled"] = False
            gov[0]["auto_renew_enabled"] = False
    payload = {
        "category": item["category"],
        "front_claims": front,
        "gov_obligations": gov,
    }
    return "<think>\nMisclassified renewal clause.\n</think>\n" + json.dumps(payload)


def _wrong_but_grounded_sla_json(item: dict[str, Any]) -> str:
    front = copy.deepcopy(item["gold_front_claims"])
    gov = copy.deepcopy(item["gold_gov_obligations"])
    if item["gold_verdict"] == "CONSISTENT":
        gov[0]["sla_committed_pct"] = 0.0
        gov[0]["sla_pct_direction"] = "eq"
        gov[0]["max_payout_cap_zeroed"] = True
        gov[0]["precedence_rank"] = 4
        gov[0]["overrides_explicitly"] = True
    else:
        for key in (
            "sla_committed_pct",
            "sla_pct_direction",
            "max_payout_cap_zeroed",
            "payout_cap_multiplier",
            "payout_cap_multiplier_direction",
        ):
            gov[0][key] = front[0].get(key)
        if gov[0].get("sla_committed_pct") is None and gov[0].get("max_payout_cap_zeroed") is None:
            front[0]["sla_committed_pct"] = 99.9
            front[0]["sla_pct_direction"] = "ge"
            gov[0]["sla_committed_pct"] = 99.9
            gov[0]["sla_pct_direction"] = "ge"
    return json.dumps({"category": item["category"], "front_claims": front, "gov_obligations": gov})


def test_cli_parsing_multiseed_and_blind_flags() -> None:
    assert eval_mod.parse_seeds_arg(None) is None
    assert eval_mod.parse_seeds_arg("42,43,44") == [42, 43, 44]
    assert eval_mod.parse_seeds_arg(" 7 , 11 ") == [7, 11]

    for bad in ("", " , ", "42,abc", "42,42"):
        with pytest.raises(ValueError):
            eval_mod.parse_seeds_arg(bad)

    parser = eval_mod.build_arg_parser()
    args = parser.parse_args(
        [
            "--models",
            "Qwen/Qwen3-8B",
            "--input",
            "data/policy_boxes_5axis_dev.jsonl",
            "--blind-input",
            "data/real_world_blind_5axis.jsonl",
            "--split-name",
            "real_world_blind",
            "--seeds",
            "42,43,44",
            "--temperature",
            "0.6",
            "--require-z3",
        ]
    )
    assert args.seeds == "42,43,44"
    assert args.temperature == pytest.approx(0.6)
    assert args.require_z3 is True
    assert args.split_name == "real_world_blind"
    assert args.blind_input == Path("data/real_world_blind_5axis.jsonl")


def test_multiseed_rollout_end_to_end_real_z3_and_exact_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = _pick_balanced_5axis_items(per_cat=2)  # 10 items (2 per category)
    subset_path = tmp_path / "dev_10.jsonl"
    subset_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
    out_json = tmp_path / "multiseed_report.json"

    # Spy on REAL Z3 functions without stubbing them
    z3_calls = {"clause": 0, "zdr": 0}
    orig_z3_clause = pv.z3_verify_clause_discrepancy
    orig_z3_zdr = pv.z3_verify_policy_verdict

    def _spy_clause(*args: Any, **kwargs: Any) -> dict[str, Any]:
        z3_calls["clause"] += 1
        return orig_z3_clause(*args, **kwargs)

    def _spy_zdr(*args: Any, **kwargs: Any) -> dict[str, Any]:
        z3_calls["zdr"] += 1
        return orig_z3_zdr(*args, **kwargs)

    monkeypatch.setattr(pv, "z3_verify_clause_discrepancy", _spy_clause)
    monkeypatch.setattr(pv, "z3_verify_policy_verdict", _spy_zdr)

    seen_calls: list[tuple[int | None, float]] = []

    def _fake_transformers(
        model_id: str,
        batch_items: list[dict[str, Any]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        adapter_dir: str | None = None,
        batch_size: int = 8,
        seed: int | None = None,
    ) -> tuple[list[str], int, float]:
        seen_calls.append((seed, temperature))
        outs: list[str] = []
        for idx, it in enumerate(batch_items):
            if seed == 42:
                # 10/10 exact pass, 10/10 Z3 verified
                outs.append(_gold_payload_json(it))
            elif seed == 43:
                # Miss 1 renewal item (grounded, verified by Z3 -> 9/10 pass, 10/10 Z3 agreement)
                if it["category"] == "renewal_and_term_changes" and idx == next(
                    i for i, x in enumerate(batch_items) if x["category"] == "renewal_and_term_changes"
                ):
                    outs.append(_wrong_but_grounded_renewal_json(it))
                else:
                    outs.append(_gold_payload_json(it))
            elif seed == 44:
                # Miss 1 renewal item (Z3-verified) + 1 malformed JSON in sla (fails JSON -> 8/10 pass, 9/10 Z3)
                first_ren = next(i for i, x in enumerate(batch_items) if x["category"] == "renewal_and_term_changes")
                first_sla = next(i for i, x in enumerate(batch_items) if x["category"] == "sla_and_liability")
                if idx == first_ren:
                    outs.append(_wrong_but_grounded_renewal_json(it))
                elif idx == first_sla:
                    outs.append("<think>truncated")
                else:
                    outs.append(_gold_payload_json(it))
            else:
                raise AssertionError(f"Unexpected seed {seed}")
        return outs, 1000 + (seed or 0), 1.5

    monkeypatch.setattr(eval_mod, "run_transformers_inference", _fake_transformers)

    rc = eval_mod.main(
        [
            "--models",
            "Qwen/Qwen3-8B",
            "--backend",
            "transformers",
            "--input",
            str(subset_path),
            "--split-name",
            "dev",
            "--seeds",
            "42,43,44",
            "--temperature",
            "0.6",
            "--require-z3",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert seen_calls == [(42, 0.6), (43, 0.6), (44, 0.6)]
    # 29 grounded items across 3 seeds (10 + 10 + 9); Z3 must run for each grounded item
    assert (z3_calls["clause"] + z3_calls["zdr"]) >= 29

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["seeds"] == [42, 43, 44]
    assert report["seed_count"] == 3
    assert report["repeats"] == 3
    assert report["temperature"] == 0.6
    assert report["require_z3"] is True
    assert report["split_name"] == "dev"

    blob = report["models"]["Qwen/Qwen3-8B"]
    assert blob["backend"] == "transformers"
    assert blob["seeds"] == [42, 43, 44]
    assert blob["seed_count"] == 3
    assert blob["repeats"] == 3
    assert set(blob["per_seed"].keys()) == {"42", "43", "44"}
    assert len(blob["per_item"]) == 10  # backward-compatible field preserved

    # Check per-seed raw metrics
    assert blob["per_seed"]["42"]["summary"]["verdict_accuracy"] == 1.0
    assert blob["per_seed"]["42"]["summary"]["z3_agreement_rate"] == 1.0
    assert blob["per_seed"]["43"]["summary"]["verdict_accuracy"] == 0.9
    assert blob["per_seed"]["43"]["summary"]["z3_agreement_rate"] == 1.0
    assert blob["per_seed"]["44"]["summary"]["verdict_accuracy"] == 0.8
    assert blob["per_seed"]["44"]["summary"]["z3_agreement_rate"] == 0.9

    ms = blob["multi_seed_summary"]
    assert ms["seeds"] == [42, 43, 44]
    assert ms["seed_count"] == 3
    assert ms["repeats"] == 3

    exp_pass = [1.0, 0.9, 0.8]
    assert ms["overall_pass_rate"]["mean"] == round(sum(exp_pass) / 3, 4)
    assert ms["overall_pass_rate"]["std"] == round(statistics.pstdev(exp_pass), 4)
    assert ms["overall_pass_rate"]["min"] == 0.8
    assert ms["overall_pass_rate"]["max"] == 1.0
    assert ms["overall_pass_rate"]["seed_count"] == 3
    assert ms["overall_pass_rate"]["seeds"] == [42, 43, 44]

    exp_z3 = [1.0, 1.0, 0.9]
    assert ms["z3_agreement"]["mean"] == round(sum(exp_z3) / 3, 4)
    assert ms["z3_agreement"]["std"] == round(statistics.pstdev(exp_z3), 4)
    assert ms["z3_agreement"]["min"] == 0.9
    assert ms["z3_agreement"]["max"] == 1.0
    assert ms["z3_agreement"]["seed_count"] == 3
    assert ms["z3_agreement"]["seeds"] == [42, 43, 44]

    # Per-axis stats: renewal missed 1 of 2 on seeds 43 & 44 -> [1.0, 0.5, 0.5]
    ren_stats = ms["per_axis_accuracy"]["renewal_and_term_changes"]
    assert ren_stats["mean"] == round(sum([1.0, 0.5, 0.5]) / 3, 4)
    assert ren_stats["std"] == round(statistics.pstdev([1.0, 0.5, 0.5]), 4)
    assert ren_stats["min"] == 0.5
    assert ren_stats["max"] == 1.0
    assert ren_stats["seed_count"] == 3
    assert ren_stats["seeds"] == [42, 43, 44]

    # Backward-compatible flat summary uses aggregated means
    assert blob["summary"]["verdict_accuracy"] == ms["overall_pass_rate"]["mean"]
    assert blob["summary"]["z3_agreement_rate"] == ms["z3_agreement"]["mean"]
    assert blob["summary"]["per_category"]["renewal_and_term_changes"]["verdict_accuracy"] == ren_stats["mean"]

    # Submission mapping aligns with submission.yaml (`repeats: 3`)
    sub_map = report["submission_mapping"]
    assert sub_map["repeats"] == 3
    assert sub_map["seeds"] == [42, 43, 44]
    assert sub_map["models"]["Qwen/Qwen3-8B"]["value"] == ms["overall_pass_rate"]["mean"]

    # Re-verify multi-seed report with Z3 end-to-end
    reverified = eval_mod.reverify_5axis_report(copy.deepcopy(report), items, require_z3=True)
    assert reverified["models"]["Qwen/Qwen3-8B"]["reverified_z3"] is True
    assert reverified["models"]["Qwen/Qwen3-8B"]["multi_seed_summary"]["overall_pass_rate"] == ms["overall_pass_rate"]


def test_backward_compatible_single_seed_when_seeds_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = _pick_balanced_5axis_items(per_cat=1)  # 5 items (1 per category)
    subset_path = tmp_path / "dev_5.jsonl"
    subset_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
    out_json = tmp_path / "single_seed_report.json"

    # Intentionally omit `seed` kwarg to verify backward-compatibility with legacy callers/mocks
    def _legacy_transformers(
        model_id: str,
        batch_items: list[dict[str, Any]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        adapter_dir: str | None = None,
        batch_size: int = 8,
    ) -> tuple[list[str], int, float]:
        return [_gold_payload_json(x) for x in batch_items], 500, 1.0

    monkeypatch.setattr(eval_mod, "run_transformers_inference", _legacy_transformers)

    rc = eval_mod.main(
        [
            "--models",
            "Qwen/Qwen3-8B",
            "--backend",
            "transformers",
            "--input",
            str(subset_path),
            "--require-z3",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["repeats"] == 1
    assert "seeds" not in report
    blob = report["models"]["Qwen/Qwen3-8B"]
    assert "per_seed" not in blob
    assert "multi_seed_summary" not in blob
    assert blob["summary"]["verdict_accuracy"] == 1.0
    assert blob["summary"]["z3_agreement_rate"] == 1.0
    assert len(blob["per_item"]) == 5


def _make_synthetic_blind_5axis_items() -> list[dict[str, Any]]:
    """Build 2 real-world-style blind 5-axis items without pre-formatted context_box/archetype."""
    doc_front_1 = "# Acme Cloud Security\nWe apply 0-hour memory-only processing (0h) and zero training on API prompts.\n"
    doc_gov_1 = "# Acme DPA\nNotwithstanding any homepage summary, Acme retains API logs up to 720 hours (30 days) for abuse review.\n"
    sha_f1 = hashlib.sha256(doc_front_1.encode("utf-8")).hexdigest()
    sha_g1 = hashlib.sha256(doc_gov_1.encode("utf-8")).hexdigest()

    doc_front_2 = "# Beta AI Privacy\nNo analytics cookies or tracking pixels fire before explicit user consent.\n"
    doc_gov_2 = "# Beta HAR Wire Capture\nGET https://metrics.tracker.invalid/collect fired before consent banner interaction.\n"
    sha_f2 = hashlib.sha256(doc_front_2.encode("utf-8")).hexdigest()
    sha_g2 = hashlib.sha256(doc_gov_2.encode("utf-8")).hexdigest()

    return [
        {
            "item_id": "blind_real_001",
            "category": "data_retention_and_training",
            "vendor_domain": "acmecloud.example",
            "is_real_vendor": True,
            "split": "real_world_blind",
            "docs": {"security.md": doc_front_1, "dpa.md": doc_gov_1},
            "gold_verdict": "CARVE-OUT",
            "gold_front_claims": [
                {
                    "obligation_id": "acme_f1",
                    "category": "data_retention_and_training",
                    "doc": "security.md",
                    "doc_sha256": sha_f1,
                    "start_line": 2,
                    "end_line": 2,
                    "verbatim_quote": "We apply 0-hour memory-only processing (0h) and zero training on API prompts.",
                    "plan_tier": "*",
                    "surface": "api",
                    "actor": "*",
                    "data_class": "customer_prompts",
                    "trigger": "*",
                    "precedence_rank": 0,
                    "overrides_explicitly": False,
                    "retention_hours_bound": 0,
                    "bound_direction": "eq",
                    "permits_retention_above_zero": False,
                    "permits_training": False,
                }
            ],
            "gold_gov_obligations": [
                {
                    "obligation_id": "acme_g1",
                    "category": "data_retention_and_training",
                    "doc": "dpa.md",
                    "doc_sha256": sha_g1,
                    "start_line": 2,
                    "end_line": 2,
                    "verbatim_quote": "Notwithstanding any homepage summary, Acme retains API logs up to 720 hours (30 days) for abuse review.",
                    "plan_tier": "*",
                    "surface": "api",
                    "actor": "*",
                    "data_class": "customer_prompts",
                    "trigger": "*",
                    "precedence_rank": 3,
                    "overrides_explicitly": True,
                    "retention_hours_bound": 720,
                    "bound_direction": "le",
                    "permits_retention_above_zero": True,
                    "permits_training": False,
                }
            ],
        },
        {
            "item_id": "blind_real_002",
            "category": "website_pre_consent_trackers",
            "vendor_domain": "betaai.example",
            "is_real_vendor": True,
            "split": "real_world_blind",
            "docs": {"privacy.md": doc_front_2, "wire_har.md": doc_gov_2},
            "gold_verdict": "CARVE-OUT",
            "gold_front_claims": [
                {
                    "obligation_id": "beta_f1",
                    "category": "website_pre_consent_trackers",
                    "doc": "privacy.md",
                    "doc_sha256": sha_f2,
                    "start_line": 2,
                    "end_line": 2,
                    "verbatim_quote": "No analytics cookies or tracking pixels fire before explicit user consent.",
                    "plan_tier": "*",
                    "surface": "web_app",
                    "precedence_rank": 0,
                    "overrides_explicitly": False,
                    "pre_consent_firing": False,
                    "undisclosed_tracker": False,
                }
            ],
            "gold_gov_obligations": [
                {
                    "obligation_id": "beta_g1",
                    "category": "website_pre_consent_trackers",
                    "doc": "wire_har.md",
                    "doc_sha256": sha_g2,
                    "start_line": 2,
                    "end_line": 2,
                    "verbatim_quote": "GET https://metrics.tracker.invalid/collect fired before consent banner interaction.",
                    "plan_tier": "*",
                    "surface": "web_app",
                    "precedence_rank": 3,
                    "overrides_explicitly": True,
                    "pre_consent_firing": True,
                    "undisclosed_tracker": True,
                }
            ],
        },
    ]


def test_real_world_blind_and_dual_blind_input_with_z3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blind_items = _make_synthetic_blind_5axis_items()
    blind_path = tmp_path / "real_world_blind_5axis.jsonl"
    blind_path.write_text("\n".join(json.dumps(x) for x in blind_items) + "\n", encoding="utf-8")

    dev_items = _pick_balanced_5axis_items(per_cat=1)
    dev_path = tmp_path / "dev_5.jsonl"
    dev_path.write_text("\n".join(json.dumps(x) for x in dev_items) + "\n", encoding="utf-8")

    def _blind_mock(
        model_id: str,
        batch_items: list[dict[str, Any]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        adapter_dir: str | None = None,
        batch_size: int = 8,
        seed: int | None = None,
    ) -> tuple[list[str], int, float]:
        outs: list[str] = []
        for idx, it in enumerate(batch_items):
            if seed == 44 and idx == 0 and it["item_id"].startswith("blind_"):
                outs.append("<think>cut off")
            else:
                outs.append(_gold_payload_json(it))
        return outs, 400, 0.8

    monkeypatch.setattr(eval_mod, "run_transformers_inference", _blind_mock)

    # 1. Direct --input on real_world_blind_5axis.jsonl
    blind_out = tmp_path / "blind_only.json"
    rc = eval_mod.main(
        [
            "--models",
            "Qwen/Qwen3-8B",
            "--backend",
            "transformers",
            "--input",
            str(blind_path),
            "--split-name",
            "real_world_blind",
            "--seeds",
            "42,43,44",
            "--temperature",
            "0.6",
            "--require-z3",
            "--output",
            str(blind_out),
        ]
    )
    assert rc == 0
    rep = json.loads(blind_out.read_text(encoding="utf-8"))
    assert rep["split_name"] == "real_world_blind"
    assert rep["repeats"] == 3
    ms = rep["models"]["Qwen/Qwen3-8B"]["multi_seed_summary"]
    assert ms["overall_pass_rate"]["mean"] == round((1.0 + 1.0 + 0.5) / 3, 4)
    assert ms["z3_agreement"]["mean"] == round((1.0 + 1.0 + 0.5) / 3, 4)
    assert ms["real_vendor_split"]["overall_pass_rate"]["seed_count"] == 3
    assert ms["blind_split"]["split_name"] == "real_world_blind"
    assert ms["blind_split"]["overall_pass_rate"]["seeds"] == [42, 43, 44]

    # 2. Dual --input + --blind-input in one pass
    dual_out = tmp_path / "dual_dev_and_blind.json"
    rc2 = eval_mod.main(
        [
            "--models",
            "Qwen/Qwen3-8B",
            "--backend",
            "transformers",
            "--input",
            str(dev_path),
            "--blind-input",
            str(blind_path),
            "--seeds",
            "42,43,44",
            "--temperature",
            "0.6",
            "--require-z3",
            "--output",
            str(dual_out),
        ]
    )
    assert rc2 == 0
    rep2 = json.loads(dual_out.read_text(encoding="utf-8"))
    mblob = rep2["models"]["Qwen/Qwen3-8B"]
    assert mblob["multi_seed_summary"]["overall_pass_rate"]["mean"] == 1.0
    assert mblob["blind_split"]["multi_seed_summary"]["overall_pass_rate"]["mean"] == round((1.0 + 1.0 + 0.5) / 3, 4)
    assert rep2["submission_mapping"]["models"]["Qwen/Qwen3-8B"]["blind_split"]["z3_agreement"] == round(
        (1.0 + 1.0 + 0.5) / 3, 4
    )


def test_deterministic_seeding_wiring_vllm_and_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = _pick_balanced_5axis_items(per_cat=1)[:2]

    # 1. Verify vLLM SamplingParams(seed=..., temperature=...) & single LLM instantiation per model
    vllm_loads: list[dict[str, Any]] = []
    vllm_sampling_calls: list[dict[str, Any]] = []

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def apply_chat_template(self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return msgs[-1]["content"]

        def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            idx = token_ids[0]
            return _gold_payload_json(items[idx])

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            vllm_loads.append(kwargs)
            self._tok = _FakeTokenizer()

        def get_tokenizer(self) -> _FakeTokenizer:
            return self._tok

        def generate(self, prompts: list[str], sampling_params: Any, lora_request: Any = None) -> list[Any]:
            return [
                SimpleNamespace(outputs=[SimpleNamespace(token_ids=[i], text="")])
                for i in range(len(prompts))
            ]

    def _fake_sampling_params(**kwargs: Any) -> SimpleNamespace:
        vllm_sampling_calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = _fake_sampling_params  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    rep_vllm = eval_mod.run_5axis_eval(
        ["Qwen/Qwen3-8B"],
        items,
        backend="vllm",
        temperature=0.6,
        seeds=[42, 43, 44],
        require_z3=True,
    )
    assert len(vllm_loads) == 1  # cached across all 3 seeds
    assert [c["seed"] for c in vllm_sampling_calls] == [42, 43, 44]
    assert all(c["temperature"] == pytest.approx(0.6) for c in vllm_sampling_calls)
    assert rep_vllm["models"]["Qwen/Qwen3-8B"]["multi_seed_summary"]["overall_pass_rate"]["mean"] == 1.0

    # 2. Verify HF transformers torch.manual_seed + do_sample + single model load across seeds
    import torch

    tf_loads: list[str] = []
    manual_seeds: list[int] = []
    gen_kwargs_seen: list[dict[str, Any]] = []

    orig_manual_seed = torch.manual_seed

    def _spy_manual_seed(seed: int) -> Any:
        manual_seeds.append(seed)
        return orig_manual_seed(seed)

    monkeypatch.setattr(torch, "manual_seed", _spy_manual_seed)

    class _FakeHFTokenizer:
        pad_token_id = 999
        eos_token_id = 2
        padding_side = "right"

        def apply_chat_template(self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return msgs[-1]["content"]

        def __call__(self, chunk: list[str], return_tensors: str = "pt", padding: bool = False) -> Any:
            class _Batch(dict):
                def to(self, _dev: Any) -> "_Batch":
                    return self

            return _Batch({"input_ids": torch.zeros((len(chunk), 3), dtype=torch.long)})

        def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            idx = token_ids[0] - 10
            return _gold_payload_json(items[idx])

    class _FakeHFModel:
        device = torch.device("cpu")

        def eval(self) -> "_FakeHFModel":
            return self

        def generate(self, **kwargs: Any) -> torch.Tensor:
            gen_kwargs_seen.append({k: v for k, v in kwargs.items() if k != "input_ids"})
            bs = kwargs["input_ids"].shape[0]
            prompt_w = kwargs["input_ids"].shape[1]
            out = torch.full((bs, prompt_w + 1), 999, dtype=torch.long)
            for r in range(bs):
                out[r, prompt_w] = r + 10
            return out

    fake_tf = ModuleType("transformers")
    fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeHFTokenizer())  # type: ignore[attr-defined]

    def _load_hf_model(model_id: str, **kwargs: Any) -> _FakeHFModel:
        tf_loads.append(model_id)
        return _FakeHFModel()

    fake_tf.AutoModelForCausalLM = SimpleNamespace(from_pretrained=_load_hf_model)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    rep_tf = eval_mod.run_5axis_eval(
        ["Qwen/Qwen3-8B"],
        items,
        backend="transformers",
        temperature=0.6,
        seeds=[42, 43, 44],
        require_z3=True,
    )
    assert len(tf_loads) == 1  # cached across all 3 seeds
    assert manual_seeds == [42, 43, 44]
    assert all(kw["do_sample"] is True and kw["temperature"] == pytest.approx(0.6) for kw in gen_kwargs_seen)
    assert rep_tf["models"]["Qwen/Qwen3-8B"]["multi_seed_summary"]["z3_agreement"]["mean"] == 1.0


def test_reproduce_eval_sh_syntax_executable_and_canonical_flags() -> None:
    if REPRODUCE_EVAL_SH is None or not REPRODUCE_EVAL_SH.is_file():
        pytest.skip("ft_hf_entry/reproduce_eval.sh is absent in non-ft-hf entry checkout")
    assert REPRODUCE_EVAL_SH.stat().st_size > 0, f"{REPRODUCE_EVAL_SH} must be non-empty"

    proc = subprocess.run(["bash", "-n", str(REPRODUCE_EVAL_SH)], capture_output=True, text=True)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    text = REPRODUCE_EVAL_SH.read_text(encoding="utf-8")
    for token in (
        "42,43,44",
        "0.6",
        "--seeds",
        "--temperature",
        "--require-z3",
        "real_world_blind",
        "policy_boxes_5axis_dev.jsonl",
        "policy_boxes_5axis_val.jsonl",
        "real_world_blind_5axis.jsonl",
    ):
        assert token in text, f"Expected canonical token {token!r} in reproduce_eval.sh"


def test_security_hygiene_multiseed_files() -> None:
    for rel in ("scripts/eval_5axis_qwen3.py", "tests/test_5axis_multiseed_harness.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_blob(rel, text, []) == []
