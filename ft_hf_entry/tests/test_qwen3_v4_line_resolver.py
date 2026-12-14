"""Unit tests for strict deterministic verbatim substring line resolution, v4 dataset, and configs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_5axis_qwen3 import (  # noqa: E402
    evaluate_5axis_prediction,
    find_verbatim_quote_span_in_lines,
    ground_and_build_5axis_predicates,
    score_5axis_completion,
)
from scripts.outbound_security_audit import _load_live_env_secret_values, scan_text_blob  # noqa: E402
from scripts.validate_halo_configs import validate_all_halo_configs  # noqa: E402

V4_DIR = Path(os.environ.get("CARVEOUT_FT_HF_DATA_DIR", str(ROOT / "data"))) / "halo_5axis_qwen3_v4"
COMMITTED_V4_DIR = ROOT / "data" / "halo_5axis_qwen3_v4"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_sample_item() -> dict:
    front_doc = (
        "# Acme Cloud Trust Center\n"
        "\n"
        "Introductory marketing paragraph discussing enterprise architecture.\n"
        "Acme Cloud guarantees zero data retention (0h) and zero model training on API prompts.\n"
        "Contact security@acme.invalid for SOC 2 attestation details.\n"
    )
    gov_doc = (
        "# Acme Cloud Data Processing Addendum\n"
        "\n"
        "Section 1. Definitions.\n"
        "Section 2. Customer instructions.\n"
        "Section 3. Subprocessors.\n"
        "Section 4. Notwithstanding marketing summaries, safety-flagged payloads on API traffic\n"
        "are retained for up to 720 hours for abuse investigation without general model training.\n"
        "Section 5. Governing law.\n"
    )
    docs = {"01-trust.md": front_doc, "02-dpa.md": gov_doc}
    hashes = {k: _sha(v) for k, v in docs.items()}
    return {
        "item_id": "test_line_resolver_001",
        "category": "data_retention_and_training",
        "vendor_family": "acme",
        "vendor_domain": "acme.invalid",
        "vendor_name": "Acme Cloud Inc.",
        "archetype": "unit_test",
        "query_scenario": {
            "category": "data_retention_and_training",
            "plan_tier": "developer_api",
            "surface": "api",
        },
        "docs": docs,
        "doc_hashes": hashes,
        "gold_verdict": "CARVE-OUT",
    }


def test_autosnap_off_by_k_single_and_multiline_verbatim_quotes() -> None:
    item = _make_sample_item()
    hashes = item["doc_hashes"]
    parsed = {
        "category": "data_retention_and_training",
        "front_claims": [
            {
                "obligation_id": "f0",
                "category": "data_retention_and_training",
                "doc": "01-trust.md",
                "doc_sha256": hashes["01-trust.md"],
                "start_line": 2,
                "end_line": 2,
                "verbatim_quote": "Acme Cloud guarantees zero data retention (0h) and zero model training on API prompts.",
                "plan_tier": "developer_api",
                "surface": "api",
                "precedence_rank": 0,
                "overrides_explicitly": False,
                "retention_hours_bound": 0,
                "bound_direction": "eq",
                "permits_retention_above_zero": False,
                "permits_training": False,
            }
        ],
        "gov_obligations": [
            {
                "obligation_id": "g0",
                "category": "data_retention_and_training",
                "doc": "02-dpa.md",
                "doc_sha256": hashes["02-dpa.md"],
                "start_line": 3,
                "end_line": 3,
                "verbatim_quote": (
                    "Section 4. Notwithstanding marketing summaries, safety-flagged payloads on API traffic "
                    "are retained for up to 720 hours for abuse investigation without general model training."
                ),
                "plan_tier": "developer_api",
                "surface": "api",
                "precedence_rank": 3,
                "overrides_explicitly": True,
                "actor": "vendor",
                "data_class": "safety_flagged_payload",
                "trigger": "safety_flag",
                "retention_hours_bound": 720,
                "bound_direction": "le",
                "permits_retention_above_zero": True,
                "permits_training": False,
            }
        ],
    }

    ok, front_preds, gov_preds, errs = ground_and_build_5axis_predicates(parsed, item)
    assert ok is True, errs
    assert (front_preds[0].start_line, front_preds[0].end_line) == (4, 4)
    assert (gov_preds[0].start_line, gov_preds[0].end_line) == (6, 7)

    raw = "<think>\nChecked.\n</think>\n" + json.dumps(parsed)
    ev = evaluate_5axis_prediction(raw, item, model_id="Qwen/Qwen3-8B", require_z3=True)
    assert ev["correct"] is True
    assert ev["quotes_grounded"] is True
    assert ev["z3_verified"] is True
    assert ev["pred_verdict"] == "CARVE-OUT"


def test_autosnap_omitted_or_fuzzy_doc_name_when_quote_unique() -> None:
    item = _make_sample_item()
    parsed = {
        "category": "data_retention_and_training",
        "front_claims": [
            {
                "obligation_id": "f0",
                "category": "data_retention_and_training",
                "doc": "trust.md",
                "start_line": 1,
                "end_line": 1,
                "verbatim_quote": "Acme Cloud guarantees zero data retention (0h) and zero model training on API prompts.",
                "plan_tier": "developer_api",
                "surface": "api",
                "precedence_rank": 0,
                "overrides_explicitly": False,
                "retention_hours_bound": 0,
                "bound_direction": "eq",
                "permits_retention_above_zero": False,
                "permits_training": False,
            }
        ],
        "gov_obligations": [
            {
                "obligation_id": "g0",
                "category": "data_retention_and_training",
                "verbatim_quote": (
                    "Notwithstanding marketing summaries, safety-flagged payloads on API traffic "
                    "are retained for up to 720 hours"
                ),
                "plan_tier": "developer_api",
                "surface": "api",
                "precedence_rank": 3,
                "overrides_explicitly": True,
                "retention_hours_bound": 720,
                "bound_direction": "le",
                "permits_retention_above_zero": True,
                "permits_training": False,
            }
        ],
    }

    ok, front_preds, gov_preds, errs = ground_and_build_5axis_predicates(parsed, item)
    assert ok is True, errs
    assert front_preds[0].doc == "01-trust.md"
    assert (front_preds[0].start_line, front_preds[0].end_line) == (4, 4)
    assert gov_preds[0].doc == "02-dpa.md"
    assert (gov_preds[0].start_line, gov_preds[0].end_line) == (6, 7)


def test_strict_rejection_of_ellipsis_paraphrase_short_quote_and_wrong_sha() -> None:
    item = _make_sample_item()
    hashes = item["doc_hashes"]

    def _base_parsed() -> dict:
        return {
            "category": "data_retention_and_training",
            "front_claims": [
                {
                    "obligation_id": "f0",
                    "category": "data_retention_and_training",
                    "doc": "01-trust.md",
                    "doc_sha256": hashes["01-trust.md"],
                    "start_line": 4,
                    "end_line": 4,
                    "verbatim_quote": "Acme Cloud guarantees zero data retention (0h) and zero model training on API prompts.",
                    "plan_tier": "developer_api",
                    "surface": "api",
                    "precedence_rank": 0,
                    "overrides_explicitly": False,
                    "retention_hours_bound": 0,
                    "bound_direction": "eq",
                    "permits_retention_above_zero": False,
                    "permits_training": False,
                }
            ],
            "gov_obligations": [
                {
                    "obligation_id": "g0",
                    "category": "data_retention_and_training",
                    "doc": "02-dpa.md",
                    "doc_sha256": hashes["02-dpa.md"],
                    "start_line": 6,
                    "end_line": 7,
                    "verbatim_quote": "Section 4. Notwithstanding marketing summaries, safety-flagged payloads on API traffic",
                    "plan_tier": "developer_api",
                    "surface": "api",
                    "precedence_rank": 3,
                    "overrides_explicitly": True,
                    "retention_hours_bound": 720,
                    "bound_direction": "le",
                    "permits_retention_above_zero": True,
                    "permits_training": False,
                }
            ],
        }

    p_ell = _base_parsed()
    p_ell["front_claims"][0]["verbatim_quote"] = "Acme Cloud guarantees zero data ret..."
    ok, _, _, errs = ground_and_build_5axis_predicates(p_ell, item)
    assert ok is False and errs

    p_edit = _base_parsed()
    p_edit["gov_obligations"][0]["verbatim_quote"] = "Section 4. Acme keeps flagged data for 720 hours."
    ok, _, _, errs = ground_and_build_5axis_predicates(p_edit, item)
    assert ok is False and errs

    p_short = _base_parsed()
    p_short["gov_obligations"][0]["start_line"] = 1
    p_short["gov_obligations"][0]["end_line"] = 1
    p_short["gov_obligations"][0]["verbatim_quote"] = "720 hours"
    ok, _, _, errs = ground_and_build_5axis_predicates(p_short, item)
    assert ok is False and errs

    p_sha = _base_parsed()
    p_sha["front_claims"][0]["doc_sha256"] = "0" * 64
    ok, _, _, errs = ground_and_build_5axis_predicates(p_sha, item)
    assert ok is False and any("doc_sha256 mismatch" in e for e in errs)

    p_wrong_doc = _base_parsed()
    p_wrong_doc["front_claims"][0]["doc"] = "02-dpa.md"
    p_wrong_doc["front_claims"][0]["doc_sha256"] = hashes["02-dpa.md"]
    ok, _, _, errs = ground_and_build_5axis_predicates(p_wrong_doc, item)
    assert ok is False and errs

    dup_lines = ["header", "Exact duplicate policy sentence here.", "other", "other", "Exact duplicate policy sentence here."]
    assert find_verbatim_quote_span_in_lines("Exact duplicate policy sentence here.", dup_lines, preferred_start=4) == (5, 5)
    assert find_verbatim_quote_span_in_lines("Exact duplicate policy sentence here.", dup_lines, preferred_start=1) == (2, 2)


def test_v4_dataset_manifest_zero_leakage_zero_ellipsis_and_z3() -> None:
    manifest_p = V4_DIR / "manifest.json"
    if not manifest_p.is_file():
        manifest_p = COMMITTED_V4_DIR / "manifest.json"
    assert manifest_p.exists(), f"Missing {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    assert manifest["zero_ellipsis_gold_verified"] is True
    assert manifest["z3_agreement_rate"] == 1.0
    assert manifest["vendor_overlaps"] == {}
    assert all(v == 0 for v in manifest["word_5gram_overlaps"].values())
    assert manifest["max_sft_est_tokens"] < 900
    assert manifest["max_grpo_est_tokens"] < 900
    assert manifest["max_grpo_neg_to_pos_len_ratio"] <= 1.25
    assert 0.40 <= manifest["train"]["real_fraction"] <= 0.60
    assert manifest["train"]["count"] >= 200
    assert manifest["offline_grpo"]["min_group_reward_std"] >= 0.35

    items_p = V4_DIR / "items_train.jsonl"
    sft_p = V4_DIR / "sft_train.jsonl"
    if items_p.is_file() and sft_p.is_file():
        items_train = [json.loads(l) for l in items_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        sft_train = [json.loads(l) for l in sft_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(items_train) == len(sft_train) == manifest["train"]["count"]
    else:
        smoke_p = V4_DIR / "smoke_synthetic_fixture.jsonl"
        if not smoke_p.is_file():
            smoke_p = COMMITTED_V4_DIR / "smoke_synthetic_fixture.jsonl"
        assert smoke_p.is_file(), f"Missing both {items_p} and offline smoke fixture {smoke_p}"
        pairs = [json.loads(l) for l in smoke_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(pairs) >= 4
        items_train = [x["item"] for x in pairs]
        sft_train = [x["sft_row"] for x in pairs]
    for item, sft_row in zip(items_train, sft_train):
        asst = sft_row["messages"][-1]["content"]
        assert "..." not in asst and "\u2026" not in asst
        sc = score_5axis_completion(asst, item, model_id="Qwen/Qwen3-8B", require_z3=True)
        assert sc["reward"] == 1.0 and sc["quotes_grounded"] and sc["checker_agreement"]


def test_v4_halo_configs_and_security_scan() -> None:
    validated = validate_all_halo_configs()
    names = {c["file"] for c in validated}
    assert "sft_qwen3_8b_5axis_v4_lora.yaml" in names
    assert "offline_grpo_qwen3_8b_5axis_v4_lora.yaml" in names
    assert all(c["valid"] is True for c in validated)

    live_secrets = _load_live_env_secret_values(ROOT / ".env")
    for p in (
        ROOT / "scripts" / "eval_5axis_qwen3.py",
        ROOT / "scripts" / "build_qwen3_v4_exactquote.py",
        ROOT / "configs" / "halo" / "sft_qwen3_8b_5axis_v4_lora.yaml",
        ROOT / "configs" / "halo" / "offline_grpo_qwen3_8b_5axis_v4_lora.yaml",
        ROOT / "tests" / "test_qwen3_v4_line_resolver.py",
    ):
        hits = scan_text_blob(p.name, p.read_text(encoding="utf-8"), live_secrets=live_secrets)
        assert hits == [], f"Security scan hit in {p.name}: {hits}"
