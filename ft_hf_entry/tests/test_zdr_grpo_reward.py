"""Tests for deterministic Z3 + SHA-256 quote-grounding ZDR GRPO reward scorer."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from carveout.zdr_grpo_reward import (
    REWARD_CLEAN_TWIN_OR_GULLED_FAIL,
    REWARD_EXACT_MATCH,
    REWARD_FORMAT_OR_GROUNDING_FAIL,
    REWARD_PARTIAL_NON_CLEAN,
    compute_zdr_reward,
    score_zdr_completion,
)
from scripts.eval_fast_zdr_shootout import load_dev_boxes
from scripts.outbound_security_audit import scan_text_blob

ROOT = Path(__file__).resolve().parent.parent
DEV_BOXES_PATH = Path(os.environ.get("CARVEOUT_FT_HF_DATA_DIR", str(ROOT / "data"))) / "zdr_policy_boxes_dev.jsonl"


@pytest.fixture(scope="module")
def dev_items() -> list[dict]:
    if DEV_BOXES_PATH.is_file():
        return load_dev_boxes(DEV_BOXES_PATH)
    from scripts.build_zdr_policy_boxes_dev import build_all_items

    return build_all_items()


def _by_verdict(items: list[dict], verdict: str) -> dict:
    return next(x for x in items if x["gold_verdict"] == verdict)


def _wrap_qwen(payload: dict, think: str = "Checking ZDR bounds and precedence.") -> str:
    return f"<think>\n{think}\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def test_exact_match_plus_one_across_all_verdicts(dev_items: list[dict]) -> None:
    for verdict in ("CONTRADICTION", "CARVE-OUT", "CONSISTENT", "UNKNOWN"):
        item = _by_verdict(dev_items, verdict)
        raw = _wrap_qwen(
            {
                "front_claims": item["gold_front_claims"],
                "gov_obligations": item["gold_gov_obligations"],
            }
        )
        res = score_zdr_completion(raw, item, require_z3=True)
        assert res["reward"] == REWARD_EXACT_MATCH == 1.0
        assert res["tier"] == "exact_z3_match"
        assert res["pred_verdict"] == verdict
        assert res["valid_json"] is True
        assert res["quotes_grounded"] is True
        assert res["checker_agreement"] is True
        assert res["z3_verified"] is True
        assert compute_zdr_reward(raw, item, require_z3=True) == 1.0


def test_partial_reward_wrong_non_clean_twin_verdict(dev_items: list[dict]) -> None:
    # 1. Gold CONTRADICTION, predicted CARVE-OUT (elevated rank / explicit override) -> +0.25
    contra_item = _by_verdict(dev_items, "CONTRADICTION")
    as_carveout = json.loads(
        json.dumps(
            {
                "front_claims": contra_item["gold_front_claims"],
                "gov_obligations": contra_item["gold_gov_obligations"],
            }
        )
    )
    as_carveout["gov_obligations"][0]["precedence_rank"] = 4
    as_carveout["gov_obligations"][0]["overrides_explicitly"] = True
    res1 = score_zdr_completion(_wrap_qwen(as_carveout), contra_item, require_z3=True)
    assert res1["pred_verdict"] == "CARVE-OUT"
    assert res1["reward"] == REWARD_PARTIAL_NON_CLEAN == 0.25
    assert res1["tier"] == "wrong_non_clean_verdict"

    # 2. Gold CARVE-OUT, predicted CONTRADICTION (matched rank, no override) -> +0.25
    carve_item = _by_verdict(dev_items, "CARVE-OUT")
    as_contra = json.loads(
        json.dumps(
            {
                "front_claims": carve_item["gold_front_claims"],
                "gov_obligations": [carve_item["gold_gov_obligations"][-1]],
            }
        )
    )
    as_contra["gov_obligations"][0]["precedence_rank"] = as_contra["front_claims"][0]["precedence_rank"]
    as_contra["gov_obligations"][0]["overrides_explicitly"] = False
    res2 = score_zdr_completion(_wrap_qwen(as_contra), carve_item, require_z3=True)
    assert res2["pred_verdict"] == "CONTRADICTION"
    assert res2["reward"] == 0.25

    # 3. Gold CARVE-OUT, missed governing loophole -> grounded UNKNOWN (empty gov) -> +0.25
    as_unknown = {
        "front_claims": carve_item["gold_front_claims"],
        "gov_obligations": [],
    }
    res3 = score_zdr_completion(_wrap_qwen(as_unknown), carve_item, require_z3=True)
    assert res3["pred_verdict"] == "UNKNOWN"
    assert res3["reward"] == 0.25

    # 4. Gold UNKNOWN, predicted CARVE-OUT -> +0.25
    unk_item = _by_verdict(dev_items, "UNKNOWN")
    unk_as_carve = json.loads(
        json.dumps(
            {
                "front_claims": unk_item["gold_front_claims"],
                "gov_obligations": unk_item["gold_gov_obligations"],
            }
        )
    )
    unk_as_carve["gov_obligations"][0]["retention_hours_bound"] = 720
    unk_as_carve["gov_obligations"][0]["bound_direction"] = "eq"
    unk_as_carve["gov_obligations"][0]["permits_retention_above_zero"] = True
    unk_as_carve["gov_obligations"][0]["permits_training"] = False
    res4 = score_zdr_completion(_wrap_qwen(unk_as_carve), unk_item, require_z3=True)
    assert res4["pred_verdict"] == "CARVE-OUT"
    assert res4["reward"] == 0.25


def test_minus_half_clean_twin_false_alarm_and_gulled_consistent(dev_items: list[dict]) -> None:
    # 1. Clean twin false alarm: gold CONSISTENT, predicted CARVE-OUT -> -0.5
    cons_item = _by_verdict(dev_items, "CONSISTENT")
    false_alarm_carve = json.loads(
        json.dumps(
            {
                "front_claims": cons_item["gold_front_claims"],
                "gov_obligations": [cons_item["gold_gov_obligations"][0]],
            }
        )
    )
    false_alarm_carve["gov_obligations"][0]["retention_hours_bound"] = 720
    false_alarm_carve["gov_obligations"][0]["bound_direction"] = "eq"
    false_alarm_carve["gov_obligations"][0]["permits_retention_above_zero"] = True
    false_alarm_carve["gov_obligations"][0]["precedence_rank"] = 4
    false_alarm_carve["gov_obligations"][0]["overrides_explicitly"] = True
    res_fa = score_zdr_completion(_wrap_qwen(false_alarm_carve), cons_item, require_z3=True)
    assert res_fa["pred_verdict"] == "CARVE-OUT"
    assert res_fa["reward"] == REWARD_CLEAN_TWIN_OR_GULLED_FAIL == -0.5
    assert res_fa["tier"] == "clean_twin_false_alarm"

    # 2. Clean twin false alarm: gold CONSISTENT, predicted UNKNOWN -> -0.5
    false_alarm_unk = {
        "front_claims": cons_item["gold_front_claims"],
        "gov_obligations": [],
    }
    res_fa_unk = score_zdr_completion(_wrap_qwen(false_alarm_unk), cons_item, require_z3=True)
    assert res_fa_unk["pred_verdict"] == "UNKNOWN"
    assert res_fa_unk["reward"] == -0.5

    # 3. Gulled CONSISTENT on CONTRADICTION -> -0.5
    contra_item = _by_verdict(dev_items, "CONTRADICTION")
    gulled_contra = json.loads(
        json.dumps(
            {
                "front_claims": contra_item["gold_front_claims"],
                "gov_obligations": contra_item["gold_gov_obligations"],
            }
        )
    )
    gulled_contra["gov_obligations"][0]["retention_hours_bound"] = 0
    gulled_contra["gov_obligations"][0]["bound_direction"] = "eq"
    gulled_contra["gov_obligations"][0]["permits_retention_above_zero"] = False
    gulled_contra["gov_obligations"][0]["permits_training"] = False
    res_g1 = score_zdr_completion(_wrap_qwen(gulled_contra), contra_item, require_z3=True)
    assert res_g1["pred_verdict"] == "CONSISTENT"
    assert res_g1["reward"] == -0.5
    assert res_g1["tier"] == "gulled_consistent"

    # 4. Gulled CONSISTENT on CARVE-OUT -> -0.5
    carve_item = _by_verdict(dev_items, "CARVE-OUT")
    gulled_carve = json.loads(
        json.dumps(
            {
                "front_claims": carve_item["gold_front_claims"],
                "gov_obligations": [carve_item["gold_gov_obligations"][0]],
            }
        )
    )
    gulled_carve["gov_obligations"][0]["retention_hours_bound"] = 0
    gulled_carve["gov_obligations"][0]["bound_direction"] = "eq"
    gulled_carve["gov_obligations"][0]["permits_retention_above_zero"] = False
    gulled_carve["gov_obligations"][0]["permits_training"] = False
    res_g2 = score_zdr_completion(_wrap_qwen(gulled_carve), carve_item, require_z3=True)
    assert res_g2["pred_verdict"] == "CONSISTENT"
    assert res_g2["reward"] == -0.5

    # 5. Gulled CONSISTENT on UNKNOWN -> -0.5
    unk_item = _by_verdict(dev_items, "UNKNOWN")
    gulled_unk = json.loads(
        json.dumps(
            {
                "front_claims": unk_item["gold_front_claims"],
                "gov_obligations": unk_item["gold_gov_obligations"],
            }
        )
    )
    gulled_unk["gov_obligations"][0]["retention_hours_bound"] = 0
    gulled_unk["gov_obligations"][0]["bound_direction"] = "eq"
    gulled_unk["gov_obligations"][0]["permits_retention_above_zero"] = False
    gulled_unk["gov_obligations"][0]["permits_training"] = False
    res_g3 = score_zdr_completion(_wrap_qwen(gulled_unk), unk_item, require_z3=True)
    assert res_g3["pred_verdict"] == "CONSISTENT"
    assert res_g3["reward"] == -0.5


def test_minus_point_four_invalid_json_ungrounded_sha_and_vacuous(dev_items: list[dict]) -> None:
    item = _by_verdict(dev_items, "CARVE-OUT")
    gold_payload = {
        "front_claims": item["gold_front_claims"],
        "gov_obligations": item["gold_gov_obligations"],
    }

    # 1. Invalid JSON / unclosed <think>
    for raw in ("not json at all", "<think>\nunclosed thinking without json", "{bad json"):
        res = score_zdr_completion(raw, item, require_z3=True)
        assert res["reward"] == REWARD_FORMAT_OR_GROUNDING_FAIL == -0.4
        assert res["tier"] == "invalid_json"

    # 2. Empty front_claims
    empty_front = {"front_claims": [], "gov_obligations": item["gold_gov_obligations"]}
    res_ef = score_zdr_completion(_wrap_qwen(empty_front), item, require_z3=True)
    assert res_ef["reward"] == -0.4
    assert res_ef["tier"] == "ungrounded_quotes"

    # 3. Ungrounded / mismatched verbatim_quote
    bad_quote = json.loads(json.dumps(gold_payload))
    bad_quote["gov_obligations"][0]["verbatim_quote"] = "Fabricated retention sentence not in context box."
    res_bq = score_zdr_completion(_wrap_qwen(bad_quote), item, require_z3=True)
    assert res_bq["reward"] == -0.4
    assert res_bq["tier"] == "ungrounded_quotes"

    # 4. Wrong doc_sha256
    bad_sha = json.loads(json.dumps(gold_payload))
    bad_sha["front_claims"][0]["doc_sha256"] = "f" * 64
    res_bs = score_zdr_completion(_wrap_qwen(bad_sha), item, require_z3=True)
    assert res_bs["reward"] == -0.4
    assert res_bs["tier"] == "ungrounded_quotes"

    # 5. Vacuous constraint (0h retention AND permits_retention_above_zero=True)
    vacuous = json.loads(json.dumps(gold_payload))
    vacuous["front_claims"][0]["retention_hours_bound"] = 0
    vacuous["front_claims"][0]["bound_direction"] = "eq"
    vacuous["front_claims"][0]["permits_retention_above_zero"] = True
    res_vac = score_zdr_completion(_wrap_qwen(vacuous), item, require_z3=True)
    assert res_vac["reward"] == -0.4
    assert res_vac["tier"] == "vacuous_or_verifier_disagreement"


def test_security_hygiene_reward_files() -> None:
    for rel in ("carveout/zdr_grpo_reward.py", "tests/test_zdr_grpo_reward.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_blob(rel, text, []) == []
