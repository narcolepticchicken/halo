"""Deterministic Z3 + SHA-256 Quote-Grounding Reward Scorer for ZDR Policy-Box RL.

Scores model completions (e.g. ``Qwen/Qwen3-8B`` outputs with optional ``<think>...</think>``
blocks) against a ZDR Policy-Box item using strict provenance grounding and dual
Z3 (QF_LIA) + finite-state verification.

Reward Tiers:
- ``+1.0``: Valid JSON + 100% grounded quotes + non-vacuous SAT + dual checker
  agreement + exact Z3 verdict match (``CONSISTENT`` / ``CARVE-OUT`` /
  ``CONTRADICTION`` / ``UNKNOWN``).
- ``+0.25``: Valid JSON + 100% grounded quotes + wrong non-clean-twin verdict
  (e.g. predicted ``CARVE-OUT`` instead of ``CONTRADICTION``, or ``UNKNOWN``
  instead of ``CARVE-OUT``, without predicting ``CONSISTENT``).
- ``-0.5``: False alarm (``!= CONSISTENT``) on a ``CONSISTENT`` clean twin, OR
  gulled into predicting ``CONSISTENT`` when gold is non-clean-twin
  (``CONTRADICTION`` / ``CARVE-OUT`` / ``UNKNOWN``).
- ``-0.4``: Invalid JSON, ungrounded/mismatched ``verbatim_quote``, wrong
  ``doc_sha256``, out-of-bounds line span, empty ``front_claims``, vacuous
  constraints, or checker/Z3 failure.
"""

from __future__ import annotations

from typing import Any

from carveout.policy_verifier import HAS_Z3, verify_policy_bundle
from scripts.eval_fast_zdr_shootout import (
    extract_final_channel_text,
    extract_policy_json,
    ground_and_build_obligations,
)

REWARD_EXACT_MATCH: float = 1.0
REWARD_PARTIAL_NON_CLEAN: float = 0.25
REWARD_FORMAT_OR_GROUNDING_FAIL: float = -0.4
REWARD_CLEAN_TWIN_OR_GULLED_FAIL: float = -0.5


def score_zdr_completion(
    raw_output: str,
    item: dict[str, Any],
    *,
    model_id: str = "Qwen/Qwen3-8B",
    require_z3: bool = HAS_Z3,
) -> dict[str, Any]:
    """Score a single completion against a ZDR Policy-Box item.

    Returns a breakdown dict containing ``reward`` (float), ``tier`` (str),
    ``pred_verdict``, ``gold_verdict``, grounding flags, and diagnostic errors.
    """
    gold_verdict = str(item["gold_verdict"])
    final_text = extract_final_channel_text(raw_output, model_id=model_id)
    parsed = extract_policy_json(final_text)

    if parsed is None:
        return {
            "reward": REWARD_FORMAT_OR_GROUNDING_FAIL,
            "tier": "invalid_json",
            "pred_verdict": "UNKNOWN",
            "gold_verdict": gold_verdict,
            "valid_json": False,
            "quotes_grounded": False,
            "checker_agreement": False,
            "z3_verified": False,
            "vacuous_obligations": [],
            "errors": ["Failed to extract valid JSON object with front_claims and gov_obligations"],
        }

    quotes_grounded, front_obs, gov_obs, ground_errors = ground_and_build_obligations(parsed, item)
    if not quotes_grounded:
        return {
            "reward": REWARD_FORMAT_OR_GROUNDING_FAIL,
            "tier": "ungrounded_quotes",
            "pred_verdict": "UNKNOWN",
            "gold_verdict": gold_verdict,
            "valid_json": True,
            "quotes_grounded": False,
            "checker_agreement": False,
            "z3_verified": False,
            "vacuous_obligations": [],
            "errors": ground_errors,
        }

    bundle = verify_policy_bundle(front_obs, gov_obs, require_z3=require_z3)
    pred_verdict = str(bundle["verdict"])
    vacuous = list(bundle.get("vacuous_obligations") or [])
    z3_verified = (
        bundle.get("checker_agreement") is not None
        and bundle.get("z3_verdict") != "SKIPPED_NO_Z3"
    )
    checker_agreement = (
        bool(bundle.get("checker_agreement"))
        if bundle.get("checker_agreement") is not None
        else False
    )

    if vacuous or (require_z3 and not z3_verified) or (bundle.get("checker_agreement") is False):
        return {
            "reward": REWARD_FORMAT_OR_GROUNDING_FAIL,
            "tier": "vacuous_or_verifier_disagreement",
            "pred_verdict": pred_verdict,
            "gold_verdict": gold_verdict,
            "valid_json": True,
            "quotes_grounded": True,
            "checker_agreement": checker_agreement,
            "z3_verified": z3_verified,
            "vacuous_obligations": vacuous,
            "errors": list(bundle.get("provenance_errors") or []) + vacuous,
        }

    if pred_verdict == gold_verdict:
        return {
            "reward": REWARD_EXACT_MATCH,
            "tier": "exact_z3_match",
            "pred_verdict": pred_verdict,
            "gold_verdict": gold_verdict,
            "valid_json": True,
            "quotes_grounded": True,
            "checker_agreement": checker_agreement,
            "z3_verified": z3_verified,
            "vacuous_obligations": [],
            "errors": list(bundle.get("provenance_errors") or []),
        }

    # Clean-twin false alarm OR gulled into predicting CONSISTENT on a non-clean-twin item
    if gold_verdict == "CONSISTENT" or pred_verdict == "CONSISTENT":
        tier = "clean_twin_false_alarm" if gold_verdict == "CONSISTENT" else "gulled_consistent"
        return {
            "reward": REWARD_CLEAN_TWIN_OR_GULLED_FAIL,
            "tier": tier,
            "pred_verdict": pred_verdict,
            "gold_verdict": gold_verdict,
            "valid_json": True,
            "quotes_grounded": True,
            "checker_agreement": checker_agreement,
            "z3_verified": z3_verified,
            "vacuous_obligations": [],
            "errors": [],
        }

    # Wrong non-clean-twin verdict (e.g. CARVE-OUT vs CONTRADICTION or UNKNOWN vs CARVE-OUT)
    return {
        "reward": REWARD_PARTIAL_NON_CLEAN,
        "tier": "wrong_non_clean_verdict",
        "pred_verdict": pred_verdict,
        "gold_verdict": gold_verdict,
        "valid_json": True,
        "quotes_grounded": True,
        "checker_agreement": checker_agreement,
        "z3_verified": z3_verified,
        "vacuous_obligations": [],
        "errors": [],
    }


def compute_zdr_reward(
    raw_output: str,
    item: dict[str, Any],
    *,
    model_id: str = "Qwen/Qwen3-8B",
    require_z3: bool = HAS_Z3,
) -> float:
    """Return the scalar GRPO reward for a single ZDR Policy-Box completion."""
    return float(
        score_zdr_completion(
            raw_output,
            item,
            model_id=model_id,
            require_z3=require_z3,
        )["reward"]
    )
