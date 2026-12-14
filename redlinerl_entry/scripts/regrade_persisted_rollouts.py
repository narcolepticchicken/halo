#!/usr/bin/env python3
"""Deterministic CPU re-grader for persisted `ft-mistral` (`Ministral-3-8B`) evaluation rollouts
under the hardened 4-gate `redlinerl/verifier.py`.

Re-grades:
  - `artifacts/eval_ministral3_base_3seed.json` (`270` Base test rollouts)
  - `artifacts/eval_ministral3_redlinerl_3seed.json` (`270` v4 test rollouts)
  - `artifacts/eval_ministral3_v3_test_3seed.json` (`270` v3 test rollouts)
  - `artifacts/eval_ministral3_base_val_3seed.json` (`120` Base val rollouts)
  - `artifacts/eval_ministral3_v3_val_3seed.json` (`120` v3 val rollouts)
  - `artifacts/eval_ministral3_v4_sft_val_3seed.json` (`120` v4 Stage-1 SFT-only val rollouts)
  - `artifacts/eval_ministral3_v4_val_3seed.json` (`120` v4 SFT+DAPO val rollouts)
and updates `artifacts/eval_ministral3_paired_stats.json`.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ENTRY_ROOT = Path(__file__).resolve().parent.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from redlinerl.benchmark_generator import generate_redlinerl_splits  # noqa: E402
from redlinerl.schemas import RedlineClauseItem  # noqa: E402
from redlinerl.verifier import verify_redline_prediction  # noqa: E402
from scripts.compute_paired_stats import compute_paired_stats  # noqa: E402
from scripts.eval_redlinerl import _aggregate_records  # noqa: E402


def regrade_artifact(
    path: Path,
    items: list[RedlineClauseItem],
    *,
    preserve_outer_fence_defect: bool,
) -> tuple[dict[str, Any], dict[str, int]]:
    by_id = {it.item_id: it for it in items}
    orig = json.loads(path.read_text(encoding="utf-8"))
    by_seed: dict[int, list[dict[str, Any]]] = {int(s): [] for s in orig["seeds"]}
    fail_counts: Counter[str] = Counter()

    for rec in orig["records"]:
        it = by_id[rec["item_id"]]
        if not rec["json_valid"]:
            raw_str = ""
        else:
            clean_json = json.dumps(
                {"redlined_clause": rec["redlined_clause"], "rationale": rec["rationale"]},
                ensure_ascii=True,
            )
            if preserve_outer_fence_defect and not rec["gate4_passed"]:
                raw_str = f"```json\n{clean_json}\n```"
            else:
                raw_str = clean_json

        verdict = verify_redline_prediction(it, raw_str)
        for fc in verdict.failure_codes:
            fail_counts[fc] += 1

        by_seed[int(rec["seed"])].append(
            {
                "seed": int(rec["seed"]),
                "item_id": it.item_id,
                "template_id": it.template_id,
                "family": it.family,
                "strict_pass": verdict.strict_pass,
                "shaped_reward": verdict.shaped_reward,
                "word_edit_ratio": verdict.word_edit_ratio,
                "json_valid": verdict.json_valid,
                "gate1_passed": verdict.gate1_surgical_edit.passed,
                "gate2_passed": verdict.gate2_context_preservation.passed,
                "gate3_passed": verdict.gate3_trap_elimination.passed,
                "gate4_passed": verdict.gate4_structural_integrity.passed,
                "failure_codes": verdict.failure_codes,
                "num_generated_tokens": rec.get("num_generated_tokens", 0),
                "redlined_clause": verdict.extracted_redline,
                "rationale": verdict.extracted_rationale,
            }
        )

    rep = _aggregate_records(
        by_seed,
        base_model=orig["base_model"],
        adapter_dir=orig.get("adapter_dir"),
        items=items,
        elapsed_seconds=orig.get("elapsed_seconds", 0.0),
    )
    rep["failure_mode_counts"] = dict(sorted(fail_counts.items()))
    path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep, dict(sorted(fail_counts.items()))


def main() -> int:
    splits = generate_redlinerl_splits()
    val_items = splits["val"]
    test_items = splits["test"]
    art = ENTRY_ROOT / "artifacts"

    base_test, _ = regrade_artifact(art / "eval_ministral3_base_3seed.json", test_items, preserve_outer_fence_defect=True)
    v4_test, _ = regrade_artifact(art / "eval_ministral3_redlinerl_3seed.json", test_items, preserve_outer_fence_defect=False)
    v3_test, _ = regrade_artifact(art / "eval_ministral3_v3_test_3seed.json", test_items, preserve_outer_fence_defect=False)
    base_val, _ = regrade_artifact(art / "eval_ministral3_base_val_3seed.json", val_items, preserve_outer_fence_defect=True)
    v3_val, _ = regrade_artifact(art / "eval_ministral3_v3_val_3seed.json", val_items, preserve_outer_fence_defect=False)
    v4_sft_val, _ = regrade_artifact(art / "eval_ministral3_v4_sft_val_3seed.json", val_items, preserve_outer_fence_defect=False)
    v4_val, _ = regrade_artifact(art / "eval_ministral3_v4_val_3seed.json", val_items, preserve_outer_fence_defect=False)

    paired = compute_paired_stats(art / "eval_ministral3_base_3seed.json", art / "eval_ministral3_redlinerl_3seed.json")
    paired["comparison_vs_v3_test"] = compute_paired_stats(
        art / "eval_ministral3_v3_test_3seed.json",
        art / "eval_ministral3_redlinerl_3seed.json",
    )
    paired["comparison_v4_dapo_vs_sft_only_val"] = compute_paired_stats(
        art / "eval_ministral3_v4_sft_val_3seed.json",
        art / "eval_ministral3_v4_val_3seed.json",
    )
    (art / "eval_ministral3_paired_stats.json").write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")

    summary = {
        "base_test_3seed": base_test["strict_clause_pass_rate"],
        "v3_test_3seed": v3_test["strict_clause_pass_rate"],
        "v4_test_3seed": v4_test["strict_clause_pass_rate"],
        "base_val_3seed": base_val["strict_clause_pass_rate"],
        "v3_val_3seed": v3_val["strict_clause_pass_rate"],
        "v4_sft_val_3seed": v4_sft_val["strict_clause_pass_rate"],
        "v4_val_3seed": v4_val["strict_clause_pass_rate"],
        "paired_v4_vs_base_p": paired["rollout_discordant_pairs"]["exact_mcnemar_p_two_sided"],
        "paired_v4_vs_v3_p": paired["comparison_vs_v3_test"]["rollout_discordant_pairs"]["exact_mcnemar_p_two_sided"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
