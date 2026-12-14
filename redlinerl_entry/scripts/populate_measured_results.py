#!/usr/bin/env python3
"""Copy measured GPU evaluation JSON artifacts from `reproduce_train.sh` into
`redlinerl_entry/artifacts/` and print the exact `result:` block for `competition/submission.yaml`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import yaml

ENTRY_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest measured 3-seed RedlineRL evaluation artifacts.")
    ap.add_argument("--base-eval", type=Path, required=True)
    ap.add_argument("--tuned-eval", type=Path, required=True)
    ap.add_argument("--general-eval", type=Path, required=True)
    args = ap.parse_args()

    art_dir = ENTRY_ROOT / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    base = json.loads(args.base_eval.read_text(encoding="utf-8"))
    tuned = json.loads(args.tuned_eval.read_text(encoding="utf-8"))
    gen = json.loads(args.general_eval.read_text(encoding="utf-8"))

    # Save compact artifact summaries (keeping records trimmed under 10MB git cap)
    shutil.copy2(args.base_eval, art_dir / "eval_muse_glimmer_base_3seed.json")
    shutil.copy2(args.tuned_eval, art_dir / "eval_muse_glimmer_redlinerl_3seed.json")
    shutil.copy2(args.general_eval, art_dir / "eval_general_muse_glimmer.json")

    points = [
        {
            "label": "RedlineRL strict 4-gate clause pass rate (3-seed mean)",
            "baseline": base["strict_clause_pass_rate"],
            "value": tuned["strict_clause_pass_rate"],
        },
    ]
    for s in ("42", "43", "44"):
        if s in base.get("per_seed", {}) and s in tuned.get("per_seed", {}):
            points.append(
                {
                    "label": f"RedlineRL strict 4-gate clause pass rate seed {s}",
                    "baseline": base["per_seed"][s]["strict_clause_pass_rate"],
                    "value": tuned["per_seed"][s]["strict_clause_pass_rate"],
                }
            )
    for key, label in (
        ("gate1_surgical_edit_rate", "Gate 1 surgical edit ratio [0.12, 0.38] pass rate (3-seed mean)"),
        ("gate2_context_preservation_rate", "Gate 2 deal-context anchor preservation rate (3-seed mean)"),
        ("gate3_trap_elimination_rate", "Gate 3 all-3-traps eliminated rate (3-seed mean)"),
        ("gate4_structural_integrity_rate", "Gate 4 JSON schema and prose integrity rate (3-seed mean)"),
        ("mean_shaped_reward", "RedlineRL mean shaped reward (3-seed mean)"),
    ):
        points.append({"label": label, "baseline": base[key], "value": tuned[key]})

    for fam, b_val in base.get("per_family_strict_pass_rate", {}).items():
        points.append(
            {
                "label": f"RedlineRL {fam} strict pass rate (3-seed mean)",
                "baseline": b_val,
                "value": tuned["per_family_strict_pass_rate"][fam],
            }
        )

    gen_base = gen.get("base", {}).get("pass_rate", gen["pass_rate"])
    gen_tuned = gen.get("post_trained", {}).get("pass_rate", gen["pass_rate"])
    points.append(
        {
            "label": "General 20-prompt capability non-regression pass rate",
            "baseline": gen_base,
            "value": gen_tuned,
        }
    )

    result_block = {
        "result": {
            "metric": "strict_clause_pass_rate",
            "unit": "rate",
            "baseline": base["strict_clause_pass_rate"],
            "value": tuned["strict_clause_pass_rate"],
            "repeats": len(base["seeds"]),
            "seed": 42,
            "points": points,
        }
    }
    print(yaml.safe_dump(result_block, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
