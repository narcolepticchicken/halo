#!/usr/bin/env python3
"""Evaluate live Baseten frontier models on the cleaned 30-episode CarveoutRealWeb v2
benchmark (`data/real_world_transfer/eval.jsonl`: 10 Firecrawl real-vendor counterfactual
triplets across 8 real companies + gold sandbox oracle check).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import evaluate_episode_list, run_gold_oracle_trajectory  # noqa: E402
from carveout.budget import BudgetGuard  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.live_auditor import _load_dotenv_if_present  # noqa: E402
from scripts.baseten_sandbox_eval import (  # noqa: E402
    BASETEN_DEFAULT_BASE_URL,
    BASETEN_FRONTIER_ROSTER,
    _eval_episodes_parallel,
)


def main() -> int:
    _load_dotenv_if_present()
    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Missing BASETEN_API_KEY")
    base_url = os.environ.get("BASETEN_BASE_URL", BASETEN_DEFAULT_BASE_URL).strip()

    eval_path = ROOT / "data" / "real_world_transfer" / "eval.jsonl"
    episodes = load_episodes_jsonl(eval_path)
    oracle_scores = [run_gold_oracle_trajectory(ep)[0] for ep in episodes]
    oracle_metrics = evaluate_episode_list(episodes, oracle_scores)

    guard = BudgetGuard()
    target_ids = {"meta-models/muse-spark-open", "openai/gpt-oss-120b"}
    roster = [m for m in BASETEN_FRONTIER_ROSTER if m["id"] in target_ids]

    results: list[dict[str, Any]] = []
    for entry in roster:
        est_usd = max(0.15, round(len(episodes) * (14000 * entry["prompt_usd_per_tok"] + 2200 * entry["comp_usd_per_tok"]), 2))
        guard.check_can_spend("baseten", str(est_usd))
        print(f"[realweb-v2] evaluating {entry['id']} on {len(episodes)} episodes (est ${est_usd:.2f})...", flush=True)
        metrics, _ = _eval_episodes_parallel(
            episodes,
            base_url=base_url,
            api_key=api_key,
            model=entry["id"],
            max_turns=8,
            max_tokens_per_turn=2560,
            temperature=0.2,
            seed=42,
            concurrency=10,
        )
        mean_toks = float(metrics.get("mean_total_tokens") or 10000.0)
        cost_per_ep = (0.85 * mean_toks * entry["prompt_usd_per_tok"]) + (0.15 * mean_toks * entry["comp_usd_per_tok"])
        actual_usd = max(0.05, round(cost_per_ep * len(episodes), 4))
        guard.record_spend(
            "baseten",
            str(actual_usd),
            operation=f"realweb_v2_30ep_{entry['id']}",
            metadata={"episodes": len(episodes), "mean_tokens": mean_toks},
        )
        row = {
            "id": entry["id"],
            "label": entry["label"],
            "episode_pass_rate": metrics["episode_pass_rate"],
            "strict_triplet_pass_rate": metrics["strict_triplet_pass_rate"],
            "carveout_recall": metrics["carveout_recall"],
            "carveout_ppv": metrics["carveout_ppv"],
            "clean_twin_pass_rate": metrics["clean_twin_pass_rate"],
            "mean_turns_used": metrics["mean_turns_used"],
            "mean_total_tokens": mean_toks,
            "cost_usd": actual_usd,
            "elapsed_seconds": metrics["elapsed_seconds"],
        }
        print(f"[realweb-v2 DONE] {row}", flush=True)
        results.append(row)

    out_path = ROOT / "artifacts" / "baseten_realweb_v2_30ep.json"
    out_payload = {
        "benchmark": "CarveoutRealWeb v2 (30 episodes = 10 Firecrawl real-vendor counterfactual triplets across 8 companies)",
        "num_episodes": len(episodes),
        "num_triplets": len(episodes) // 3,
        "gold_oracle_episode_pass_rate": oracle_metrics["episode_pass_rate"],
        "gold_oracle_strict_triplet_pass_rate": oracle_metrics["strict_triplet_pass_rate"],
        "models": results,
    }
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
