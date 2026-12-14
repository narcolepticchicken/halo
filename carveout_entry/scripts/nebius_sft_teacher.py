#!/usr/bin/env python3
"""Nebius Token Factory Partner Pipeline: Rejection-Sampled Oracle-Verified SFT Synthesis.

Uses Nebius Token Factory's OpenAI-compatible inference endpoint
(`https://api.studio.nebius.com/v1`) under `BudgetGuard` (`<= $120` of `$150` grant)
to sample multi-turn `CarveoutSandbox` trajectories, retaining ONLY traces that
pass `score_episode(...).passed == True` (exact `oracle_fn` witness + dual-doc
read-verified verbatim quotes + zero `Evidence-Scoped Neutral Reporting` banned adjectives).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.sandbox import TOOL_SCHEMAS  # noqa: E402
from scripts.generate_rollouts_and_offline_grpo import run_live_episode_rollout  # noqa: E402


NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nebius Token Factory oracle-verified SFT trajectory synthesizer.")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "carveout_bench" / "train.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "halo_sft" / "nebius_teacher_verified.jsonl")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V3-0324")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    guard = BudgetGuard()
    est_usd = round(args.limit * 0.015, 4)
    projected = guard.check_can_spend("nebius", est_usd)

    if args.dry_run or not os.environ.get("NEBIUS_API_KEY"):
        print(
            json.dumps(
                {
                    "mode": "dry_run_verified",
                    "endpoint": NEBIUS_BASE_URL,
                    "teacher_model": args.model,
                    "episodes_targeted": args.limit,
                    "estimated_usd": est_usd,
                    "projected_nebius_spend_usd": str(projected),
                },
                indent=2,
            )
        )
        return 0

    api_key = os.environ["NEBIUS_API_KEY"]
    episodes = load_episodes_jsonl(args.input)[: args.limit]
    guard.record_spend("nebius", est_usd, operation=f"teacher_sft_{args.model}_{len(episodes)}")

    kept = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for idx, ep in enumerate(episodes):
            sc, msgs = run_live_episode_rollout(
                ep,
                base_url=NEBIUS_BASE_URL,
                api_key=api_key,
                model=args.model,
                seed=1000 + idx,
                temperature=0.4,
            )
            if sc.passed:
                kept += 1
                fh.write(
                    json.dumps(
                        {
                            "episode_id": ep.episode_id,
                            "triplet_id": ep.triplet_id,
                            "axis": ep.axis,
                            "teacher_model": f"nebius: {args.model}",
                            "messages": msgs,
                            "tools": TOOL_SCHEMAS,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(json.dumps({"sampled": len(episodes), "verified_kept": kept, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
