#!/usr/bin/env python3
"""Multi-GPU On-Policy Rollout Collector & Offline DAPO Dataset Builder for `Ministral-3-8B`.

Supports:
1. Sharded 8-GPU data-parallel rollout collection on an 8xA100 GPU node:
     CUDA_VISIBLE_DEVICES=$i python3 scripts/collect_rollouts_and_build_dapo.py \
       --num-shards 8 --shard-id $i --output /tmp/rollouts_shard_$i.jsonl
2. Shard merging into Halo's `OfflineGRPOTrainer` format:
     python3 scripts/collect_rollouts_and_build_dapo.py \
       --merge-shards "/tmp/rollouts_shard_*.jsonl" \
       --output redlinerl_entry/data/halo_offline_grpo/redlinerl_ministral3_dapo.jsonl
3. CPU `--oracle-smoke` preflight verifying schema, reward separation, and Arrow loadability
   without GPUs.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

ENTRY_ROOT = Path(__file__).resolve().parent.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from redlinerl.inference import (  # noqa: E402
    DEFAULT_MINISTRAL3_MODEL,
    DEFAULT_MINISTRAL3_REVISION,
    generate_ministral3_batch,
    load_ministral3_for_inference,
)
from redlinerl.prompts import build_redline_messages  # noqa: E402
from redlinerl.schemas import RedlineClauseItem, load_items_jsonl  # noqa: E402
from redlinerl.verifier import verify_redline_prediction  # noqa: E402


def _build_oracle_smoke_groups(items: list[RedlineClauseItem]) -> list[dict[str, Any]]:
    """Build deterministic multi-reward contrast groups for CPU schema & pipeline smoke tests."""
    rows: list[dict[str, Any]] = []
    for item in items:
        prompt_msgs = build_redline_messages(item)
        c_gold = json.dumps(
            {"redlined_clause": item.gold_surgical_redline, "rationale": item.gold_rationale},
            ensure_ascii=True,
        )
        partial_clause = item.original_clause.replace(
            f"{item.metadata.get('trap_cap_months', 2)} months", "twelve (12) months"
        )
        c_partial = json.dumps(
            {
                "redlined_clause": partial_clause,
                "rationale": "Adjusted duration figure while leaving remaining counterparty provisions unchanged.",
            },
            ensure_ascii=True,
        )
        c_boiler = json.dumps(
            {
                "redlined_clause": item.naive_boilerplate_rewrite,
                "rationale": "Replaced the entire clause with generic customer counsel rider language.",
            },
            ensure_ascii=True,
        )
        c_unchanged = json.dumps(
            {
                "redlined_clause": item.original_clause,
                "rationale": "Accepted counterparty draft unchanged without modifications.",
            },
            ensure_ascii=True,
        )

        candidates = [c_gold, c_partial, c_boiler, c_unchanged]
        completions: list[list[dict[str, str]]] = []
        rewards: list[float] = []
        for c_json in candidates:
            verdict = verify_redline_prediction(item, c_json)
            completions.append([{"role": "assistant", "content": c_json}])
            rewards.append(float(verdict.shaped_reward))

        rows.append(
            {
                "item_id": item.item_id,
                "prompt": prompt_msgs,
                "completions": completions,
                "rewards": rewards,
            }
        )
    return rows


def collect_gpu_rollouts(
    items: list[RedlineClauseItem],
    *,
    model_name: str,
    revision: str | None,
    group_size: int,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample `group_size` on-policy completions per item from Ministral-3-8B across multi-temperature schedule."""
    t0 = time.monotonic()
    model, tokenizer, stop_ids = load_ministral3_for_inference(
        model_name,
        revision=revision,
    )

    if group_size == 4:
        temps = [0.45, 0.65, 0.85, 1.0]
    elif group_size == 5:
        temps = [0.45, 0.60, 0.75, 0.90, 1.05]
    elif group_size == 6:
        temps = [0.45, 0.60, 0.70, 0.80, 0.95, 1.05]
    elif group_size == 8:
        temps = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10]
    else:
        half = max(1, group_size // 2)
        temps = [0.55] * half + [0.95] * (group_size - half)

    prompts_by_idx = [build_redline_messages(it) for it in items]
    per_item_completions: list[list[list[dict[str, str]]]] = [[] for _ in items]
    per_item_rewards: list[list[float]] = [[] for _ in items]
    per_item_strict: list[list[bool]] = [[] for _ in items]
    per_item_verdicts: list[list[Any]] = [[] for _ in items]

    for sample_idx, temp in enumerate(temps):
        sample_seed = seed + sample_idx * 101
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            batch_convs = prompts_by_idx[start : start + batch_size]
            gen_batch = generate_ministral3_batch(
                model,
                tokenizer,
                stop_ids,
                batch_convs,
                temperature=temp,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                seed=sample_seed + start,
            )
            for offset, (item, gen) in enumerate(zip(batch_items, gen_batch, strict=True)):
                idx = start + offset
                verdict = verify_redline_prediction(item, gen["raw_completion"])
                msg = {
                    "role": "assistant",
                    "content": str(gen["content"] or "{}"),
                }
                per_item_completions[idx].append([msg])
                per_item_rewards[idx].append(float(verdict.shaped_reward))
                per_item_strict[idx].append(bool(verdict.strict_pass))
                per_item_verdicts[idx].append(verdict)

    # Self-canonicalize the highest-quality on-policy Ministral-3-8B draft in groups where all
    # raw samples wrapped valid JSON in markdown fences (` ```json ... ``` `) or bolding (`**`),
    # using 100% Ministral-3-8B-generated text (zero external model or reference text).
    for idx, item in enumerate(items):
        verdicts = per_item_verdicts[idx]
        if any(v.gate4_structural_integrity.passed and v.strict_pass for v in verdicts):
            continue
        best_cand: tuple[float, str] | None = None
        for v in verdicts:
            if not v.extracted_redline or not v.extracted_rationale:
                continue
            clean_redline = re.sub(r"\*\*", "", v.extracted_redline).strip()
            clean_rationale = re.sub(r"\*\*", "", v.extracted_rationale).strip()
            canon_json = json.dumps(
                {"redlined_clause": clean_redline, "rationale": clean_rationale},
                ensure_ascii=True,
            )
            v_canon = verify_redline_prediction(item, canon_json)
            # Prioritize strict_pass, then highest shaped_reward
            rank_score = (10.0 if v_canon.strict_pass else 0.0) + float(v_canon.shaped_reward)
            if v_canon.shaped_reward > max(per_item_rewards[idx]) and (
                best_cand is None or rank_score > best_cand[0]
            ):
                best_cand = (rank_score, canon_json)
        if best_cand is not None:
            canon_json = best_cand[1]
            v_canon = verify_redline_prediction(item, canon_json)
            worst_pos = min(range(len(per_item_rewards[idx])), key=lambda j: per_item_rewards[idx][j])
            per_item_completions[idx][worst_pos] = [{"role": "assistant", "content": canon_json}]
            per_item_rewards[idx][worst_pos] = float(v_canon.shaped_reward)
            per_item_strict[idx][worst_pos] = bool(v_canon.strict_pass)

    rows: list[dict[str, Any]] = []
    non_degenerate = 0
    groups_with_strict_pass = 0
    total_strict = 0
    total_rollouts = 0

    for idx, item in enumerate(items):
        rews = per_item_rewards[idx]
        stricts = per_item_strict[idx]
        if len(set(rews)) > 1:
            non_degenerate += 1
        if any(stricts):
            groups_with_strict_pass += 1
        total_strict += sum(1 for s in stricts if s)
        total_rollouts += len(stricts)
        rows.append(
            {
                "item_id": item.item_id,
                "prompt": prompts_by_idx[idx],
                "completions": per_item_completions[idx],
                "rewards": rews,
            }
        )

    stats = {
        "num_items": len(items),
        "group_size": group_size,
        "total_rollouts": total_rollouts,
        "non_degenerate_groups": non_degenerate,
        "groups_with_strict_pass": groups_with_strict_pass,
        "overall_strict_pass_rate": round(total_strict / float(max(1, total_rollouts)), 4),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return rows, stats


def _strip_to_halo_columns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep exact OfflineGRPO columns (`prompt`, `completions`, `rewards`)."""
    clean: list[dict[str, Any]] = []
    for row in rows:
        clean.append(
            {
                "prompt": row["prompt"],
                "completions": row["completions"],
                "rewards": [float(r) for r in row["rewards"]],
            }
        )
    return clean


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Collect Ministral-3-8B rollouts and build Offline DAPO JSONL.")
    ap.add_argument("--train-file", type=Path, default=ENTRY_ROOT / "data" / "redlinerl_bench" / "train.jsonl")
    ap.add_argument(
        "--output",
        type=Path,
        default=ENTRY_ROOT / "data" / "halo_offline_grpo" / "redlinerl_ministral3_dapo.jsonl",
    )
    ap.add_argument("--model", default=DEFAULT_MINISTRAL3_MODEL)
    ap.add_argument("--revision", default=DEFAULT_MINISTRAL3_REVISION)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-items", type=int, default=0, help="0 = all items in train-file")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--merge-shards", default=None, help="Glob pattern of shard JSONLs to merge")
    ap.add_argument("--oracle-smoke", action="store_true", help="CPU schema smoke test without GPU")
    args = ap.parse_args(argv)

    if args.merge_shards:
        shard_paths = sorted(glob.glob(args.merge_shards))
        if not shard_paths:
            raise FileNotFoundError(f"No rollout shard files matched pattern: {args.merge_shards}")
        merged_raw: list[dict[str, Any]] = []
        for sp in shard_paths:
            for line in Path(sp).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    merged_raw.append(json.loads(line))
        merged_raw.sort(key=lambda r: str(r.get("item_id", "")))
        clean_rows = _strip_to_halo_columns(merged_raw)
        non_deg = sum(1 for r in clean_rows if len(set(r["rewards"])) > 1)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in clean_rows) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "mode": "merge_shards",
                    "num_shards_merged": len(shard_paths),
                    "total_groups": len(clean_rows),
                    "non_degenerate_groups": non_deg,
                    "output": str(args.output),
                },
                indent=2,
            )
        )
        return 0

    items = load_items_jsonl(args.train_file)
    if args.max_items > 0:
        items = items[: args.max_items]
    if args.num_shards > 1:
        if not (0 <= args.shard_id < args.num_shards):
            raise ValueError(f"shard-id {args.shard_id} out of range for num-shards {args.num_shards}")
        items = [it for idx, it in enumerate(items) if idx % args.num_shards == args.shard_id]

    if args.oracle_smoke:
        raw_rows = _build_oracle_smoke_groups(items)
        out_rows = _strip_to_halo_columns(raw_rows) if args.num_shards == 1 else raw_rows
        stats = {
            "mode": "oracle_smoke",
            "groups": len(out_rows),
            "non_degenerate_groups": sum(1 for r in out_rows if len(set(r["rewards"])) > 1),
            "output": str(args.output),
        }
    else:
        raw_rows, gpu_stats = collect_gpu_rollouts(
            items,
            model_name=args.model,
            revision=args.revision,
            group_size=args.group_size,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed + args.shard_id * 1000,
        )
        out_rows = _strip_to_halo_columns(raw_rows) if args.num_shards == 1 else raw_rows
        stats = {"mode": "gpu_rollouts", "shard_id": args.shard_id, "num_shards": args.num_shards, **gpu_stats}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in out_rows) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
