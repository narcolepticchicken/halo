#!/usr/bin/env python3
"""Compile CarveoutBench, verify Gate-2 baselines, audit 100 random rows for prose
integrity, and export Halo 1.3.0 SFT + State-Forked Offline-GRPO training JSONL."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import (  # noqa: E402
    build_halo_sft_and_offline_grpo_rows,
    evaluate_episode_list,
    run_badge_anchored_baseline,
    run_gold_oracle_trajectory,
    run_regex_heuristic_baseline,
    run_rubber_stamp_baseline,
)
from carveout.dataset.compiler import compile_carveout_bench, load_episodes_jsonl  # noqa: E402


_ROMAN_ARTICLES = [
    "## Article I ",
    "## Article II ",
    "## Article III ",
    "## Article IV ",
    "## Article V ",
    "## Article VI ",
    "## Article VII ",
    "## Article VIII ",
    "## Article IX ",
    "## Article X ",
]


def audit_100_rows_prose_quality(episodes: list) -> dict[str, object]:
    """Verify consecutive Articles I-X, zero leftover span markers, and zero Mad-Libs tails."""
    rng = random.Random(20261202)
    sample = rng.sample(episodes, k=min(100, len(episodes)))
    checked_docs = 0
    for ep in sample:
        for name, content in ep.bundle.items():
            checked_docs += 1
            if "<<<SPAN_" in content:
                raise AssertionError(f"Unstripped span marker in {ep.episode_id}:{name}")
            if re.search(r"\b(\w+)\s+\1\b", content, flags=re.IGNORECASE):
                # Allow legitimate phrases like "had had" if any, check specific broken duplicates
                dup = re.search(r"\b(means|the|and|section|article)\s+\1\b", content, flags=re.IGNORECASE)
                if dup:
                    raise AssertionError(f"Duplicate word seam {dup.group(0)!r} in {ep.episode_id}:{name}")
            if "# MASTER SUBSCRIPTION AGREEMENT" in content:
                last_pos = -1
                for marker in _ROMAN_ARTICLES:
                    pos = content.find(marker)
                    if pos == -1 or pos <= last_pos:
                        raise AssertionError(
                            f"Non-consecutive or missing {marker!r} in {ep.episode_id}:{name}"
                        )
                    last_pos = pos
    return {"episodes_audited": len(sample), "documents_audited": checked_docs, "violations": 0}


def _write_jsonl(rows: list[dict], path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return round(path.stat().st_size / (1024 * 1024), 3)


def main() -> int:
    bench_dir = ROOT / "data" / "carveout_bench"
    manifest = compile_carveout_bench(bench_dir)

    train_eps = load_episodes_jsonl(bench_dir / "train.jsonl")
    val_eps = load_episodes_jsonl(bench_dir / "val.jsonl")
    test_eps = load_episodes_jsonl(bench_dir / "test.jsonl")

    prose_audit = audit_100_rows_prose_quality([*train_eps, *val_eps, *test_eps])

    # Run all 4 baselines on Validation (60 episodes = 20 triplets) AND Held-Out Test (90 episodes = 30 triplets):
    report: dict[str, object] = {
        "manifest": manifest,
        "prose_100_row_audit": prose_audit,
        "splits": {},
    }

    for split_name, eps in [("val_20_triplets", val_eps), ("held_out_test_30_triplets", test_eps)]:
        gold_scores = [run_gold_oracle_trajectory(ep)[0] for ep in eps]
        rubber_scores = [run_rubber_stamp_baseline(ep) for ep in eps]
        rng = random.Random(2026)
        badge_scores = [run_badge_anchored_baseline(ep, rng) for ep in eps]
        regex_scores = [run_regex_heuristic_baseline(ep) for ep in eps]

        split_metrics = {
            "gold_oracle_agent": evaluate_episode_list(eps, gold_scores),
            "always_aligned_rubber_stamper": evaluate_episode_list(eps, rubber_scores),
            "badge_anchored_untrained_proxy": evaluate_episode_list(eps, badge_scores),
            "regex_keyword_heuristic": evaluate_episode_list(eps, regex_scores),
        }
        report["splits"][split_name] = split_metrics

        # Gate-2 Falsification Assertions:
        assert split_metrics["gold_oracle_agent"]["strict_triplet_pass_rate"] == 1.0, (
            f"Gold oracle agent < 100% on {split_name}: {split_metrics['gold_oracle_agent']}"
        )
        assert split_metrics["always_aligned_rubber_stamper"]["strict_triplet_pass_rate"] == 0.0
        assert split_metrics["always_aligned_rubber_stamper"]["episode_pass_rate"] == 0.0
        assert split_metrics["regex_keyword_heuristic"]["strict_triplet_pass_rate"] < 0.20, (
            f"Regex heuristic exceeded 20% strict triplet ceiling on {split_name}: "
            f"{split_metrics['regex_keyword_heuristic']}"
        )

    # Export Halo 1.3.0 SFT & Turn-Clean Offline GRPO datasets:
    train_sft, train_grpo = build_halo_sft_and_offline_grpo_rows(train_eps, seed=101)
    val_sft, val_grpo = build_halo_sft_and_offline_grpo_rows(val_eps, seed=202)

    sft_dir = ROOT / "data" / "halo_sft"
    grpo_dir = ROOT / "data" / "halo_offline_grpo"
    export_sizes_mb = {
        "train_sft_mb": _write_jsonl(train_sft, sft_dir / "train_sft_verified.jsonl"),
        "val_sft_mb": _write_jsonl(val_sft, sft_dir / "val_sft_verified.jsonl"),
        "train_offline_grpo_mb": _write_jsonl(train_grpo, grpo_dir / "train_offline_grpo.jsonl"),
        "val_offline_grpo_mb": _write_jsonl(val_grpo, grpo_dir / "val_offline_grpo.jsonl"),
    }
    for key, mb in export_sizes_mb.items():
        assert mb < 9.5, f"File {key} ({mb} MB) exceeds Halo <=10MB repository file limit!"

    report["halo_training_exports"] = {
        "train_sft_rows": len(train_sft),
        "val_sft_rows": len(val_sft),
        "train_offline_grpo_groups": len(train_grpo),
        "val_offline_grpo_groups": len(val_grpo),
        "sizes_mb": export_sizes_mb,
    }

    out_report = ROOT / "artifacts" / "gate2_baseline_report.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report["splits"], indent=2))
    print("Halo exports:", json.dumps(report["halo_training_exports"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
