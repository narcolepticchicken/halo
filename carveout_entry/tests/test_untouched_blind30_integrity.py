"""Offline CPU tests for the pre-frozen 30-episode untouched blind transfer split."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import evaluate_episode_list, run_gold_oracle_trajectory  # noqa: E402
import scripts.build_untouched_blind30_eval as blind30_mod  # noqa: E402
import scripts.ensure_hf_datasets as hydrate_mod  # noqa: E402


def test_untouched_blind30_zero_leakage_and_cpu_oracle() -> None:
    episodes = blind30_mod.build_untouched_blind30_episodes()
    assert len(episodes) == 30

    vendors = {ep.vendor_domain for ep in episodes}
    families = {ep.vendor_family for ep in episodes}
    assert len(vendors) == 10
    assert len(families) == 10

    scores = []
    for ep in episodes:
        sc, _, _ = run_gold_oracle_trajectory(ep)
        assert sc.passed, f"Gold oracle failed on {ep.episode_id}: {sc.reason}"
        scores.append(sc)
    summary = evaluate_episode_list(episodes, scores)
    assert summary["episode_pass_rate"] == 1.0
    assert summary["strict_triplet_pass_rate"] == 1.0
    assert summary["carveout_ppv"] == 1.0
    assert summary["false_clearance_rate_on_carveouts"] == 0.0


def test_blind30_leakage_audit_artifact_invariants() -> None:
    audit_path = ROOT / "artifacts" / "blind30_leakage_audit.json"
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    proto = audit["frozen_protocol_before_rollouts"]
    assert proto["frozen_before_rollouts"] is True
    assert proto["seeds"] == [42, 43, 44]
    assert proto["temperature"] == 0.6
    assert proto["max_turns"] == 8
    assert proto["max_new_tokens"] == 2048
    assert proto["force_final_turn_json"] is True

    anti = audit["metadata_anti_leakage_checks"]
    assert anti["filename_header_badge_url_verdict_leakage_rate"] == 0.0
    assert anti["zero_inline_schema_key_or_status_enum_hints"] is True

    ov = audit["zero_overlap_summary"]
    assert ov["passed"] is True
    assert ov["shared_vendor_count"] == 0
    assert ov["shared_live_demo_domain_count"] == 0
    assert ov["shared_family_count"] == 0
    assert ov["shared_bundle_count"] == 0
    assert ov["max_single_split_5gram_jaccard"] < 0.03
    assert ov["combined_all_prior_splits_5gram_jaccard"] < 0.03


def test_ensure_hf_datasets_includes_blind30_and_runs_offline(tmp_path: Path) -> None:
    assert "untouched_blind30_transfer/eval.jsonl" in hydrate_mod.REQUIRED_BY_PROFILE["eval"]
    assert "untouched_blind30_transfer/eval.jsonl" in hydrate_mod.REQUIRED_BY_PROFILE["all"]

    for rel in hydrate_mod.REQUIRED_BY_PROFILE["eval"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"ok": true}\n', encoding="utf-8")

    res = hydrate_mod.ensure_hf_datasets(tmp_path, profile="eval", quiet=True)
    assert res["hydrated_from_hub"] is False
    assert res["verified_files"] == len(hydrate_mod.REQUIRED_BY_PROFILE["eval"])


def test_reproduce_train_dry_run_clean_env(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TMPDIR": str(tmp_path),
    }
    for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "WHITECIRCLE_API_KEY"):
        env.pop(k, None)
    proc = subprocess.run(
        ["bash", str(ROOT / "scripts" / "reproduce_train.sh"), "--dry-run", "--out-dir", str(tmp_path / "train_dry")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"reproduce_train.sh --dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "[Preflight OK]" in proc.stdout


def test_blind30_measured_receipt_invariants() -> None:
    rec_p = ROOT / "artifacts" / "eval_v22_untouched_blind30_3seed.json"
    assert rec_p.is_file()
    assert rec_p.stat().st_size < 3 * 1024 * 1024
    rec = json.loads(rec_p.read_text(encoding="utf-8"))

    assert rec["protocol"]["frozen_before_rollouts"] is True
    assert rec["protocol"]["one_locked_shot"] is True
    assert rec["protocol"]["seeds"] == [42, 43, 44]
    assert rec["modal_gpu_telemetry"]["idle_gpus_remaining"] == 0
    assert rec["modal_gpu_telemetry"]["fits_two_hour_per_seed_budget"] is True
    assert rec["base"]["total_rollouts"] == 90
    assert rec["v22"]["total_rollouts"] == 90
    assert rec["headline_comparison"]["base_carveout_ppv"] == 1.0
    assert rec["headline_comparison"]["v22_carveout_ppv"] == 1.0
    assert rec["headline_comparison"]["base_false_clearance_rate"] == 0.0
    assert rec["headline_comparison"]["v22_false_clearance_rate"] == 0.0

