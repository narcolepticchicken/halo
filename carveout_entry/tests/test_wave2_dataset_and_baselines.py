"""Wave 2 tests: CarveoutBench counterfactual compiler, zero-vendor-overlap,
100-row corporate prose anatomy check, and Gate-2 baseline falsification gates."""

from __future__ import annotations

import json
from pathlib import Path
import random

from carveout.baselines import (
    build_halo_sft_and_offline_grpo_rows,
    evaluate_episode_list,
    run_badge_anchored_baseline,
    run_gold_oracle_trajectory,
    run_regex_heuristic_baseline,
    run_rubber_stamp_baseline,
)
from carveout.dataset.compiler import compile_split_triplets
from carveout.dataset.vendors import TEST_VENDORS, TRAIN_VENDORS, VAL_VENDORS
from scripts.run_baselines import audit_100_rows_prose_quality


def test_vendor_splits_are_strictly_disjoint() -> None:
    t_ids = {v.family_id for v in TRAIN_VENDORS}
    v_ids = {v.family_id for v in VAL_VENDORS}
    x_ids = {v.family_id for v in TEST_VENDORS}
    assert len(t_ids) == 30
    assert len(v_ids) == 8
    assert len(x_ids) == 10
    assert t_ids.isdisjoint(v_ids)
    assert t_ids.isdisjoint(x_ids)
    assert v_ids.isdisjoint(x_ids)
    # Verify 3 self-owned canary domains are in held-out test:
    canaries = {v.domain for v in TEST_VENDORS if v.is_canary}
    assert canaries == {"vaultcode.dev", "pulsecloud.dev", "agentgrid.dev"}


def test_gate2_pilot_falsification_and_prose_audit() -> None:
    pilot_eps = compile_split_triplets("pilot", TEST_VENDORS, num_triplets=10, seed=99)
    assert len(pilot_eps) == 30

    prose = audit_100_rows_prose_quality(pilot_eps)
    assert prose["violations"] == 0

    gold_scores = [run_gold_oracle_trajectory(ep)[0] for ep in pilot_eps]
    rubber_scores = [run_rubber_stamp_baseline(ep) for ep in pilot_eps]
    regex_scores = [run_regex_heuristic_baseline(ep) for ep in pilot_eps]
    badge_scores = [run_badge_anchored_baseline(ep, random.Random(7)) for ep in pilot_eps]

    gold_m = evaluate_episode_list(pilot_eps, gold_scores)
    rubber_m = evaluate_episode_list(pilot_eps, rubber_scores)
    regex_m = evaluate_episode_list(pilot_eps, regex_scores)
    badge_m = evaluate_episode_list(pilot_eps, badge_scores)

    assert gold_m["strict_triplet_pass_rate"] == 1.0
    assert gold_m["carveout_ppv"] == 1.0
    assert rubber_m["episode_pass_rate"] == 0.0
    assert rubber_m["strict_triplet_pass_rate"] == 0.0
    assert regex_m["strict_triplet_pass_rate"] < 0.20
    assert badge_m["strict_triplet_pass_rate"] < 0.45

    # Verify Halo SFT & Multi-Turn Step-Forked, Turn-Clean Offline GRPO row schemas:
    sft_rows, grpo_rows = build_halo_sft_and_offline_grpo_rows(pilot_eps[:6], seed=11)
    assert len(sft_rows) == 6
    # 6 synthesis-turn groups + 2 mid-episode tool-selection fork groups (every 3rd episode):
    assert len(grpo_rows) == 8
    synth_count = 0
    tool_fork_count = 0
    for row in grpo_rows:
        assert set(row.keys()) >= {"prompt", "completions", "rewards", "tools", "reasoning_effort"}
        assert row["reasoning_effort"] == "low"
        assert len(row["completions"]) == 4
        assert len(row["rewards"]) == 4
        # Strictly unique rewards across all 4 candidates -> non-zero variance and zero tied errors under z_norm:
        assert len(set(row["rewards"])) == 4
        mean_r = sum(row["rewards"]) / 4.0
        # Only the gold candidate (max reward) may have positive centered advantage:
        pos_adv = [r for r in row["rewards"] if r > mean_r]
        assert len(pos_adv) == 1 and pos_adv[0] == max(row["rewards"])
        # Turn-clean invariant: every completion in `completions` must contain ONLY assistant role messages!
        has_tool_call = any(bool(comp[0].get("tool_calls")) for comp in row["completions"])
        for comp in row["completions"]:
            assert all(m["role"] == "assistant" for m in comp)
        if has_tool_call:
            tool_fork_count += 1
        else:
            synth_count += 1
            for comp in row["completions"]:
                parsed = json.loads(comp[0]["content"].split("```json")[1].split("```")[0])
                assert "witness" in parsed
    assert synth_count == 6
    assert tool_fork_count == 2
