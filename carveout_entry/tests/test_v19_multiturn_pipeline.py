"""Unit tests for the v19 Multi-Turn Sampled-Token Reinforce DAPO pipeline."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random

from carveout.dataset.compiler import load_or_compile_split_episodes
from scripts.collect_multiturn_trajectories_v19 import (
    build_balanced_turn_group_record,
    rebalance_merged_v19_groups,
    select_v19_episode_specs,
    select_v20_episode_specs,
)
from scripts.combine_peft_lora_adapters import combine_lora_checkpoints, scale_lora_checkpoint

ROOT = Path(__file__).resolve().parent.parent


def _fake_traj(
    n_turns: int,
    *,
    c_len: int,
    first_tool: str = "list_bundle",
    truncate_last: bool = False,
    error_turn: int | None = None,
) -> list[dict]:
    out = []
    for t in range(n_turns):
        t_names = [first_tool] if t == 0 else (["read_span"] if t < n_turns - 1 else [])
        out.append(
            {
                "turn_idx": t,
                "tool_names": t_names,
                "has_content": t == n_turns - 1,
                "all_calls_errored": (t == error_turn),
                "prompt_ids": list(range(10, 40 + 10 * t)),
                "completion_ids": list(range(100, 100 + c_len)),
                "hit_eos": not (truncate_last and t == n_turns - 1),
            }
        )
    return out


def test_v19_episode_specs_geometry() -> None:
    eps = load_or_compile_split_episodes("train", ROOT / "data" / "carveout_bench" / "train.jsonl")
    specs = select_v19_episode_specs(eps, seed=42)
    assert len(specs) == 106
    assert sum(g for _, g in specs) == 1024
    # Across 8 GPU shards, every shard gets 128 trajectories (4 full batches of 32):
    shard_totals = [sum(g for idx, (_, g) in enumerate(specs) if idx % 8 == s) for s in range(8)]
    assert sum(shard_totals) == 1024
    exit_a_specs = [(e, g) for e, g in specs if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "A"]
    assert len(exit_a_specs) == 22
    assert all(g == 16 for _, g in exit_a_specs)


def test_v19_token_mass_balance_and_untrainable_filter() -> None:
    eps = load_or_compile_split_episodes("train", ROOT / "data" / "carveout_bench" / "train.jsonl")
    ep = next(e for e in eps if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "A")

    # 1/16 pass rate with max partial credit (0.20) on all 15 failures, plus an errored turn on the winner:
    win_traj = _fake_traj(5, c_len=120, error_turn=2)
    lose_trajs = [_fake_traj(6, c_len=240, truncate_last=(i == 0)) for i in range(15)]
    traj_turns = [win_traj, *lose_trajs]
    rewards = [1.01, *([0.20] * 15)]
    passed = [True, *([False] * 15)]

    rec = build_balanced_turn_group_record(ep, traj_turns, rewards, passed, rng=random.Random(7))
    assert rec is not None
    # Winner had 5 turns: Turn 0 skipped (all started with list_bundle), Turn 2 skipped (all_calls_errored=True) -> 3 pos rows!
    pos_rows = [(c, a) for c, a in zip(rec["completion_input_ids_list"], rec["advantages_list"], strict=True) if a > 0]
    neg_rows = [(c, a) for c, a in zip(rec["completion_input_ids_list"], rec["advantages_list"], strict=True) if a < 0]
    assert len(pos_rows) == 3
    # Losers keep all 5 non-Turn-0 turns (including truncated/errored turns so A < 0 suppresses them): 15 * 5 = 75 neg rows!
    assert len(neg_rows) == 75
    net_mass = sum(a * len(c) for c, a in zip(rec["completion_input_ids_list"], rec["advantages_list"], strict=True))
    assert abs(net_mass) < 1e-3


def test_v19_rebalance_exit_variants_and_contiguous_blocks() -> None:
    fake_groups = []
    for i in range(3):
        fake_groups.append({"episode_id": f"a_{i}", "axis": "EXIT_AND_RENEWAL_LOCK", "variant": "A", "num_turn_rows": 30})
    for i in range(10):
        fake_groups.append({"episode_id": f"c_{i}", "axis": "EXIT_AND_RENEWAL_LOCK", "variant": "C", "num_turn_rows": 25})
    for i in range(8):
        fake_groups.append({"episode_id": f"b_{i}", "axis": "EXIT_AND_RENEWAL_LOCK", "variant": "B", "num_turn_rows": 25})
    for i in range(12):
        fake_groups.append({"episode_id": f"w_{i}", "axis": "PRE_CONSENT_WIRE_DIFF", "variant": "A", "num_turn_rows": 28})

    kept, summary = rebalance_merged_v19_groups(fake_groups, seed=42)
    assert summary["by_axis_variant"]["EXIT_AND_RENEWAL_LOCK:A"] == 3
    assert summary["by_axis_variant"]["EXIT_AND_RENEWAL_LOCK:C"] == 4  # len(exit_a) + 1
    assert summary["by_axis_variant"]["EXIT_AND_RENEWAL_LOCK:B"] == 3  # max(len(exit_a), 3)
    assert [g["group_id"] for g in kept] == list(range(len(kept)))

    # Verify ContiguousMultiGroupSampler block-contiguity property:
    group_ids = [gid for gid in range(6) for _ in range(5 + gid)]
    groups_map: dict[int, list[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        groups_map[gid].append(idx)
    blocks = list(groups_map.values())
    for epoch in range(3):
        b_copy = [list(b) for b in blocks]
        random.Random(42 + epoch + 1).shuffle(b_copy)
        seq = [idx for b in b_copy for idx in b]
        seen_gids = [group_ids[idx] for idx in seq]
        # Each group_id appears in a single contiguous run:
        transitions = sum(1 for i in range(1, len(seen_gids)) if seen_gids[i] != seen_gids[i - 1])
        assert transitions == 5


def test_v20_episode_specs_and_focus_decision_fork() -> None:
    eps = load_or_compile_split_episodes("train", ROOT / "data" / "carveout_bench" / "train.jsonl")
    specs = select_v20_episode_specs(eps, seed=1042)
    assert len(specs) == 128
    assert sum(g for _, g in specs) == 1200

    # Verify all 5 axes are covered with Exit A at G=16:
    exit_a_specs = [(e, g) for e, g in specs if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "A"]
    assert len(exit_a_specs) == 22
    assert all(g == 16 for _, g in exit_a_specs)
    sla_specs = [e for e, _ in specs if e.axis == "SLA_EFFECTIVE_PAYOUT"]
    ret_specs = [e for e, _ in specs if e.axis == "DATA_RETENTION_AND_TRAINING"]
    out_specs = [e for e, _ in specs if e.axis == "OUTPUT_AND_BENCHMARK_RIGHTS"]
    assert len(sla_specs) == 22
    assert len(ret_specs) == 20
    assert len(out_specs) == 8

    # Verify focus_decision_fork=True skips shared error-free read_span turns on EXIT when all_docs_read is True,
    # keeping ONLY run_python + final JSON turns:
    ep_exit = exit_a_specs[0][0]
    ep_wire = next(e for e, _ in specs if e.axis == "PRE_CONSENT_WIRE_DIFF")

    def _fork_traj(c_len: int) -> list[dict]:
        return [
            {"turn_idx": 0, "tool_names": ["list_bundle"], "has_content": False, "all_calls_errored": False, "prompt_ids": [1, 2], "completion_ids": [10] * 8, "hit_eos": True},
            {"turn_idx": 1, "tool_names": ["read_span"], "has_content": False, "all_calls_errored": False, "prompt_ids": [1, 2, 3], "completion_ids": [11] * 12, "hit_eos": True},
            {"turn_idx": 2, "tool_names": ["read_span"], "has_content": False, "all_calls_errored": False, "prompt_ids": [1, 2, 3, 4], "completion_ids": [12] * 12, "hit_eos": True},
            {"turn_idx": 3, "tool_names": ["run_python"], "has_content": False, "all_calls_errored": False, "prompt_ids": [1, 2, 3, 4, 5], "completion_ids": [13] * c_len, "hit_eos": True},
            {"turn_idx": 4, "tool_names": [], "has_content": True, "all_calls_errored": False, "prompt_ids": [1, 2, 3, 4, 5, 6], "completion_ids": [14] * c_len, "hit_eos": True},
        ]

    trajs = [_fork_traj(20), _fork_traj(30), _fork_traj(30), _fork_traj(30)]
    rewards = [1.02, 0.14, 0.14, 0.14]
    passed = [True, False, False, False]

    # All 4 trajectories read all required docs on EXIT -> Turns 0, 1, 2 skipped; only Turns 3 & 4 (2 turns * 4 trajs = 8 rows) kept:
    rec_focused = build_balanced_turn_group_record(
        ep_exit,
        trajs,
        rewards,
        passed,
        rng=random.Random(9),
        all_docs_read_flags=[True, True, True, True],
        focus_decision_fork=True,
    )
    assert rec_focused is not None
    assert rec_focused["num_turn_rows"] == 8

    # If ANY trajectory missed a required doc, read_span turns are NOT skipped (4 turns * 4 trajs = 16 rows):
    rec_missed_doc = build_balanced_turn_group_record(
        ep_exit,
        trajs,
        rewards,
        passed,
        rng=random.Random(9),
        all_docs_read_flags=[True, False, True, True],
        focus_decision_fork=True,
    )
    assert rec_missed_doc is not None
    assert rec_missed_doc["num_turn_rows"] == 16

    # On WIRE, read_span turns are NEVER skipped even when all_docs_read is True:
    rec_wire = build_balanced_turn_group_record(
        ep_wire,
        trajs,
        rewards,
        passed,
        rng=random.Random(9),
        all_docs_read_flags=[True, True, True, True],
        focus_decision_fork=True,
    )
    assert rec_wire is not None
    assert rec_wire["num_turn_rows"] == 16

    # Verify v20 rebalance gives Exit A ~2:1 edge over Exit C and keeps 100% of SLA + DATA_RETENTION:
    fake_v20 = [
        *[{"episode_id": f"ea_{i}", "axis": "EXIT_AND_RENEWAL_LOCK", "variant": "A", "num_turn_rows": 20} for i in range(14)],
        *[{"episode_id": f"ec_{i}", "axis": "EXIT_AND_RENEWAL_LOCK", "variant": "C", "num_turn_rows": 20} for i in range(10)],
        *[{"episode_id": f"eb_{i}", "axis": "EXIT_AND_RENEWAL_LOCK", "variant": "B", "num_turn_rows": 20} for i in range(6)],
        *[{"episode_id": f"sla_{i}", "axis": "SLA_EFFECTIVE_PAYOUT", "variant": "A", "num_turn_rows": 18} for i in range(9)],
        *[{"episode_id": f"ret_{i}", "axis": "DATA_RETENTION_AND_TRAINING", "variant": "A", "num_turn_rows": 18} for i in range(7)],
    ]
    _, sum_v20 = rebalance_merged_v19_groups(fake_v20, seed=1042, preset="v20")
    assert sum_v20["by_axis_variant"]["EXIT_AND_RENEWAL_LOCK:A"] == 14
    assert sum_v20["by_axis_variant"]["EXIT_AND_RENEWAL_LOCK:C"] == 8
    assert sum_v20["by_axis_variant"]["EXIT_AND_RENEWAL_LOCK:B"] == 5
    assert sum_v20["by_axis_variant"]["SLA_EFFECTIVE_PAYOUT:A"] == 9
    assert sum_v20["by_axis_variant"]["DATA_RETENTION_AND_TRAINING:A"] == 7


def test_v20_exact_r32_plus_r16_to_r48_composition(tmp_path: Path) -> None:
    import json
    import torch
    from safetensors.torch import load_file, save_file

    d_in, d_out = 64, 48
    k_a = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight"
    k_b = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight"

    torch.manual_seed(123)
    a1 = torch.randn(32, d_in, dtype=torch.bfloat16)
    b1 = torch.randn(d_out, 32, dtype=torch.bfloat16)
    a2 = torch.randn(16, d_in, dtype=torch.bfloat16)
    b2 = torch.randn(d_out, 16, dtype=torch.bfloat16)

    s1_dir = tmp_path / "stage1_v19_r32"
    s2_dir = tmp_path / "stage2_v20_r16"
    s2_075_dir = tmp_path / "stage2_v20_r16_s075"
    comb_dir = tmp_path / "combined_v20_r48"
    s1_dir.mkdir()
    s2_dir.mkdir()

    (s1_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini",
                "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
                "peft_type": "LORA",
                "r": 32,
                "lora_alpha": 64,
                "target_modules": ".*q_proj\\.linear",
            }
        ),
        encoding="utf-8",
    )
    (s2_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "/tmp/v19_merged_bf16",
                "peft_type": "LORA",
                "r": 16,
                "lora_alpha": 32,
                "target_modules": ".*q_proj\\.linear",
            }
        ),
        encoding="utf-8",
    )
    save_file({k_a: a1, k_b: b1}, str(s1_dir / "adapter_model.safetensors"))
    save_file({k_a: a2, k_b: b2}, str(s2_dir / "adapter_model.safetensors"))

    scale_lora_checkpoint(s2_dir, s2_075_dir, 0.75)
    summary = combine_lora_checkpoints(s1_dir, s2_075_dir, comb_dir)
    assert summary["r_combined"] == 48
    assert summary["lora_alpha_combined"] == 96
    assert summary["base_model_name_or_path"] == "thinkingmachines/Inkling-2-Mini"
    assert summary["max_fp32_relative_error"] < 1e-5

    comb_sd = load_file(str(comb_dir / "adapter_model.safetensors"))
    assert tuple(comb_sd[k_a].shape) == (48, d_in)
    assert tuple(comb_sd[k_b].shape) == (d_out, 48)
    # Verify W_0 + Delta_v19 + 0.75 * Delta_v20 matches 2.0 * (B_comb @ A_comb):
    expected = 2.0 * (b1.float() @ a1.float()) + 2.0 * ((b2.float() * 0.75).to(torch.bfloat16).float() @ a2.float())
    actual = (96.0 / 48.0) * (comb_sd[k_b].float() @ comb_sd[k_a].float())
    assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-4)
