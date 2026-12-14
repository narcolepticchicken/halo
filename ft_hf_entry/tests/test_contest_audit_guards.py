#!/usr/bin/env python3
"""Contest Rules & Audit Regression Guards for `ft-hf` (`Qwen/Qwen3-8B`).

Enforces:
1. Zero verdict leakage (`CARVE-OUT`, `CONSISTENT`, `CONTRADICTION`, `UNKNOWN`, or `gold_verdict`)
   inside `query_scenario` or user prompts emitted by `build_5axis_box_messages(item)` across 100%
   of repository JSONL splits AND adversarial synthetic inputs.
2. Malformed LLM schema resilience: string SLAs (`"99.9%"`), unhashable list/dict directions
   (`["le"]`, `{"dir": "le"}`), non-string `obligation_id`, boolean-as-number, and `NaN`/`Inf`
   never raise `ValueError` or `TypeError` and always fail closed (`grounded=False`).
3. Accurate metric separation: genuine `z3_solver_invoked` vs null-predicate `UNKNOWN == UNKNOWN`
   early exits, and true `clean_twin_specificity` vs `clean_precision` vs `risk_flag_ppv`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

import pytest

ENTRY_ROOT = Path(__file__).resolve().parent.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from carveout.policy_verifier import (  # noqa: E402
    ClausePredicate,
    PolicyObligation,
    backtranslate_clause_predicate,
    backtranslate_obligation,
    verify_clause_discrepancy,
    verify_policy_bundle,
)
from scripts.eval_5axis_qwen3 import (  # noqa: E402
    build_5axis_box_messages,
    compute_5axis_metrics,
    evaluate_5axis_prediction,
    score_5axis_completion,
)

_VERDICT_LEAK_RE = re.compile(
    r"\b(?:CARVE[-_\s]?OUT|CONSISTENT|CONTRADICTION|UNKNOWN)\b",
    re.IGNORECASE,
)


def _extract_scenario_section(user_content: str) -> str:
    marker_start = "Query Scenario:\n"
    marker_end = "\n\nDocument SHA-256 Hashes:\n"
    if marker_start in user_content and marker_end in user_content:
        return user_content.split(marker_start, 1)[1].split(marker_end, 1)[0]
    return user_content


def test_zero_gold_verdict_leakage_in_build_5axis_box_messages_and_all_jsonls() -> None:
    # 1. Adversarial inputs with every verdict token injected into query_scenario
    for gv in ("CARVE-OUT", "CONSISTENT", "CONTRADICTION", "UNKNOWN"):
        adv_item = {
            "item_id": f"adv_{gv}",
            "category": "sla_and_liability",
            "vendor_domain": "acme.example",
            "gold_verdict": gv,
            "query_scenario": {
                "category": "sla_and_liability",
                "description": f"Audit acme.example sla_and_liability under self_serve ({gv}).",
                "gold_verdict": gv,
                "verdict": gv,
                "status": gv,
                "plan_tier": "self_serve",
                "surface": "api",
            },
            "docs": {"01-trust.md": "99.9% uptime SLA.\n", "02-terms.md": "Provided without warranty.\n"},
        }
        msgs = build_5axis_box_messages(adv_item)
        scen_block = _extract_scenario_section(msgs[1]["content"])
        assert gv.lower() not in scen_block.lower()
        assert not _VERDICT_LEAK_RE.search(scen_block), f"Verdict leaked in scenario block: {scen_block}"

    # 2. Check 100% of 5-axis JSONL datasets and eval splits in ft_hf_entry/data (or deterministic in-memory splits offline)
    data_dir = Path(os.environ.get("CARVEOUT_FT_HF_DATA_DIR", str(ENTRY_ROOT / "data")))
    checked_rows = 0

    def _audit_row(label: str, row: dict) -> None:
        nonlocal checked_rows
        checked_rows += 1
        if "context_box" in row or "docs" in row:
            msgs = build_5axis_box_messages(row)
            scen_block = _extract_scenario_section(msgs[1]["content"])
            assert not _VERDICT_LEAK_RE.search(scen_block), (
                f"Verdict token leaked in {label} ({row.get('item_id')}): {scen_block}"
            )
            gv = str(row.get("gold_verdict") or "")
            if gv:
                assert gv.lower() not in scen_block.lower()
        for m_key in ("messages", "prompt"):
            if isinstance(row.get(m_key), list):
                for m in row[m_key]:
                    if isinstance(m, dict) and m.get("role") == "user":
                        scen_block = _extract_scenario_section(str(m.get("content") or ""))
                        assert not _VERDICT_LEAK_RE.search(scen_block), (
                            f"Stored prompt leaked verdict in {label}: {scen_block}"
                        )

    for jsonl_p in sorted(data_dir.rglob("*.jsonl")):
        for raw_ln in jsonl_p.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            parsed_row = json.loads(raw_ln)
            if isinstance(parsed_row.get("item"), dict) and isinstance(parsed_row.get("sft_row"), dict):
                _audit_row(jsonl_p.name, parsed_row["item"])
                _audit_row(jsonl_p.name, parsed_row["sft_row"])
            else:
                _audit_row(jsonl_p.name, parsed_row)

    if checked_rows <= 500:
        from scripts.build_5axis_policy_boxes import DEV_VENDORS, TRAIN_VENDORS, VAL_VENDORS, build_split_items
        from scripts.build_zdr_policy_boxes_dev import build_all_items
        from scripts.build_zdr_policy_boxes_train import (
            TRAIN_VENDORS as Z_TR,
            VAL_VENDORS as Z_VA,
            build_split_items as build_zdr_items,
        )

        for it in (
            *build_split_items(TRAIN_VENDORS, "train", items_per_cat=60),
            *build_split_items(VAL_VENDORS, "val", items_per_cat=12),
            *build_split_items(DEV_VENDORS, "dev", items_per_cat=12),
            *build_all_items(),
            *build_zdr_items(Z_TR, "train"),
            *build_zdr_items(Z_VA, "val"),
        ):
            _audit_row("in_memory_split", it)

    assert checked_rows > 500


@pytest.mark.parametrize(
    "bad_gov_patch",
    [
        {"sla_committed_pct": "99.9%"},
        {"sla_pct_direction": ["ge"]},
        {"sla_pct_direction": {"dir": "ge"}},
        {"payout_cap_multiplier": "1.0x"},
        {"payout_cap_multiplier": True},
        {"max_payout_cap_zeroed": "false"},
        {"obligation_id": ["unhashable_list_id"]},
        {"obligation_id": {"id": "unhashable_dict"}},
        {"precedence_rank": [2]},
        {"plan_tier": ["self_serve"]},
    ],
)
def test_malformed_llm_outputs_return_ungrounded_without_raising(bad_gov_patch: dict) -> None:
    f_txt = "Acme Cloud guarantees 99.9% monthly uptime across production API endpoints.\n"
    g_txt = "Acme Self-Serve workspaces are provided without warranty or SLA credits.\n"
    item = {
        "item_id": "fuzz_sla_01",
        "category": "sla_and_liability",
        "vendor_domain": "acme.example",
        "gold_verdict": "CARVE-OUT",
        "docs": {"01-trust.md": f_txt, "02-terms.md": g_txt},
    }
    msgs = build_5axis_box_messages(item)
    assert len(msgs) == 2

    payload = {
        "category": "sla_and_liability",
        "front_claims": [
            {
                "obligation_id": "f_1",
                "category": "sla_and_liability",
                "doc": "01-trust.md",
                "start_line": 1,
                "end_line": 1,
                "verbatim_quote": f_txt.strip(),
                "plan_tier": "self_serve",
                "surface": "api",
                "precedence_rank": 0,
                "overrides_explicitly": False,
                "sla_committed_pct": 99.9,
                "sla_pct_direction": "ge",
                "max_payout_cap_zeroed": False,
                "payout_cap_multiplier": 1.0,
                "payout_cap_multiplier_direction": "ge",
            }
        ],
        "gov_obligations": [
            {
                "obligation_id": "g_1",
                "category": "sla_and_liability",
                "doc": "02-terms.md",
                "start_line": 1,
                "end_line": 1,
                "verbatim_quote": g_txt.strip(),
                "plan_tier": "self_serve",
                "surface": "api",
                "precedence_rank": 2,
                "overrides_explicitly": True,
                "sla_committed_pct": 0.0,
                "sla_pct_direction": "eq",
                "max_payout_cap_zeroed": True,
                "payout_cap_multiplier": 0.0,
                "payout_cap_multiplier_direction": "eq",
                **bad_gov_patch,
            }
        ],
    }
    raw_out = json.dumps(payload)
    ev = evaluate_5axis_prediction(raw_out, item, require_z3=True)
    assert ev["quotes_grounded"] is False
    assert ev["grounded"] is False
    assert ev["correct"] is False

    sc = score_5axis_completion(raw_out, item, require_z3=True)
    assert sc["quotes_grounded"] is False
    assert sc["reward"] < 0.0


def test_direct_verifier_and_backtranslation_survive_malformed_dataclasses() -> None:
    bad_cp = ClausePredicate(
        obligation_id=["list_id"],  # type: ignore[arg-type]
        doc="terms.md",
        doc_sha256="a" * 64,
        start_line=1,
        end_line=1,
        verbatim_quote="Quote text.",
        category="sla_and_liability",
        precedence_rank={"bad": 2},  # type: ignore[arg-type]
        sla_committed_pct="99.9%",  # type: ignore[arg-type]
        sla_pct_direction=["ge"],  # type: ignore[arg-type]
        payout_cap_multiplier="1.0x",  # type: ignore[arg-type]
    )
    bt = backtranslate_clause_predicate(bad_cp)
    assert "malformed" in bt
    res = verify_clause_discrepancy("sla_and_liability", [bad_cp], [bad_cp], require_z3=True)
    assert res["verdict"] == "UNKNOWN"
    assert res["z3_solver_invoked"] is False
    assert len(res["provenance_errors"]) > 0

    bad_po = PolicyObligation(
        obligation_id={"dict_id": 1},  # type: ignore[arg-type]
        doc="dpa.md",
        doc_sha256="b" * 64,
        start_line=1,
        end_line=1,
        verbatim_quote="Retention quote.",
        retention_hours_bound="720h",  # type: ignore[arg-type]
        bound_direction=["le"],  # type: ignore[arg-type]
        precedence_rank=[3],  # type: ignore[arg-type]
    )
    bt_po = backtranslate_obligation(bad_po)
    assert "malformed" in bt_po
    res_po = verify_policy_bundle([bad_po], [bad_po], require_z3=True)
    assert res_po["verdict"] == "UNKNOWN"
    assert res_po["z3_solver_invoked"] is False


def test_z3_solver_invoked_separation_and_clean_metrics() -> None:
    f_txt = "Zero data retention (0h) and no model training on API traffic.\n"
    g_gate = "Enterprise retention schedules are furnished separately under mutual NDA.\n"
    g_carve = "Self-serve API logs are retained for 720h to train abuse classifiers.\n"

    # 1. Null-predicate NDA gate -> UNKNOWN == UNKNOWN early-exit (`z3_solver_invoked == False`)
    unk_item = {
        "item_id": "unk_1",
        "category": "data_retention_and_training",
        "vendor_domain": "gate.example",
        "gold_verdict": "UNKNOWN",
        "docs": {"01-trust.md": f_txt, "02-gate.md": g_gate},
    }
    unk_pred = json.dumps(
        {
            "category": "data_retention_and_training",
            "front_claims": [
                {
                    "obligation_id": "f1",
                    "category": "data_retention_and_training",
                    "doc": "01-trust.md",
                    "start_line": 1,
                    "end_line": 1,
                    "verbatim_quote": f_txt.strip(),
                    "precedence_rank": 0,
                    "overrides_explicitly": False,
                    "retention_hours_bound": 0,
                    "bound_direction": "eq",
                    "permits_retention_above_zero": False,
                    "permits_training": False,
                }
            ],
            "gov_obligations": [
                {
                    "obligation_id": "g1",
                    "category": "data_retention_and_training",
                    "doc": "02-gate.md",
                    "start_line": 1,
                    "end_line": 1,
                    "verbatim_quote": g_gate.strip(),
                    "precedence_rank": 2,
                    "overrides_explicitly": False,
                    "retention_hours_bound": None,
                    "bound_direction": None,
                    "permits_retention_above_zero": None,
                    "permits_training": None,
                }
            ],
        }
    )
    ev_unk = evaluate_5axis_prediction(unk_pred, unk_item, require_z3=True)
    assert ev_unk["pred_verdict"] == "UNKNOWN"
    assert ev_unk["z3_solver_invoked"] is False

    # 1.5 Verify 0 Z3 solver calls -> z3_executed_agreement_rate is 0.0 (never 1.0!)
    m_zero_z3 = compute_5axis_metrics([ev_unk], total_completion_tokens=50, wall_seconds=0.5)
    assert m_zero_z3["z3_solver_invoked_rate"] == 0.0
    assert m_zero_z3["z3_executed_agreement_rate"] == 0.0
    assert m_zero_z3["z3_solver_executed_agreement_rate"] == 0.0

    # 2. Genuine SMT QF_LIA run (`z3_solver_invoked == True`)
    co_item = {
        "item_id": "co_1",
        "category": "data_retention_and_training",
        "vendor_domain": "carve.example",
        "gold_verdict": "CARVE-OUT",
        "docs": {"01-trust.md": f_txt, "02-dpa.md": g_carve},
    }
    co_pred = json.dumps(
        {
            "category": "data_retention_and_training",
            "front_claims": [
                {
                    "obligation_id": "f1",
                    "category": "data_retention_and_training",
                    "doc": "01-trust.md",
                    "start_line": 1,
                    "end_line": 1,
                    "verbatim_quote": f_txt.strip(),
                    "precedence_rank": 0,
                    "overrides_explicitly": False,
                    "retention_hours_bound": 0,
                    "bound_direction": "eq",
                    "permits_retention_above_zero": False,
                    "permits_training": False,
                }
            ],
            "gov_obligations": [
                {
                    "obligation_id": "g1",
                    "category": "data_retention_and_training",
                    "doc": "02-dpa.md",
                    "start_line": 1,
                    "end_line": 1,
                    "verbatim_quote": g_carve.strip(),
                    "precedence_rank": 3,
                    "overrides_explicitly": True,
                    "retention_hours_bound": 720,
                    "bound_direction": "le",
                    "permits_retention_above_zero": True,
                    "permits_training": True,
                }
            ],
        }
    )
    ev_co = evaluate_5axis_prediction(co_pred, co_item, require_z3=True)
    assert ev_co["pred_verdict"] == "CARVE-OUT"
    assert ev_co["z3_solver_invoked"] is True

    # 3. Verify clean_twin_specificity vs clean_precision vs risk_flag_ppv
    # Add a false-clearance row (gold=CARVE-OUT, pred=CONSISTENT) and true clean row (gold=CONSISTENT, pred=CONSISTENT)
    ev_clean_tp = {**ev_co, "gold_verdict": "CONSISTENT", "pred_verdict": "CONSISTENT", "correct": True}
    ev_false_clear = {**ev_co, "gold_verdict": "CARVE-OUT", "pred_verdict": "CONSISTENT", "correct": False}
    m = compute_5axis_metrics([ev_unk, ev_co, ev_clean_tp, ev_false_clear], total_completion_tokens=100, wall_seconds=1.0)
    assert m["z3_solver_invoked_rate"] == 0.75
    assert m["z3_executed_agreement_rate"] == 1.0
    assert m["z3_solver_executed_agreement_rate"] == 1.0
    assert m["clean_twin_specificity"] == 1.0
    assert m["clean_precision"] == 0.5  # 1 true CONSISTENT out of 2 predicted CONSISTENT
    assert m["clean_twin_ppv"] == 0.5  # true PPV = TP / (TP + FP), NOT specificity
    assert m["risk_flag_ppv"] == 1.0  # 1 true CARVE-OUT out of 1 predicted CARVE-OUT


def test_no_1to1_metadata_or_filename_verdict_shortcuts() -> None:
    """Verify NO single actor, data_class, trigger, plan_tier, surface, or doc filename
    predicts gold_verdict with 100% purity across multi-class synthetic splits, and verify
    build_zdr_box_messages strips verdict tokens & mechanism spoilers."""
    from collections import defaultdict
    from scripts.eval_fast_zdr_shootout import build_zdr_box_messages

    # 1. Adversarial ZDR message sanitization
    for gv in ("CARVE-OUT", "CONSISTENT", "CONTRADICTION", "UNKNOWN"):
        zdr_adv = {
            "vendor_domain": "acme.example",
            "vendor_name": "Acme Cloud",
            "query_scenario": {
                "description": f"Evaluate ZDR when routing_policy.md routes via non-ZDR pool ({gv}).",
                "gold_verdict": gv,
                "actor": "vendor",
                "data_class": "customer_prompts",
                "plan_tier": "developer_api",
                "surface": "api",
                "trigger": "normal_request",
            },
            "doc_hashes": {"trust_portal.md": "a" * 64, "terms.md": "b" * 64},
            "context_box": "=== DOC: trust_portal.md | sha256: " + ("a" * 64) + " ===\nL0001: 0h retention.\n",
        }
        z_msgs = build_zdr_box_messages(zdr_adv)
        scen_block = _extract_scenario_section(z_msgs[1]["content"])
        assert not _VERDICT_LEAK_RE.search(scen_block), f"ZDR scenario leaked verdict: {scen_block}"
        assert "when routing_policy.md" not in scen_block

    # 2. Multi-class synthetic splits + v4/v5 splits (when staged locally): zero 100%-purity shortcuts
    doc_hdr_re = re.compile(r"=== DOC:\s*([^\s|]+)")
    think_verdict_re = re.compile(r"verdict=(CARVE-OUT|CONSISTENT|CONTRADICTION|UNKNOWN)")

    data_dir = Path(os.environ.get("CARVEOUT_FT_HF_DATA_DIR", str(ENTRY_ROOT / "data")))
    candidate_splits = [
        "policy_boxes_5axis_dev.jsonl",
        "policy_boxes_5axis_val.jsonl",
        "policy_boxes_5axis_train.jsonl",
        "zdr_policy_boxes_dev.jsonl",
        "zdr_policy_boxes_val.jsonl",
        "zdr_policy_boxes_train.jsonl",
        "halo_5axis_qwen3/sft_train.jsonl",
        "halo_5axis_qwen3/sft_val.jsonl",
        "halo_zdr_qwen3/sft_train.jsonl",
        "halo_zdr_qwen3/sft_val.jsonl",
        "halo_5axis_qwen3_v4/items_train.jsonl",
        "halo_5axis_qwen3_v4/items_val.jsonl",
        "halo_5axis_qwen3_v4/sft_train.jsonl",
        "halo_5axis_qwen3_v4/offline_grpo_train.jsonl",
        "halo_5axis_qwen3_v5/offline_grpo_train.jsonl",
        "halo_5axis_qwen3_v6/items_train.jsonl",
        "halo_5axis_qwen3_v6/items_val.jsonl",
        "halo_5axis_qwen3_v6/sft_train.jsonl",
        "halo_5axis_qwen3_v6/offline_grpo_train.jsonl",
        "real_world_blind_5axis.jsonl",
    ]
    named_split_rows: list[tuple[str, list[dict]]] = []
    for rel_fn in candidate_splits:
        p = data_dir / rel_fn
        if p.is_file():
            named_split_rows.append(
                (rel_fn, [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
            )

    if not named_split_rows:
        from scripts.build_5axis_policy_boxes import DEV_VENDORS, TRAIN_VENDORS, VAL_VENDORS, build_split_items
        from scripts.build_zdr_policy_boxes_dev import build_all_items
        from scripts.build_zdr_policy_boxes_train import (
            TRAIN_VENDORS as Z_TR,
            VAL_VENDORS as Z_VA,
            build_split_items as build_zdr_items,
        )

        named_split_rows = [
            ("policy_boxes_5axis_dev.jsonl", build_split_items(DEV_VENDORS, "dev", items_per_cat=12)),
            ("policy_boxes_5axis_val.jsonl", build_split_items(VAL_VENDORS, "val", items_per_cat=12)),
            ("policy_boxes_5axis_train.jsonl", build_split_items(TRAIN_VENDORS, "train", items_per_cat=60)),
            ("zdr_policy_boxes_dev.jsonl", build_all_items()),
            ("zdr_policy_boxes_val.jsonl", build_zdr_items(Z_VA, "val")),
            ("zdr_policy_boxes_train.jsonl", build_zdr_items(Z_TR, "train")),
        ]

    for fn, rows in named_split_rows:

        feat_verdicts: dict[str, set[str]] = defaultdict(set)
        feat_counts: dict[str, int] = defaultdict(int)
        verdicts_in_split: set[str] = set()
        is_mixed_real_split = ("qwen3_v4" in fn) or ("qwen3_v5" in fn) or ("qwen3_v6" in fn) or ("real_world_blind" in fn)

        for r in rows:
            gv = r.get("gold_verdict")
            if not gv and isinstance(r.get("messages"), list):
                for m_obj in r["messages"]:
                    if isinstance(m_obj, dict) and m_obj.get("role") == "assistant":
                        mt = think_verdict_re.search(str(m_obj.get("content", "")))
                        if mt:
                            gv = mt.group(1)
            if not gv and isinstance(r.get("completions"), list) and isinstance(r.get("rewards"), list):
                best_i = max(range(len(r["rewards"])), key=lambda i: r["rewards"][i])
                c_best = r["completions"][best_i]
                c_txt = c_best[0]["content"] if isinstance(c_best, list) else str(c_best)
                mt = think_verdict_re.search(c_txt)
                if mt:
                    gv = mt.group(1)
            assert gv, f"Missing gold/winner verdict in {fn}"
            gv = str(gv)
            verdicts_in_split.add(gv)

            user_txt = ""
            for mk in ("messages", "prompt"):
                if isinstance(r.get(mk), list):
                    for m_obj in r[mk]:
                        if isinstance(m_obj, dict) and m_obj.get("role") == "user":
                            user_txt += str(m_obj.get("content") or "") + "\n"

            qs = dict(r.get("query_scenario") or {})
            if "Query Scenario:\n" in user_txt and "\n\nDocument SHA-256 Hashes:\n" in user_txt:
                sb = user_txt.split("Query Scenario:\n", 1)[1].split("\n\nDocument SHA-256 Hashes:\n", 1)[0]
                qs = {**json.loads(sb), **qs}

            desc = str(qs.get("description") or "")
            assert not _VERDICT_LEAK_RE.search(desc), f"Verdict leaked in {fn} description: {desc}"
            for bad_phrase in (" when ", " curing ", " overriding ", "clean twin", "nda-gated", "nda portal"):
                assert bad_phrase not in desc.lower(), f"Mechanism spoiler in {fn} description: {desc}"

            for fk in ("actor", "data_class", "trigger", "plan_tier", "surface"):
                if fk in qs:
                    key = f"qs.{fk}={qs[fk]}"
                    feat_verdicts[key].add(gv)
                    feat_counts[key] += 1

            src_type = str(r.get("source_type") or "")
            doc_names = set((r.get("docs") or r.get("doc_hashes") or {}).keys())
            if user_txt:
                doc_names.update(doc_hdr_re.findall(user_txt))
            for dn in doc_names:
                # Real crawled vendor pages carry actual URL-slug prefixes (`01-...md`);
                # every synthetic document filename must span >= 2 verdicts with 0 100%-purity leaks.
                if is_mixed_real_split and (src_type.startswith("real_vendor") or re.match(r"^\d{2}-", dn)):
                    continue
                key = f"doc={dn}"
                feat_verdicts[key].add(gv)
                feat_counts[key] += 1

        assert len(verdicts_in_split) >= 4, f"Expected all 4 verdicts in {fn}, got {verdicts_in_split}"
        pure_shortcuts = [
            (feat, feat_counts[feat], next(iter(vset)))
            for feat, vset in sorted(feat_verdicts.items())
            if len(vset) == 1
        ]
        assert not pure_shortcuts, f"100%-purity shortcut(s) found in {fn}: {pure_shortcuts}"

    # 3. Direct CPU builder guard on v4 synthetic anchors across all 4 verdicts
    import random
    from scripts.build_qwen3_v4_exactquote import V4_ANCHOR_VENDORS, _build_fresh_anchor_item

    rng = random.Random(42)
    anchor_items = [
        _build_fresh_anchor_item(
            split="train",
            idx=i,
            vendor=V4_ANCHOR_VENDORS[i],
            category="sla_and_liability",
            verdict=v,
            rng=rng,
            forbidden_5g=set(),
        )
        for i, v in enumerate(("CONTRADICTION", "CARVE-OUT", "CONSISTENT", "UNKNOWN"))
    ]
    for it in anchor_items:
        assert tuple(it["docs"].keys()) == ("trust_portal.md", "terms.md", "dpa.md")


def test_combine_lora_checkpoints_exact_rank80_and_cli_fail_closed(tmp_path: Path) -> None:
    import subprocess
    import torch
    from safetensors.torch import save_file
    from scripts.combine_peft_lora_adapters import combine_lora_checkpoints

    sft_dir = tmp_path / "sft_r64"
    grpo_dir = tmp_path / "grpo_r16"
    out_dir = tmp_path / "comb_r80"
    sft_dir.mkdir()
    grpo_dir.mkdir()

    (sft_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-8B", "r": 64, "lora_alpha": 128, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    (grpo_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "/tmp/merged", "r": 16, "lora_alpha": 32, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    (sft_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (sft_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    torch.manual_seed(42)
    a1 = torch.randn(64, 32, dtype=torch.bfloat16)
    b1 = torch.randn(48, 64, dtype=torch.bfloat16)
    a2 = torch.randn(16, 32, dtype=torch.bfloat16)
    b2 = torch.randn(48, 16, dtype=torch.bfloat16)
    save_file({"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a1, "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b1}, str(sft_dir / "adapter_model.safetensors"))
    save_file({"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a2, "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b2}, str(grpo_dir / "adapter_model.safetensors"))

    summary = combine_lora_checkpoints(sft_dir, grpo_dir, out_dir)
    assert summary["r_combined"] == 80
    assert summary["lora_alpha_combined"] == 160
    assert summary["max_fp32_relative_error"] < 1e-5
    assert not (out_dir / "tokenizer.json").exists()
    assert not (out_dir / "tokenizer_config.json").exists()

    # Verify reproduce_eval.sh & reproduce_train.sh CLI flags + fail-closed behavior
    eval_sh = ENTRY_ROOT / "reproduce_eval.sh"
    train_sh = ENTRY_ROOT / "scripts" / "reproduce_train.sh"
    assert subprocess.run(["bash", "-n", str(eval_sh)], capture_output=True).returncode == 0
    assert subprocess.run(["bash", "-n", str(train_sh)], capture_output=True).returncode == 0
    assert "--base_revision=b968826d9c46dd6066d109eabc6255188de91218" in train_sh.read_text(encoding="utf-8")

    # Invalid --adapter-dir= must fail closed (exit != 0)
    bad_proc = subprocess.run(
        ["bash", str(eval_sh), "--cpu-preflight", f"--out-dir={tmp_path / 'out1'}", f"--adapter-dir={tmp_path / 'missing_dir'}"],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0

