"""Tests for 5-category formal Z3 verifier, fix simulator, vendor-disjoint datasets, and Halo exports."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import statistics

import pytest
import z3

from carveout.policy_verifier import (
    CHECK_CATEGORIES,
    ClausePredicate,
    enumerate_clause_discrepancy,
    simulate_clause_or_setting_fix,
    verify_clause_discrepancy,
    z3_verify_clause_discrepancy,
)
from scripts.eval_5axis_qwen3 import (
    compute_5axis_metrics,
    evaluate_5axis_prediction,
    reverify_5axis_report,
    score_5axis_completion,
    score_real_vendors_from_bundles,
)
from scripts.eval_fast_zdr_shootout import load_dev_boxes, parse_context_box_lines
from scripts.outbound_security_audit import scan_text_blob

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CARVEOUT_FT_HF_DATA_DIR", str(ROOT / "data")))
TRAIN_5AXIS = DATA_DIR / "policy_boxes_5axis_train.jsonl"
VAL_5AXIS = DATA_DIR / "policy_boxes_5axis_val.jsonl"
DEV_5AXIS = DATA_DIR / "policy_boxes_5axis_dev.jsonl"
HALO_5AXIS_DIR = DATA_DIR / "halo_5axis_qwen3"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pred(
    oid: str,
    category: str,
    *,
    doc: str = "msa.md",
    quote: str | None = None,
    plan_tier: str = "developer_api",
    surface: str = "api",
    precedence_rank: int = 0,
    overrides_explicitly: bool = False,
    **kwargs,
) -> ClausePredicate:
    q = quote or f"Clause text for {oid} in {category}."
    return ClausePredicate(
        obligation_id=oid,
        doc=doc,
        doc_sha256=_sha(f"{doc}:{q}"),
        start_line=1,
        end_line=1,
        verbatim_quote=q,
        category=category,  # type: ignore[arg-type]
        precedence_rank=precedence_rank,
        overrides_explicitly=overrides_explicitly,
        plan_tier=plan_tier,  # type: ignore[arg-type]
        surface=surface,  # type: ignore[arg-type]
        **kwargs,
    )


def _assert_dual_5axis(category: str, front: list[ClausePredicate], gov: list[ClausePredicate], expected: str) -> dict:
    enum_res = enumerate_clause_discrepancy(category, front, gov)
    z3_res = z3_verify_clause_discrepancy(category, front, gov)
    res = verify_clause_discrepancy(category, front, gov, require_z3=True)

    assert enum_res["verdict"] == expected
    assert z3_res["verdict"] == expected
    assert enum_res["conflict_signatures"] == z3_res["conflict_signatures"]
    assert res["verdict"] == expected
    assert res["checker_agreement"] is True
    assert res["enumerator_verdict"] == expected
    assert res["z3_verdict"] == expected

    if expected != "UNKNOWN":
        assert "(set-logic QF_LIA)" in res["smtlib2"]
        chk = z3.Solver()
        chk.from_string(res["smtlib2"])
        assert chk.check() == (z3.unsat if expected in ("CARVE-OUT", "CONTRADICTION") else z3.sat)
        if expected in ("CARVE-OUT", "CONTRADICTION"):
            assert len(res["unsat_core"]) >= 2
            assert len(res["witness_states"]) >= 1
    return res


def test_dual_z3_and_enumerator_across_all_5_categories() -> None:
    # 1. data_retention_and_training
    _assert_dual_5axis(
        "data_retention_and_training",
        [_pred("z_f", "data_retention_and_training", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False, precedence_rank=0)],
        [_pred("z_g", "data_retention_and_training", retention_hours_bound=720, bound_direction="eq", permits_retention_above_zero=True, permits_training=False, precedence_rank=3, overrides_explicitly=True)],
        "CARVE-OUT",
    )
    _assert_dual_5axis(
        "data_retention_and_training",
        [_pred("z_f2", "data_retention_and_training", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False, precedence_rank=1)],
        [_pred("z_g2", "data_retention_and_training", retention_hours_bound=168, bound_direction="eq", permits_retention_above_zero=True, permits_training=True, precedence_rank=1)],
        "CONTRADICTION",
    )
    _assert_dual_5axis(
        "data_retention_and_training",
        [_pred("z_f3", "data_retention_and_training", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False, precedence_rank=0)],
        [_pred("z_g3", "data_retention_and_training", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False, precedence_rank=3)],
        "CONSISTENT",
    )

    # 2. output_and_ip_rights
    _assert_dual_5axis(
        "output_and_ip_rights",
        [_pred("ip_f1", "output_and_ip_rights", customer_owns_outputs=True, customer_owns_finetune_weights=True, has_benchmark_or_distillation_gag=False, precedence_rank=0)],
        [_pred("ip_g1", "output_and_ip_rights", customer_owns_outputs=True, customer_owns_finetune_weights=True, has_benchmark_or_distillation_gag=False, precedence_rank=2)],
        "CONSISTENT",
    )
    _assert_dual_5axis(
        "output_and_ip_rights",
        [_pred("ip_f2", "output_and_ip_rights", customer_owns_outputs=True, customer_owns_finetune_weights=True, has_benchmark_or_distillation_gag=False, precedence_rank=0)],
        [_pred("ip_g2", "output_and_ip_rights", customer_owns_outputs=True, customer_owns_finetune_weights=False, has_benchmark_or_distillation_gag=True, precedence_rank=3, overrides_explicitly=True)],
        "CARVE-OUT",
    )
    _assert_dual_5axis(
        "output_and_ip_rights",
        [_pred("ip_f3", "output_and_ip_rights", customer_owns_outputs=True, has_benchmark_or_distillation_gag=False, precedence_rank=1)],
        [_pred("ip_g3", "output_and_ip_rights", customer_owns_outputs=True, has_benchmark_or_distillation_gag=True, precedence_rank=1)],
        "CONTRADICTION",
    )

    # 3. renewal_and_term_changes
    _assert_dual_5axis(
        "renewal_and_term_changes",
        [_pred("ren_f1", "renewal_and_term_changes", auto_renew_enabled=False, notice_days=15, notice_days_direction="le", lock_in_months=1, lock_in_months_direction="le", unilateral_term_change_without_notice=False, precedence_rank=0)],
        [_pred("ren_g1", "renewal_and_term_changes", auto_renew_enabled=False, notice_days=15, notice_days_direction="eq", lock_in_months=1, lock_in_months_direction="eq", unilateral_term_change_without_notice=False, precedence_rank=2)],
        "CONSISTENT",
    )
    _assert_dual_5axis(
        "renewal_and_term_changes",
        [_pred("ren_f2", "renewal_and_term_changes", auto_renew_enabled=False, notice_days=0, notice_days_direction="le", lock_in_months=1, lock_in_months_direction="le", unilateral_term_change_without_notice=False, precedence_rank=0)],
        [_pred("ren_g2", "renewal_and_term_changes", auto_renew_enabled=True, notice_days=90, notice_days_direction="ge", lock_in_months=12, lock_in_months_direction="ge", unilateral_term_change_without_notice=True, precedence_rank=2, overrides_explicitly=True)],
        "CARVE-OUT",
    )
    _assert_dual_5axis(
        "renewal_and_term_changes",
        [_pred("ren_f3", "renewal_and_term_changes", notice_days=0, notice_days_direction="le", precedence_rank=1)],
        [_pred("ren_g3", "renewal_and_term_changes", notice_days=60, notice_days_direction="ge", precedence_rank=1)],
        "CONTRADICTION",
    )

    # 4. sla_and_liability
    _assert_dual_5axis(
        "sla_and_liability",
        [_pred("sla_f1", "sla_and_liability", sla_committed_pct=99.95, sla_pct_direction="ge", max_payout_cap_zeroed=False, payout_cap_multiplier=0.5, payout_cap_multiplier_direction="ge", precedence_rank=0)],
        [_pred("sla_g1", "sla_and_liability", sla_committed_pct=99.95, sla_pct_direction="ge", max_payout_cap_zeroed=False, payout_cap_multiplier=0.5, payout_cap_multiplier_direction="ge", precedence_rank=3)],
        "CONSISTENT",
    )
    _assert_dual_5axis(
        "sla_and_liability",
        [_pred("sla_f2", "sla_and_liability", sla_committed_pct=99.99, sla_pct_direction="ge", max_payout_cap_zeroed=False, payout_cap_multiplier=0.5, payout_cap_multiplier_direction="ge", precedence_rank=0)],
        [_pred("sla_g2", "sla_and_liability", sla_committed_pct=99.99, sla_pct_direction="eq", max_payout_cap_zeroed=True, payout_cap_multiplier=0.1, payout_cap_multiplier_direction="le", precedence_rank=3, overrides_explicitly=True)],
        "CARVE-OUT",
    )
    _assert_dual_5axis(
        "sla_and_liability",
        [_pred("sla_f3", "sla_and_liability", sla_committed_pct=99.99, sla_pct_direction="ge", max_payout_cap_zeroed=False, precedence_rank=1)],
        [_pred("sla_g3", "sla_and_liability", sla_committed_pct=0.0, sla_pct_direction="eq", max_payout_cap_zeroed=True, precedence_rank=1)],
        "CONTRADICTION",
    )

    # 5. website_pre_consent_trackers
    _assert_dual_5axis(
        "website_pre_consent_trackers",
        [_pred("trk_f1", "website_pre_consent_trackers", surface="web_app", pre_consent_firing=False, undisclosed_tracker=False, precedence_rank=0)],
        [_pred("trk_g1", "website_pre_consent_trackers", surface="web_app", pre_consent_firing=False, undisclosed_tracker=False, precedence_rank=3)],
        "CONSISTENT",
    )
    _assert_dual_5axis(
        "website_pre_consent_trackers",
        [_pred("trk_f2", "website_pre_consent_trackers", surface="web_app", pre_consent_firing=False, undisclosed_tracker=False, precedence_rank=0)],
        [_pred("trk_g2", "website_pre_consent_trackers", surface="web_app", pre_consent_firing=True, undisclosed_tracker=True, precedence_rank=3, overrides_explicitly=True)],
        "CARVE-OUT",
    )
    _assert_dual_5axis(
        "website_pre_consent_trackers",
        [_pred("trk_f3", "website_pre_consent_trackers", surface="web_app", pre_consent_firing=False, precedence_rank=0)],
        [_pred("trk_g3", "website_pre_consent_trackers", surface="web_app", pre_consent_firing=True, precedence_rank=0)],
        "CONTRADICTION",
    )


def test_fail_closed_unknown_on_invalid_provenance_vacuous_and_nda_gate() -> None:
    # 1. Non-normative NDA gate across non-ZDR categories -> UNKNOWN with checker_agreement=True
    for cat in CHECK_CATEGORIES:
        front = [_pred(f"{cat}_f", cat, retention_hours_bound=0, bound_direction="eq") if cat == "data_retention_and_training" else (
            _pred(f"{cat}_f", cat, customer_owns_outputs=True) if cat == "output_and_ip_rights" else (
                _pred(f"{cat}_f", cat, auto_renew_enabled=False) if cat == "renewal_and_term_changes" else (
                    _pred(f"{cat}_f", cat, sla_committed_pct=99.9, sla_pct_direction="ge") if cat == "sla_and_liability" else
                    _pred(f"{cat}_f", cat, pre_consent_firing=False)
                )
            )
        )]
        gov_gate = [_pred(f"{cat}_gate", cat, doc="nda_gate.md", precedence_rank=3)]
        _assert_dual_5axis(cat, front, gov_gate, "UNKNOWN")

    # 2. Invalid provenance (empty verbatim_quote / bad category / invalid sha)
    bad_prov = verify_clause_discrepancy(
        "output_and_ip_rights",
        [_pred("bad_q", "output_and_ip_rights", quote="   ", customer_owns_outputs=True)],
        [_pred("bad_g", "output_and_ip_rights", customer_owns_outputs=True, precedence_rank=2)],
        require_z3=True,
    )
    assert bad_prov["verdict"] == "UNKNOWN"
    assert bad_prov["provenance_errors"]

    bad_cat = verify_clause_discrepancy("unknown_axis", [], [], require_z3=True)
    assert bad_cat["verdict"] == "UNKNOWN"
    assert bad_cat["checker_agreement"] is False

    # 3. Vacuous ZDR predicate via verify_clause_discrepancy
    vac_res = verify_clause_discrepancy(
        "data_retention_and_training",
        [_pred("vac_f", "data_retention_and_training", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=True)],
        [_pred("vac_g", "data_retention_and_training", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, precedence_rank=3)],
        require_z3=True,
    )
    assert vac_res["verdict"] == "UNKNOWN"
    assert "vac_f" in vac_res["vacuous_obligations"]


def test_simulate_clause_or_setting_fix_catches_partial_vs_strong_overrides() -> None:
    active_checks = [
        {"check_id": "chk_zdr", "category": "data_retention_and_training", "status": "DEFINITION_CARVEOUT", "summary": "30-day prompt retention, diagnostic telemetry ML training, and subprocessor failover."},
        {"check_id": "chk_ip", "category": "output_and_ip_rights", "status": "CARVE-OUT", "summary": "Vendor retains fine-tune weights and imposes benchmark gag."},
        {"check_id": "chk_ren", "category": "renewal_and_term_changes", "status": "NOTICE_RATCHET_LOCK", "summary": "60-day auto-renewal lock and unilateral term modifications."},
        {"check_id": "chk_sla", "category": "sla_and_liability", "status": "FORMULA_CAP_ZEROED", "summary": "SLA credit cap zeroed at 10% base fee."},
        {"check_id": "chk_trk", "category": "website_pre_consent_trackers", "status": "PRE_CONSENT_BEACON", "summary": "Pre-consent analytics beacon firing."},
    ]

    # 1. Weak clause: lacks "Notwithstanding"/"supersedes", omits telemetry, subprocessors, weights, SLA floor, etc.
    weak_clause = (
        "Provider will apply zero-data-retention (0-day) for prompts and never train on Customer prompts. "
        "Customer owns outputs and gets 99.9% uptime."
    )
    weak_res = simulate_clause_or_setting_fix(
        "example.ai",
        "Enterprise",
        active_checks,
        applied_settings=[],
        custom_clause_text=weak_clause,
    )
    assert weak_res["z3_verified"] is True
    assert weak_res["all_resolved"] is False
    assert weak_res["coverage_flags"]["has_precedence_override"] is False
    assert len(weak_res["remaining_exposures"]) == 5

    # 2. Partial "Notwithstanding" clause: cures ZDR prompt retention, but omits telemetry/subprocessors & SLA floor
    partial_clause = (
        "Notwithstanding anything to the contrary in online terms, this Order Form supersedes conflicting terms: "
        "Customer Data prompts are processed with zero-data-retention (0-day volatile memory) and Provider shall never train models on Customer prompts. "
        "Customer owns outputs, and Provider commits to 99.95% uptime SLA."
    )
    partial_res = simulate_clause_or_setting_fix(
        "example.ai",
        "Enterprise",
        active_checks,
        applied_settings=["block_pre_consent_trackers"],
        custom_clause_text=partial_clause,
    )
    assert partial_res["z3_verified"] is True
    assert partial_res["coverage_flags"]["has_precedence_override"] is True
    assert partial_res["coverage_flags"]["covers_zdr_retention"] is True
    assert partial_res["coverage_flags"]["covers_telemetry_and_subprocessors"] is False
    assert partial_res["coverage_flags"]["covers_sla_credit_floor"] is False
    assert any(c["check_id"] == "chk_trk" for c in partial_res["resolved_checks"])
    remaining_ids = {e["check_id"] for e in partial_res["remaining_exposures"]}
    assert {"chk_zdr", "chk_ip", "chk_ren", "chk_sla"}.issubset(remaining_ids)

    # 3. Strong Order Form clause covering ALL 5 categories + precedence override -> 0 remaining exposures
    strong_clause = (
        "Order of Precedence: Notwithstanding anything to the contrary in any online MSA, DPA, SLA, or privacy policy, "
        "this signed Order Form supersedes all hyperlinked terms. "
        "(1) Customer Data includes all prompts, completions, diagnostic telemetry, and error payloads, processed exclusively "
        "in 0-day volatile memory with zero-data-retention, and Provider shall never train, fine-tune, or distill models on Customer Data or diagnostic telemetry; "
        "all subprocessors and downstream providers are bound by written 0-day flow-down obligations with fail-closed ZDR (HTTP 503). "
        "(2) Customer owns all outputs and Customer owns all fine-tuned weights and LoRA adapter weights, with unrestricted public benchmarking and distillation rights. "
        "(3) Auto-renewal is disabled (opt-out by default) with cancellation at any time within 15 days and no unilateral updates or term changes during the term absent a mutually signed amendment. "
        "(4) Provider commits to a 99.95% uptime SLA with service credits calculated on combined seat plus metered usage fees without cap or 10% base cap. "
        "(5) Zero pre-consent trackers or analytics beacons fire prior to opt-in consent."
    )
    strong_res = simulate_clause_or_setting_fix(
        "example.ai",
        "Enterprise",
        active_checks,
        applied_settings=[],
        custom_clause_text=strong_clause,
    )
    assert strong_res["z3_verified"] is True
    assert strong_res["all_resolved"] is True
    assert strong_res["verdict"] == "CONSISTENT"
    assert strong_res["remaining_exposures"] == []
    assert len(strong_res["resolved_checks"]) == 5


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < 5:
        return set()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


_CACHED_5AXIS_SPLITS: tuple[list[dict], list[dict], list[dict]] | None = None


def _load_or_build_5axis_splits() -> tuple[list[dict], list[dict], list[dict]]:
    global _CACHED_5AXIS_SPLITS
    if TRAIN_5AXIS.is_file() and VAL_5AXIS.is_file() and DEV_5AXIS.is_file():
        return load_dev_boxes(TRAIN_5AXIS), load_dev_boxes(VAL_5AXIS), load_dev_boxes(DEV_5AXIS)
    if _CACHED_5AXIS_SPLITS is None:
        from scripts.build_5axis_policy_boxes import DEV_VENDORS, TRAIN_VENDORS, VAL_VENDORS, build_split_items

        _CACHED_5AXIS_SPLITS = (
            build_split_items(TRAIN_VENDORS, "train", items_per_cat=60),
            build_split_items(VAL_VENDORS, "val", items_per_cat=12),
            build_split_items(DEV_VENDORS, "dev", items_per_cat=12),
        )
    return _CACHED_5AXIS_SPLITS


def test_5axis_datasets_shape_disjointness_jaccard_and_z3() -> None:
    train_items, val_items, dev_items = _load_or_build_5axis_splits()

    assert len(train_items) == 300
    assert len(val_items) == 60
    assert len(dev_items) == 60

    for items, exp_vendors, exp_per_cat in ((train_items, 50, 60), (val_items, 12, 12), (dev_items, 12, 12)):
        assert len({x["vendor_family"] for x in items}) == exp_vendors
        cat_counts = Counter(x["category"] for x in items)
        assert set(cat_counts.keys()) == set(CHECK_CATEGORIES)
        assert all(c == exp_per_cat for c in cat_counts.values())
        for cat in CHECK_CATEGORIES:
            v_counts = Counter(x["gold_verdict"] for x in items if x["category"] == cat)
            assert set(v_counts.keys()) == {"CONTRADICTION", "CARVE-OUT", "CONSISTENT", "UNKNOWN"}
            assert all(vc == exp_per_cat // 4 for vc in v_counts.values())

    # Zero vendor overlap across train/val/dev AND vs all existing ZDR + carveout_bench datasets
    tr_fams = {x["vendor_family"].lower() for x in train_items}
    va_fams = {x["vendor_family"].lower() for x in val_items}
    dv_fams = {x["vendor_family"].lower() for x in dev_items}
    assert tr_fams.isdisjoint(va_fams)
    assert tr_fams.isdisjoint(dv_fams)
    assert va_fams.isdisjoint(dv_fams)

    heldout_paths = [
        DATA_DIR / "zdr_policy_boxes_dev.jsonl",
        DATA_DIR / "zdr_policy_boxes_val.jsonl",
        DATA_DIR / "zdr_policy_boxes_train.jsonl",
        DATA_DIR / "carveout_bench" / "test.jsonl",
        DATA_DIR / "carveout_bench" / "train.jsonl",
        DATA_DIR / "carveout_bench" / "val.jsonl",
        DATA_DIR / "carveout_bench" / "pilot_20_triplets.jsonl",
        DATA_DIR / "real_world_transfer" / "eval.jsonl",
    ]
    other_fams: set[str] = set()
    other_doms: set[str] = set()
    jaccard_targets: list[dict] = []
    for p in heldout_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("vendor_family"):
                other_fams.add(str(row["vendor_family"]).lower())
            if row.get("vendor_domain"):
                other_doms.add(str(row["vendor_domain"]).lower())
            if p.name.startswith("zdr_policy_boxes_") or p.name == "test.jsonl":
                jaccard_targets.append(row)
    if not jaccard_targets:
        from scripts.build_zdr_policy_boxes_dev import build_all_items
        from scripts.build_zdr_policy_boxes_train import TRAIN_VENDORS as Z_TR, VAL_VENDORS as Z_VA

        for zv in (*Z_TR, *Z_VA):
            other_fams.add(str(zv["family"]).lower())
            other_doms.add(str(zv["domain"]).lower())
        z_dev = build_all_items()
        for row in z_dev:
            other_fams.add(str(row["vendor_family"]).lower())
            other_doms.add(str(row["vendor_domain"]).lower())
        jaccard_targets.extend(z_dev)

    pointers_p = DATA_DIR / "public_vendor_url_pointers.json"
    if pointers_p.is_file():
        ptrs = json.loads(pointers_p.read_text(encoding="utf-8"))
        for dom in (ptrs.get("flagship_vendor_metadata") or {}):
            other_doms.add(str(dom).lower())

    all_5axis = [*train_items, *val_items, *dev_items]
    all_fams = {x["vendor_family"].lower() for x in all_5axis}
    all_doms = {x["vendor_domain"].lower() for x in all_5axis}
    assert all_fams.isdisjoint(other_fams)
    assert all_doms.isdisjoint(other_doms)

    src_5g = [_word_5grams("\n".join(x["docs"].values())) for x in all_5axis]
    tgt_5g = [_word_5grams("\n".join((r.get("docs") or r.get("bundle") or {}).values())) for r in jaccard_targets]
    max_j = 0.0
    for sg in src_5g:
        for tg in tgt_5g:
            u = sg | tg
            if u:
                max_j = max(max_j, len(sg & tg) / len(u))
    assert max_j < 0.55, f"max 5-gram Jaccard too high: {max_j:.4f}"

    # Every single item verifies cleanly in Z3
    for item in all_5axis:
        docs_lines, header_hashes = parse_context_box_lines(item["context_box"])
        assert item["doc_hashes"] == header_hashes
        for dname, dtext in item["docs"].items():
            assert docs_lines[dname] == dtext.splitlines()
        front_preds = [ClausePredicate(**x) for x in item["gold_front_claims"]]
        gov_preds = [ClausePredicate(**x) for x in item["gold_gov_obligations"]]
        res = verify_clause_discrepancy(item["category"], front_preds, gov_preds, require_z3=True)
        assert res["verdict"] == item["gold_verdict"]
        assert res["checker_agreement"] is True


def test_halo_5axis_sft_and_grpo_reward_std(tmp_path: Path) -> None:
    train_items, val_items, _ = _load_or_build_5axis_splits()
    if (HALO_5AXIS_DIR / "sft_train.jsonl").is_file():
        halo_dir = HALO_5AXIS_DIR
        src_train = train_items
        exp_tr, exp_va = 300, 60
    else:
        from scripts.build_5axis_policy_boxes import export_halo_5axis_datasets

        halo_dir = tmp_path / "halo_5axis_qwen3"
        src_train = train_items[:20]
        src_val = val_items[:10]
        export_halo_5axis_datasets(src_train, src_val, halo_dir)
        exp_tr, exp_va = len(src_train), len(src_val)

    sft_train = load_dev_boxes(halo_dir / "sft_train.jsonl")
    sft_val = load_dev_boxes(halo_dir / "sft_val.jsonl")
    grpo_train = load_dev_boxes(halo_dir / "offline_grpo_train.jsonl")

    assert len(sft_train) == exp_tr
    assert len(sft_val) == exp_va
    assert len(grpo_train) == exp_tr

    for row in (*sft_train, *sft_val):
        msgs = row["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[2]["content"].startswith("<think>\n")
        assert "\n</think>\n{" in msgs[2]["content"]

    stds: list[float] = []
    total_completions = 0
    for item, row in zip(src_train, grpo_train):
        assert set(row.keys()) == {"prompt", "completions", "rewards"}
        assert len(row["completions"]) == 4
        assert len(row["rewards"]) == 4
        std = statistics.pstdev(row["rewards"])
        assert std > 0.4
        stds.append(std)
        for comp_msgs, stored_reward in zip(row["completions"], row["rewards"]):
            recomputed = score_5axis_completion(comp_msgs[0]["content"], item, require_z3=True)["reward"]
            assert recomputed == pytest.approx(stored_reward)
        total_completions += len(row["completions"])

    assert total_completions == exp_tr * 4
    assert min(stds) > 0.4


def test_eval_5axis_and_real_vendor_bundle_scoring() -> None:
    _, _, full_dev = _load_or_build_5axis_splits()
    dev_items = full_dev[:10]
    per_item = []
    for item in dev_items:
        raw = "<think>\nChecking.\n</think>\n" + json.dumps(
            {
                "category": item["category"],
                "front_claims": item["gold_front_claims"],
                "gov_obligations": item["gold_gov_obligations"],
            }
        )
        ev = evaluate_5axis_prediction(raw, item, model_id="Qwen/Qwen3-8B", require_z3=True)
        assert ev["correct"] is True
        assert ev["z3_verified"] is True
        per_item.append(ev)

    summary = compute_5axis_metrics(per_item, total_completion_tokens=1000, wall_seconds=1.0)
    assert summary["verdict_accuracy"] == 1.0
    assert summary["grounding_rate"] == 1.0

    report = {"models": {"Qwen/Qwen3-8B": {"summary": summary, "per_item": per_item}}}
    reverified = reverify_5axis_report(report, dev_items, require_z3=True)
    assert reverified["models"]["Qwen/Qwen3-8B"]["reverified_z3"] is True

    bundles_p = ROOT / "artifacts" / "flagship_clean_bundles.json"
    if not bundles_p.is_file() and (DATA_DIR / "flagship_clean_bundles.json").is_file():
        bundles_p = DATA_DIR / "flagship_clean_bundles.json"
    if bundles_p.is_file():
        real_report = score_real_vendors_from_bundles(bundles_p, require_z3=True)
        assert real_report["vendors_scored"] >= 32
    else:
        # Raw third-party crawled prose and >50 KB pointer manifests
        # live on HF Hub; verify pointer manifest whenever hydrated + offline multi-vendor Z3 smoke check.
        ptrs_p = DATA_DIR / "public_vendor_url_pointers.json"
        if ptrs_p.is_file():
            ptrs = json.loads(ptrs_p.read_text(encoding="utf-8"))
            assert len(ptrs.get("flagship_vendor_metadata") or {}) >= 32
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            smoke_p = Path(td) / "smoke_bundles.json"
            smoke_p.write_text(
                json.dumps(
                    {
                        "vendors": {
                            "acme.invalid": {
                                "display_name": "Acme Cloud",
                                "plan_tier": "developer_api",
                                "bundle": {
                                    "01-trust.md": "Zero data retention (0h) and no model training on API traffic.\n",
                                    "02-dpa.md": "API payloads are retained 720 hours for abuse classifier training.\n",
                                },
                            },
                            "beta.invalid": {
                                "display_name": "Beta Cloud",
                                "plan_tier": "enterprise",
                                "bundle": {
                                    "01-security.md": "99.95% monthly uptime SLA backed by invoice credits.\n",
                                    "02-terms.md": "Self-serve accounts are provided AS IS without SLA credits.\n",
                                },
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            real_report = score_real_vendors_from_bundles(smoke_p, require_z3=True)
            assert real_report["vendors_scored"] == 2
    assert real_report["total_vendor_category_pairs"] == real_report["vendors_scored"] * 5
    assert real_report["z3_agreement_rate"] == 1.0


def test_security_hygiene_5axis_files() -> None:
    for rel in (
        "carveout/policy_verifier.py",
        "scripts/build_5axis_policy_boxes.py",
        "scripts/eval_5axis_qwen3.py",
        "configs/halo/sft_qwen3_8b_5axis_lora.yaml",
        "configs/halo/offline_grpo_qwen3_8b_5axis_lora.yaml",
        "tests/test_5axis_verifier_and_dataset.py",
        "data/policy_boxes_5axis_train.jsonl",
        "data/policy_boxes_5axis_val.jsonl",
        "data/policy_boxes_5axis_dev.jsonl",
        "data/halo_5axis_qwen3/sft_train.jsonl",
        "data/halo_5axis_qwen3/sft_val.jsonl",
        "data/halo_5axis_qwen3/offline_grpo_train.jsonl",
    ):
        p = (DATA_DIR / rel.removeprefix("data/")) if rel.startswith("data/") else (ROOT / rel)
        if rel.startswith("data/") and not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        assert scan_text_blob(rel, text, []) == []
