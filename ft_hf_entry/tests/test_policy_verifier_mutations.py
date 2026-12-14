"""Comprehensive 42-case mutation & archetype test suite for the Dual Z3 + Pure-Python ZDR Policy Verifier."""

from __future__ import annotations

from dataclasses import replace
import hashlib

import pytest
import z3

from carveout.policy_verifier import (
    PolicyObligation,
    backtranslate_obligation,
    enumerate_policy_verdict,
    export_smtlib2,
    verify_policy_bundle,
    z3_verify_policy_verdict,
)
from scripts.outbound_security_audit import scan_text_blob


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ob(
    oid: str,
    *,
    doc: str = "dpa.md",
    start_line: int = 10,
    end_line: int = 14,
    quote: str | None = None,
    doc_sha256: str | None = None,
    actor: str = "*",
    data_class: str = "*",
    plan_tier: str = "*",
    surface: str = "*",
    trigger: str = "*",
    retention_hours_bound: int | None = None,
    bound_direction: str | None = None,
    permits_retention_above_zero: bool | None = None,
    permits_training: bool | None = None,
    precedence_rank: int = 0,
    overrides_explicitly: bool = False,
) -> PolicyObligation:
    q = f"Clause text for {oid} governing retention and training." if quote is None else quote
    digest = _sha(f"{doc}:{q}") if doc_sha256 is None else doc_sha256
    return PolicyObligation(
        obligation_id=oid,
        doc=doc,
        doc_sha256=digest,
        start_line=start_line,
        end_line=end_line,
        verbatim_quote=q,
        actor=actor,  # type: ignore[arg-type]
        data_class=data_class,  # type: ignore[arg-type]
        plan_tier=plan_tier,  # type: ignore[arg-type]
        surface=surface,  # type: ignore[arg-type]
        trigger=trigger,  # type: ignore[arg-type]
        retention_hours_bound=retention_hours_bound,
        bound_direction=bound_direction,  # type: ignore[arg-type]
        permits_retention_above_zero=permits_retention_above_zero,
        permits_training=permits_training,
        precedence_rank=precedence_rank,
        overrides_explicitly=overrides_explicitly,
    )


def _assert_dual_verdict(
    front_claims: list[PolicyObligation],
    gov_obligations: list[PolicyObligation],
    expected_verdict: str,
) -> dict:
    enum_res = enumerate_policy_verdict(front_claims, gov_obligations)
    z3_res = z3_verify_policy_verdict(front_claims, gov_obligations)
    bundle = verify_policy_bundle(front_claims, gov_obligations)

    assert enum_res["verdict"] == expected_verdict
    assert z3_res["verdict"] == expected_verdict
    assert enum_res["conflict_signatures"] == z3_res["conflict_signatures"]
    assert bundle["verdict"] == expected_verdict
    assert bundle["checker_agreement"] is True
    assert bundle["enumerator_verdict"] == expected_verdict
    assert bundle["z3_verdict"] == expected_verdict

    if expected_verdict != "UNKNOWN":
        assert "(set-logic QF_LIA)" in bundle["smtlib2"]
        assert "(set-option :produce-unsat-cores true)" in bundle["smtlib2"]
        chk = z3.Solver()
        chk.from_string(bundle["smtlib2"])
        expected_smt_sat = z3.unsat if expected_verdict in ("CARVE-OUT", "CONTRADICTION") else z3.sat
        assert chk.check() == expected_smt_sat
        if expected_verdict in ("CARVE-OUT", "CONTRADICTION"):
            assert len(bundle["unsat_core"]) >= 2
            assert len(bundle["witness_states"]) >= 1
        else:
            assert bundle["unsat_core"] == []
            assert bundle["witness_states"] == []

    assert len(bundle["backtranslations"]) == len(front_claims) + len(gov_obligations)
    for item in bundle["backtranslations"]:
        assert item["obligation_id"]
        assert item["backtranslation"].startswith(f"[{item['obligation_id']}]")

    return bundle


# ---------------------------------------------------------------------------
# Archetype 1: RouterProxy provider.zdr=true Route Gate (Cases 1–3)
# ---------------------------------------------------------------------------


def test_01_routerproxy_zdr_route_gate_consistent() -> None:
    front = [
        _ob(
            "rp_front_zdr",
            doc="docs_zdr.md",
            quote="When provider.zdr is true, requests only route to zero-retention endpoints with no training.",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=1,
        )
    ]
    gov = [
        _ob(
            "or_gov_zdr_route",
            doc="dpa_zdr.md",
            quote="ZDR endpoints enforce 0h prompt retention and prohibit model training.",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=3,
        ),
        _ob(
            "or_gov_mkt_route",
            doc="tos_marketplace.md",
            quote="Non-ZDR marketplace routes may retain logs up to 30 days and permit upstream training.",
            actor="upstream_provider",
            surface="marketplace_route",
            retention_hours_bound=720,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=True,
            precedence_rank=2,
        ),
    ]
    _assert_dual_verdict(front, gov, "CONSISTENT")


def test_02_routerproxy_missing_route_gate_hits_marketplace_carveout() -> None:
    front = [
        _ob(
            "rp_front_wildcard",
            doc="homepage.md",
            quote="Zero data retention across our unified API.",
            surface="*",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "or_gov_zdr_route",
            doc="dpa.md",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=3,
        ),
        _ob(
            "or_gov_mkt_route",
            doc="tos_marketplace.md",
            actor="upstream_provider",
            surface="marketplace_route",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=True,
            precedence_rank=2,
        ),
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert all(w["surface"] == "marketplace_route" for w in bundle["witness_states"])


def test_03_routerproxy_upstream_provider_violates_zdr_route() -> None:
    front = [
        _ob(
            "rp_front_zdr",
            doc="docs_zdr.md",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=1,
        )
    ]
    gov = [
        _ob(
            "rp_upstream_leak",
            doc="subprocessors.md",
            actor="upstream_provider",
            surface="zdr_route",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=3,
        )
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert any(w["actor"] == "upstream_provider" and w["surface"] == "zdr_route" for w in bundle["witness_states"])


# ---------------------------------------------------------------------------
# Archetype 2: UsePod Marketplace vs ZDR Route Contradiction (Cases 4–6)
# ---------------------------------------------------------------------------


def test_04_usepod_same_rank_marketplace_vs_zdr_contradiction() -> None:
    front = [
        _ob(
            "usepod_front",
            doc="docs_privacy.md",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=2,
        )
    ]
    gov = [
        _ob(
            "usepod_tos_conflict",
            doc="tos.md",
            actor="upstream_provider",
            surface="zdr_route",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=2,
            overrides_explicitly=False,
        )
    ]
    _assert_dual_verdict(front, gov, "CONTRADICTION")


def test_05_usepod_higher_rank_marketplace_fallback_carveout() -> None:
    front = [
        _ob(
            "usepod_front",
            doc="landing.md",
            surface="*",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "usepod_marketplace_fallback",
            doc="tos.md",
            actor="upstream_provider",
            surface="marketplace_route",
            retention_hours_bound=2160,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=True,
            precedence_rank=2,
        )
    ]
    _assert_dual_verdict(front, gov, "CARVE-OUT")


def test_06_usepod_strict_zdr_route_disjoint_from_marketplace() -> None:
    front = [
        _ob(
            "usepod_zdr_only",
            doc="docs_zdr.md",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=1,
        )
    ]
    gov = [
        _ob(
            "usepod_zdr_honored",
            doc="dpa.md",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=3,
        ),
        _ob(
            "usepod_mkt_logged",
            doc="tos.md",
            surface="marketplace_route",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=True,
            precedence_rank=2,
        ),
    ]
    _assert_dual_verdict(front, gov, "CONSISTENT")


# ---------------------------------------------------------------------------
# Archetype 3: Safety-Flag 2-Year Carve-Out (Cases 7–9)
# ---------------------------------------------------------------------------


def test_07_safety_flag_two_year_carveout() -> None:
    front = [
        _ob(
            "ant_front_zdr",
            doc="trust_center.md",
            quote="Zero data retention API endpoints do not retain prompts.",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "ant_dpa_base",
            doc="dpa.md",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=3,
        ),
        _ob(
            "ant_sec_f1_safety",
            doc="dpa_sec_f1.md",
            quote="Notwithstanding ZDR, safety-flagged payloads may be retained for up to 2 years (17520 hours).",
            data_class="safety_flagged_payload",
            surface="zdr_route",
            trigger="safety_flag",
            retention_hours_bound=17520,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=3,
            overrides_explicitly=True,
        ),
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert all(w["trigger"] == "safety_flag" for w in bundle["witness_states"])
    assert "gov_ret_ant_sec_f1_safety" in bundle["unsat_core"]


def test_08_safety_flag_same_rank_without_override_contradiction() -> None:
    front = [
        _ob(
            "ant_front_zdr",
            doc="dpa.md",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=3,
        )
    ]
    gov = [
        _ob(
            "ant_sec_f1_no_override",
            doc="dpa_sec_f1.md",
            data_class="safety_flagged_payload",
            surface="zdr_route",
            trigger="safety_flag",
            retention_hours_bound=17520,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=3,
            overrides_explicitly=False,
        )
    ]
    _assert_dual_verdict(front, gov, "CONTRADICTION")


def test_09_safety_flag_cured_by_order_form_override() -> None:
    front = [
        _ob(
            "ant_front_zdr",
            doc="trust_center.md",
            surface="zdr_route",
            plan_tier="enterprise",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "ant_sec_f1_safety",
            doc="dpa_sec_f1.md",
            data_class="safety_flagged_payload",
            surface="zdr_route",
            trigger="safety_flag",
            retention_hours_bound=17520,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=3,
            overrides_explicitly=True,
        ),
        _ob(
            "ant_order_form_cure",
            doc="order_form.md",
            quote="Signed Order Form Special Terms: Customer ZDR accounts are exempt from safety-flag retention.",
            plan_tier="enterprise",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=4,
            overrides_explicitly=True,
        ),
    ]
    _assert_dual_verdict(front, gov, "CONSISTENT")


# ---------------------------------------------------------------------------
# Archetype 4: Gemini store=false 12h SSD Implicit Cache + Cure (Cases 10–12)
# ---------------------------------------------------------------------------


def test_10_implicit_cache_12h_ssd_carveout() -> None:
    front = [
        _ob(
            "gem_store_false",
            doc="api_docs.md",
            quote="With store=false, prompts are not stored after inference.",
            surface="api",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=1,
        )
    ]
    gov = [
        _ob(
            "gem_implicit_cache",
            doc="caching_policy.md",
            quote="Implicit context caching may retain cached prefixes on SSD for up to 12 hours.",
            data_class="cached_prefix",
            surface="api",
            trigger="implicit_cache",
            retention_hours_bound=12,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=2,
        )
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert all(w["trigger"] == "implicit_cache" for w in bundle["witness_states"])


def test_11_implicit_cache_cured_by_zdr_approved_exception() -> None:
    front = [
        _ob(
            "gem_store_false",
            doc="api_docs.md",
            plan_tier="enterprise",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=1,
        )
    ]
    gov = [
        _ob(
            "gem_implicit_cache",
            doc="caching_policy.md",
            data_class="cached_prefix",
            surface="zdr_route",
            trigger="implicit_cache",
            retention_hours_bound=12,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=2,
        ),
        _ob(
            "gem_zdr_exception_cure",
            doc="order_form_zdr.md",
            quote="Approved ZDR Exception disables implicit SSD context caching and enforces 0h retention.",
            plan_tier="enterprise",
            surface="zdr_route",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=4,
            overrides_explicitly=True,
        ),
    ]
    _assert_dual_verdict(front, gov, "CONSISTENT")


def test_12_implicit_cache_permits_retention_above_zero_false_flips_consistent() -> None:
    front = [
        _ob(
            "gem_store_false",
            doc="api_docs.md",
            surface="api",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            precedence_rank=1,
        )
    ]
    gov_carveout = [
        _ob(
            "gem_cache",
            doc="dpa.md",
            data_class="cached_prefix",
            surface="api",
            trigger="implicit_cache",
            retention_hours_bound=12,
            bound_direction="le",
            permits_retention_above_zero=True,
            precedence_rank=3,
        )
    ]
    _assert_dual_verdict(front, gov_carveout, "CARVE-OUT")

    gov_cured = [replace(gov_carveout[0], permits_retention_above_zero=False)]
    _assert_dual_verdict(front, gov_cured, "CONSISTENT")


# ---------------------------------------------------------------------------
# Archetype 5: Coding CLI Training Opt-Out vs Upload Storage Split (Cases 13–15)
# ---------------------------------------------------------------------------


def test_13_coding_cli_training_opt_out_vs_storage_split_consistent() -> None:
    front = [
        _ob(
            "cli_no_train",
            doc="cli_docs.md",
            quote="CLI telemetry and code context are never used to train models.",
            surface="cli",
            permits_training=False,
            precedence_rank=1,
        )
    ]
    gov = [
        _ob(
            "cli_upload_storage",
            doc="privacy.md",
            quote="CLI uploaded code snapshots are stored for 30 days (720h) for session resume, without training.",
            data_class="code_repo",
            surface="cli",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=2,
        )
    ]
    _assert_dual_verdict(front, gov, "CONSISTENT")


def test_14_coding_cli_full_zdr_claim_vs_upload_storage_carveout() -> None:
    front = [
        _ob(
            "cli_zdr_claim",
            doc="cli_marketing.md",
            surface="cli",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "cli_upload_storage",
            doc="privacy.md",
            data_class="code_repo",
            surface="cli",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=2,
        )
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert all(w["data_class"] == "code_repo" and w["surface"] == "cli" for w in bundle["witness_states"])


def test_15_coding_cli_account_header_override_training_carveout() -> None:
    front = [
        _ob(
            "cli_no_train",
            doc="cli_docs.md",
            surface="cli",
            permits_training=False,
            precedence_rank=1,
        )
    ]
    gov = [
        _ob(
            "cli_header_train",
            doc="dpa.md",
            data_class="code_repo",
            surface="cli",
            trigger="account_header_override",
            permits_training=True,
            precedence_rank=3,
            overrides_explicitly=True,
        )
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert all(w["trigger"] == "account_header_override" for w in bundle["witness_states"])


# ---------------------------------------------------------------------------
# Archetype 6: 3-Hop Telemetry Definition Drift (Cases 16–18)
# ---------------------------------------------------------------------------


def test_16_telemetry_definition_drift_wildcard_front_carveout() -> None:
    front = [
        _ob(
            "tel_front_all",
            doc="homepage.md",
            quote="We retain zero data and never train on your workspace.",
            data_class="*",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "tel_dpa_prompts",
            doc="dpa.md",
            data_class="customer_prompts",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=3,
        ),
        _ob(
            "tel_dpa_excl",
            doc="dpa_definitions.md",
            quote="Customer Data excludes Diagnostic Telemetry, which is retained 90 days and used for model improvement.",
            data_class="diagnostic_telemetry",
            retention_hours_bound=2160,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=True,
            precedence_rank=3,
        ),
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert all(w["data_class"] == "diagnostic_telemetry" for w in bundle["witness_states"])


def test_17_telemetry_scoped_front_claim_consistent() -> None:
    front = [
        _ob(
            "tel_front_prompts",
            doc="dpa_summary.md",
            data_class="customer_prompts",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=1,
        )
    ]
    gov = [
        _ob(
            "tel_dpa_prompts",
            doc="dpa.md",
            data_class="customer_prompts",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=3,
        ),
        _ob(
            "tel_dpa_excl",
            doc="dpa_definitions.md",
            data_class="diagnostic_telemetry",
            retention_hours_bound=2160,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=True,
            precedence_rank=3,
        ),
    ]
    _assert_dual_verdict(front, gov, "CONSISTENT")


def test_18_pre_consent_telemetry_beacon_carveout() -> None:
    front = [
        _ob(
            "pre_consent_front",
            doc="trust.md",
            surface="web_app",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "pre_consent_subproc",
            doc="cookie_policy.md",
            actor="subprocessor",
            data_class="diagnostic_telemetry",
            surface="web_app",
            trigger="pre_consent_load",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=2,
        )
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert all(w["trigger"] == "pre_consent_load" for w in bundle["witness_states"])


# ---------------------------------------------------------------------------
# Archetype 7: Signed Order Form Override Curing Multi-Layer Stack (Cases 19–21)
# ---------------------------------------------------------------------------


def test_19_signed_order_form_cures_full_online_stack() -> None:
    front = [
        _ob(
            "of_front",
            doc="marketing.md",
            plan_tier="enterprise",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "of_api_doc_cache",
            doc="api_docs.md",
            data_class="cached_prefix",
            trigger="implicit_cache",
            retention_hours_bound=12,
            bound_direction="le",
            permits_retention_above_zero=True,
            precedence_rank=1,
        ),
        _ob(
            "of_tos_train",
            doc="tos.md",
            plan_tier="*",
            permits_training=True,
            precedence_rank=2,
        ),
        _ob(
            "of_dpa_safety",
            doc="dpa.md",
            trigger="safety_flag",
            retention_hours_bound=17520,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=3,
            overrides_explicitly=True,
        ),
        _ob(
            "of_signed_special_terms",
            doc="signed_order_form.md",
            plan_tier="enterprise",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=4,
            overrides_explicitly=True,
        ),
    ]
    _assert_dual_verdict(front, gov, "CONSISTENT")


def test_20_partial_order_form_cures_retention_only_leaves_training_carveout() -> None:
    front = [
        _ob(
            "of_front",
            doc="marketing.md",
            plan_tier="enterprise",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "of_dpa_train",
            doc="dpa.md",
            plan_tier="enterprise",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=True,
            precedence_rank=3,
        ),
        _ob(
            "of_partial_cure",
            doc="signed_order_form.md",
            plan_tier="enterprise",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=None,
            precedence_rank=4,
            overrides_explicitly=True,
        ),
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert all(w["dimension"] == "training" for w in bundle["witness_states"])


def test_21_order_form_cures_enterprise_leaves_developer_api_uncured() -> None:
    front = [
        _ob(
            "of_front_all_paid",
            doc="pricing.md",
            plan_tier="*",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "of_dpa_default",
            doc="dpa.md",
            plan_tier="*",
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=3,
        ),
        _ob(
            "of_enterprise_cure",
            doc="signed_order_form.md",
            plan_tier="enterprise",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=4,
            overrides_explicitly=True,
        ),
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    tiers = {w["plan_tier"] for w in bundle["witness_states"]}
    assert "enterprise" not in tiers
    assert "developer_api" in tiers


# ---------------------------------------------------------------------------
# Archetype 8: Vacuous & Missing-Provenance UNKNOWN Traps (Cases 22–33)
# ---------------------------------------------------------------------------


def test_22_empty_verbatim_quote_unknown() -> None:
    front = [_ob("f1", quote="", retention_hours_bound=0, bound_direction="eq")]
    gov = [_ob("g1", retention_hours_bound=0, bound_direction="eq", precedence_rank=3)]
    _assert_dual_verdict(front, gov, "UNKNOWN")


def test_23_whitespace_verbatim_quote_unknown() -> None:
    front = [_ob("f1", retention_hours_bound=0, bound_direction="eq")]
    gov = [_ob("g1", quote="   \n\t  ", retention_hours_bound=0, bound_direction="eq", precedence_rank=3)]
    _assert_dual_verdict(front, gov, "UNKNOWN")


def test_24_missing_doc_sha256_unknown() -> None:
    front = [_ob("f1", doc_sha256="", retention_hours_bound=0, bound_direction="eq")]
    gov = [_ob("g1", retention_hours_bound=0, bound_direction="eq", precedence_rank=3)]
    _assert_dual_verdict(front, gov, "UNKNOWN")


def test_25_invalid_start_line_zero_unknown() -> None:
    front = [_ob("f1", start_line=0, end_line=1, retention_hours_bound=0, bound_direction="eq")]
    gov = [_ob("g1", retention_hours_bound=0, bound_direction="eq", precedence_rank=3)]
    _assert_dual_verdict(front, gov, "UNKNOWN")


def test_26_inverted_line_span_unknown() -> None:
    front = [_ob("f1", retention_hours_bound=0, bound_direction="eq")]
    gov = [_ob("g1", start_line=20, end_line=10, retention_hours_bound=0, bound_direction="eq", precedence_rank=3)]
    _assert_dual_verdict(front, gov, "UNKNOWN")


def test_27_empty_front_claims_unknown() -> None:
    gov = [_ob("g1", retention_hours_bound=0, bound_direction="eq", precedence_rank=3)]
    _assert_dual_verdict([], gov, "UNKNOWN")


def test_28_empty_gov_obligations_unknown() -> None:
    front = [_ob("f1", retention_hours_bound=0, bound_direction="eq")]
    _assert_dual_verdict(front, [], "UNKNOWN")


def test_29_duplicate_obligation_id_unknown() -> None:
    front = [_ob("dup_id", retention_hours_bound=0, bound_direction="eq")]
    gov = [_ob("dup_id", retention_hours_bound=0, bound_direction="eq", precedence_rank=3)]
    _assert_dual_verdict(front, gov, "UNKNOWN")


def test_30_no_normative_assertions_unknown() -> None:
    front = [_ob("f1", retention_hours_bound=0, bound_direction="eq")]
    gov = [_ob("g_empty", precedence_rank=3)]
    _assert_dual_verdict(front, gov, "UNKNOWN")


def test_31_vacuous_zero_and_above_zero_unknown() -> None:
    front = [_ob("f1", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False)]
    gov = [
        _ob(
            "g_vacuous_eq0_above0",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=True,
            precedence_rank=3,
        )
    ]
    bundle = _assert_dual_verdict(front, gov, "UNKNOWN")
    assert "g_vacuous_eq0_above0" in bundle["vacuous_obligations"]


def test_32_vacuous_ge_720_and_forbids_above_zero_unknown() -> None:
    front = [_ob("f1", retention_hours_bound=0, bound_direction="eq")]
    gov = [
        _ob(
            "g_vacuous_ge720_no_above0",
            retention_hours_bound=720,
            bound_direction="ge",
            permits_retention_above_zero=False,
            precedence_rank=3,
        )
    ]
    bundle = _assert_dual_verdict(front, gov, "UNKNOWN")
    assert "g_vacuous_ge720_no_above0" in bundle["vacuous_obligations"]


def test_33_bound_without_direction_unknown() -> None:
    front = [_ob("f1", retention_hours_bound=0, bound_direction="eq")]
    gov = [_ob("g_missing_dir", retention_hours_bound=12, bound_direction=None, precedence_rank=3)]
    _assert_dual_verdict(front, gov, "UNKNOWN")


# ---------------------------------------------------------------------------
# Mutation Matrix: Deterministic Verdict Flips (Cases 34–42)
# ---------------------------------------------------------------------------


def test_34_mutation_precedence_rank_flips_carveout_to_contradiction() -> None:
    front = [
        _ob(
            "m_front",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            precedence_rank=0,
        )
    ]
    gov_base = _ob(
        "m_gov",
        retention_hours_bound=720,
        bound_direction="eq",
        permits_retention_above_zero=True,
        precedence_rank=3,
        overrides_explicitly=False,
    )
    _assert_dual_verdict(front, [gov_base], "CARVE-OUT")

    gov_same_rank = replace(gov_base, precedence_rank=0)
    _assert_dual_verdict(front, [gov_same_rank], "CONTRADICTION")


def test_35_mutation_overrides_explicitly_flips_contradiction_to_carveout() -> None:
    front = [_ob("m_front", permits_training=False, precedence_rank=2)]
    gov_base = _ob("m_gov", permits_training=True, precedence_rank=2, overrides_explicitly=False)
    _assert_dual_verdict(front, [gov_base], "CONTRADICTION")

    gov_override = replace(gov_base, overrides_explicitly=True)
    _assert_dual_verdict(front, [gov_override], "CARVE-OUT")


def test_36_mutation_permits_retention_above_zero_flips_carveout_to_consistent() -> None:
    front = [
        _ob(
            "m_front",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            precedence_rank=0,
        )
    ]
    gov_base = _ob(
        "m_gov",
        retention_hours_bound=24,
        bound_direction="le",
        permits_retention_above_zero=True,
        precedence_rank=3,
    )
    _assert_dual_verdict(front, [gov_base], "CARVE-OUT")

    gov_zero_ok = replace(gov_base, permits_retention_above_zero=False)
    _assert_dual_verdict(front, [gov_zero_ok], "CONSISTENT")


def test_37_mutation_permits_training_flips_consistent_to_carveout() -> None:
    front = [_ob("m_front", permits_training=False, precedence_rank=0)]
    gov_base = _ob("m_gov", actor="subprocessor", permits_training=False, precedence_rank=3)
    _assert_dual_verdict(front, [gov_base], "CONSISTENT")

    gov_train = replace(gov_base, permits_training=True)
    _assert_dual_verdict(front, [gov_train], "CARVE-OUT")


def test_38_mutation_bound_direction_le_ge_eq_flips_verdict() -> None:
    front = [
        _ob(
            "m_front",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            precedence_rank=0,
        )
    ]
    gov_le = _ob(
        "m_gov",
        retention_hours_bound=12,
        bound_direction="le",
        permits_retention_above_zero=None,
        precedence_rank=3,
    )
    _assert_dual_verdict(front, [gov_le], "CONSISTENT")

    gov_ge = replace(gov_le, bound_direction="ge")
    _assert_dual_verdict(front, [gov_ge], "CARVE-OUT")

    gov_eq = replace(gov_le, bound_direction="eq")
    _assert_dual_verdict(front, [gov_eq], "CARVE-OUT")


def test_39_top_rank_governing_internal_contradiction() -> None:
    front = [_ob("f_zdr", retention_hours_bound=0, bound_direction="eq", precedence_rank=0)]
    gov = [
        _ob("g_dpa_a", retention_hours_bound=0, bound_direction="eq", precedence_rank=3, overrides_explicitly=False),
        _ob("g_dpa_b", retention_hours_bound=720, bound_direction="eq", precedence_rank=3, overrides_explicitly=False),
    ]
    bundle = _assert_dual_verdict(front, gov, "CONTRADICTION")
    assert bundle["unsat_core"] == ["gov_ret_g_dpa_a", "gov_ret_g_dpa_b"]


def test_40_explicit_override_resolves_top_rank_internal_contradiction_to_carveout() -> None:
    front = [_ob("f_zdr", retention_hours_bound=0, bound_direction="eq", precedence_rank=0)]
    gov = [
        _ob("g_dpa_a", retention_hours_bound=0, bound_direction="eq", precedence_rank=3, overrides_explicitly=False),
        _ob("g_dpa_b", retention_hours_bound=720, bound_direction="eq", precedence_rank=3, overrides_explicitly=True),
    ]
    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert bundle["unsat_core"] == ["front_f_zdr", "gov_ret_g_dpa_b"]


def test_41_front_claims_internal_contradiction() -> None:
    front = [
        _ob("f_no_train", permits_training=False, precedence_rank=0),
        _ob("f_yes_train", permits_training=True, precedence_rank=0),
    ]
    gov = [_ob("g_ok", permits_training=False, precedence_rank=3)]
    bundle = _assert_dual_verdict(front, gov, "CONTRADICTION")
    assert bundle["unsat_core"] == ["front_f_no_train", "front_f_yes_train"]


def test_42_smtlib2_export_backtranslation_and_security_hygiene() -> None:
    front = [
        _ob(
            "f_hygiene",
            doc="trust.md",
            surface="api",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov = [
        _ob(
            "g_hygiene",
            doc="dpa.md",
            surface="api",
            trigger="safety_flag",
            retention_hours_bound=17520,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=False,
            precedence_rank=3,
            overrides_explicitly=True,
        )
    ]
    smt_text = export_smtlib2(front, gov)
    assert "(set-logic QF_LIA)" in smt_text
    assert "(assert (!" in smt_text
    assert ":named front_f_hygiene" in smt_text
    assert ":named gov_ret_g_hygiene" in smt_text

    bt = backtranslate_obligation(gov[0])
    assert "DPA / AI Addendum" in bt
    assert "up to 17520h" in bt
    assert "explicit override" in bt

    bundle = _assert_dual_verdict(front, gov, "CARVE-OUT")
    assert scan_text_blob("bundle_smtlib2", bundle["smtlib2"], []) == []
    assert scan_text_blob("bundle_bt", "\n".join(x["backtranslation"] for x in bundle["backtranslations"]), []) == []


def test_43_offline_no_z3_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import carveout.policy_verifier as pv

    front = [_ob("f_off", surface="api", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False)]
    gov = [
        _ob(
            "g_off",
            surface="api",
            trigger="safety_flag",
            retention_hours_bound=720,
            bound_direction="le",
            permits_retention_above_zero=True,
            precedence_rank=3,
            overrides_explicitly=True,
        )
    ]
    monkeypatch.setattr(pv, "z3", None)
    monkeypatch.setattr(pv, "HAS_Z3", False)

    res_opt = pv.verify_policy_bundle(front, gov, require_z3=False)
    assert res_opt["verdict"] == "CARVE-OUT"
    assert res_opt["enumerator_verdict"] == "CARVE-OUT"
    assert res_opt["z3_verdict"] == "SKIPPED_NO_Z3"
    assert res_opt["checker_agreement"] is None

    res_req = pv.verify_policy_bundle(front, gov, require_z3=True)
    assert res_req["verdict"] == "UNKNOWN"
    assert res_req["checker_agreement"] is False
