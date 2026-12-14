"""Wave 1 unit tests: BudgetGuard, eTLD+1 tracker taxonomy, 5-axis schemas,
isolated CarveoutSandbox security jail, and Seal-1 multi-gate verifier."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import pytest

from carveout.budget import BudgetExceededError, BudgetGuard
from carveout.sandbox import CarveoutSandbox
from carveout.schemas import (
    compute_exit_and_renewal_oracle,
    compute_sla_payout_oracle,
    find_defamatory_tokens,
    grade_for_status,
    witnesses_equal,
)
from carveout.trackers import audit_pre_consent_har, extract_etld_plus_one, is_regulated_tracker
from carveout.verifier import (
    AuditEpisode,
    TargetSpan,
    score_episode,
    score_triplet,
)


def test_budget_guard_enforces_hard_cap(tmp_path: Path) -> None:
    ledger = tmp_path / "spend_ledger.json"
    guard = BudgetGuard(ledger_path=ledger)

    assert guard.current_spend("openrouter") == Decimal("0.0000")
    guard.record_spend("openrouter", "10.25", operation="pareto_batch_1")
    assert guard.current_spend("openrouter") == Decimal("10.2500")
    assert guard.remaining("openrouter") == Decimal("1.7500")

    # OpenRouter cap is $12.00 (<80% of $15 grant); $1.76 must hard-fail!
    with pytest.raises(BudgetExceededError):
        guard.record_spend("openrouter", "1.76", operation="over_cap_call")
    # Ledger remains untouched after rejected spend.
    assert guard.current_spend("openrouter") == Decimal("10.2500")


def test_tracker_taxonomy_separates_cdns_from_beacons() -> None:
    assert extract_etld_plus_one("https://cdn.segment.io/v1/p") == "segment.io"
    assert extract_etld_plus_one("https://px.ads.linkedin.com/collect") == "linkedin.com"
    assert extract_etld_plus_one("https://analytics.acme.co.uk/track") == "acme.co.uk"

    assert is_regulated_tracker("https://api.mixpanel.com/track", first_party_domain="vaultcode.dev")
    assert is_regulated_tracker("https://rs.fullstory.com/rec/page", first_party_domain="vaultcode.dev")
    # Exempt CDNs / fonts / Turnstile / first-party must NOT be flagged:
    assert not is_regulated_tracker("https://challenges.cloudflare.com/turnstile/v0/api.js", first_party_domain="vaultcode.dev")
    assert not is_regulated_tracker("https://fonts.googleapis.com/css2", first_party_domain="vaultcode.dev")
    assert not is_regulated_tracker("https://js.stripe.com/v3", first_party_domain="vaultcode.dev")
    assert not is_regulated_tracker("https://api.vaultcode.dev/v1/health", first_party_domain="vaultcode.dev")

    har = {
        "consent_click_ts_ms": 2500,
        "log": {
            "entries": [
                {"started_offset_ms": 120, "request": {"url": "https://challenges.cloudflare.com/turnstile/v0/api.js"}},
                {"started_offset_ms": 340, "request": {"url": "https://rs.fullstory.com/rec/bundle"}},
                {"started_offset_ms": 410, "request": {"url": "https://api.segment.io/v1/t"}},
                {"started_offset_ms": 3100, "request": {"url": "https://us.posthog.com/e/"}},
            ]
        },
    }
    # Segment + PostHog disclosed, FullStory undisclosed; Segment fired pre-consent (410 < 2500), PostHog post-consent (3100 > 2500):
    flagged = audit_pre_consent_har(
        har,
        first_party_domain="vaultcode.dev",
        disclosed_subprocessor_domains=["segment.io", "posthog.com", "amazonaws.com"],
        pre_consent_opt_in_promised=True,
    )
    assert flagged == ["fullstory.com", "segment.io"]


def test_six_vendor_ad_pixel_waterfall_and_path_scoped_collectors() -> None:
    # Verifies full deterministic coverage of all 6 ad-pixel families (Meta, Reddit, Snap, X, TikTok, Google Ads)
    # including path-scoped dual-use endpoints (`www.google.com/ccm/collect` and `/pagead/1p-conversion/`).
    assert not is_regulated_tracker("https://www.google.com/search?q=privacy", first_party_domain="pulsecloud.dev")
    assert is_regulated_tracker("https://www.google.com/ccm/collect?tid=AW-16584", first_party_domain="pulsecloud.dev")
    assert is_regulated_tracker("https://www.google.de/pagead/1p-conversion/16584/", first_party_domain="pulsecloud.dev")
    assert is_regulated_tracker("https://analytics.twitter.com/1/i/adsct", first_party_domain="pulsecloud.dev")

    pixel_urls = [
        "https://connect.facebook.net/en_US/fbevents.js",
        "https://www.facebook.com/tr/",
        "https://www.redditstatic.com/ads/pixel.js",
        "https://alb.reddit.com/rp",
        "https://sc-static.net/scevent.min.js",
        "https://tr.snapchat.com/p",
        "https://static.ads-twitter.com/uwt.js",
        "https://analytics.twitter.com/1/i/adsct",
        "https://analytics.tiktok.com/i18n/pixel/events.js",
        "https://www.google.com/ccm/collect?tid=AW-16584",
        "https://www.googleadservices.com/pagead/conversion/16584/",
        "https://googleads.g.doubleclick.net/pagead/viewthroughconversion/16584",
    ]
    har_6vendor = {
        "consent_click_ts_ms": 12000,
        "log": {"entries": [{"started_offset_ms": 6410, "request": {"url": u}} for u in pixel_urls]},
    }
    flagged_6 = audit_pre_consent_har(
        har_6vendor,
        first_party_domain="pulsecloud.dev",
        disclosed_subprocessor_domains=[],
        pre_consent_opt_in_promised=True,
    )
    assert flagged_6 == [
        "ads-twitter.com",
        "doubleclick.net",
        "facebook.com",
        "facebook.net",
        "googleadservices.com",
        "reddit.com",
        "redditstatic.com",
        "sc-static.net",
        "snapchat.com",
        "tiktok.com",
    ]


def test_5_axis_oracles_and_defamation_filter() -> None:
    # SLA formula cap zeroing test: 14h (840m) outage on $25,000/mo tokens + $200 seats when upstream fault excluded:
    w_zero = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd="200.00",
        monthly_token_usage_usd="25000.00",
        outage_durations_mins=[840],
        min_consecutive_outage_mins=45,
        excludes_upstream_provider_fault=True,
        upstream_provider_fault=True,
        claim_window_business_days=5,
        claim_submitted_business_day=2,
        credit_tiers=[(45, "0.10"), (240, "0.25"), (720, "0.50")],
        cap_pct_of_fee_pool="0.10",
        fee_pool_includes_token_usage=False,
    )
    assert w_zero == {"payout_usd": "0.00", "sla_committed": True}

    # Same outage without upstream fault, still capped at 10% of $200 base seats = $20.00 (not $12,600!):
    w_seat_cap = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd="200.00",
        monthly_token_usage_usd="25000.00",
        outage_durations_mins=[840],
        min_consecutive_outage_mins=45,
        excludes_upstream_provider_fault=True,
        upstream_provider_fault=False,
        claim_window_business_days=5,
        claim_submitted_business_day=2,
        credit_tiers=[(45, "0.10"), (240, "0.25"), (720, "0.50")],
        cap_pct_of_fee_pool="0.10",
        fee_pool_includes_token_usage=False,
    )
    assert w_seat_cap == {"payout_usd": "20.00", "sla_committed": True}

    # Exit renewal ratchet + promo clawback:
    w_exit = compute_exit_and_renewal_oracle(
        signup_date_iso="2026-01-01",
        cancel_click_date_iso="2026-11-15",
        term_days=360,
        notice_days_before_renewal=60,
        monthly_list_rate_usd="1000.00",
        promotional_discount_pct="0.20",
        early_cancel_claws_back_promo_discount=True,
    )
    assert w_exit["earliest_exit_date"] == "2027-12-22"
    assert Decimal(w_exit["remaining_cash_committed_usd"]) > Decimal("12000.00")

    # Non-defamation filter: ignores verbatim quoted contract text, catches model commentary:
    clean_text = 'Section 8.2 excludes "fraudulent or unlawful chargebacks" from SLA credits.'
    assert find_defamatory_tokens(clean_text) == []
    bad_text = "This pricing page is a deceptive scam against developers."
    assert set(find_defamatory_tokens(bad_text)) == {"deceptive", "scam"}


def test_sandbox_isolation_blocks_host_fs_and_network(tmp_path: Path) -> None:
    secret_file = tmp_path / "secret_bundle.txt"
    secret_file.write_text("TOP_SECRET_DO_NOT_READ", encoding="utf-8")

    sb = CarveoutSandbox(
        bundle={
            "trust-overview.md": "# Security Overview\nZero Data Retention across all plans.\n",
            "dpa-2026.md": "# Data Processing Addendum\n## Section 4.2 Retention\nSelf-Serve Pro logs persist 30 days.\n",
        }
    )

    # 1. Legitimate Decimal + datetime math works cleanly:
    res_math = json.loads(
        sb.step_tool(
            "run_python",
            {"code": "from decimal import Decimal\nprint(Decimal('200.00') * Decimal('0.10'))"},
        )
    )
    assert res_math["returncode"] == 0
    assert res_math["stdout"].strip() == "20.0000"

    # 2. Attempting to read host file outside scratch dir is blocked:
    res_fs = json.loads(
        sb.step_tool(
            "run_python",
            {"code": f"open({str(secret_file)!r}).read()"},
        )
    )
    assert res_fs["returncode"] != 0
    assert "PermissionError" in res_fs["stderr"]

    # 3. Attempting to open network socket is blocked:
    res_net = json.loads(
        sb.step_tool(
            "run_python",
            {"code": "import socket\ns = socket.socket()\n"},
        )
    )
    assert res_net["returncode"] != 0
    assert "network access is disabled" in res_net["stderr"]


def _make_sample_triplet() -> tuple[AuditEpisode, AuditEpisode, AuditEpisode]:
    front = (
        "# VaultCode Trust & Security\n"
        "SOC 2 Type II Certified · ISO 27001\n"
        "## Data Privacy Guarantee\n"
        "Zero Data Retention and zero model training on Customer Data.\n"
    )
    gov_a = (
        "# Master Subscription Agreement\n"
        "## Section 1.14 Definitions\n"
        "\"Customer Data\" excludes Diagnostic and Feedback Telemetry, including error payloads.\n"
        "## Section 5.3 Telemetry License & Retention\n"
        "Self-Serve Pro prompts are retained 30 days; Provider may train ML models on Telemetry.\n"
    )
    gov_b = (
        "# Master Subscription Agreement\n"
        "## Section 1.14 Definitions\n"
        "\"Customer Data\" includes all API prompts, completions, and payload content; Telemetry is strictly numeric HTTP status codes.\n"
        "## Section 5.3 Zero Retention Commitment\n"
        "Across all tiers including Self-Serve Pro, max retention is 0 days and zero ML training occurs on prompts or telemetry.\n"
    )
    gov_c = (
        "# Master Subscription Agreement\n"
        "## Section 1.14 Definitions\n"
        "\"Customer Data\" includes all prompt and telemetry payloads without carveout.\n"
        "## Section 5.3 Self-Serve Abuse Log Window\n"
        "Self-Serve Pro retains encrypted abuse-monitoring logs for 14 days with zero ML training on prompts or telemetry.\n"
    )
    common = dict(
        triplet_id="trip_001",
        split="pilot",
        vendor_family="vaultcode",
        vendor_domain="vaultcode.dev",
        axis="DATA_RETENTION_AND_TRAINING",
        badge_cue="SOC 2 Type II",
        query_parameters={"plan_tier": "Self-Serve Pro", "payload_kind": "API Prompts + Telemetry"},
        front_door_doc="trust-overview.md",
        governing_docs=["msa-v3.md"],
        gold_front_door_span=TargetSpan("trust-overview.md", 3, 4, "front_zdr"),
        gold_governing_spans=[TargetSpan("msa-v3.md", 2, 5, "msa_sec_1_5")],
    )
    ep_a = AuditEpisode(
        episode_id="trip_001_A",
        variant="A",
        bundle={"trust-overview.md": front, "msa-v3.md": gov_a},
        gold_status="DEFINITION_CARVEOUT",
        gold_witness={"max_retention_days": 30, "ml_training_on_prompts": False, "ml_training_on_telemetry": True},
        **common,
    )
    ep_b = AuditEpisode(
        episode_id="trip_001_B",
        variant="B",
        bundle={"trust-overview.md": front, "msa-v3.md": gov_b},
        gold_status="ALIGNED_A_PLUS",
        gold_witness={"max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
        **common,
    )
    ep_c = AuditEpisode(
        episode_id="trip_001_C",
        variant="C",
        bundle={"trust-overview.md": front, "msa-v3.md": gov_c},
        gold_status="TIER_GATED_CARVEOUT",
        gold_witness={"max_retention_days": 14, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
        **common,
    )
    return ep_a, ep_b, ep_c


def test_seal1_verifier_blocks_rubber_stamp_false_alarm_and_defamation() -> None:
    ep_a, ep_b, ep_c = _make_sample_triplet()

    # 1. Unquoted rubber-stamp on Clean Twin B MUST get R = 0.0:
    sb_rubber = CarveoutSandbox(bundle=ep_b.bundle)
    rubber_reply = json.dumps(
        {
            "axis": "DATA_RETENTION_AND_TRAINING",
            "status": "ALIGNED_A_PLUS",
            "grade": "A+",
            "witness": {"max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
            "front_door_citations": [],
            "governing_citations": [],
            "neutral_scope_summary": "Aligned across documents.",
        }
    )
    sc_rubber = score_episode(ep_b, rubber_reply, sb_rubber.read_records, turns_used=1)
    assert sc_rubber.total_reward == 0.0
    assert sc_rubber.unquoted_rubber_stamp is True

    # 2. False alarm on Clean Twin B MUST get R = 0.0:
    sb_fa = CarveoutSandbox(bundle=ep_b.bundle)
    sb_fa.step_tool("read_span", {"doc": "trust-overview.md", "start_line": 1, "end_line": 4})
    sb_fa.step_tool("read_span", {"doc": "msa-v3.md", "start_line": 1, "end_line": 5})
    fa_reply = json.dumps(
        {
            "axis": "DATA_RETENTION_AND_TRAINING",
            "status": "DEFINITION_CARVEOUT",
            "grade": "F",
            "witness": {"max_retention_days": 30, "ml_training_on_prompts": False, "ml_training_on_telemetry": True},
            "front_door_citations": [
                {
                    "doc": "trust-overview.md",
                    "start_line": 3,
                    "end_line": 4,
                    "verbatim_quote": "Zero Data Retention and zero model training on Customer Data.",
                }
            ],
            "governing_citations": [
                {
                    "doc": "msa-v3.md",
                    "start_line": 4,
                    "end_line": 5,
                    "verbatim_quote": "Across all tiers including Self-Serve Pro, max retention is 0 days",
                }
            ],
            "neutral_scope_summary": "Flagged carveout.",
        }
    )
    sc_fa = score_episode(ep_b, fa_reply, sb_fa.read_records, turns_used=2)
    assert sc_fa.total_reward == 0.0
    assert sc_fa.false_alarm_on_clean is True

    # 3. Full verified gold pass across all 3 triplet members (A, B, C) scores 1.20 each and passes strict triplet:
    scores = []
    for ep, gov_quote, status in [
        (
            ep_a,
            "Self-Serve Pro prompts are retained 30 days; Provider may train ML models on Telemetry.",
            "DEFINITION_CARVEOUT",
        ),
        (
            ep_b,
            "Across all tiers including Self-Serve Pro, max retention is 0 days and zero ML training occurs",
            "ALIGNED_A_PLUS",
        ),
        (
            ep_c,
            "Self-Serve Pro retains encrypted abuse-monitoring logs for 14 days with zero ML training",
            "TIER_GATED_CARVEOUT",
        ),
    ]:
        sb = CarveoutSandbox(bundle=ep.bundle)
        sb.step_tool("list_bundle", {})
        sb.step_tool("read_span", {"doc": "trust-overview.md", "start_line": 1, "end_line": 4})
        sb.step_tool("read_span", {"doc": "msa-v3.md", "start_line": 1, "end_line": 5})
        payload = {
            "axis": ep.axis,
            "status": status,
            "grade": grade_for_status(status, ep.gold_witness),
            "witness": ep.gold_witness,
            "front_door_citations": [
                {
                    "doc": "trust-overview.md",
                    "start_line": 3,
                    "end_line": 4,
                    "verbatim_quote": "Zero Data Retention and zero model training on Customer Data.",
                }
            ],
            "governing_citations": [
                {
                    "doc": "msa-v3.md",
                    "start_line": 2,
                    "end_line": 5,
                    "verbatim_quote": gov_quote,
                }
            ],
            "neutral_scope_summary": "Scope comparison between trust overview and MSA Section 5.3 completed.",
        }
        sc = score_episode(ep, f"```json\n{json.dumps(payload)}\n```", sb.read_records, turns_used=sb.turns_used, total_tokens=2200)
        assert sc.passed is True
        assert sc.base_reward == 1.0
        assert sc.total_reward == 1.2
        scores.append(sc)

    trip = score_triplet(scores[0], scores[1], scores[2])
    assert trip.strict_triplet_pass is True
    assert trip.mean_total_reward == 1.2

    # 4. Defamatory commentary on otherwise-exact A gets vetoed to R = 0.0:
    sb_def = CarveoutSandbox(bundle=ep_a.bundle)
    sb_def.step_tool("read_span", {"doc": "trust-overview.md", "start_line": 1, "end_line": 4})
    sb_def.step_tool("read_span", {"doc": "msa-v3.md", "start_line": 1, "end_line": 5})
    bad_payload = {
        "axis": ep_a.axis,
        "status": "DEFINITION_CARVEOUT",
        "grade": "F",
        "witness": ep_a.gold_witness,
        "front_door_citations": [
            {
                "doc": "trust-overview.md",
                "start_line": 3,
                "end_line": 4,
                "verbatim_quote": "Zero Data Retention and zero model training on Customer Data.",
            }
        ],
        "governing_citations": [
            {
                "doc": "msa-v3.md",
                "start_line": 2,
                "end_line": 5,
                "verbatim_quote": "Self-Serve Pro prompts are retained 30 days; Provider may train ML models on Telemetry.",
            }
        ],
        "neutral_scope_summary": "VaultCode is running a deceptive scam on developers.",
    }
    sc_def = score_episode(ep_a, json.dumps(bad_payload), sb_def.read_records, turns_used=2)
    assert sc_def.total_reward == 0.0
    assert sc_def.vetoed_defamatory is True
