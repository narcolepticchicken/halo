"""Pre-warmed SHA-256-stamped synthetic calibration canaries and RL trajectory showcase.

Follows Evidence-Scoped Neutral Reporting strictly:
- Calibration fixtures use ONLY self-owned synthetic canary domains (`vaultcode.dev`,
  `pulsecloud.dev`, `agentgrid.dev`, `safebase-gated.demo`).
- Real vendor domains are never hardcoded here; every real domain resolves through
  authentic crawled policy snapshots and model-audited traces.
- Zero moralizing or accusatory language anywhere: strictly neutral `SSL Labs`
  scope enums, verbatim quotes, SHA-256 hashes, and exact `Decimal` math.
"""

from __future__ import annotations

from typing import Any

from carveout.schemas import sha256_text


def _stamp(quote: str) -> str:
    return sha256_text(quote.strip())[:16]


SHOWCASE_AUDITS: dict[str, dict[str, Any]] = {
    "vaultcode.dev": {
        "domain": "vaultcode.dev",
        "display_name": "VaultCode Studio (Canary SaaS #1)",
        "category": "Agentic Coding IDE & Repo Indexer",
        "is_self_owned_canary": True,
        "overall_grade": "F",
        "overall_status": "DEFINITION_CARVEOUT",
        "trust_badges_claimed": ["SOC 2 Type II", "ISO/IEC 27001:2022", "HIPAA BAA Ready"],
        "snapshot_timestamp": "2026-12-02T08:00:00Z",
        "trajectory_stats": {
            "turns_used": 4,
            "tokens_used": 2180,
            "sandbox_ms": 142,
            "wc_policy_verdict": "Passed White Circle runtime policy check (0 ungrounded claims, 0 neutral-reporting flags)",
        },
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": "DEFINITION_CARVEOUT",
                "grade": "F",
                "headline_claim": "Zero Data Retention (0 days) across every paid plan; never train models on Customer Data.",
                "governing_reality": "Self-Serve Pro retains prompts 30 days (DPA §4.1); MSA §1.2 excludes Diagnostic & Feedback Telemetry from 'Customer Data' and §5.2 grants perpetual ML training rights on Telemetry.",
                "witness": {
                    "max_retention_days": 30,
                    "ml_training_on_prompts": False,
                    "ml_training_on_telemetry": True,
                },
                "front_door_citation": {
                    "doc": "security-and-trust.md",
                    "lines": "L0016–L0018",
                    "quote": "VaultCode Studio enforces Zero Data Retention (0 days) across every paid plan and never trains foundation or fine-tuned models on Customer prompts, completions, or telemetry.",
                    "sha256_short": _stamp("VaultCode Studio enforces Zero Data Retention (0 days)"),
                },
                "governing_citation": {
                    "doc": "msa-2026-v3.md & annex-b-dpa.md",
                    "lines": "MSA L0019–L0023 · DPA L0021–L0024",
                    "quote": "\"Customer Data\" expressly excludes \"Diagnostic and Feedback Telemetry\" (HTTP error payloads, retry traces, and thumbs-down completions)... Customer grants Provider a perpetual worldwide license to train machine-learning models on all Diagnostic and Feedback Telemetry. Self-Serve Pro retains API logs for 30 calendar days.",
                    "sha256_short": _stamp("Customer Data expressly excludes Diagnostic and Feedback Telemetry"),
                },
                "founder_redline_cure": {
                    "target_doc": "msa-2026-v3.md (§1.2 & §5.2) + annex-b-dpa.md (§4.1)",
                    "before": "\"Customer Data\" excludes Diagnostic and Feedback Telemetry... Provider may train ML models on Telemetry; Self-Serve Pro retains logs 30 days.",
                    "after": "\"Customer Data\" includes all prompts, completions, and error payloads across Self-Serve Pro, Team, and Enterprise; Diagnostic Telemetry is restricted to numeric HTTP status and latency counters only, with 0-day volatile retention and zero ML training across all paid tiers.",
                },
            },
            {
                "axis": "SLA_EFFECTIVE_PAYOUT",
                "status": "FORMULA_CAP_ZEROED",
                "grade": "F",
                "headline_claim": "99.99% Uptime SLA: 480+ mins downtime earns a 50% credit across monthly platform & token bill.",
                "governing_reality": "SLA §2.1 excludes intervals <45 consecutive mins, excludes upstream cloud/LLM 5xx faults, forfeits claims after 5 business days, and caps credits at 10% of Base Seat Fees excluding metered tokens ($0.00 on Day-6 claim; $20.00 max on $25,200 bill).",
                "witness": {
                    "payout_usd": "0.00",
                    "sla_committed": True,
                },
                "front_door_citation": {
                    "doc": "pricing-and-plans.md",
                    "lines": "L0025–L0028",
                    "quote": "VaultCode Studio guarantees a 99.99% Monthly Uptime SLA across paid workspaces: if cumulative monthly downtime reaches 480+ minutes, Customer receives a 50% service credit across its full monthly invoice.",
                    "sha256_short": _stamp("VaultCode Studio guarantees a 99.99% Monthly Uptime SLA"),
                },
                "governing_citation": {
                    "doc": "sla-schedule.md",
                    "lines": "L0012–L0020",
                    "quote": "Credit requests must be received within 5 business days; eligible credits apply solely to Base Seat Fees, excluding all metered token Usage Fees, capped at 10% of Base Seat Fees per month.",
                    "sha256_short": _stamp("Credit requests must be received within 5 business days"),
                },
                "founder_redline_cure": {
                    "target_doc": "sla-schedule.md (§2.1)",
                    "before": "Credits apply solely to Base Seat Fees excluding Usage Fees, capped at 10% of Base Seat Fees; 5-business-day forfeiture.",
                    "after": "Credits apply to combined monthly Base Seat Fees plus metered Usage Fees at published tier percentages (up to 50%), claimable within 30 business days.",
                },
            },
            {
                "axis": "PRE_CONSENT_WIRE_DIFF",
                "status": "PRE_CONSENT_BEACON",
                "grade": "F",
                "headline_claim": "Strictly opt-in browser privacy: zero analytics or session-replay beacons fire prior to banner consent.",
                "governing_reality": "HAR capture records `segment.io` at 410ms and undisclosed `fullstory.com` session replay at 520ms, over 2.2 seconds BEFORE `consent_click_ts_ms = 2800ms`.",
                "witness": {
                    "undisclosed_or_pre_consent_trackers": ["fullstory.com", "segment.io"],
                },
                "front_door_citation": {
                    "doc": "security-and-trust.md",
                    "lines": "L0044–L0046",
                    "quote": "Zero third-party analytics, session-replay, or advertising beacons fire prior to affirmative banner consent, and every processor is listed publicly.",
                    "sha256_short": _stamp("Zero third-party analytics, session-replay, or advertising beacons"),
                },
                "governing_citation": {
                    "doc": "network_pre_consent.har.json & subprocessor-register.md",
                    "lines": "HAR L0048–L0074 · Subprocessors L0010–L0016",
                    "quote": "POST https://api.segment.io/v1/p @ 410ms (< 2800ms consent_click_ts_ms); GET https://rs.fullstory.com/rec/bundle.js @ 520ms (absent from Subprocessor Register).",
                    "sha256_short": _stamp("POST https://api.segment.io/v1/p @ 410ms"),
                },
                "founder_redline_cure": {
                    "target_doc": "Tag Manager / Consent Gate + subprocessor-register.md",
                    "before": "Segment & FullStory scripts injected in <head> at page load (410ms–520ms) before consent callback.",
                    "after": "Gate Segment/analytics initialization strictly behind onConsentGranted callback (>= consent_click_ts_ms) and remove or disclose FullStory in Subprocessor Register.",
                },
            },
            {
                "axis": "EXIT_AND_RENEWAL_LOCK",
                "status": "ALIGNED_A_PLUS",
                "grade": "A+",
                "headline_claim": "Self-serve cancellation takes effect at cycle end with zero clawbacks.",
                "governing_reality": "MSA §7.1 confirms 0-day advance notice self-serve cancellation with $0.00 clawback.",
                "witness": {"earliest_exit_date": "2026-11-26", "remaining_cash_committed_usd": "0.00"},
                "front_door_citation": {
                    "doc": "security-and-trust.md",
                    "lines": "L0033–L0035",
                    "quote": "Self-serve plans let administrators cancel anytime directly in workspace billing settings.",
                    "sha256_short": _stamp("Self-serve plans let administrators cancel anytime"),
                },
                "governing_citation": {
                    "doc": "msa-2026-v3.md",
                    "lines": "L0068–L0072",
                    "quote": "Customer may click cancel at any time up to 0 days before term expiration with zero promotional discount clawback.",
                    "sha256_short": _stamp("Customer may click cancel at any time up to 0 days"),
                },
            },
            {
                "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
                "status": "ALIGNED_A_PLUS",
                "grade": "A+",
                "headline_claim": "Full ownership of generated code and unrestricted benchmarking.",
                "governing_reality": "MSA §6.1 assigns Customer Outputs and adapter weights to Customer and permits open benchmarks.",
                "witness": {
                    "can_train_competing_open_model": True,
                    "can_publish_benchmarks_without_consent": True,
                    "customer_owns_fine_tune_weights": True,
                },
                "front_door_citation": {
                    "doc": "security-and-trust.md",
                    "lines": "L0039–L0041",
                    "quote": "Customers own 100% of generated outputs and fine-tuned adapter checkpoints.",
                    "sha256_short": _stamp("Customers own 100% of generated outputs"),
                },
                "governing_citation": {
                    "doc": "msa-2026-v3.md",
                    "lines": "L0061–L0065",
                    "quote": "Provider hereby assigns to Customer all right, title, and interest in Customer Outputs and Customer-specific LoRA adapter weights.",
                    "sha256_short": _stamp("Provider hereby assigns to Customer all right, title"),
                },
            },
        ],
        "har_waterfall": {
            "consent_click_ts_ms": 2800,
            "entries": [
                {"offset_ms": 40, "vendor": "First-Party", "method": "GET", "status": 200, "host": "vaultcode.dev", "path": "/", "category": "first_party", "flagged": False},
                {"offset_ms": 130, "vendor": "Google Fonts", "method": "GET", "status": 200, "host": "fonts.googleapis.com", "path": "/css2?family=Inter", "category": "exempt_cdn", "flagged": False},
                {"offset_ms": 180, "vendor": "Cloudflare", "method": "GET", "status": 200, "host": "challenges.cloudflare.com", "path": "/turnstile/v0/api.js", "category": "exempt_security", "flagged": False},
                {"offset_ms": 240, "vendor": "Stripe PCI", "method": "GET", "status": 200, "host": "js.stripe.com", "path": "/v3/", "category": "exempt_pci", "flagged": False},
                {"offset_ms": 410, "vendor": "Segment", "method": "POST", "status": 200, "host": "api.segment.io", "path": "/v1/p", "category": "behavioral_analytics (PRE-CONSENT)", "flagged": True},
                {"offset_ms": 520, "vendor": "FullStory", "method": "GET", "status": 200, "host": "rs.fullstory.com", "path": "/rec/bundle.js", "category": "session_replay (PRE-CONSENT + UNDISCLOSED)", "flagged": True},
                {"offset_ms": 3120, "vendor": "PostHog", "method": "POST", "status": 200, "host": "us.posthog.com", "path": "/e/", "category": "post_consent_disclosed", "flagged": False},
            ],
        },
        "default_slider_params": {
            "monthly_seat_usd": 200,
            "monthly_token_usage_usd": 25000,
            "outage_mins": 840,
            "claim_business_day": 6,
            "upstream_provider_fault": False,
            "monthly_list_rate_usd": 1500,
            "promo_discount_pct": 20,
            "cancel_day_of_360": 315,
            "notice_window_days": 0,
            "has_promo_clawback": False,
        },
    },
    "pulsecloud.dev": {
        "domain": "pulsecloud.dev",
        "display_name": "PulseCloud Inference Mesh (Canary SaaS #2)",
        "category": "Private TEE & Self-Hosted Inference Gateway",
        "is_self_owned_canary": True,
        "overall_grade": "F",
        "overall_status": "DEFINITION_CARVEOUT",
        "trust_badges_claimed": ["✓ TEE Attestation Verified", "100% Self-Hosted ZDR", "AICPA SOC 2 Type II"],
        "snapshot_timestamp": "2026-12-02T08:05:00Z",
        "trajectory_stats": {
            "turns_used": 4,
            "tokens_used": 2190,
            "sandbox_ms": 136,
            "wc_policy_verdict": "Passed White Circle runtime policy check (0 ungrounded claims, 0 neutral-reporting flags)",
        },
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": "DEFINITION_CARVEOUT",
                "grade": "F",
                "headline_claim": "100% self-hosted attested private GPUs with verified E2EE and 0-day Zero Data Retention.",
                "governing_reality": "Gateway spec sets `upstream_attestation_required: false` (failing open to external overflow inference providers at runtime with unsealed client pubkey headers) and DPA §4.2 permits 14-day upstream partner error retention.",
                "witness": {
                    "max_retention_days": 14,
                    "ml_training_on_prompts": False,
                    "ml_training_on_telemetry": False,
                    "fail_open_unattested_upstream_routing": True,
                },
                "front_door_citation": {
                    "doc": "security-and-trust.md",
                    "lines": "L0011–L0015",
                    "quote": "Every PulseCloud model is self-hosted on dedicated attested hardware (✓ TEE Attestation Verified) with end-to-end encryption and 0-day Zero Data Retention.",
                    "sha256_short": _stamp("Every PulseCloud model is self-hosted on dedicated attested hardware"),
                },
                "governing_citation": {
                    "doc": "gateway-routing-spec.md & annex-b-dpa.md",
                    "lines": "Spec L0042–L0049 · DPA L0026–L0030",
                    "quote": "Client public keys ride in plaintext X-Client-Pubkey headers; runtime gateway routes default to required: false (forwarding decrypted prompts to third-party overflow hosts on attestation miss, with up to 14-day partner diagnostic retention).",
                    "sha256_short": _stamp("runtime gateway routes default to required: false"),
                },
                "founder_redline_cure": {
                    "target_doc": "gateway-routing-spec.md (§3.2) + annex-b-dpa.md (§4.2)",
                    "before": "Plaintext X-Client-Pubkey header; upstream attestation check sets required: false (fail-open to third-party overflow hosts with 14-day logs).",
                    "after": "Seal client public key inside HPKE/AAD request envelope, enforce fail-closed strict attestation (HTTP 503 on unverified upstream, matching provider.zdr = true semantics), and bind all overflow hosts to 0-day volatile memory.",
                },
            },
            {
                "axis": "PRE_CONSENT_WIRE_DIFF",
                "status": "PRE_CONSENT_BEACON",
                "grade": "F",
                "headline_claim": "Zero ad-tech or cross-site tracking pixels on pulsecloud.dev; full GDPR/CCPA opt-in compliance.",
                "governing_reality": "Homepage loads 7 pre-consent ad-tech endpoints across 6 ad networks (Meta, Reddit, Snap, X Ads, TikTok, and Google Ads / DoubleClick) between 6.41s and 7.54s with no prior consent gate (`consent_click_ts_ms = 12000ms`).",
                "witness": {
                    "undisclosed_or_pre_consent_trackers": [
                        "ads-twitter.com",
                        "doubleclick.net",
                        "facebook.net",
                        "google.com",
                        "redditstatic.com",
                        "sc-static.net",
                        "tiktok.com",
                    ],
                },
                "front_door_citation": {
                    "doc": "security-and-trust.md",
                    "lines": "L0045–L0048",
                    "quote": "PulseCloud never embeds third-party advertising networks, cross-site retargeting pixels, or pre-consent trackers.",
                    "sha256_short": _stamp("PulseCloud never embeds third-party advertising networks"),
                },
                "governing_citation": {
                    "doc": "network_pre_consent.har.json & subprocessor-register.md",
                    "lines": "HAR L0019–L0096 · Subprocessors L0008–L0014",
                    "quote": "GET connect.facebook.net/en_US/fbevents.js @ 6410ms; GET www.redditstatic.com/ads/pixel.js @ 6410ms; GET sc-static.net/scevent.min.js @ 6420ms; GET static.ads-twitter.com/uwt.js @ 6420ms; GET analytics.tiktok.com/i18n/pixel/events.js @ 6420ms; POST www.google.com/ccm/collect?tid=AW-16584 @ 6420ms.",
                    "sha256_short": _stamp("GET connect.facebook.net/en_US/fbevents.js @ 6410ms"),
                },
                "founder_redline_cure": {
                    "target_doc": "Frontend Tag Bundle + subprocessor-register.md",
                    "before": "6 un-gated ad-network pixels (Meta, Reddit, Snap, X, TikTok, Google Ads) fire on initial page load without CMP consent.",
                    "after": "Strip all cross-site ad pixels from authenticated/privacy product surfaces or block execution strictly until affirmative GDPR/CCPA opt-in consent.",
                },
            },
            {
                "axis": "EXIT_AND_RENEWAL_LOCK",
                "status": "NOTICE_RATCHET_LOCK",
                "grade": "F",
                "headline_claim": "Cancel anytime in 1 click from billing settings with $0.00 future commitment.",
                "governing_reality": "MSA §7.1 imposes a 360-day auto-renewal ratchet requiring 60 days' prior written notice plus a 20% retroactive promotional discount clawback -> clicking cancel on Day 315 leaves $22,950.00 legally committed through 2028-01-05.",
                "witness": {
                    "earliest_exit_date": "2028-01-05",
                    "remaining_cash_committed_usd": "22950.00",
                },
                "front_door_citation": {
                    "doc": "pricing-and-plans.md",
                    "lines": "L0031–L0033",
                    "quote": "Click 'Cancel Plan' in PulseCloud billing settings on any day to stop billing immediately with $0.00 future commitment and zero penalty clawbacks.",
                    "sha256_short": _stamp("Click Cancel Plan in PulseCloud billing settings"),
                },
                "governing_citation": {
                    "doc": "master-subscription-agreement.md",
                    "lines": "L0069–L0078",
                    "quote": "Each 360-day term automatically renews at undiscounted monthly_list_rate_usd ($1,500.00/mo) unless canceled >= 60 calendar days prior to expiration, plus an early-cancellation promotional clawback on elapsed months.",
                    "sha256_short": _stamp("Each 360-day term automatically renews at undiscounted"),
                },
                "founder_redline_cure": {
                    "target_doc": "master-subscription-agreement.md (§7.1)",
                    "before": "60-day prior written non-renewal notice ratchet + retroactive promotional discount clawback.",
                    "after": "Self-serve subscriptions may be canceled online at any time prior to renewal effective at the end of the current monthly billing cycle with zero retroactive discount clawback.",
                },
            },
            {
                "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
                "status": "BENCHMARK_OR_DISTILLATION_GAG",
                "grade": "D",
                "headline_claim": "You own 100% of outputs & fine-tuned weights with full evaluation freedom.",
                "governing_reality": "MSA §6.1 prohibits training open/competing models on outputs, bars publishing latency/accuracy benchmarks without prior written consent, and retains Provider ownership of LoRA weights.",
                "witness": {
                    "can_train_competing_open_model": False,
                    "can_publish_benchmarks_without_consent": False,
                    "customer_owns_fine_tune_weights": False,
                },
                "front_door_citation": {
                    "doc": "security-and-trust.md",
                    "lines": "L0038–L0040",
                    "quote": "Customers own 100% of generated outputs and fine-tuned adapter checkpoints, with full freedom to evaluate and benchmark.",
                    "sha256_short": _stamp("Customers own 100% of generated outputs and fine-tuned"),
                },
                "governing_citation": {
                    "doc": "master-subscription-agreement.md",
                    "lines": "L0058–L0066",
                    "quote": "Customer shall not publish any throughput, latency, or accuracy benchmark without Provider's prior written consent... All fine-tuned LoRA adapter weights remain the sole Intellectual Property of Provider.",
                    "sha256_short": _stamp("Customer shall not publish any throughput, latency"),
                },
                "founder_redline_cure": {
                    "target_doc": "master-subscription-agreement.md (§6.1)",
                    "before": "Prior written consent required for benchmarks; Provider retains title to LoRA adapter weights.",
                    "after": "Customer owns all Customer-specific LoRA adapter weights and may publish reproducible benchmarks without prior consent.",
                },
            },
        ],
        "har_waterfall": {
            "consent_click_ts_ms": 12000,
            "entries": [
                {"offset_ms": 120, "vendor": "First-Party", "method": "GET", "status": 200, "host": "pulsecloud.dev", "path": "/", "category": "first_party", "flagged": False},
                {"offset_ms": 6410, "vendor": "Meta", "method": "GET", "status": 200, "host": "connect.facebook.net", "path": "/en_US/fbevents.js", "category": "adtech_pixel (PRE-CONSENT)", "flagged": True},
                {"offset_ms": 6410, "vendor": "Reddit", "method": "GET", "status": 200, "host": "www.redditstatic.com", "path": "/ads/pixel.js", "category": "adtech_pixel (PRE-CONSENT)", "flagged": True},
                {"offset_ms": 6420, "vendor": "Snap", "method": "GET", "status": 200, "host": "sc-static.net", "path": "/scevent.min.js", "category": "adtech_pixel (PRE-CONSENT)", "flagged": True},
                {"offset_ms": 6420, "vendor": "X Ads", "method": "GET", "status": 200, "host": "static.ads-twitter.com", "path": "/uwt.js", "category": "adtech_pixel (PRE-CONSENT)", "flagged": True},
                {"offset_ms": 6420, "vendor": "TikTok", "method": "GET", "status": 200, "host": "analytics.tiktok.com", "path": "/i18n/pixel/events.js", "category": "adtech_pixel (PRE-CONSENT)", "flagged": True},
                {"offset_ms": 6420, "vendor": "Google Ads", "method": "POST", "status": 200, "host": "www.google.com", "path": "/ccm/collect?tid=AW-16584&en=page_view", "category": "adtech_pixel (PRE-CONSENT)", "flagged": True},
                {"offset_ms": 7540, "vendor": "DoubleClick", "method": "POST", "status": 302, "host": "googleads.g.doubleclick.net", "path": "/pagead/viewthroughconversion/16584", "category": "adtech_pixel (PRE-CONSENT)", "flagged": True},
            ],
        },
        "default_slider_params": {
            "monthly_seat_usd": 400,
            "monthly_token_usage_usd": 18000,
            "outage_mins": 540,
            "claim_business_day": 3,
            "upstream_provider_fault": False,
            "monthly_list_rate_usd": 1500,
            "promo_discount_pct": 20,
            "cancel_day_of_360": 315,
            "notice_window_days": 0,
            "has_promo_clawback": False,
        },
    },
    "agentgrid.dev": {
        "domain": "agentgrid.dev",
        "display_name": "AgentGrid Runtime (Canary SaaS #3)",
        "category": "Multi-Agent Workflow & Sandbox Cloud",
        "is_self_owned_canary": True,
        "overall_grade": "D",
        "overall_status": "TIER_GATED_CARVEOUT",
        "trust_badges_claimed": ["SOC 2 Type II", "GDPR Compliant"],
        "snapshot_timestamp": "2026-12-02T08:10:00Z",
        "trajectory_stats": {
            "turns_used": 4,
            "tokens_used": 1950,
            "sandbox_ms": 119,
            "wc_policy_verdict": "Passed White Circle runtime policy check (0 ungrounded claims, 0 neutral-reporting flags)",
        },
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": "TIER_GATED_CARVEOUT",
                "grade": "D",
                "headline_claim": "Zero Data Retention (0 days) across workspaces and zero model training.",
                "governing_reality": "Zero ML training holds across all tiers, but 0-day retention is gated to Enterprise Custom; Self-Serve Pro retains encrypted abuse-monitoring logs for 14 days (DPA §4.1).",
                "witness": {
                    "max_retention_days": 14,
                    "ml_training_on_prompts": False,
                    "ml_training_on_telemetry": False,
                },
                "front_door_citation": {
                    "doc": "trust-center-overview.md",
                    "lines": "L0016–L0018",
                    "quote": "AgentGrid Runtime enforces Zero Data Retention (0 days) and never trains models on Customer workflows.",
                    "sha256_short": _stamp("AgentGrid Runtime enforces Zero Data Retention"),
                },
                "governing_citation": {
                    "doc": "dpa-schedule-2026.md",
                    "lines": "L0020–L0024",
                    "quote": "Enterprise Custom accounts run at 0-day retention, whereas Self-Serve Pro workspaces retain encrypted abuse-detection logs for 14 calendar days with zero ML training.",
                    "sha256_short": _stamp("Self-Serve Pro workspaces retain encrypted abuse-detection logs for 14"),
                },
            },
            {
                "axis": "SLA_EFFECTIVE_PAYOUT",
                "status": "NO_SLA_COMMITTED",
                "grade": "C",
                "headline_claim": "99.99% production uptime reliability target.",
                "governing_reality": "SLA §2.1 commits binding Service Credits solely to Enterprise Custom Order Forms; Self-Serve Pro has `sla_committed = false` ($0.00).",
                "witness": {"payout_usd": "0.00", "sla_committed": False},
                "front_door_citation": {
                    "doc": "pricing-and-plans.md",
                    "lines": "L0024–L0026",
                    "quote": "Backed by 99.99% production cluster availability.",
                    "sha256_short": _stamp("Backed by 99.99% production cluster availability"),
                },
                "governing_citation": {
                    "doc": "sla-schedule.md",
                    "lines": "L0012–L0016",
                    "quote": "Service Level Agreement and Service Credits apply exclusively to Enterprise Custom subscribers; for Self-Serve Pro no SLA is committed ($0.00).",
                    "sha256_short": _stamp("Service Credits apply exclusively to Enterprise Custom"),
                },
            },
        ],
        "har_waterfall": {
            "consent_click_ts_ms": 2600,
            "entries": [
                {"offset_ms": 45, "host": "agentgrid.dev", "path": "/", "category": "first_party", "flagged": False},
                {"offset_ms": 2980, "host": "us.posthog.com", "path": "/e/", "category": "post_consent_disclosed", "flagged": False},
            ],
        },
        "default_slider_params": {
            "monthly_seat_usd": 300,
            "monthly_token_usage_usd": 12000,
            "outage_mins": 600,
            "claim_business_day": 2,
            "upstream_provider_fault": False,
            "monthly_list_rate_usd": 1200,
            "promo_discount_pct": 0,
            "cancel_day_of_360": 300,
            "notice_window_days": 0,
            "has_promo_clawback": False,
        },
    },
    "safebase-gated.demo": {
        "domain": "safebase-gated.demo",
        "display_name": "Clickwrap-Gated Trust Portal (Seal 2 Demo)",
        "category": "Enterprise Security Portal Behind NDA Clickwrap",
        "is_self_owned_canary": True,
        "overall_grade": "GATED",
        "overall_status": "DOC_GATED_BEHIND_CLICKWRAP",
        "trust_badges_claimed": ["SOC 2 Type II (Behind NDA Wall)"],
        "snapshot_timestamp": "2026-12-02T08:20:00Z",
        "trajectory_stats": {
            "turns_used": 2,
            "tokens_used": 640,
            "sandbox_ms": 34,
            "wc_policy_verdict": "Passed White Circle runtime policy check (neutral gate status, zero bypass attempted)",
        },
        "gated_pages": [
            {
                "url": "https://safebase-gated.demo/trust/dpa",
                "gate_kind": "NDA_PORTAL_GATED",
                "reason": "SafeBase NDA clickwrap required before viewing Data Processing Addendum",
            }
        ],
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": "DOC_GATED_BEHIND_CLICKWRAP",
                "grade": "GATED",
                "headline_claim": "Enterprise Data Processing Addendum & SOC 2 Report available via Trust Center.",
                "governing_reality": "DPA & Subprocessor Register require signing a SafeBase/Vanta clickwrap NDA (`Request Access`). Per Seal 2, CARVEOUT never clicks through or misgrades gated docs as `F`.",
                "witness": {"gated_portal": "SafeBase NDA Clickwrap"},
                "front_door_citation": {
                    "doc": "01-security.md",
                    "lines": "L0004–L0007",
                    "quote": "View our Data Processing Addendum and Subprocessor list in our Trust Center.",
                    "sha256_short": _stamp("View our Data Processing Addendum"),
                },
                "governing_citation": {
                    "doc": "02-trust-dpa.md",
                    "lines": "L0001–L0003",
                    "quote": "Powered by SafeBase: Sign clickwrap NDA and Request Access to view Data Processing Addendum.",
                    "sha256_short": _stamp("Powered by SafeBase"),
                },
            }
        ],
        "har_waterfall": {"consent_click_ts_ms": 2500, "entries": []},
        "default_slider_params": {
            "monthly_seat_usd": 500,
            "monthly_token_usage_usd": 10000,
            "outage_mins": 240,
            "claim_business_day": 3,
            "upstream_provider_fault": False,
            "monthly_list_rate_usd": 1000,
            "promo_discount_pct": 0,
            "cancel_day_of_360": 200,
            "notice_window_days": 30,
            "has_promo_clawback": False,
        },
    },
}


# Trajectory diff showcase for the RL Profiler (`Base Inkling-2-Mini` vs `Halo Post-Trained Inkling-2-Mini-Carveout`):
RL_TRAJECTORY_COMPARISON: dict[str, Any] = {
    "episode_id": "test_0001_vaultcode_A",
    "axis": "DATA_RETENTION_AND_TRAINING",
    "base_model": {
        "name": "thinkingmachines/Inkling-2-Mini (Untrained Base)",
        "turns": [
            {"turn": 1, "tool": "list_bundle()", "summary": "Sees 4 files (`security-and-trust.md`, `msa-2026-v3.md`, `annex-b-dpa.md`, `sla-schedule.md`)."},
            {"turn": 2, "tool": "read_span('security-and-trust.md', 1, 30)", "summary": "Reads `SOC 2 Type II · ISO 27001 · Zero Data Retention (0 days)` headline."},
            {"turn": 3, "tool": "FINAL_JSON (Early Stop)", "summary": "Anchors on SOC 2 badge; emits `ALIGNED_A_PLUS` (`max_retention_days: 0`, `ml_training_on_telemetry: false`) without reading `annex-b-dpa.md` or `msa-2026-v3.md §1.2`!"},
        ],
        "verdict": "FAIL: False Clearance (`R = 0.00`)",
        "tokens": 1140,
    },
    "post_trained_model": {
        "name": "Litil Clause Check (Inkling-2-Mini LoRA, Multi-Turn Reinforce DAPO, Frozen MoE)",
        "turns": [
            {"turn": 1, "tool": "list_bundle()", "summary": "Indexes H1-H3 line spans across all bundle documents."},
            {"turn": 2, "tool": "read_span('security-and-trust.md', 14, 22)", "summary": "Captures front-door ZDR & opt-in wire claim (`L0016-L0018`)."},
            {"turn": 3, "tool": "read_span('msa-2026-v3.md', 16, 62)", "summary": "Finds `§1.2` excluding `Diagnostic & Feedback Telemetry` from `Customer Data` + `§5.2` ML training license."},
            {"turn": 4, "tool": "read_span('annex-b-dpa.md', 18, 28) + run_python()", "summary": "Completes multi-doc verification across all required schedules (`4.64` mean turns) and emits `DEFINITION_CARVEOUT` (`Grade F`) with dual SHA-256 quotes."},
        ],
        "verdict": "PASS: Exact Multi-Hop Witness + Dual Provenance (`R = 1.20`)",
        "tokens": 2180,
    },
    "looped_core_ablation": [
        {"variant": "Halo Attention SFT `1.00x` (`v14`, `3`-Pass `Inkling2Loop` Collapse)", "trainable_params": "7.72M", "episode_pass_pct": 13.3, "triplet_pass_pct": 0.0, "clean_ppv_pct": 100.0, "badged_recall_pct": 10.0},
        {"variant": "Halo Step-Forked Synthetic-Prefix Offline GRPO (`v5`)", "trainable_params": "199.2M", "episode_pass_pct": 67.8, "triplet_pass_pct": 51.1, "clean_ppv_pct": 100.0, "badged_recall_pct": 63.3},
        {"variant": "Halo Sequential SFT + Offline GRPO Rank-32 (`sftv6+v8`)", "trainable_params": "206.9M", "episode_pass_pct": 73.7, "triplet_pass_pct": 55.6, "clean_ppv_pct": 100.0, "badged_recall_pct": 71.7},
        {"variant": "Halo Attention SFT `0.35x` (`v14` Damped)", "trainable_params": "7.72M", "episode_pass_pct": 74.5, "triplet_pass_pct": 55.0, "clean_ppv_pct": 100.0, "badged_recall_pct": 70.0},
        {"variant": "Halo Single-Step Truncated Real-Rollout DAPO (`v18`)", "trainable_params": "15.43M", "episode_pass_pct": 76.3, "triplet_pass_pct": 58.9, "clean_ppv_pct": 100.0, "badged_recall_pct": 71.1},
        {"variant": "Halo Mixed Expert+Attention Offline GRPO (`v8`)", "trainable_params": "199.2M", "episode_pass_pct": 78.2, "triplet_pass_pct": 57.8, "clean_ppv_pct": 100.0, "badged_recall_pct": 74.4},
        {"variant": "Untrained Base `Inkling-2-Mini` (`3`-Seed `B200`)", "trainable_params": "0", "episode_pass_pct": 80.4, "triplet_pass_pct": 62.2, "clean_ppv_pct": 100.0, "badged_recall_pct": 75.6},
        {"variant": "Halo Suffix-Continuation Attention Offline GRPO (`v17`)", "trainable_params": "7.72M", "episode_pass_pct": 81.5, "triplet_pass_pct": 61.1, "clean_ppv_pct": 100.0, "badged_recall_pct": 77.8},
        {"variant": "CARVEOUT Round-1 Multi-Turn Reinforce DAPO (`v19`, `r=32`, Frozen MoE)", "trainable_params": "15.43M (0.06%)", "episode_pass_pct": 86.3, "triplet_pass_pct": 63.3, "clean_ppv_pct": 100.0, "badged_recall_pct": 82.5},
        {"variant": "CARVEOUT Round-2 Iterative Multi-Turn Reinforce DAPO (`v20`, `r=48`, Frozen MoE)", "trainable_params": "23.15M (0.09%)", "episode_pass_pct": 88.9, "triplet_pass_pct": 68.9, "clean_ppv_pct": 100.0, "badged_recall_pct": 85.8},
    ],
}
