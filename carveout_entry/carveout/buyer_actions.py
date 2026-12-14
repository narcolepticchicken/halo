"""Plain-English Buyer Action, Dollar-Exposure & Surgical Contract Redline Engine.

Translates Litil Clause Check 5-axis technical scope audits into immediate, zero-jargon
procurement & engineering decisions (`buyer_playbook`) for every audited vendor:
  1. `headline_call`:
       - `"SAFE TO SIGN AS-IS"`
       - `"PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE"`
       - `"PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS"`
       - `"FLIP CONFIG BEFORE PRODUCTION"`
       - `"HOLD · REQUEST DPA OR REDLINE FIRST"`
  2. `what_breaks_in_plain_english`:
       Strictly 2 crisp, plain-English sentences with zero ML/benchmark enum codes
       explaining the concrete risk on the buyer's selected plan tier.
  3. `immediate_config_fix`:
       Concrete API JSON payload, CLI flag, workspace toggle, or renewal reminder.
  4. `dollar_exposure`:
       Exact `Decimal` unprotected outage credit & auto-renewal lock-in calculation.
  5. `surgical_redline_rider`:
       Ready-to-copy, lawyer-grade Markdown Order Form Rider with tailored
       **STRIKE / REPLACE** clauses grounded in the vendor's governing citations.

Enforces Evidence-Scoped Neutral Reporting (`0` accusatory or
defamatory tokens) and zero outbound secret-scanner patterns.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
import re
from typing import Any, Literal

from carveout.clause_engine import benchmark_restriction_span, is_synthetic_commentary_quote
from carveout.schemas import (
    BANNED_DEFAMATORY_RE,
    compute_exit_and_renewal_oracle,
    compute_sla_payout_oracle,
    quantize_usd,
)

HeadlineCall = Literal[
    "SAFE TO SIGN AS-IS",
    "PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE",
    "PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS",
    "CHECK APPLICABLE TERMS",
    "FLIP CONFIG BEFORE PRODUCTION",
    "HOLD · REQUEST DPA OR REDLINE FIRST",
]

VALID_HEADLINE_CALLS: frozenset[str] = frozenset(
    {
        "SAFE TO SIGN AS-IS",
        "PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE",
        "PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS",
        "CHECK APPLICABLE TERMS",
        "FLIP CONFIG BEFORE PRODUCTION",
        "HOLD · REQUEST DPA OR REDLINE FIRST",
    }
)

# Strictly banned from `what_breaks_in_plain_english` so technical benchmark
# enums never leak into buyer-facing executive guidance.
BENCHMARK_JARGON_TOKENS: tuple[str, ...] = (
    "ALIGNED_A_PLUS",
    "TIER_GATED_CARVEOUT",
    "ENTERPRISE_ZDR_SCOPED",
    "DEFINITION_CARVEOUT",
    "FORMULA_CAP_ZEROED",
    "NOTICE_RATCHET_LOCK",
    "BENCHMARK_OR_DISTILLATION_GAG",
    "WEIGHT_OWNERSHIP_RETAINED",
    "PRE_CONSENT_BEACON",
    "NO_SLA_COMMITTED",
    "DOC_GATED_BEHIND_CLICKWRAP",
    "DATA_RETENTION_AND_TRAINING",
    "SLA_EFFECTIVE_PAYOUT",
    "EXIT_AND_RENEWAL_LOCK",
    "OUTPUT_AND_BENCHMARK_RIGHTS",
    "PRE_CONSENT_WIRE_DIFF",
    "BOT_CHALLENGE_BLOCKED",
    "NDA_PORTAL_GATED",
    "ContractNLI",
    "GRPO",
    "DAPO",
    "LoRA",
)

# Domain-specific immediate engineering / workspace toggles for widely used AI stack vendors.
DOMAIN_CONFIG_RECIPES: dict[str, str] = {
    "openrouter.ai": (
        "Enforce request-level Zero Data Retention routing by passing "
        '`"provider": {"zdr": true, "data_collection": "deny"}` in every `/api/v1/chat/completions` '
        "payload, keep prompt logging disabled in OpenRouter Privacy Settings, and optionally monitor "
        "downstream third-party inference hosts with an out-of-band ZDR Canary Probe."
    ),
    "cursor.com": (
        'Enable "Privacy Mode" and set it to Team-Enforced inside the Cursor organization administrator '
        "dashboard before indexing proprietary repositories so code context is never persisted or used for "
        "training, and execute the commercial DPA prior to onboarding regulated codebases."
    ),
    "openai.com": (
        "Separate consumer ChatGPT accounts (opt-out required in Data Controls) from Business, Enterprise, and "
        'commercial API traffic (model training off by default). Passing `"store": false` disables application '
        "state storage without establishing Zero Data Retention on its own; execute OpenAI's Zero Data Retention "
        "organization amendment to eliminate operational abuse-log retention."
    ),
    "anthropic.com": (
        "Route production workloads exclusively through commercial Claude API keys with feedback and "
        "model-improvement sharing disabled in Console Settings, and execute Anthropic's Zero Data Retention "
        "addendum if your compliance posture prohibits the standard safety-monitoring retention buffer."
    ),
    "baseten.co": (
        "Configure dedicated model deployments with scale-to-zero `TTL_IDLE <= 5m` so volatile GPU worker "
        "memory clears rapidly after traffic bursts, disable request and response body logging inside Truss "
        "prediction hooks, and execute the Baseten DPA for regulated workloads."
    ),
    "modal.com": (
        "Inject API keys exclusively via `modal.Secret`, keep customer payloads in ephemeral container memory "
        "without writing raw prompts or completions to persistent `modal.Volume` mounts or `stdout`/`stderr` "
        "logs, and execute the Modal commercial DPA before running production inference functions."
    ),
    "supabase.com": (
        "Run `ALTER TABLE ... ENABLE ROW LEVEL SECURITY` on every table storing prompts, transcripts, or "
        "`pgvector` embeddings, set Storage buckets to private, cap Postgres and Edge Function log retention "
        "windows, and execute the Supabase DPA prior to storing personal data."
    ),
    "wandb.ai": (
        "Attach a personal-data and prompt-body redaction hook before calling `wandb.log` or `weave.init` "
        "(or set `WANDB_MODE=offline` in sensitive production containers), restrict project visibility to "
        "private team scope, and confirm trace retention bounds under an executed W&B DPA."
    ),
    "together.ai": (
        "Turn off serverless request payload logging (`Log prompts: Off`) and persistent prompt caching in "
        "Together account privacy settings, route production traffic strictly to designated zero-retention "
        "endpoints, and verify post-inference deletion with a ZDR Canary Probe."
    ),
    "fireworks.ai": (
        "Disable serverless prompt logging and automatic fine-tuning dataset collection in Fireworks account "
        "privacy settings, confirm zero-data-retention coverage across serverless and dedicated deployments "
        "in writing, and verify endpoints with a ZDR Canary Probe."
    ),
    "groq.com": (
        "Disable optional API request retention and model-improvement sharing in GroqCloud Data Controls, "
        "strip user identifiers from request metadata headers, and execute an enterprise DPA addendum "
        "confirming 0-day volatile retention for regulated payloads."
    ),
    "perplexity.ai": (
        "Turn off AI Data Retention in Perplexity account settings across internal research seats, route "
        "application queries strictly through commercial Sonar API keys, and execute an enterprise DPA "
        "before querying confidential business context."
    ),
    "weaviate.io": (
        "Enable native tenant isolation (`multiTenancyConfig: { enabled: true }`) or dedicated cluster "
        "deployment, set `DISABLE_TELEMETRY=true` on self-managed nodes, avoid storing unencrypted raw "
        "prompt text in vector metadata, and cap backup retention TTLs at 7 days or fewer."
    ),
    "firecrawl.dev": (
        'Pass `"zeroDataRetention": true` and `maxAge: 0` on `/v1/scrape` and `/v1/crawl` requests handling '
        "sensitive URLs so scraped Markdown and HTML never persist in server-side caches, and never forward "
        "live session cookies or bearer headers in crawl parameters."
    ),
    "cloudflare.com": (
        "Configure Cloudflare AI Gateway with `Collect Logs: Off` (`cf-aig-collect-log: false`) and `0-day TTL` "
        "(`cf-aig-cache-ttl: 0`) so proxied prompt and completion bodies are never written to persistent edge "
        "storage, backed by an executed Cloudflare enterprise DPA."
    ),
    "posthog.com": (
        "Initialize PostHog with `opt_out_capturing_by_default: true`, `autocapture: false`, and "
        "`session_recording: { maskAllInputs: true }`, calling `opt_in_capturing()` strictly after affirmative "
        "cookie-banner consent so prompt inputs never enter pre-consent beacons or DOM replays."
    ),
    "sentry.io": (
        "Configure `Sentry.init` with `sendDefaultPii: false` and `replaysSessionSampleRate: 0` prior to "
        "affirmative user consent, and strip request bodies, prompt fields, and `Authorization` headers "
        "inside a `beforeSend` scrubbing hook before events leave the host."
    ),
    "vercel.com": (
        "Disable function payload and prompt body logging on Vercel Serverless and Edge routes handling sensitive "
        "data, configure Vercel AI SDK telemetry with `recordInputs: false` and `recordOutputs: false`, and execute "
        "the Vercel Enterprise DPA for regulated customer PII."
    ),
    "linear.app": (
        "Review AI workspace subprocessor toggles in Linear Security & Privacy Settings, restrict issue attachment "
        "visibility to private team scopes, and execute the Linear Data Processing Addendum before syncing customer "
        "support PII into workspace tickets."
    ),
    "notion.so": (
        "Confirm workspace Notion AI zero-training and commercial API retention controls in Notion Settings & Members, "
        "restrict public page sharing at the workspace root, and execute the Notion DPA for regulated records."
    ),
    "datadoghq.com": (
        "Enable Datadog Sensitive Data Scanner (`obfuscate` / `redact` rules) on APM traces, LLM Observability spans, "
        "and log pipelines before ingestion, cap log index retention TTLs, and confirm your executed Datadog DPA schedule."
    ),
    "stripe.com": (
        "Restrict raw cardholder and PII fields to Stripe Elements or tokenized Vault endpoints, set webhook and "
        "metadata fields to exclude sensitive customer payloads, and confirm active retention schedules in the Stripe DPA."
    ),
    "whitecircle.com": (
        "Route policy evaluation requests through your executed White Circle commercial workspace and DPA, "
        "strip unnecessary end-user PII before sending text payloads to runtime guardrail endpoints, and request "
        "written confirmation of Customer Data deletion upon contract exit."
    ),
    "whitecircle.ai": (
        "Route policy evaluation requests through your executed White Circle commercial workspace and DPA, "
        "strip unnecessary end-user PII before sending text payloads to runtime guardrail endpoints, and request "
        "written confirmation of Customer Data deletion upon contract exit."
    ),
    "aws.amazon.com": (
        "Keep Amazon Bedrock model invocation logging disabled (or point CloudWatch/S3 invocation logs to a "
        "customer-managed KMS bucket with a strict lifecycle TTL), and attach the AWS Data Processing Addendum "
        "or BAA for regulated workloads."
    ),
    "nvidia.com": (
        "Keep NGC and NVIDIA Cloud service diagnostic telemetry scoped to your enterprise agreement, execute the "
        "NVIDIA Data Processing Addendum for personal data, and obtain prior written consent if your workflow "
        "involves disclosing comparative benchmark figures."
    ),
}

_NON_TOKEN_SAAS_DOMAINS: frozenset[str] = frozenset(
    {
        "stripe.com",
        "linear.app",
        "notion.so",
        "vercel.com",
        "datadoghq.com",
        "sentry.io",
        "posthog.com",
        "cloudflare.com",
        "supabase.com",
    }
)

# A payment provider must keep certain transaction records. An immediate
# deletion promise for an inference endpoint would be meaningless here.
_SERVICE_RECORDS = {
    "stripe.com": "payment and transaction data, account identifiers, API payloads and webhook records",
    "linear.app": "issues, attachments, comments and issue history",
    "notion.so": "workspace pages, database entries, attachments and access logs",
    "vercel.com": "source code, deployment artifacts, environment variables and runtime logs",
    "datadoghq.com": "metrics, traces, logs and alert payloads",
    "grafana.com": "metrics, traces, logs and dashboard data",
    "sentry.io": "error reports, stack traces, request data and session recordings",
    "posthog.com": "event data, account identifiers and session recordings",
    "cloudflare.com": "request metadata, traffic logs, cached files and API payloads",
    "supabase.com": "database records, authentication logs, storage objects and backups",
    "pinecone.io": "vectors, source records, metadata and query logs",
    "weaviate.io": "vectors, source records, metadata and query logs",
    "neon.tech": "database records, branch snapshots, access logs and backups",
    "figma.com": "design files, prototypes, comments and version history",
    "clerk.com": "identity records, session tokens and authentication logs",
    "workos.com": "directory records, authentication events and audit logs",
    "resend.com": "email content, attachments, recipient addresses and delivery logs",
    "zapier.com": "workflow payloads, connected account records and task history",
    "whitecircle.com": "policy evaluation inputs, moderation payloads, event metadata and workspace configuration records",
    "whitecircle.ai": "policy evaluation inputs, moderation payloads, event metadata and workspace configuration records",
}

ENTERPRISE_BASELINE_WARNING = "Enterprise schedule not supplied: baseline shown from public Standard terms"


def service_data_rider(domain: str) -> str:
    """Return a proposed service-specific schedule, or defer to the inference rider."""
    if domain in {"whitecircle.com", "whitecircle.ai"}:
        return (
            "Notwithstanding conflicting online terms at https://whitecircle.com/terms, https://whitecircle.com/privacy, "
            "or https://whitecircle.com/dpa, this rider controls Customer Data submitted to White Circle Platform Services. "
            "White Circle and its authorized subprocessors shall process Customer Data solely to deliver contracted runtime "
            "policy evaluation and safety checks, shall not use Customer Data or Customer Personal Data to train or fine-tune "
            "any machine-learning model (per DPA Section 3.4), and shall exclude Customer Data from cross-customer Deidentified "
            "Data aggregation unless expressly authorized in writing. Upon termination or written request, White Circle shall "
            "return or delete Customer Data within 30 days and certify deletion in writing."
        )
    records = _SERVICE_RECORDS.get(domain)
    if not records:
        return ""
    purpose = (
        "process payments, settle transactions, prevent unauthorized charges and resolve disputes"
        if domain == "stripe.com" else "provide and secure the contracted services"
    )
    return (
        f"Notwithstanding conflicting online terms, this rider controls the use of Customer Data, including {records}. "
        f"Provider and its subprocessors shall process Customer Data only to {purpose} or as required by law. "
        "Provider shall document the retention period for each record type in the DPA, restrict access to authorized "
        "personnel and bind subprocessors to the same limits in writing. On termination, Provider shall return or "
        "delete Customer Data within 30 days and confirm deletion in writing. Provider shall isolate any records "
        "that law requires it to retain and delete them when the required period expires."
    )


def _match_domain_config_recipe(domain: str) -> str | None:
    dom = (domain or "").strip().lower().removeprefix("www.")
    if not dom:
        return None
    if dom in DOMAIN_CONFIG_RECIPES:
        return DOMAIN_CONFIG_RECIPES[dom]
    for known_dom, recipe in DOMAIN_CONFIG_RECIPES.items():
        if dom.endswith(f".{known_dom}"):
            return recipe
    return None


def _inspect_audit_gates(audit: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Partition `audit['gated_pages']` into `(bot_blocked, nda_gated, readable_doc_count)`."""
    bot_blocked: list[dict[str, Any]] = []
    nda_gated: list[dict[str, Any]] = []
    for raw_gp in audit.get("gated_pages") or []:
        if not isinstance(raw_gp, dict):
            continue
        kind = str(raw_gp.get("gate_kind") or "").strip().upper()
        reason_l = str(raw_gp.get("reason") or "").lower()
        if kind == "BOT_CHALLENGE_BLOCKED" or (
            kind != "NDA_PORTAL_GATED"
            and any(
                k in reason_l
                for k in ("turnstile", "cloudflare", "human", "anti-bot", "challenge", "http 403", "http 429", "http 503", "forbidden", "access denied")
            )
        ):
            bot_blocked.append(raw_gp)
        elif kind == "NDA_PORTAL_GATED":
            nda_gated.append(raw_gp)
    readable_docs = sum(
        1
        for d in (audit.get("scraped_documents") or [])
        if isinstance(d, dict) and not str(d.get("doc") or "").startswith("00-access-gate")
    )
    return bot_blocked, nda_gated, readable_docs


def _clean_frag(val: object) -> str:
    """Strip sentence-ending punctuation inside interpolated fragments to preserve exact sentence counts."""
    return re.sub(r"[.!?]+(?=\s|$)", "", str(val or "").strip())


def _join_english(items: list[str]) -> str:
    """Format a short list of hostnames or items using natural English conjunctions."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _clean_neutral_text(text: str) -> str:
    """Guarantee zero Evidence-Scoped Neutral Reporting banned moralizing tokens or em-dashes in generated prose."""
    cleaned = BANNED_DEFAMATORY_RE.sub("contractually excluded", text or "")
    for tok in BENCHMARK_JARGON_TOKENS:
        cleaned = re.sub(rf"\b{re.escape(tok)}\b", "", cleaned)
    cleaned = re.sub(r"\s*—\s*", ": ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _clean_neutral_markdown(text: str) -> str:
    """Apply `_clean_neutral_text` line by line while preserving paragraph breaks and Markdown tables."""
    return "\n".join(_clean_neutral_text(line) if line.strip() else "" for line in (text or "").splitlines()).strip()


def _find_axis(audit: dict[str, Any], axis_name: str) -> dict[str, Any]:
    for ax in audit.get("axes") or []:
        if isinstance(ax, dict) and ax.get("axis") == axis_name:
            return ax
    return {}


def _public_terms(audit: dict[str, Any]) -> bool:
    return not audit.get("uploaded_paper") and audit.get("audit_engine") in {
        "reviewed-public-snapshots", "direct-https-clause-extraction",
    }


def _verified_claim(axis: dict[str, Any]) -> str:
    ref = axis.get("governing_citation") or {}
    if axis.get("status") == "UNVERIFIED" or not ref.get("quote_verified") or not ref.get("quote"):
        return ""
    return str(axis.get("headline_claim") or "")


def _timing_unverified(audit: dict[str, Any], axis: dict[str, Any]) -> bool:
    witness = axis.get("witness") or {}
    wire = audit.get("wire_pentest") or {}
    return (axis.get("status") == "UNVERIFIED" or bool(witness.get("tracker_timing_unverified"))
            or (wire.get("capture_method") or witness.get("capture_method")) in {"static_html_beacon_scan", "none"}
            or (wire.get("capture_status") or witness.get("capture_status")) == "NOT_CAPTURED")


def _publication_summary(axis: dict[str, Any]) -> str:
    """A limit on training competitors is not evidence of a publication ban."""
    witness = axis.get("witness") or {}
    quote = str((axis.get("governing_citation") or {}).get("quote") or "")
    if axis.get("status") == "DOC_GATED_BEHIND_CLICKWRAP" or witness.get("benchmark_publication_unverified"):
        return "benchmark publication rights remain unverified"
    if witness.get("can_publish_benchmarks_without_consent") is False or witness.get("can_publish_benchmarks") is False:
        if benchmark_restriction_span(quote):
            return "the terms restrict publication of performance benchmarks"
        if re.search(r"benchmark tests.*unless you include.*replicate", quote, re.I):
            return "sharing benchmarks requires enough detail to replicate the tests"
    if witness.get("can_train_competing_open_model") is False and re.search(r"compet(?:e|ing|itive)", quote, re.I):
        return "the terms restrict training competing models, while publication rights remain unverified"
    if witness.get("can_publish_benchmarks_without_consent") is False or witness.get("can_publish_benchmarks") is False:
        return "benchmark publication rights remain unverified"
    return ""


def _fmt_usd_commas(amount_str: str) -> str:
    dec = Decimal(quantize_usd(amount_str))
    if dec == dec.to_integral_value():
        return f"${int(dec):,}"
    return f"${dec:,.2f}"


def compute_vendor_dollar_exposure(
    audit: dict[str, Any],
    *,
    plan_tier: str = "Self-Serve Pro",
    monthly_seat_usd: str | float | int | None = None,
    monthly_token_usage_usd: str | float | int | None = None,
    monthly_list_rate_usd: str | float | int | None = None,
) -> dict[str, Any]:
    """Deterministically compute monthly SLA gap & auto-renewal cash lock-in in `Decimal` USD."""
    defaults = audit.get("default_slider_params") if isinstance(audit.get("default_slider_params"), dict) else {}
    seat_str = quantize_usd(monthly_seat_usd if monthly_seat_usd is not None else defaults.get("monthly_seat_usd", "200.00"))
    token_str = quantize_usd(
        monthly_token_usage_usd if monthly_token_usage_usd is not None else defaults.get("monthly_token_usage_usd", "25000.00")
    )
    list_rate_str = quantize_usd(
        monthly_list_rate_usd if monthly_list_rate_usd is not None else defaults.get("monthly_list_rate_usd", "1500.00")
    )
    outage_mins = int(defaults.get("outage_mins", 840))
    claim_day = int(defaults.get("claim_business_day", 6))

    sla_ax = _find_axis(audit, "SLA_EFFECTIVE_PAYOUT")
    sla_status = str(sla_ax.get("status") or "NO_SLA_COMMITTED")
    sla_w = sla_ax.get("witness") if isinstance(sla_ax.get("witness"), dict) else {}

    exit_ax = _find_axis(audit, "EXIT_AND_RENEWAL_LOCK")
    exit_status = str(exit_ax.get("status") or "ALIGNED_A_PLUS")
    exit_w = exit_ax.get("witness") if isinstance(exit_ax.get("witness"), dict) else {}

    # 1. Implied full-invoice uptime credit (50% credit on 14-hour severe outage across seats + metered usage)
    implied_sla = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd=seat_str,
        monthly_token_usage_usd=token_str,
        outage_durations_mins=[outage_mins],
        min_consecutive_outage_mins=1,
        excludes_upstream_provider_fault=False,
        upstream_provider_fault=False,
        claim_window_business_days=30,
        claim_submitted_business_day=claim_day,
        credit_tiers=[(15, "0.10"), (120, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.50",
        fee_pool_includes_token_usage=True,
    )

    # 2. Enforceable payout under vendor's public self-serve terms
    sla_unavailable_publicly = (
        sla_status in {"NO_SLA_COMMITTED", "DOC_GATED_BEHIND_CLICKWRAP"}
        or sla_w.get("sla_committed") is False
        or bool(sla_w.get("enterprise_order_scoped"))
    )
    if sla_unavailable_publicly:
        enforceable_payout_usd = "0.00"
    elif "payout_usd" in sla_w and sla_w.get("payout_usd") is not None:
        enforceable_payout_usd = quantize_usd(sla_w["payout_usd"])
    elif sla_status == "FORMULA_CAP_ZEROED":
        raw_cap = sla_w.get("credit_cap_pct")
        if isinstance(raw_cap, (int, float)) and not isinstance(raw_cap, bool) and raw_cap > 0:
            cap_dec = Decimal(str(raw_cap)) / Decimal("100") if float(raw_cap) > 1.0 else Decimal(str(raw_cap))
            cap_pct_str = f"{min(Decimal('1.00'), max(Decimal('0.01'), cap_dec)):.2f}"
        else:
            cap_pct_str = "0.10"
        raw_claim_win = sla_w.get("claim_window_business_days")
        claim_win = int(raw_claim_win) if isinstance(raw_claim_win, int) and raw_claim_win > 0 else 5
        inc_tok = bool(sla_w.get("fee_pool_includes_token_usage", False))
        excl_up = bool(sla_w.get("excludes_upstream_provider_fault", True))
        capped = compute_sla_payout_oracle(
            sla_committed=True,
            monthly_seat_usd=seat_str,
            monthly_token_usage_usd=token_str,
            outage_durations_mins=[outage_mins],
            min_consecutive_outage_mins=45,
            excludes_upstream_provider_fault=excl_up,
            upstream_provider_fault=False,
            claim_window_business_days=claim_win,
            claim_submitted_business_day=claim_day,
            credit_tiers=[(45, "0.10"), (240, "0.25"), (480, "0.50")],
            cap_pct_of_fee_pool=cap_pct_str,
            fee_pool_includes_token_usage=inc_tok,
        )
        enforceable_payout_usd = capped["payout_usd"]
    elif sla_status == "ALIGNED_A_PLUS":
        includes_tokens = sla_w.get("fee_pool_includes_token_usage", True) is not False
        actual = compute_sla_payout_oracle(
            sla_committed=True,
            monthly_seat_usd=seat_str,
            monthly_token_usage_usd=token_str,
            outage_durations_mins=[outage_mins],
            min_consecutive_outage_mins=5,
            excludes_upstream_provider_fault=False,
            upstream_provider_fault=False,
            claim_window_business_days=30,
            claim_submitted_business_day=claim_day,
            credit_tiers=[(15, "0.10"), (120, "0.25"), (480, "0.50")],
            cap_pct_of_fee_pool="0.50",
            fee_pool_includes_token_usage=includes_tokens,
        )
        enforceable_payout_usd = actual["payout_usd"]
    else:
        enforceable_payout_usd = "0.00"

    monthly_workload_dec = Decimal(seat_str) + Decimal(token_str)
    unprotected_sla_dec = max(Decimal("0.00"), Decimal(implied_sla["payout_usd"]) - Decimal(enforceable_payout_usd))

    # 3. Auto-renewal notice cliff exposure (never invent a 60-day window when enterprise_notice_days is absent)
    if exit_status == "DOC_GATED_BEHIND_CLICKWRAP" or (_public_terms(audit) and exit_w.get("auto_renews") is not True):
        # A placeholder witness from an unread schedule is not a notice term.
        exit_w = {"enterprise_notice_days": 0}
    raw_notice = exit_w.get("enterprise_notice_days")
    if "remaining_cash_committed_usd" in exit_w and exit_w.get("remaining_cash_committed_usd") is not None:
        renewal_lock_usd = quantize_usd(exit_w["remaining_cash_committed_usd"])
        if isinstance(raw_notice, int) and raw_notice > 0:
            notice_days = int(raw_notice)
        elif "notice_window_days" in defaults:
            notice_days = int(defaults["notice_window_days"])
        else:
            notice_days = 0
    else:
        if raw_notice is None:
            raw_notice = defaults.get("notice_window_days", 0)
        notice_days = int(raw_notice or 0)
        is_annual_tier = any(k in (plan_tier or "").lower() for k in ("annual", "enterprise"))
        self_serve_cancel = (
            exit_w.get("self_serve_cancel_anytime") is True
            and not is_annual_tier
            and (exit_status == "ALIGNED_A_PLUS" or notice_days <= 30)
        )
        if self_serve_cancel or notice_days <= 0:
            renewal_lock_usd = "0.00"
        else:
            signup_dt = date(2026, 1, 15)
            cancel_offset = max(1, min(355, 360 - max(1, notice_days // 2)))
            cancel_dt = signup_dt + timedelta(days=cancel_offset)
            has_clawback = bool(defaults.get("has_promo_clawback", False))
            promo_pct = Decimal(str(defaults.get("promo_discount_pct", 0))) / Decimal("100")
            exit_oracle = compute_exit_and_renewal_oracle(
                signup_date_iso=signup_dt.isoformat(),
                cancel_click_date_iso=cancel_dt.isoformat(),
                term_days=360,
                notice_days_before_renewal=notice_days,
                monthly_list_rate_usd=list_rate_str,
                promotional_discount_pct=f"{promo_pct:.4f}",
                early_cancel_claws_back_promo_discount=has_clawback,
                prorated_termination_allowed=False,
            )
            renewal_lock_usd = exit_oracle["remaining_cash_committed_usd"]

    total_exposure_dec = unprotected_sla_dec + Decimal(renewal_lock_usd)
    unprotected_fmt = _fmt_usd_commas(quantize_usd(unprotected_sla_dec))
    workload_fmt = _fmt_usd_commas(quantize_usd(monthly_workload_dec))
    renewal_fmt = _fmt_usd_commas(renewal_lock_usd)

    dom_low = str(audit.get("domain") or "").strip().lower()
    workload_noun = "subscription and usage workload" if dom_low in _NON_TOKEN_SAAS_DOMAINS else "API and seat workload"
    if Decimal(renewal_lock_usd) > Decimal("0"):
        summary = (
            f"{unprotected_fmt}/mo in uncompensated outage exposure on a {workload_fmt}/mo {workload_noun}, "
            f"plus {renewal_fmt} in committed annual renewal cash if the {notice_days}-day advance notice cutoff is missed."
        )
    elif unprotected_sla_dec > Decimal("0"):
        summary = (
            f"{unprotected_fmt}/mo modeled outage credit gap on a {workload_fmt}/mo {workload_noun}."
        )
    else:
        summary = (
            f"$0.00 modeled outage credit gap and zero automatic multi-month renewal lock-in on a "
            f"{workload_fmt}/mo reference workload."
        )

    summary += f" The estimate assumes a {outage_mins / 60:g}-hour outage and a target credit of {_fmt_usd_commas(implied_sla['payout_usd'])}."
    if monthly_workload_dec > 0:
        summary += f" That is {100 * Decimal(implied_sla['payout_usd']) / monthly_workload_dec:.0f}% of monthly fees."
    return {
        "monthly_workload_usd": quantize_usd(monthly_workload_dec),
        "outage_mins": outage_mins,
        "implied_uptime_credit_usd": implied_sla["payout_usd"],
        "enforceable_uptime_credit_usd": enforceable_payout_usd,
        "unprotected_outage_exposure_usd": quantize_usd(unprotected_sla_dec),
        "auto_renewal_lock_exposure_usd": renewal_lock_usd,
        "notice_window_days": notice_days,
        "total_modeled_exposure_usd": quantize_usd(total_exposure_dec),
        "plain_english_summary": summary,
    }


def _classify_headline_call(audit: dict[str, Any]) -> HeadlineCall:
    if audit.get("uploaded_paper"):
        return "HOLD · REQUEST DPA OR REDLINE FIRST"
    dom = str(audit.get("domain") or "").strip().lower()
    overall_grade = str(audit.get("overall_grade") or "B").upper()

    zdr_ax = _find_axis(audit, "DATA_RETENTION_AND_TRAINING")
    zdr_status = str(zdr_ax.get("status") or "DOC_GATED_BEHIND_CLICKWRAP")
    zw = zdr_ax.get("witness") if isinstance(zdr_ax.get("witness"), dict) else {}

    if _public_terms(audit):
        if not audit.get("scraped_documents"):
            return "HOLD · REQUEST DPA OR REDLINE FIRST"
        if zw.get("configuration"):
            return "FLIP CONFIG BEFORE PRODUCTION"
        if (
            zdr_status in {"VERIFIED_PUBLIC_CLAUSE", "ALIGNED_A_PLUS"}
            and not zw.get("ml_training_on_prompts")
            and not zw.get("ml_training_on_telemetry")
        ):
            if overall_grade in {"A", "A+"}:
                return "PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE"
            return "PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS"
        # Plan-gated zero retention (for example Enterprise-only ZDR) with no training on prompts is a plan or
        # settings decision for the buyer, not a reason to stop.
        if not zw.get("ml_training_on_prompts") and not zw.get("ml_training_on_telemetry") and overall_grade not in {"D", "F"}:
            return "PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS"
        return "HOLD · REQUEST DPA OR REDLINE FIRST"

    sla_ax = _find_axis(audit, "SLA_EFFECTIVE_PAYOUT")
    exit_ax = _find_axis(audit, "EXIT_AND_RENEWAL_LOCK")
    out_ax = _find_axis(audit, "OUTPUT_AND_BENCHMARK_RIGHTS")
    wire_ax = _find_axis(audit, "PRE_CONSENT_WIRE_DIFF")

    ew = exit_ax.get("witness") if isinstance(exit_ax.get("witness"), dict) else {}
    ww = wire_ax.get("witness") if isinstance(wire_ax.get("witness"), dict) else {}

    # Hard blockers -> HOLD · REQUEST DPA OR REDLINE FIRST
    bot_blocked, nda_gated, _readable_docs = _inspect_audit_gates(audit)
    ev_comp = str(audit.get("evidence_completeness") or "").strip().upper()
    if ev_comp == "INSUFFICIENT_PUBLIC_LEGAL_DOCS" or str(audit.get("overall_status") or "") == "INSUFFICIENT_PUBLIC_LEGAL_DOCS":
        return "HOLD · REQUEST DPA OR REDLINE FIRST"
    has_unverified_gate = (
        bool(bot_blocked)
        or bool(nda_gated)
        or ev_comp in {"PARTIAL_EVIDENCE", "GATED_NO_PUBLIC_DOCS", "UNREACHABLE_NO_PUBLIC_DOCS"}
    )
    dpa_gated = (
        overall_grade == "GATED"
        or zdr_status == "DOC_GATED_BEHIND_CLICKWRAP"
        or bool(bot_blocked)
        or ev_comp in {"GATED_NO_PUBLIC_DOCS", "UNREACHABLE_NO_PUBLIC_DOCS"}
    )
    has_ml_training = bool(zw.get("ml_training_on_prompts") or zw.get("ml_training_on_telemetry"))
    fail_open_routing = bool(zw.get("fail_open_unattested_upstream_routing"))
    severe_statuses = {
        "DEFINITION_CARVEOUT",
        "FORMULA_CAP_ZEROED",
        "BENCHMARK_OR_DISTILLATION_GAG",
        "WEIGHT_OWNERSHIP_RETAINED",
        "PRE_CONSENT_BEACON",
    }
    def _is_severe_axis(ax: dict[str, Any]) -> bool:
        if not ax:
            return False
        ax_name = str(ax.get("axis") or "")
        ax_status = str(ax.get("status") or "")
        ax_grade = str(ax.get("grade") or "").upper()
        if ax_status in severe_statuses or ax_grade == "F":
            return True
        if ax_grade == "D":
            ax_w = ax.get("witness") if isinstance(ax.get("witness"), dict) else {}
            if (
                ax_name == "DATA_RETENTION_AND_TRAINING"
                and ax_status == "TIER_GATED_CARVEOUT"
                and ax_w.get("ml_training_on_prompts") is False
                and ax_w.get("ml_training_on_telemetry") is False
            ):
                return False
            return True
        return False

    any_severe_axis = any(
        _is_severe_axis(ax)
        for ax in (zdr_ax, sla_ax, exit_ax, out_ax, wire_ax)
    )
    notice_days = int(ew.get("enterprise_notice_days") or 0)
    committed_cash = Decimal(quantize_usd(ew.get("remaining_cash_committed_usd") or "0.00"))
    heavy_renewal_ratchet = (
        str(exit_ax.get("status") or "") == "NOTICE_RATCHET_LOCK"
        and (notice_days > 30 or committed_cash > Decimal("0.00"))
    )
    wire_status = str(wire_ax.get("status") or "")
    pre_consent_trackers = (
        wire_status == "PRE_CONSENT_BEACON"
        and bool(ww.get("undisclosed_or_pre_consent_trackers"))
    )

    if (
        overall_grade in {"D", "F"}
        or dpa_gated
        or has_ml_training
        or fail_open_routing
        or any_severe_axis
        or heavy_renewal_ratchet
        or pre_consent_trackers
    ):
        return "HOLD · REQUEST DPA OR REDLINE FIRST"

    # Multi-provider routers like OpenRouter ALWAYS require request-level ZDR parameters
    # (`provider: {"zdr": true, "data_collection": "deny"}`) before production cutover.
    ret_days = int(zw.get("max_retention_days") or 0) if zw.get("max_retention_days") is not None else 30
    wc_flagged = bool(
        audit.get("wc_flagged")
        or (audit.get("trajectory_stats") or {}).get("wc_flagged")
        or (audit.get("whitecircle_policy_check") or {}).get("flagged")
        or (audit.get("whitecircle_check") or {}).get("flagged")
    )
    if dom == "openrouter.ai" or zdr_status != "ALIGNED_A_PLUS" or ret_days > 0 or wc_flagged or has_unverified_gate:
        return "FLIP CONFIG BEFORE PRODUCTION"

    # Require affirmative verified source coverage across all 4 core commercial/privacy axes
    # before classifying any vendor as SAFE TO SIGN AS-IS:
    required_axes = (zdr_ax, sla_ax, exit_ax, out_ax)
    has_affirmative_4axis_coverage = all(
        bool(ax)
        and str(ax.get("status") or "") == "ALIGNED_A_PLUS"
        and str(((ax.get("governing_citation") or {}).get("doc")) or "").strip() != ""
        and len(str(((ax.get("governing_citation") or {}).get("quote")) or "").strip()) >= 16
        for ax in required_axes
    )
    sw = sla_ax.get("witness") if isinstance(sla_ax.get("witness"), dict) else {}
    sla_affirmative = sw.get("sla_committed") is not False and not bool(sw.get("enterprise_order_scoped"))
    wire_clean = not wire_ax or str(wire_ax.get("status") or "ALIGNED_A_PLUS") == "ALIGNED_A_PLUS"

    if (
        overall_grade in {"A+", "A"}
        and ret_days == 0
        and not has_ml_training
        and has_affirmative_4axis_coverage
        and sla_affirmative
        and wire_clean
    ):
        return "SAFE TO SIGN AS-IS"

    return "FLIP CONFIG BEFORE PRODUCTION"


def _build_plain_english_summary(
    audit: dict[str, Any],
    *,
    headline_call: HeadlineCall,
    plan_tier: str,
    exposure: dict[str, Any],
) -> str:
    """Produce strictly 2 crisp, jargon-free sentences tailored to the vendor and plan tier."""
    dom = str(audit.get("domain") or "this vendor").strip().lower()
    raw_name = str(audit.get("display_name") or dom).split("(")[0].strip() or dom
    name = _clean_frag(raw_name) or _clean_frag(dom)
    raw_tier = (plan_tier or "Self-Serve Pro").strip()
    tier = _clean_frag(re.sub(r"\s*\(public terms\)\s*", "", raw_tier, flags=re.IGNORECASE).strip() or "Self-Serve Pro")

    zdr_ax = _find_axis(audit, "DATA_RETENTION_AND_TRAINING")
    zdr_status = str(zdr_ax.get("status") or "")
    zw = zdr_ax.get("witness") if isinstance(zdr_ax.get("witness"), dict) else {}

    sla_ax = _find_axis(audit, "SLA_EFFECTIVE_PAYOUT")
    sla_status = str(sla_ax.get("status") or "")
    sw = sla_ax.get("witness") if isinstance(sla_ax.get("witness"), dict) else {}

    exit_ax = _find_axis(audit, "EXIT_AND_RENEWAL_LOCK")
    exit_status = str(exit_ax.get("status") or "")
    ew = exit_ax.get("witness") if isinstance(exit_ax.get("witness"), dict) else {}

    out_ax = _find_axis(audit, "OUTPUT_AND_BENCHMARK_RIGHTS")

    wire_ax = _find_axis(audit, "PRE_CONSENT_WIRE_DIFF")
    wire_status = str(wire_ax.get("status") or "")
    ww = wire_ax.get("witness") if isinstance(wire_ax.get("witness"), dict) else {}

    ret_days = zw.get("max_retention_days")
    train_prompts = bool(zw.get("ml_training_on_prompts"))
    train_telem = bool(zw.get("ml_training_on_telemetry"))
    fail_open = bool(zw.get("fail_open_unattested_upstream_routing"))
    trackers = [_clean_frag(t) for t in list(ww.get("undisclosed_or_pre_consent_trackers") or []) if _clean_frag(t)]
    notice_days = int(exposure.get("notice_window_days") or 0)
    unprot_sla = _fmt_usd_commas(exposure["unprotected_outage_exposure_usd"])

    # Sentence 1: Primary Data Custody / ZDR / DPA Reality
    if _public_terms(audit):
        if not audit.get("scraped_documents"):
            return "Public legal terms could not be retrieved. Training, retention, renewal and service credits are unverified."
        data = _verified_claim(zdr_ax) or "Training and retention remain unverified in the retrieved terms."
        renewal = _verified_claim(exit_ax) or "Renewal and notice requirements remain unverified."
        if dom == "openai.com" and (out_ax.get("witness") or {}).get("benchmark_publication_unverified"):
            renewal = renewal.rstrip(".") + " · Customer benchmark publication rights remain unverified."
        return " ".join(part.replace(". ", " · ") for part in (data, renewal))

    if headline_call == "SAFE TO SIGN AS-IS" and not audit.get("uploaded_paper"):
        scraped_docs = audit.get("scraped_documents") or []
        cited_docs = {
            str(((ax.get("governing_citation") or {}).get("doc")) or "").strip()
            for ax in (audit.get("axes") or [])
            if isinstance(ax, dict) and str(((ax.get("governing_citation") or {}).get("doc")) or "").strip()
        }
        doc_count = len(scraped_docs) if scraped_docs else max(1, len(cited_docs))
        doc_word = "document" if doc_count == 1 else "documents"
        s1 = (
            f"No conflicting carveout across {doc_count} public {doc_word} crawled for {name} ({tier}): "
            "posted retention, SLA, cancellation, and output clauses match its plan-page disclosures."
        )
        s2 = (
            "Verify order-form precedence, subprocessor schedules, and uptime-credit attachments "
            "with counsel before signing."
        )
        return _clean_neutral_text(f"{s1} {s2}")

    has_uploaded_paper = bool(audit.get("uploaded_paper"))
    if dom == "openai.com" and not has_uploaded_paper and zw.get("retention_period_unverified"):
        return (
            "The commercial DPA limits processing to service delivery, while consumer ChatGPT users can opt out of training. "
            "API log retention and customer benchmark publication rights remain unverified."
        )
    if has_uploaded_paper and (train_prompts or train_telem or fail_open) and zdr_ax.get("governing_reality"):
        return _clean_neutral_text(f"Uploaded contract terms require review. {zdr_ax['governing_reality']}")
    if has_uploaded_paper and not (train_prompts or train_telem or fail_open):
        # Uploaded excerpts need no public vendor default to fill a missing term.
        if zw.get("ml_training_unspecified"):
            s1 = "The uploaded contract terms leave model training rights unverified."
        else:
            s1 = "The uploaded contract terms contain no identified permission to train on customer data."
        if ret_days == 0:
            s2 = "The excerpt calls for immediate deletion."
        elif ret_days is not None:
            s2 = f"The excerpt describes retention for up to {ret_days} days."
        else:
            s2 = "Check the governing schedule for the retention period."
        return _clean_neutral_text(f"{s1} {s2}")
    if dom == "openrouter.ai" and not has_uploaded_paper:
        s1 = (
            f"OpenRouter does not train on your prompts by default, though upstream model providers on {tier} "
            "may retain or train on inputs unless request-level or account-level ZDR routing is turned on."
        )
        s2 = (
            'Pass `"provider": {"zdr": true, "data_collection": "deny"}` on every production API call (or lock ZDR '
            "in account Privacy Settings), and note that public terms provide no uptime credit SLA."
        )
        return _clean_neutral_text(f"{s1} {s2}")

    bot_blocked, _nda_gated, readable_docs = _inspect_audit_gates(audit)
    explicit_nda_gate = any(
        isinstance(gp, dict) and str(gp.get("gate_kind") or "").upper() == "NDA_PORTAL_GATED"
        for gp in (audit.get("gated_pages") or [])
    )
    post_term_only = bool(zw.get("post_termination_deletion_only"))
    exit_quote_low = str(((exit_ax.get("governing_citation") or {}).get("quote")) or "").lower()
    has_24h_cancel = bool(re.search(r"\bat\s+least\s+24\s+hours\s+before\b", exit_quote_low))
    ev_comp = str(audit.get("evidence_completeness") or "").strip().upper()
    if bot_blocked:
        blocked_n = len(bot_blocked)
        url_word = "URL" if blocked_n == 1 else "URLs"
        if readable_docs > 0:
            page_word = "page" if readable_docs == 1 else "pages"
            s1 = (
                f"Loaded {readable_docs} public policy {page_word} on {name}, while "
                f"anti-bot protection blocked {blocked_n} governing {url_word} for {tier}."
            )
            s2 = (
                "Review the partial clauses below and attach a PDF or DOCX copy of the vendor's Order Form or "
                "Data Processing Addendum to verify overriding terms before signing."
            )
        else:
            s1 = (
                f"Anti-bot protection on {name} blocked access to {blocked_n} policy "
                f"{url_word}, so {tier} data retention and model-training terms remain unverified from public pages."
            )
            s2 = (
                "Apply the workspace controls below and attach a PDF or DOCX copy of the vendor's Order Form or "
                "Data Processing Addendum to audit the governing contract directly."
            )
        return _clean_neutral_text(f"{s1} {s2}")

    if ev_comp == "INSUFFICIENT_PUBLIC_LEGAL_DOCS" or str(audit.get("overall_status") or "") == "INSUFFICIENT_PUBLIC_LEGAL_DOCS":
        s1 = (
            f"No public Terms of Service, Privacy Policy, or Data Processing Addendum were found on {dom}."
        )
        s2 = (
            "This domain publishes no legal or AI data-handling policies to evaluate; attach a PDF or DOCX contract "
            "above if you have an offline agreement to review."
        )
        return _clean_neutral_text(f"{s1} {s2}")

    if ev_comp == "UNREACHABLE_NO_PUBLIC_DOCS":
        s1 = (
            f"No public policy pages responded on {name} during live discovery, so {tier} data retention "
            "and model-training obligations remain unverified."
        )
        s2 = (
            "Attach the vendor PDF or DOCX Order Form or Data Processing Addendum above to audit governing "
            "clauses directly before routing production workloads."
        )
        return _clean_neutral_text(f"{s1} {s2}")

    if fail_open:
        days_txt = f"up to {int(ret_days)} days" if ret_days else "extended diagnostic windows"
        s1 = (
            f"Public documentation describes attested private GPUs, yet on {tier} the runtime gateway defaults "
            f"to forwarding overflow requests to external hosts that retain error logs for {days_txt}."
        )
    elif zdr_status == "DOC_GATED_BEHIND_CLICKWRAP" or str(audit.get("overall_grade") or "") == "GATED":
        if explicit_nda_gate:
            s1 = (
                f"{name} keeps its Data Processing Addendum behind an NDA portal on {tier}, "
                "leaving prompt-deletion deadlines and subprocessor obligations unverifiable from public pages."
            )
        else:
            s1 = (
                f"Public pages for {name} on {tier} do not include a verifiable Data Processing Addendum or retention schedule, "
                "leaving deletion deadlines and subprocessor obligations unverified."
            )
    elif post_term_only or (dom == "stripe.com" and not has_uploaded_paper):
        s1 = (
            f"{name}'s public DPA covers deletion after termination but leaves retention during service unverified."
        )
    elif zdr_status == "DEFINITION_CARVEOUT" and train_telem and not train_prompts:
        if isinstance(ret_days, int) and ret_days > 0:
            s1 = (
                f"Trust pages market zero-day data retention, yet on {tier} the governing contract retains logs for "
                f"{int(ret_days)} days and excludes error and feedback telemetry from customer data so the vendor can train models "
                "on diagnostic payloads."
            )
        else:
            s1 = (
                f"Trust pages market zero-day data retention, yet on {tier} the governing terms carve out reported feedback and security-flagged exchanges "
                "from no-training protections without publishing a fixed numeric day limit."
            )
    elif train_prompts and train_telem:
        days_txt = f" for up to {int(ret_days)} days" if (isinstance(ret_days, int) and ret_days > 0) else ""
        src_lbl = "Uploaded contract terms" if has_uploaded_paper else f"Published {tier} terms"
        s1 = (
            f"{src_lbl} permit {name} to retain customer inputs{days_txt} and use prompts and usage "
            "telemetry for model training unless a workspace opt-out or commercial API addendum is executed."
        )
    elif train_prompts:
        days_txt = f" and retain customer data for up to {int(ret_days)} days" if (has_uploaded_paper and isinstance(ret_days, int) and ret_days > 0) else ""
        src_lbl = "Uploaded contract terms" if has_uploaded_paper else f"Published {tier} terms"
        s1 = (
            f"{src_lbl} allow customer prompts to be used for model training{days_txt} by default until you "
            "move traffic to commercial API credentials or execute a written no-training rider."
        )
    elif train_telem:
        s1 = (
            f"{name} excludes direct prompt training on {tier}, yet the governing schedules reserve a license "
            "to train or tune machine-learning models on diagnostic, feedback, or operational telemetry."
        )
    elif isinstance(ret_days, int) and int(ret_days) > 0:
        src_lbl = "Uploaded contract terms" if has_uploaded_paper else f"Published {tier} terms"
        s1 = (
            f"{src_lbl} prohibit training models on customer inputs, though default operational "
            f"settings allow {name} to retain request or diagnostic logs for up to {int(ret_days)} days until "
            "zero-retention controls are enabled."
        )
    elif ret_days is None:
        s1 = (
            f"Published {tier} excerpts for {name} do not specify a verified numeric day limit for active request retention; "
            "confirm retention schedules and training opt-outs in the governing DPA or customer agreement."
        )
    else:
        s1 = (
            f"{name} supports zero-day payload retention and no-training terms on {tier} once a workspace "
            "administrator locks privacy controls prior to production traffic."
        )

    # Sentence 2: Secondary Commercial / SLA / Renewal / Output / Pre-Consent Network Consequence
    secondary_clauses: list[str] = []
    spend_noun = "subscription and usage fees" if dom in _NON_TOKEN_SAAS_DOMAINS else "metered API charges"
    if sla_status == "FORMULA_CAP_ZEROED":
        secondary_clauses.append(
            f"service-level credits exclude {spend_noun} or forfeit claims outside a narrow window "
            f"({unprot_sla}/mo uncovered on a major outage)"
        )
    elif sla_status in {"NO_SLA_COMMITTED", "DOC_GATED_BEHIND_CLICKWRAP"} or sw.get("sla_committed") is False or sw.get("enterprise_order_scoped"):
        secondary_clauses.append(
            f"the public terms do not confirm uptime credits for {spend_noun}"
        )

    if exit_status == "NOTICE_RATCHET_LOCK" or Decimal(exposure["auto_renewal_lock_exposure_usd"]) > Decimal("0"):
        lock_fmt = _fmt_usd_commas(exposure["auto_renewal_lock_exposure_usd"])
        if has_24h_cancel:
            secondary_clauses.append(
                "cited subscription terms require cancelling at least 24 hours before renewal to avoid next-period billing"
            )
        elif notice_days >= 45:
            secondary_clauses.append(
                f"missing the {notice_days}-day advance non-renewal cutoff commits {lock_fmt} across the next renewal term"
            )
        elif notice_days > 0:
            secondary_clauses.append(
                f"annual orders require {notice_days} days' advance written notice to prevent automatic rollover"
            )

    if publication := _publication_summary(out_ax):
        secondary_clauses.append(publication)

    if wire_status == "PRE_CONSENT_BEACON" and not _timing_unverified(audit, wire_ax):
        preview_tr = _join_english(trackers[:2]) if trackers else "third-party analytics scripts"
        secondary_clauses.append(
            f"pre-consent network inspection recorded {preview_tr} loading before affirmative cookie-banner opt-in"
        )

    if not secondary_clauses:
        s2 = f"Run a synthetic ZDR Canary Probe against {tier} endpoints before routing confidential production workloads."
    elif len(secondary_clauses) == 1:
        c0 = secondary_clauses[0]
        s2 = f"{c0[0].upper()}{c0[1:]}."
    else:
        c0 = secondary_clauses[0]
        s2 = f"{c0[0].upper()}{c0[1:]}, and {secondary_clauses[1]}."

    return _clean_neutral_text(f"{s1} {s2}")


def _build_immediate_config_fix(
    audit: dict[str, Any],
    *,
    headline_call: HeadlineCall,
    plan_tier: str,
    exposure: dict[str, Any],
) -> str:
    dom = str(audit.get("domain") or "").strip().lower()
    zdr_ax = _find_axis(audit, "DATA_RETENTION_AND_TRAINING")
    zdr_status = str(zdr_ax.get("status") or "")
    zw = zdr_ax.get("witness") if isinstance(zdr_ax.get("witness"), dict) else {}
    wire_ax = _find_axis(audit, "PRE_CONSENT_WIRE_DIFF")
    wire_status = str(wire_ax.get("status") or "")
    ww = wire_ax.get("witness") if isinstance(wire_ax.get("witness"), dict) else {}
    trackers = list(ww.get("undisclosed_or_pre_consent_trackers") or [])
    notice_days = int(exposure.get("notice_window_days") or 0)

    bot_blocked, _nda_gated, _readable_docs = _inspect_audit_gates(audit)
    matched_recipe = _match_domain_config_recipe(dom)
    has_paper = bool(audit.get("uploaded_paper"))

    if has_paper:
        return "Compare this draft with the governing agreement and verify the actual service settings separately."

    steps: list[str] = []
    if matched_recipe is not None:
        steps.append(matched_recipe)
        if bot_blocked and not has_paper:
            blocked_target = str(bot_blocked[0].get("url") or dom)
            steps.append(
                f"Automated crawling hit an anti-bot challenge on {blocked_target}; attach your {dom} Order Form or "
                "DPA (.pdf or .docx) in the uploader above to verify governing clauses directly."
            )
    elif bot_blocked:
        blocked_target = str(bot_blocked[0].get("url") or dom)
        steps.append(
            f"Hold production API keys in your secrets manager, disable prompt logging and model-training toggles "
            f"in {dom} workspace privacy settings, test live endpoints with a ZDR Canary Probe, and attach the "
            f"vendor's .pdf or .docx Order Form or DPA above because automated crawling stopped at an anti-bot "
            f"challenge on {blocked_target}."
        )
    elif zw.get("fail_open_unattested_upstream_routing"):
        steps.append(
            'Set `"upstream_attestation_required": true` (returning fail-closed HTTP 503 on unverified overflow '
            "hosts) in gateway request headers and disable partner diagnostic logging before sending traffic."
        )
    elif zdr_status == "DOC_GATED_BEHIND_CLICKWRAP" or str(audit.get("overall_grade") or "") == "GATED":
        steps.append(
            f"Hold production credentials in your secrets manager until legal receives the countersigned DPA and "
            f"Subprocessor Schedule from {dom} for {plan_tier}, and test live API endpoints with a ZDR Canary Probe."
        )
    elif zw.get("ml_training_on_prompts") or zw.get("ml_training_on_telemetry"):
        steps.append(
            f"Disable prompt and telemetry model-improvement toggles in {dom} organization administrator privacy "
            "controls, route traffic through commercial API credentials, and attach the 0-day retention rider."
        )
    elif (zw.get("max_retention_days") or 0) > 0:
        steps.append(
            f"Enable zero-day retention (`retention_days = 0`) in {dom} organization security settings and redact "
            "personal identifiers and credentials upstream until a 0-day retention rider is signed."
        )
    else:
        steps.append(
            f"Lock workspace zero-retention privacy controls enabled in {dom} administrator settings for {plan_tier} "
            "and verify post-inference deletion with a synthetic ZDR Canary Probe."
        )

    if notice_days > 0:
        alert_days = notice_days + 5
        scope_prefix = (
            "On annual or enterprise order forms, schedule"
            if Decimal(exposure.get("auto_renewal_lock_exposure_usd", "0.00")) == Decimal("0.00")
            else "Schedule"
        )
        steps.append(
            f"{scope_prefix} a billing calendar reminder {alert_days} days before term expiration (contract notice "
            f"cutoff is {notice_days} days prior) and turn off automatic renewal immediately after checkout."
        )

    if wire_status == "PRE_CONSENT_BEACON" and trackers and not _timing_unverified(audit, wire_ax):
        steps.append(
            f"Gate {_join_english([str(t) for t in trackers[:3]])} behind your affirmative cookie-consent callback "
            "(`ts >= consent_click_ts_ms`) or block third-party session-replay hosts via Content-Security-Policy "
            "on authenticated routes."
        )

    if headline_call == "SAFE TO SIGN AS-IS" and len(steps) == 1 and matched_recipe is None:
        steps.append("Archive the dated SHA-256 policy snapshot receipt with your procurement record for SOC 2 vendor review.")

    return " ".join(steps)


def _build_redline_sections_and_markdown(
    audit: dict[str, Any],
    *,
    headline_call: HeadlineCall,
    plan_tier: str,
    exposure: dict[str, Any],
) -> tuple[list[dict[str, str]], str]:
    dom = str(audit.get("domain") or "vendor.example").strip().lower()
    name = str(audit.get("display_name") or dom).strip()
    snap_date = str(audit.get("crawl_date") or str(audit.get("snapshot_timestamp") or "2026-12-06")[:10])
    doc_sha = str(audit.get("doc_sha256") or "verified")

    zdr_ax = _find_axis(audit, "DATA_RETENTION_AND_TRAINING")
    sla_ax = _find_axis(audit, "SLA_EFFECTIVE_PAYOUT")
    exit_ax = _find_axis(audit, "EXIT_AND_RENEWAL_LOCK")
    out_ax = _find_axis(audit, "OUTPUT_AND_BENCHMARK_RIGHTS")
    wire_ax = _find_axis(audit, "PRE_CONSENT_WIRE_DIFF")

    sections: list[dict[str, str]] = []

    scraped_line_map: dict[str, int] = {
        str(d.get("doc")): int(d.get("lines") or 0)
        for d in (audit.get("scraped_documents") or [])
        if isinstance(d, dict) and d.get("doc")
    }
    bundle_texts: dict[str, str] = (
        audit.get("bundle_texts") if isinstance(audit.get("bundle_texts"), dict) else {}
    )

    def _cite_info(ax: dict[str, Any], default_doc: str) -> tuple[str, str, str, str, bool]:
        gov = ax.get("governing_citation") if isinstance(ax.get("governing_citation"), dict) else {}
        raw_doc = str(gov.get("doc") or "").strip()
        doc = raw_doc or default_doc
        lines = str(gov.get("lines") or "Governing Schedule")
        sha = str(gov.get("sha256_short") or doc_sha)
        raw_q = str(gov.get("quote") or "").strip()
        is_noisy_scrape = (
            raw_q.startswith("#")
            or "Firecrawl public snapshot" in raw_q
            or "Live Policy Snapshot (" in raw_q
            or "Powered by SafeBase" in raw_q
            or '{"props":{"pageProps"' in raw_q
            or "curl -fsSL" in raw_q
            or "© 20" in raw_q
        )
        line_nums = [int(x) for x in re.findall(r"L?(\d+)", lines)]
        valid_bounds = True
        if scraped_line_map:
            if not raw_doc or raw_doc not in scraped_line_map:
                valid_bounds = False
            elif line_nums:
                tot_ln = scraped_line_map[raw_doc]
                if tot_ln > 0 and not (1 <= line_nums[0] <= line_nums[-1] <= tot_ln):
                    valid_bounds = False
        elif not raw_doc:
            valid_bounds = False

        in_bundle_text = True
        if bundle_texts and raw_doc in bundle_texts and raw_q:
            norm_q = re.sub(r"\s+", " ", raw_q)
            norm_doc = re.sub(r"\s+", " ", str(bundle_texts[raw_doc]))
            in_bundle_text = norm_q in norm_doc

        quote_verified = (
            bool(raw_doc)
            and len(raw_q) >= 16
            and gov.get("quote_verified", True)
            and not is_noisy_scrape
            and valid_bounds
            and in_bundle_text
            and str(ax.get("status") or "") != "DOC_GATED_BEHIND_CLICKWRAP"
        )
        if quote_verified:
            return doc, lines, sha, raw_q, True
        return doc, lines, sha, "", False

    # 1. Data Retention, Telemetry Definition & Synchronous 0-Day Deletion
    zw = zdr_ax.get("witness") if isinstance(zdr_ax.get("witness"), dict) else {}
    z_status = str(zdr_ax.get("status") or "")
    z_flagged = (
        z_status != "ALIGNED_A_PLUS"
        or bool(zw.get("max_retention_days") or 0)
        or bool(zw.get("ml_training_on_prompts"))
        or bool(zw.get("ml_training_on_telemetry"))
        or bool(zw.get("fail_open_unattested_upstream_routing"))
        or dom == "openrouter.ai"
    )
    service_rider = service_data_rider(dom)
    if service_rider:
        doc, lines, sha, _, _ = _cite_info(zdr_ax, "Data Processing Addendum")
        sections.append({
            "axis": "DATA_RETENTION_AND_TRAINING",
            "title": "Data use and retention schedule",
            "target_doc": doc,
            "citation_lines": lines,
            "citation_sha256": sha,
            "quote_verified": False,
            "strike_clause": "Add a retention period for each record type and a deletion procedure.",
            "replace_clause": service_rider,
        })
    elif z_flagged:
        doc, lines, sha, quote, q_ok = _cite_info(zdr_ax, "Data Processing Addendum / Privacy Terms")
        fallback_scope = f"Any provision permitting prompt or log retention beyond 0 days, excluding diagnostic telemetry from Customer Data, or gating DPA protections behind separate Enterprise agreements on {plan_tier}."
        sections.append(
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "title": "Zero-Day Data Retention, Subprocessor Custody & Telemetry Inclusion",
                "target_doc": doc,
                "citation_lines": lines,
                "citation_sha256": sha,
                "quote_verified": q_ok,
                "strike_clause": quote if q_ok else fallback_scope,
                "replace_clause": (
                    f'"Customer Data" expressly includes all prompts, completions, context files, embeddings, HTTP error '
                    f"payloads, retry traces, crash dumps, and user feedback submitted under Customer's {plan_tier} "
                    "workspace or API keys. Operational telemetry collected by Provider is restricted to non-content "
                    "numeric HTTP status codes, token counts, and latency counters. Provider and every authorized "
                    "inference subprocessor shall process Customer Data in volatile memory only, delete it immediately "
                    "after each response (zero-day retention), never write payloads to non-volatile "
                    "disk, dead-letter queues, or backups, shall enforce fail-closed ZDR routing (returning HTTP 503 "
                    "rather than falling back to any retaining host), and shall never use Customer Data or derived "
                    "telemetry to train, fine-tune, distill, or evaluate any machine-learning model. Provider remains "
                    "strictly liable for any retention breach by a downstream subprocessor."
                ),
            }
        )

    # 2. SLA Credit Base Restoration (Including Metered API / Token Spend)
    sw = sla_ax.get("witness") if isinstance(sla_ax.get("witness"), dict) else {}
    s_status = str(sla_ax.get("status") or "")
    s_flagged = (
        s_status in {"NO_SLA_COMMITTED", "FORMULA_CAP_ZEROED", "DOC_GATED_BEHIND_CLICKWRAP"}
        or sw.get("sla_committed") is False
        or bool(sw.get("enterprise_order_scoped"))
        or sw.get("fee_pool_includes_token_usage") is False
    )
    if s_flagged:
        doc, lines, sha, quote, q_ok = _cite_info(sla_ax, "Service Level Agreement (SLA Schedule)")
        fallback_scope = "Any exclusion of metered API token, GPU, or usage fees from the SLA credit calculation base, upstream cloud or model-host 5xx fault exclusions, or claim windows shorter than 30 business days."
        if service_rider:
            fallback_scope = "Confirm the uptime commitment and which subscription and usage fees count toward credits."
            q_ok = False
        sections.append(
            {
                "axis": "SLA_EFFECTIVE_PAYOUT",
                "title": "SLA Credit Fee Pool, Upstream Outages & 30-Business-Day Claim Window",
                "target_doc": doc,
                "citation_lines": lines,
                "citation_sha256": sha,
                "quote_verified": q_ok,
                "strike_clause": quote if q_ok else fallback_scope,
                "replace_clause": (
                    "Provider shall maintain 99.9% monthly uptime for production API requests. If uptime falls "
                    "below this level, Customer may claim a credit of 10% of the affected month's service and usage "
                    "fees within 30 business days after month-end. Provider remains responsible for upstream outages."
                ) if service_rider else (
                    f"Provider commits to a minimum 99.9% Monthly Uptime Percentage across Customer's {plan_tier} "
                    "workspace and API endpoints. Service Credit percentages (10% below 99.9%, 25% below 99.0%, and "
                    "50% below 95.0% monthly uptime, counting all unavailable intervals of 5 consecutive minutes or "
                    'longer) apply to 100% of total monthly invoiced charges ("Monthly Fee Pool"), comprising both '
                    "base seat subscriptions and all metered API, token, GPU compute, and storage charges. Outages or "
                    "5xx error rates originating in Provider's upstream cloud or model-hosting providers constitute "
                    "covered downtime, and Customer shall have thirty (30) business days following the end of the "
                    "affected billing month (or receipt of Provider's written root-cause report, whichever is later) "
                    "to submit a credit claim."
                ),
            }
        )

    # 3. Auto-Renewal Notice Cap (<= 15 Days) & Promotional Clawback Waiver
    ew = exit_ax.get("witness") if isinstance(exit_ax.get("witness"), dict) else {}
    e_status = str(exit_ax.get("status") or "")
    notice_days = int(exposure.get("notice_window_days") or ew.get("enterprise_notice_days") or 0)
    e_flagged = (
        e_status in {"NOTICE_RATCHET_LOCK", "DOC_GATED_BEHIND_CLICKWRAP"}
        or notice_days > 15
        or Decimal(exposure.get("auto_renewal_lock_exposure_usd", "0.00")) > Decimal("0.00")
    )
    if e_flagged:
        doc, lines, sha, quote, q_ok = _cite_info(exit_ax, "Master Subscription Agreement (Term & Renewal)")
        fallback_scope = f"Any requirement to provide more than 15 calendar days' advance non-renewal notice (currently {max(notice_days, 30)} days) or any retroactive clawback of promotional discounts upon cancellation."
        sections.append(
            {
                "axis": "EXIT_AND_RENEWAL_LOCK",
                "title": "15-Calendar-Day Renewal Notice Cutoff & Promotional Pricing Protection",
                "target_doc": doc,
                "citation_lines": lines,
                "citation_sha256": sha,
                "quote_verified": q_ok,
                "strike_clause": quote if q_ok else fallback_scope,
                "replace_clause": (
                    "Customer may elect non-renewal of any subscription term by written email notice or self-serve "
                    "billing dashboard toggle at any time up to fifteen (15) calendar days prior to the end of the "
                    "then-current term, and Provider's delivery of a written renewal reminder at least thirty (30) "
                    "calendar days prior to that cutoff is an express condition precedent to automatic renewal. "
                    "Timely non-renewal shall never trigger retroactive clawback, list-rate repricing, or forfeiture "
                    "of previously applied promotional discounts."
                ),
            }
        )

    # 4. Output IP, Fine-Tune Adapter Weights & Unrestricted Benchmark Publication
    ow = out_ax.get("witness") if isinstance(out_ax.get("witness"), dict) else {}
    o_status = str(out_ax.get("status") or "")
    o_flagged = (
        o_status in {"BENCHMARK_OR_DISTILLATION_GAG", "WEIGHT_OWNERSHIP_RETAINED", "DOC_GATED_BEHIND_CLICKWRAP"}
        or ow.get("can_publish_benchmarks_without_consent") is False
        or ow.get("can_publish_benchmarks") is False
        or ow.get("can_train_competing_open_model") is False
        or (
            "customer_owns_fine_tune_weights" in ow
            and ow.get("customer_owns_fine_tune_weights") is False
            and o_status != "ALIGNED_A_PLUS"
        )
    )
    if o_flagged and not service_rider:
        doc, lines, sha, quote, q_ok = _cite_info(out_ax, "Terms of Service (Intellectual Property & Restrictions)")
        fallback_scope = "Any restriction barring Customer from publishing performance or Zero-Data-Retention benchmarks without Provider's prior consent, any retention of Customer-funded fine-tuned adapter weights, or any downstream restriction on Customer Outputs."
        sections.append(
            {
                "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
                "title": "Custom Weight Ownership & Unrestricted Benchmark Publication Rights",
                "target_doc": doc,
                "citation_lines": lines,
                "citation_sha256": sha,
                "quote_verified": q_ok,
                "strike_clause": quote if q_ok else fallback_scope,
                "replace_clause": (
                    "Customer retains exclusive right, title, and interest in and to all Customer Inputs, Outputs, "
                    "embeddings, fine-tuned checkpoints, and LoRA adapter weights. Provider acquires zero derivative "
                    "model-weight rights and shall not use Customer payloads, distillation targets, preference pairs, "
                    "or usage metadata to train or tune any model offered to third parties. Customer may evaluate, "
                    "distill from its own Customer Data and Outputs, and publicly publish latency, accuracy, pricing, "
                    "and Zero-Data-Retention canary test results without prior notice to or consent from Provider."
                ),
            }
        )

    # 5. Pre-Consent Wire Hygiene & Subprocessor Notice Lock
    ww = wire_ax.get("witness") if isinstance(wire_ax.get("witness"), dict) else {}
    w_status = str(wire_ax.get("status") or "")
    trackers = list(ww.get("undisclosed_or_pre_consent_trackers") or [])
    is_pre_consent_beacon = w_status == "PRE_CONSENT_BEACON" and not _timing_unverified(audit, wire_ax)
    w_flagged = is_pre_consent_beacon or w_status == "DOC_GATED_BEHIND_CLICKWRAP"
    if w_flagged:
        doc, lines, sha, quote, q_ok = _cite_info(wire_ax, "Privacy Policy & Subprocessor Register")
        tracker_note = (
            f" (specifically {_join_english([str(t) for t in trackers])})"
            if (is_pre_consent_beacon and trackers)
            else ""
        )
        fallback_scope = f"Any pre-consent firing of non-essential analytics, ad-tech, or session-replay scripts{tracker_note} or unilateral subprocessor additions without advance notice."
        sections.append(
            {
                "axis": "PRE_CONSENT_WIRE_DIFF",
                "title": "Pre-Consent Web Tracker Prohibition & 30-Day Subprocessor Notice",
                "target_doc": doc,
                "citation_lines": lines,
                "citation_sha256": sha,
                "quote_verified": q_ok,
                "strike_clause": quote if q_ok else fallback_scope,
                "replace_clause": (
                    f"Provider shall load only strictly necessary authentication, bot-protection, and payment scripts "
                    f"prior to affirmative user consent (`ts >= consent_click_ts_ms`) and shall keep behavioral "
                    f"analytics, advertising pixels, and DOM session-replay recorders{tracker_note} disabled across "
                    "authenticated Customer workspaces. Provider shall maintain a current Subprocessor Schedule and "
                    "deliver at least thirty (30) calendar days' prior written email notice with a penalty-free "
                    "termination right before authorizing any new Subprocessor to process Customer Data."
                ),
            }
        )

    # Even if 0 axes are flagged (a 100% clean A+ vendor), provide a concise Anti-Regression Lock-In Rider
    if not sections:
        sections.append(
            {
                "axis": "ANTI_REGRESSION_LOCK",
                "title": "Subprocessor Freeze & Continuous ZDR Canary Enforcement",
                "target_doc": "Master Agreement / Online Terms Modification Clause",
                "citation_lines": "Modification / URL Terms",
                "citation_sha256": doc_sha,
                "quote_verified": False,
                "strike_clause": "Any unilateral right to modify online Terms, Privacy Policy, DPA, or SLA schedules during the Term to diminish data-retention or uptime protections.",
                "replace_clause": (
                    f"Provider's verified {snap_date} commitments (`sha256:{doc_sha}`) establishing 0-day volatile "
                    "retention, zero machine-learning training on prompts or telemetry, and penalty-free cancellation "
                    "apply as a contractual floor throughout the Term and cannot be diminished by unilateral URL "
                    "updates. Provider shall deliver thirty (30) calendar days' prior written email notice before "
                    "onboarding any new inference subprocessor, and agrees that verified Zero-Data-Retention canary "
                    "test results showing an unpermitted post-inference external HTTP fetch require host isolation "
                    "within twenty-four (24) hours, written root-cause disclosure within forty-eight (48) hours, and, "
                    "if uncured within five (5) business days, immediate termination for cause with a pro-rata refund "
                    "of prepaid unearned fees."
                ),
            }
        )

    md_lines = [
        f"# BINDING ORDER FORM RIDER & DATA CUSTODY ADDENDUM FOR {name.upper()} (`{dom}`)",
        "",
        f"- **Vendor:** {name} (`{dom}`)",
        f"- **Evaluated Plan Tier:** `{plan_tier}`",
        f"- **Litil Clause Check Call:** **{headline_call.replace(' — ', ': ')}**",
        f"- **Audited Policy Bundle Snapshot:** `{snap_date}` (`sha256:{doc_sha}`)",
        f"- **Modeled Unprotected Dollar Exposure Addressed:** {exposure['plain_english_summary']}",
        "",
        "## Section 0. Order of Precedence & Anti-Browsewrap Override",
        (
            "In the event of any conflict or ambiguity between this Binding Order Form Rider (\"Rider\") and any "
            f"other agreement or online policy referenced by **{name}** (\"Provider\") for **{plan_tier}**, the "
            "governing order of precedence shall be: (1) this signed Rider, (2) the signed Order Form (excluding "
            "pre-printed hyperlinked policy overrides), (3) the executed Data Processing Addendum (\"DPA\"), "
            "(4) the Service Level Agreement (\"SLA\"), (5) the Master Subscription Agreement (\"MSA\"), and "
            "(6) public documentation or marketing pages. Where Provider's DPA or subprocessor schedule is gated "
            "behind a confidentiality portal, delivery of the complete unredacted DPA and subprocessor schedule "
            "is an express condition precedent to Customer's payment obligations. No unilateral update to any "
            "hyperlinked URL, trust center page, or clickwrap prompt during the Term may diminish the protections "
            "in this Rider absent a mutually signed written amendment."
        ),
        "",
    ]

    for idx, sec in enumerate(sections, start=1):
        quoted_strike = str(sec["strike_clause"])
        if sec.get("quote_verified"):
            action_lines = [
                f'- **STRIKE:** ~~"{quoted_strike}"~~',
                f"- **REPLACE WITH:** {sec['replace_clause']}",
            ]
        else:
            action_lines = [
                f"- **REQUESTED OVERRIDE SCOPE (NO VERIFIED PUBLIC CLAUSE TO STRIKE):** {quoted_strike}",
                f"- **ADD BINDING CLAUSE:** {sec['replace_clause']}",
            ]
        md_lines.extend(
            [
                f"## Section {idx}. {sec['title']}",
                f"- **Governing Schedule Cited:** `{sec['target_doc']}` ({sec['citation_lines']} · `sha256:{sec['citation_sha256']}`)",
                *action_lines,
                "",
            ]
        )

    md_lines.extend(
        [
            "## Execution Block",
            "",
            "| CUSTOMER | PROVIDER (" + name.upper() + ") |",
            "| :--- | :--- |",
            "| Signature: ___________________________ | Signature: ___________________________ |",
            "| Name / Title: ________________________ | Name / Title: ________________________ |",
            "| Date: ________________________________ | Date: ________________________________ |",
            "",
            "*Prepared with Litil Clause Check for counsel review; not independent legal advice.*",
        ]
    )

    return sections, "\n".join(md_lines)


CLICKWRAP_POSTURE_NOTICE = (
    "Standard online terms govern unless superseded by a signed agreement. Use the technical "
    "controls below, or attach an Order Form, DPA, or MSA to draft overriding terms."
)


def _collect_cited_online_urls(audit: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    up = audit.get("uploaded_paper")
    if isinstance(up, dict):
        for u in up.get("extracted_urls") or []:
            s = str(u or "").strip()
            if s and s not in seen:
                seen.add(s)
                urls.append(s)
    for row in audit.get("discovery_journey") or []:
        if not isinstance(row, dict):
            continue
        role = str(row.get("role") or "")
        u = str(row.get("url") or "").strip()
        if u and u not in seen and role in {"governing_legal", "offsite_incorporation"}:
            seen.add(u)
            urls.append(u)
    if not urls:
        dom = str(audit.get("domain") or "vendor.example").strip().lower()
        urls.extend([f"https://{dom}/terms", f"https://{dom}/privacy"])
    return urls[:6]


def build_uploaded_paper_special_terms_override(
    audit: dict[str, Any],
    *,
    plan_tier: str,
) -> str:
    """Draft a concrete Order Form Special-Terms `"Notwithstanding [URL]..."` override grounded in crawled Hop-1/Hop-2 URLs."""
    dom = str(audit.get("domain") or "vendor.example").strip().lower()
    if rider := service_data_rider(dom):
        return rider
    name = str(audit.get("display_name") or dom).strip()
    up = audit.get("uploaded_paper") if isinstance(audit.get("uploaded_paper"), dict) else {}
    fname = str(up.get("filename") or "Order Form / DPA")
    ov = up.get("override_analysis") if isinstance(up.get("override_analysis"), dict) else {}
    remaining = [str(x).strip() for x in (ov.get("remaining_online_carveouts") or []) if str(x).strip()]
    online_urls = _collect_cited_online_urls(audit)
    url_list_str = ", ".join(online_urls)

    tier_low = plan_tier.lower()
    if any(w in tier_low for w in ("subscription", "agreement", "terms", "dpa", "services", "platform", "products", "cloud", "orders")):
        scope_phrase = f"Customer's use of {name} under {plan_tier}"
    else:
        scope_phrase = f"Customer's {plan_tier} subscription and API usage"
    flowdown_clause = (
        "written 0-day flow-down obligations and fail-closed ZDR routing (returning HTTP 503 rather than routing to any retaining host)"
        if dom == "openrouter.ai"
        else "written zero-retention flow-down obligations across all authorized subprocessors"
    )
    override_text = (
        f"Special Terms and Order of Precedence ({fname}): "
        f"Notwithstanding anything to the contrary in {url_list_str}, or any other linked policy, "
        f"trust center page, product-specific schedule, or clickwrap prompt referenced by {name} ({dom}), "
        f"this signed Order Form and Data Custody Override govern {scope_phrase}: "
        "(1) \"Customer Data\" includes all prompts, completions, context files, HTTP error payloads, retry traces, "
        "and user feedback, processed in volatile memory only and deleted immediately after each response "
        "(zero retention); (2) Provider and its subprocessors shall never use Customer Data or operational "
        "telemetry to train, fine-tune, distill, or evaluate any machine-learning model; (3) Provider remains strictly "
        f"liable for downstream subprocessor compliance under {flowdown_clause}; and (4) no unilateral update to any "
        "referenced URL during the Term may diminish these obligations absent a mutually signed written amendment."
    )
    if dom == "openrouter.ai":
        override_text += " Customer owns all outputs. Provider shall bind its upstream providers to this assignment."
    if remaining:
        gap_notes = " ".join(f"[{i + 1}] {g}" for i, g in enumerate(remaining))
        override_text = f"{override_text}\n\nOpen Gaps Closed in Uploaded Draft ({fname}): {gap_notes}"
    return _clean_neutral_markdown(override_text)


def _parse_cit_obj(
    cit: Any,
    *,
    urls_by_doc: dict[str, str],
    default_doc: str,
    default_url: str,
) -> dict[str, Any]:
    c = cit if isinstance(cit, dict) else {}
    doc = str(c.get("doc") or default_doc).strip() or default_doc
    nums = [int(n) for n in re.findall(r"\d+", str(c.get("lines") or "1"))]
    s_ln = max(1, nums[0]) if nums else 1
    e_ln = max(s_ln, nums[-1]) if nums else s_ln
    if c.get("start_line") is not None:
        try:
            s_ln = max(1, int(c["start_line"]))
            e_ln = max(s_ln, int(c.get("end_line") or s_ln))
        except (TypeError, ValueError):
            pass
    quote = str(c.get("quote") or c.get("verbatim_quote") or "")
    url = str(c.get("url") or urls_by_doc.get(doc) or default_url).strip() or default_url
    if url.startswith("uploaded://") or doc == "00-uploaded-paper.md":
        # Private evidence must survive unchanged, including whitespace and typography.
        quote_verified = bool(quote) and c.get("quote_verified", True)
    else:
        # Preserve verbatim public source quotes without mutating words like "Fraud" into "contractually excluded"
        quote = re.sub(r"\s{2,}", " ", quote.replace("\u2014", ": ")).strip()
        quote_verified = bool(quote) and not is_synthetic_commentary_quote(quote)
    return {
        "doc": doc,
        "url": url,
        "start_line": s_ln,
        "end_line": e_ln,
        "quote": quote,
        "quote_verified": quote_verified,
    }


def _urls_by_doc_from_audit(audit: dict[str, Any]) -> dict[str, str]:
    dom = str(audit.get("domain") or "vendor.example").strip().lower()
    urls: dict[str, str] = {}
    for row in audit.get("discovery_journey") or []:
        if isinstance(row, dict) and row.get("doc") and row.get("url"):
            urls[str(row["doc"])] = str(row["url"])
    for row in audit.get("scraped_documents") or []:
        if isinstance(row, dict) and row.get("doc") and row.get("url") and str(row["doc"]) not in urls:
            urls[str(row["doc"])] = str(row["url"])
    if dom:
        urls.setdefault("homepage.md", f"https://{dom}")
    return urls


def _has_settings_zdr_toggle(dom: str, zdr_status: str, zw: dict[str, Any]) -> bool:
    if dom in {"openrouter.ai", "cursor.com", "openai.com", "together.ai", "fireworks.ai", "groq.com", "firecrawl.dev", "cloudflare.com", "perplexity.ai", "wandb.ai"}:
        return True
    if zdr_status == "TIER_GATED_CARVEOUT" and not zw.get("ml_training_on_prompts") and not zw.get("ml_training_on_telemetry") and not zw.get("fail_open_unattested_upstream_routing"):
        if zw.get("zdr_available") is True:
            return True
    return False


def draft_source(pasted: bool) -> dict[str, str]:
    mode = "pasted" if pasted else "uploaded"
    return {
        "source_kind": f"{mode}_draft",
        "source_label": f"Your {mode} draft (not verified published vendor terms)",
    }


def draft_output_summary(witness: dict[str, Any]) -> str:
    """Publication permission and assignment of output IP are independent findings."""
    owner = witness.get("owns_outputs")
    publication = witness.get("can_publish_benchmarks_without_consent")
    ownership = (
        "The draft gives the customer ownership of outputs." if owner is True else
        "The provider retains rights in outputs." if owner is False else
        "Output ownership is unverified."
    )
    permissions = (
        "The draft allows benchmark publication without prior approval." if publication is True else
        "The draft restricts benchmark publication." if publication is False else
        "Benchmark publication rights remain unverified."
    )
    return f"{ownership} {permissions}"


def _draft_fine_print_checks(audit: dict[str, Any]) -> list[dict[str, Any]]:
    """Only the submitted paper supports findings here. A domain is not evidence of its contents."""
    source = draft_source(audit.get("source_kind") == "pasted_draft")
    paper = audit["uploaded_paper"]
    doc = paper.get("mounted_doc_name") or "00-uploaded-paper.md"
    url = "uploaded://" + str(paper.get("filename") or "contract")
    checks = []
    for axis_name, check_id, title, action in (
        ("DATA_RETENTION_AND_TRAINING", "data_and_training", "Data Retention & Model Training",
         "Check the deletion deadline and training ban against the governing agreement and its exceptions."),
        ("OUTPUT_AND_BENCHMARK_RIGHTS", "output_and_ip", "Output Ownership & Benchmarks",
         "Confirm output ownership and publication rights separately in the governing agreement."),
        ("EXIT_AND_RENEWAL_LOCK", "renewal_and_term_changes", "Renewal Notice & Term Changes",
         "Check the notice deadline, renewal term and price changes in the order form."),
        ("SLA_EFFECTIVE_PAYOUT", "sla_and_liability", "Uptime SLA & Liability Caps",
         "Confirm which fees qualify for credits and when claims are due."),
        ("PRE_CONSENT_WIRE_DIFF", "website_trackers", "Marketing Site Trackers",
         "Check a browser network log to verify tracker timing."),
    ):
        axis = _find_axis(audit, axis_name)
        witness = axis.get("witness") or {}
        status = axis.get("status")
        missing = not status or status == "DOC_GATED_BEHIND_CLICKWRAP"
        severity = "unverified" if missing else "clear" if status == "ALIGNED_A_PLUS" else "contract_trap"
        impact = axis.get("governing_reality") or "The draft does not address this issue."
        if check_id == "output_and_ip":
            impact = draft_output_summary(witness)
            if severity == "clear" and (witness.get("owns_outputs") is not True
                                        or witness.get("can_publish_benchmarks_without_consent") is not True):
                severity = "unverified"
        elif check_id == "data_and_training" and severity == "clear" and witness.get("ml_training_unspecified"):
            severity = "unverified"
        check = {
            **source,
            "id": check_id,
            "title": title,
            "severity": severity,
            "impact_summary": impact,
            "action_text": action,
            "resolvable_by_setting": False,
            "default_setting_id": None,
            "remediation_type": "signed_contract_rider" if severity == "contract_trap" else "none",
        }
        for key, field in (("site_claim", "front_door_citation"), ("binding_term", "governing_citation")):
            citation = axis.get(field) or {}
            if missing or citation.get("doc") != doc:
                citation = {}
            check[key] = {
                **source,
                **_parse_cit_obj(citation, urls_by_doc={doc: url}, default_doc=doc, default_url=url),
            }
        checks.append(check)
    return checks


def build_fine_print_checks(
    audit: dict[str, Any],
    *,
    plan_tier: str,
    exposure: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build 5 separated plain-English checks (`data_and_training`, `output_and_ip`,
    `renewal_and_term_changes`, `sla_and_liability`, `website_trackers`)."""
    if audit.get("uploaded_paper"):
        return _draft_fine_print_checks(audit)
    dom = str(audit.get("domain") or "vendor.example").strip().lower()
    urls_by_doc = _urls_by_doc_from_audit(audit)
    ev_comp = str(audit.get("evidence_completeness") or "").strip().upper()
    if ev_comp == "INSUFFICIENT_PUBLIC_LEGAL_DOCS" or str(audit.get("overall_status") or "") == "INSUFFICIENT_PUBLIC_LEGAL_DOCS":
        wire_ax = _find_axis(audit, "PRE_CONSENT_WIRE_DIFF")
        no_doc_cit = {
            "doc": "01-homepage.md",
            "url": f"https://{dom}",
            "start_line": 1,
            "end_line": 1,
            "quote": f"No public legal policy or privacy document published on {dom}.",
        }
        return [
            {
                "id": "data_and_training",
                "title": "Data Retention & Model Training",
                "severity": "unverified",
                "impact_summary": f"No public Privacy Policy or Data Processing Addendum found on {dom}.",
                "site_claim": no_doc_cit,
                "binding_term": no_doc_cit,
                "action_text": "Do not send confidential data unless an offline agreement establishes retention and training rules.",
                "resolvable_by_setting": False,
                "default_setting_id": None,
            },
            {
                "id": "output_and_ip",
                "title": "Output Ownership & Benchmarks",
                "severity": "unverified",
                "impact_summary": f"No public Terms of Service or IP ownership clauses found on {dom}.",
                "site_claim": no_doc_cit,
                "binding_term": no_doc_cit,
                "action_text": "Attach an offline contract (.pdf or .docx) to verify intellectual property terms.",
                "resolvable_by_setting": False,
                "default_setting_id": None,
            },
            {
                "id": "renewal_and_term_changes",
                "title": "Renewal Notice & Term Changes",
                "severity": "unverified",
                "impact_summary": f"No public subscription, billing, or renewal terms found on {dom}.",
                "site_claim": no_doc_cit,
                "binding_term": no_doc_cit,
                "action_text": "Confirm term length and cancellation rules in any offline order form.",
                "resolvable_by_setting": False,
                "default_setting_id": None,
            },
            {
                "id": "sla_and_liability",
                "title": "Uptime SLA & Liability Caps",
                "severity": "unverified",
                "impact_summary": f"No public Service Level Agreement or liability limitation terms found on {dom}.",
                "site_claim": no_doc_cit,
                "binding_term": no_doc_cit,
                "action_text": "Attach an offline MSA or SLA schedule to evaluate availability and liability caps.",
                "resolvable_by_setting": False,
                "default_setting_id": None,
            },
            {
                "id": "website_trackers",
                "title": "Marketing Site Trackers",
                "severity": "clear",
                "impact_summary": f"Checked initial page load on {dom}; no third-party ad or analytics trackers detected.",
                "site_claim": _parse_cit_obj(wire_ax.get("front_door_citation"), urls_by_doc=urls_by_doc, default_doc="01-homepage.md", default_url=f"https://{dom}"),
                "binding_term": _parse_cit_obj(wire_ax.get("governing_citation"), urls_by_doc=urls_by_doc, default_doc="01-homepage.md", default_url=f"https://{dom}"),
                "action_text": "No web tracker remediation needed on this page.",
                "resolvable_by_setting": False,
                "default_setting_id": None,
            },
        ]
    bot_blocked, nda_gated, _readable_docs = _inspect_audit_gates(audit)
    dpa_gated_global = (
        str(audit.get("overall_grade") or "").upper() == "GATED"
        or bool(bot_blocked)
        or (bool(nda_gated) and str(_find_axis(audit, "DATA_RETENTION_AND_TRAINING").get("status") or "") == "DOC_GATED_BEHIND_CLICKWRAP")
    )

    zdr_ax = _find_axis(audit, "DATA_RETENTION_AND_TRAINING")
    z_status = str(zdr_ax.get("status") or "DOC_GATED_BEHIND_CLICKWRAP")
    zw = zdr_ax.get("witness") if isinstance(zdr_ax.get("witness"), dict) else {}
    raw_ret_days = zw.get("max_retention_days")
    ret_days: int | None = int(raw_ret_days) if isinstance(raw_ret_days, (int, float)) and not isinstance(raw_ret_days, bool) else None
    post_term_only = bool(zw.get("post_termination_deletion_only")) or dom == "stripe.com"
    explicit_nda_gate = any(
        isinstance(gp, dict) and str(gp.get("gate_kind") or "").upper() == "NDA_PORTAL_GATED"
        for gp in (audit.get("gated_pages") or [])
    )
    train_prompts = bool(zw.get("ml_training_on_prompts"))
    train_telem = bool(zw.get("ml_training_on_telemetry"))
    fail_open = bool(zw.get("fail_open_unattested_upstream_routing"))

    if _public_terms(audit):
        control = zw.get("configuration") or {}
        if z_status == "UNVERIFIED" or not audit.get("scraped_documents"):
            z_sev = "unverified"
        elif control:
            z_sev = "setting_required"
        elif z_status == "VERIFIED_PUBLIC_CLAUSE" and str(zdr_ax.get("grade") or "").upper() in {"A", "A+"} and zw.get("ml_training_on_prompts") is False:
            z_sev = "clear"
        elif zw.get("retention_period_unverified"):
            z_sev = "unverified"
        else:
            z_sev = "clear"
        z_impact = _verified_claim(zdr_ax) or "Training and retention remain unverified."
        z_action = control.get("label") or "Confirm the product, data categories, settings and retention exceptions that apply."
        z_res, z_setting = bool(control), control.get("id")
    elif z_status == "DOC_GATED_BEHIND_CLICKWRAP" or (dpa_gated_global and not _readable_docs):
        z_sev = "nda_gated" if explicit_nda_gate else "schedule_unverified"
        if explicit_nda_gate:
            z_impact = f"Binding retention and subprocessor schedules for {plan_tier} sit behind an NDA portal and cannot be verified from public pages."
        else:
            z_impact = f"Binding DPA and retention schedules for {plan_tier} are not verified in the public bundle."
        z_action = "Request the vendor's DPA and subprocessor list before sending internal or customer data."
        z_res = False
        z_setting: str | None = None
    elif post_term_only:
        z_sev = "contract_trap"
        dpa_ref = "Public DPA Section 3.1(h)" if dom == "stripe.com" else "The public DPA"
        z_impact = (
            f"{dpa_ref} covers return or deletion after termination, with exceptions for legal obligations. "
            "The retention period during service remains unverified."
        )
        z_action = "Check the DPA retention schedule and confirm active processing retention limits before sending regulated or customer PII."
        z_res = False
        z_setting = None
    elif dom == "openai.com" and zw.get("retention_period_unverified"):
        z_sev = "setting_required"
        z_impact = str(zdr_ax["governing_reality"])
        z_action = "Check organization data controls and confirm the API log retention period in the applicable agreement."
        z_res = False
        z_setting = None
    elif dom == "openrouter.ai":
        z_sev = "setting_required"
        z_impact = (
            "OpenRouter does not train on prompts unless prompt logging is enabled, while upstream model providers "
            'may retain or train on inputs unless ZDR routing (`"provider": {"zdr": true, "allow_fallbacks": false}`) or account ZDR mode is enabled.'
        )
        z_action = 'Pass `"provider": {"zdr": true, "data_collection": "deny", "allow_fallbacks": false}` on every API call and turn off prompt logging in account Privacy Settings.'
        z_res = True
        z_setting = "enforce_zdr_routing"
    elif dom == "anthropic.com":
        z_sev = "setting_required"
        z_impact = (
            "Commercial API terms bar model training on inputs without express permission, retain standard API "
            "inputs and outputs for up to 30 days (longer for safety-flagged Usage Policy violations), and require "
            "organization-level approval for Zero Data Retention."
        )
        z_action = "Route traffic through commercial API keys with Console feedback sharing off, and request an org ZDR addendum if 0-day deletion is mandatory."
        z_res = True
        z_setting = "use_commercial_api_keys"
    elif fail_open or train_telem or (train_prompts and not _has_settings_zdr_toggle(dom, z_status, zw)):
        z_sev = "contract_trap"
        ret_phrase = f"for up to {ret_days} days" if (ret_days is not None and ret_days > 0) else "under an unspecified retention schedule"
        if fail_open:
            z_impact = f"Default gateway routing can forward overflow requests to external hosts that retain error logs {ret_phrase}."
        elif train_telem and not train_prompts:
            z_impact = f"Customer prompts are not trained on by default, yet governing terms carve out reported feedback or diagnostic telemetry ({ret_phrase}) so it may be retained or analyzed."
        else:
            ret_paren = f" ({ret_days} days)" if (ret_days is not None and ret_days > 0) else " (retention schedule unverified)"
            z_impact = f"Default {plan_tier} terms permit prompt retention{ret_paren} and model training unless overridden in writing."
        z_action = "Attach an Order Form override including prompts, errors, and telemetry in Customer Data with 0-day volatile retention and no training."
        z_res = False
        z_setting = None
    elif z_status == "ALIGNED_A_PLUS" and ret_days == 0 and zw.get("zdr_available") is True and not train_prompts and not train_telem:
        z_sev = "clear"
        z_impact = f"Published {plan_tier} terms commit to 0-day prompt retention and bar training on customer inputs and outputs."
        z_action = "Confirm workspace privacy controls stay locked to zero retention before production cutover."
        z_res = False
        z_setting = None
    elif _has_settings_zdr_toggle(dom, z_status, zw):
        z_sev = "setting_required"
        ret_note = f"up to {ret_days} days" if (ret_days is not None and ret_days > 0) else "under provider default schedules"
        z_impact = f"No model training on {plan_tier} once privacy controls are configured, though default settings may retain operational logs {ret_note}."
        z_action = "Turn on workspace Zero Data Retention or privacy mode and disable prompt logging before sending confidential data."
        z_res = True
        z_setting = "enable_workspace_zdr"
    else:
        z_sev = "contract_trap"
        if ret_days is not None and ret_days > 0:
            z_impact = f"Operational logs may be retained up to {ret_days} days under standard {plan_tier} terms without a written ZDR addendum."
        else:
            z_impact = f"Active operational retention window is not specified in the saved {plan_tier} excerpts; confirm the governing DPA schedule."
        z_action = "Sign a Zero Data Retention addendum or DPA before routing sensitive customer data."
        z_res = False
        z_setting = None

    checks: list[dict[str, Any]] = [
        {
            "id": "data_and_training",
            "title": "Data Retention & Model Training",
            "severity": z_sev,
            "requires_retention_schedule": bool(post_term_only or zw.get("retention_period_unverified")),
            "impact_summary": _clean_neutral_text(z_impact),
            "site_claim": _parse_cit_obj(
                zdr_ax.get("front_door_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="homepage.md",
                default_url=f"https://{dom}",
            ),
            "binding_term": _parse_cit_obj(
                zdr_ax.get("governing_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="terms.md",
                default_url=f"https://{dom}/terms",
            ),
            "action_text": _clean_neutral_text(z_action),
            "resolvable_by_setting": z_res,
            "default_setting_id": z_setting,
        }
    ]

    # 2. Output & IP
    out_ax = _find_axis(audit, "OUTPUT_AND_BENCHMARK_RIGHTS")
    o_status = str(out_ax.get("status") or "ALIGNED_A_PLUS")
    ow = out_ax.get("witness") if isinstance(out_ax.get("witness"), dict) else {}
    out_quote_low = str(((out_ax.get("governing_citation") or {}).get("quote")) or "").lower()
    defers_to_model_terms = bool(
        dom == "openrouter.ai"
        or ow.get("defers_to_upstream_model_terms")
        or "set forth in the model terms" in out_quote_low
    )
    o_flagged = (
        o_status in {"BENCHMARK_OR_DISTILLATION_GAG", "WEIGHT_OWNERSHIP_RETAINED"}
        or ow.get("can_publish_benchmarks_without_consent") is False
        or ow.get("can_publish_benchmarks") is False
        or ow.get("can_train_competing_open_model") is False
        or ("customer_owns_fine_tune_weights" in ow and ow.get("customer_owns_fine_tune_weights") is False and o_status != "ALIGNED_A_PLUS" and not defers_to_model_terms)
    )
    if ow.get("benchmark_publication_unverified"):
        o_sev = "unverified"
        o_impact = _clean_neutral_text(out_ax.get("governing_reality") or "Benchmark publication rights remain unverified.")
        o_action = "Check the applicable customer agreement and publication policy before sharing results."
    elif o_status == "DOC_GATED_BEHIND_CLICKWRAP":
        o_sev = "nda_gated" if explicit_nda_gate else "unverified"
        o_impact = (
            "Output rights, custom weights, and benchmark restrictions sit behind an NDA portal."
            if explicit_nda_gate
            else "Output rights, custom weights, and benchmark terms are not verified in the public bundle."
        )
        o_action = "Obtain the full commercial agreement to check output ownership and evaluation rights."
    elif defers_to_model_terms:
        o_sev = "setting_required"
        o_impact = "You retain rights in Inputs, while Output ownership and benchmark terms are governed by each selected upstream model's terms."
        o_action = "Check the selected model's terms before publishing comparative benchmarks or commercializing outputs."
    elif dom == "stripe.com" or ow.get("portability_api_export_documented"):
        o_sev = "unverified"
        agmt_ref = "the Stripe Services Agreement" if dom == "stripe.com" else "the Master Services Agreement"
        o_impact = f"DPA confirms programmatic API export of stored account data (excluding PCI-scoped card credentials); check {agmt_ref} for IP and benchmark publication terms."
        o_action = f"Confirm output IP and benchmark publication clauses in {agmt_ref} before publishing comparative tests."
    elif o_flagged and (publication := _publication_summary(out_ax)):
        o_sev = "unverified" if publication.startswith("benchmark publication rights remain") else "contract_trap"
        o_impact = publication[0].upper() + publication[1:] + "."
        o_action = "Confirm the scope of evaluation, publication and competitive use in the applicable agreement."
    elif o_flagged:
        o_sev = "contract_trap"
        o_impact = "The terms limit the customer's rights to model outputs or custom weights."
        o_action = "Add an Order Form carveout confirming customer ownership of outputs and adapter weights plus benchmark evaluation rights."
    else:
        o_sev = "clear"
        o_impact = "Customer retains rights to inputs and outputs with no broad ban on publishing benchmarks."
        o_action = "No contract edit needed for standard internal or customer-facing outputs."
    checks.append(
        {
            "id": "output_and_ip",
            "title": "Output Ownership & Benchmarks",
            "severity": o_sev,
            "impact_summary": _clean_neutral_text(o_impact),
            "site_claim": _parse_cit_obj(
                out_ax.get("front_door_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="homepage.md",
                default_url=f"https://{dom}",
            ),
            "binding_term": _parse_cit_obj(
                out_ax.get("governing_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="terms.md",
                default_url=f"https://{dom}/terms",
            ),
            "action_text": _clean_neutral_text(o_action),
            "resolvable_by_setting": False,
            "default_setting_id": None,
        }
    )

    # 3. Renewal & Term Changes
    exit_ax = _find_axis(audit, "EXIT_AND_RENEWAL_LOCK")
    e_status = str(exit_ax.get("status") or "ALIGNED_A_PLUS")
    ew = exit_ax.get("witness") if isinstance(exit_ax.get("witness"), dict) else {}
    exit_quote_low = str(((exit_ax.get("governing_citation") or {}).get("quote")) or "").lower()
    has_24h_cancel = bool(re.search(r"\bat\s+least\s+24\s+hours\s+before\b", exit_quote_low))
    raw_ew_notice = ew.get("enterprise_notice_days")
    notice_days = int(raw_ew_notice) if isinstance(raw_ew_notice, int) else int(exposure.get("notice_window_days") or 0)
    renewal_lock_dec = Decimal(exposure.get("auto_renewal_lock_exposure_usd", "0.00"))
    renewal_lock_fmt = _fmt_usd_commas(quantize_usd(renewal_lock_dec))
    if _public_terms(audit) or e_status == "UNVERIFIED":
        e_sev = "unverified" if ew.get("auto_renews") is None else "clear"
        e_impact = _verified_claim(exit_ax) or "Renewal and notice requirements remain unverified."
        e_action = "Check the current order and calendar any applicable notice deadline."
        e_res, e_setting = False, None
    elif e_status == "DOC_GATED_BEHIND_CLICKWRAP" or dom == "stripe.com":
        e_sev = "nda_gated" if explicit_nda_gate else "unverified"
        e_impact = (
            "Renewal notice windows and cancellation terms sit behind an NDA portal."
            if explicit_nda_gate
            else "Renewal notice windows and cancellation terms are not verified in the public bundle."
        )
        e_action = "Confirm the notice cutoff and auto-renewal rules before issuing an annual PO."
        e_res, e_setting = False, None
    elif has_24h_cancel:
        e_sev = "setting_required"
        e_impact = "Cited subscription terms state you must cancel at least 24 hours before renewal to avoid billing for the next period; confirm the applicable plan and renewal time."
        e_action = "Cancel in billing settings at least 24 hours ahead of renewal, or confirm whether a signed annual Order Form specifies a longer notice cutoff."
        e_res, e_setting = True, "disable_auto_renewal"
    elif e_status == "NOTICE_RATCHET_LOCK" or renewal_lock_dec > Decimal("0.00") or notice_days > 30:
        e_sev = "contract_trap"
        if notice_days > 0 and renewal_lock_dec > Decimal("0.00"):
            e_impact = f"Missing the {notice_days}-day advance non-renewal cutoff locks in {renewal_lock_fmt} for the next renewal term."
        elif notice_days > 0:
            e_impact = f"Agreement requires {notice_days} days' advance written notice before term end to stop auto-renewal."
        else:
            e_impact = "Governing subscription terms include automatic renewal; check the applicable Order Form for exact non-renewal notice deadlines."
        e_action = (
            f"Cap non-renewal notice at 15 calendar days and set a billing reminder {max(notice_days, 15) + 5} days before renewal."
            if notice_days > 0
            else "Confirm the exact non-renewal cutoff in your Order Form and turn off auto-renew if unneeded."
        )
        e_res, e_setting = False, "disable_auto_renewal"
    elif notice_days > 0:
        e_sev = "setting_required"
        e_impact = f"Self-serve plans cancel online; annual orders require {notice_days} days' advance notice to prevent rollover ($0 lock on monthly billing)."
        e_action = f"Turn off auto-renew in billing settings right after checkout and set a calendar reminder {notice_days + 5} days before renewal."
        e_res, e_setting = True, "disable_auto_renewal"
    else:
        e_sev = "clear"
        e_impact = f"Cancel online anytime on {plan_tier} with $0 automatic annual renewal lock-in."
        e_action = "No renewal notice trap found; keep billing auto-renew alerts on as standard hygiene."
        e_res, e_setting = False, None
    checks.append(
        {
            "id": "renewal_and_term_changes",
            "title": "Renewal Notice & Term Changes",
            "severity": e_sev,
            "impact_summary": _clean_neutral_text(e_impact),
            "site_claim": _parse_cit_obj(
                exit_ax.get("front_door_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="homepage.md",
                default_url=f"https://{dom}",
            ),
            "binding_term": _parse_cit_obj(
                exit_ax.get("governing_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="terms.md",
                default_url=f"https://{dom}/terms",
            ),
            "action_text": _clean_neutral_text(e_action),
            "resolvable_by_setting": e_res,
            "default_setting_id": e_setting,
        }
    )

    # 4. SLA & Liability
    sla_ax = _find_axis(audit, "SLA_EFFECTIVE_PAYOUT")
    s_status = str(sla_ax.get("status") or "NO_SLA_COMMITTED")
    sw = sla_ax.get("witness") if isinstance(sla_ax.get("witness"), dict) else {}
    unprot_dec = Decimal(exposure.get("unprotected_outage_exposure_usd", "0.00"))
    enf_dec = Decimal(exposure.get("enforceable_uptime_credit_usd", "0.00"))
    imp_dec = Decimal(exposure.get("implied_uptime_credit_usd", "0.00"))
    unprot_fmt = _fmt_usd_commas(quantize_usd(unprot_dec))
    enf_fmt = _fmt_usd_commas(quantize_usd(enf_dec))
    imp_fmt = _fmt_usd_commas(quantize_usd(imp_dec))

    if s_status == "UNVERIFIED" or _public_terms(audit):
        s_impact = _verified_claim(sla_ax) or "SLA unverified"
        s_sev = "clear" if sw.get("sla_committed") and _verified_claim(sla_ax) else "unverified"
        s_action = "Check service eligibility, exclusions, claim deadlines and which fees count."
    elif s_status == "DOC_GATED_BEHIND_CLICKWRAP":
        s_sev = "nda_gated" if explicit_nda_gate else "unverified"
        s_impact = (
            "An NDA is required to review the schedule for uptime and service credits."
            if explicit_nda_gate
            else "The public terms do not confirm an uptime commitment or which fees qualify for credits."
        )
        s_action = "Request the vendor SLA Schedule before committing production workloads."
    elif s_status in {"NO_SLA_COMMITTED", "FORMULA_CAP_ZEROED"} or sw.get("sla_committed") is False or sw.get("enterprise_order_scoped") or unprot_dec > Decimal("0.00"):
        s_sev = "contract_trap"
        if enf_dec == Decimal("0.00") and s_status == "FORMULA_CAP_ZEROED":
            claim_days = sw.get("claim_window_business_days")
            cap_pct = sw.get("credit_cap_pct")
            cap_note = f"{cap_pct}% credit cap and " if cap_pct else ""
            win_note = f"{claim_days}-day claim forfeiture window" if claim_days else "narrow claim forfeiture window"
            s_impact = f"Headline SLA credits drop to $0.00 enforceable payout due to {cap_note}{win_note} (leaving {unprot_fmt}/mo exposed)."
        elif enf_dec == Decimal("0.00"):
            fees = "subscription and usage fees" if dom in _NON_TOKEN_SAAS_DOMAINS else "seat and metered API fees"
            outage_hrs = float(exposure.get("outage_mins") or 840) / 60.0
            s_impact = f"No public credit confirmed for {fees} ({unprot_fmt}/mo gap assuming a 50% credit for a {outage_hrs:g}-hour outage)."
        elif dom in _NON_TOKEN_SAAS_DOMAINS:
            s_impact = f"SLA credits cap at {enf_fmt}/mo instead of {imp_fmt}/mo because usage fees are excluded from the credit base ({unprot_fmt}/mo gap)."
        else:
            s_impact = f"SLA credits cap at {enf_fmt}/mo instead of {imp_fmt}/mo because metered token usage is excluded ({unprot_fmt}/mo gap)."
        s_action = (
            "For uptime-critical production apps, add an SLA rider covering 100% of monthly subscription and usage charges with a 30-day claim window."
            if dom in _NON_TOKEN_SAAS_DOMAINS
            else "For uptime-critical production apps, add an SLA rider covering 100% of monthly seat and token charges or run multi-provider failover."
        )
    else:
        s_sev = "clear"
        s_impact = f"Binding uptime credit schedule covers {enf_fmt}/mo on a major outage across seats and metered usage."
        s_action = "Keep the published SLA schedule in your vendor procurement file."
    checks.append(
        {
            "id": "sla_and_liability",
            "title": "Uptime SLA & Liability Caps",
            "severity": s_sev,
            "impact_summary": _clean_neutral_text(s_impact),
            "site_claim": _parse_cit_obj(
                sla_ax.get("front_door_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="homepage.md",
                default_url=f"https://{dom}",
            ),
            "binding_term": _parse_cit_obj(
                sla_ax.get("governing_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="terms.md",
                default_url=f"https://{dom}/terms",
            ),
            "action_text": _clean_neutral_text(s_action),
            "resolvable_by_setting": False,
            "default_setting_id": None,
        }
    )

    # 5. Website Trackers (strictly isolated from API data_and_training & API data_clearance)
    wire_ax = _find_axis(audit, "PRE_CONSENT_WIRE_DIFF")
    w_status = str(wire_ax.get("status") or "ALIGNED_A_PLUS")
    ww = wire_ax.get("witness") if isinstance(wire_ax.get("witness"), dict) else {}
    trackers = [_clean_frag(t) for t in list(ww.get("undisclosed_or_pre_consent_trackers") or []) if _clean_frag(t)]
    capture_ok = str(ww.get("capture_status") or "").upper() == "OK"
    if w_status == "DOC_GATED_BEHIND_CLICKWRAP":
        w_sev = "nda_gated" if explicit_nda_gate else "unverified"
        w_impact = (
            "Subprocessor and cookie disclosures sit behind an NDA portal; marketing site scripts remain unverified."
            if explicit_nda_gate
            else "Subprocessor and cookie disclosures are not verified in the public bundle; marketing site scripts remain unverified."
        )
        w_action = "Request the Subprocessor Register and call APIs only from backend services."
        w_res, w_setting = False, None
    elif _timing_unverified(audit, wire_ax) or (
        not capture_ok and not trackers and not audit.get("is_self_owned_canary")
    ):
        w_sev = "unverified"
        w_impact = "Tracker timing is unverified. The saved pages do not show which requests ran before consent."
        w_action = "Upload a browser network log (.har) to check when trackers loaded."
        w_res, w_setting = False, None
    elif w_status == "PRE_CONSENT_BEACON" and trackers:
        w_sev = "setting_required"
        w_impact = (
            f"Marketing pages load {_join_english(trackers[:4])} before cookie consent. "
            "This applies to public web pages only and does not route API prompts to ad pixels."
        )
        w_action = "Call the vendor API from backend services only and block marketing analytics hosts via Content-Security-Policy in browser apps."
        w_res, w_setting = True, "block_marketing_trackers_csp"
    elif trackers and ww.get("matches_policy") is True:
        w_sev = "clear"
        n_tr = len(trackers)
        noun = "disclosed analytics domain" if n_tr == 1 else "disclosed analytics domains"
        w_impact = (
            f"{n_tr} {noun} ({_join_english(trackers[:4])}) observed before consent interaction; "
            "0 undisclosed ad trackers detected on public pages."
        )
        w_action = "Keep routing API calls through backend services; disclosed web analytics scripts apply to public pages rather than API traffic."
        w_res, w_setting = False, None
    else:
        w_sev = "clear"
        w_impact = "No undisclosed pre-consent third-party web trackers detected on public pages."
        w_action = "Keep routing API calls through backend services rather than browser clients."
        w_res, w_setting = False, None
    checks.append(
        {
            "id": "website_trackers",
            "title": "Marketing Site Trackers",
            "severity": w_sev,
            "impact_summary": _clean_neutral_text(w_impact),
            "site_claim": _parse_cit_obj(
                wire_ax.get("front_door_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="privacy.md",
                default_url=f"https://{dom}/privacy",
            ),
            "binding_term": _parse_cit_obj(
                wire_ax.get("governing_citation"),
                urls_by_doc=urls_by_doc,
                default_doc="privacy.md",
                default_url=f"https://{dom}/privacy",
            ),
            "action_text": _clean_neutral_text(w_action),
            "resolvable_by_setting": w_res,
            "default_setting_id": w_setting,
        }
    )
    for chk in checks:
        c_sev = str(chk.get("severity") or "")
        if c_sev == "clear":
            chk["remediation_type"] = "none"
        elif bool(chk.get("resolvable_by_setting")):
            chk["remediation_type"] = "self_serve_setting"
        elif chk["id"] == "website_trackers" and c_sev == "unverified":
            # Missing capture evidence calls for inspection, not a contract amendment.
            chk["remediation_type"] = "none"
        elif c_sev in {"nda_gated", "schedule_unverified", "unverified"}:
            chk["remediation_type"] = "request_dpa"
        else:
            chk["remediation_type"] = "signed_contract_rider"
    return checks


def build_data_clearance(
    audit: dict[str, Any],
    *,
    plan_tier: str,
    fine_print_checks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build 4 workload clearance rows; marketing-homepage `website_trackers` NEVER downgrades API clearance."""
    dom = str(audit.get("domain") or "vendor.example").strip().lower()
    zdr_ax = _find_axis(audit, "DATA_RETENTION_AND_TRAINING")
    z_status = str(zdr_ax.get("status") or "")
    zw = zdr_ax.get("witness") if isinstance(zdr_ax.get("witness"), dict) else {}
    raw_ret_days = zw.get("max_retention_days")
    ret_days: int | None = int(raw_ret_days) if isinstance(raw_ret_days, (int, float)) and not isinstance(raw_ret_days, bool) else None
    post_term_only = bool(zw.get("post_termination_deletion_only")) or dom == "stripe.com"
    explicit_nda_gate = any(
        isinstance(gp, dict) and str(gp.get("gate_kind") or "").upper() == "NDA_PORTAL_GATED"
        for gp in (audit.get("gated_pages") or [])
    )
    train_prompts = bool(zw.get("ml_training_on_prompts"))
    train_telem = bool(zw.get("ml_training_on_telemetry"))
    fail_open = bool(zw.get("fail_open_unattested_upstream_routing"))
    data_check = next((c for c in fine_print_checks if c["id"] == "data_and_training"), {})
    data_sev = str(data_check.get("severity") or "setting_required")

    if audit.get("uploaded_paper"):
        months = zw.get("max_retention_months")
        period = f"{months} months" if months else f"{ret_days} days" if ret_days is not None else "Unverified"
        return [
            {
                "id": identifier,
                "label": label,
                "status": "needs_contract",
                "call": "Review uploaded rider",
                "retention_window": period,
                "outside_hosts": "Check the subprocessor schedule",
                "reason": "Confirm that the draft governs this workload.",
            }
            for identifier, label in (
                ("internal_code", "Internal Code & Docs"),
                ("customer_data", "Customer Data & PII"),
                ("regulated_legal", "Regulated / Legal Files"),
                ("public_eval", "Public / Non-Sensitive"),
            )
        ]

    if data_sev in {"nda_gated", "schedule_unverified"}:
        ret_win = "Behind NDA portal" if explicit_nda_gate else "DPA / schedule unverified"
        host_win = "Unverified (NDA portal)" if explicit_nda_gate else "Unverified in public bundle"
        reason_code = (
            "Binding DPA and retention limits sit behind an NDA portal. Request the DPA before pasting code."
            if explicit_nda_gate
            else "Binding DPA and retention schedule are not verified in the public bundle. Request the DPA before pasting code."
        )
        return [
            {
                "id": "internal_code",
                "label": "Internal Code & Docs",
                "status": data_sev,
                "call": "Request DPA first",
                "retention_window": ret_win,
                "outside_hosts": host_win,
                "reason": reason_code,
            },
            {
                "id": "customer_data",
                "label": "Customer Data & PII",
                "status": data_sev,
                "call": "Request DPA first",
                "retention_window": ret_win,
                "outside_hosts": host_win,
                "reason": "Customer PII requires reviewing the DPA and subprocessor list before upload.",
            },
            {
                "id": "regulated_legal",
                "label": "Regulated / Legal Files",
                "status": data_sev,
                "call": "Request DPA first",
                "retention_window": ret_win,
                "outside_hosts": host_win,
                "reason": "Do not upload regulated files until governing compliance addenda are signed and verified.",
            },
            {
                "id": "public_eval",
                "label": "Public / Non-Sensitive",
                "status": "safe_now",
                "call": "Safe for public tests",
                "retention_window": "Unverified (no confidential payload)",
                "outside_hosts": "Public endpoints only",
                "reason": "Safe for non-confidential research, public text, and synthetic test prompts.",
            },
        ]

    has_public_docs = bool(
        audit.get("scraped_documents")
        or audit.get("doc_sha256")
        or audit.get("sources")
        or audit.get("source_urls")
        or audit.get("documents")
        or audit.get("doc_index")
        or any(isinstance(ax, dict) and (ax.get("evidence") or ax.get("citations")) for ax in (audit.get("axes") or []))
    )
    if data_sev == "unverified" and has_public_docs:
        note = "Public terms found, but they do not confirm how prompts and files are retained or used for training."
        return [
            {
                "id": identifier,
                "label": label,
                "status": "needs_contract",
                "call": "Confirm data terms",
                "retention_window": "Not stated in public terms",
                "outside_hosts": "Check subprocessor list",
                "reason": note,
            }
            for identifier, label in (
                ("internal_code", "Internal Code & Docs"),
                ("customer_data", "Customer Data & PII"),
                ("regulated_legal", "Regulated / Legal Files"),
            )
        ] + [
            {
                "id": "public_eval",
                "label": "Public / Non-Sensitive",
                "status": "safe_now",
                "call": "Safe for public tests",
                "retention_window": "Not stated in public terms",
                "outside_hosts": "Public endpoints only",
                "reason": "Safe for non-confidential research, public text, and synthetic test prompts.",
            }
        ]

    if data_sev == "unverified":
        return [
            {
                "id": "internal_code",
                "label": "Internal Code & Docs",
                "status": "not_safe",
                "call": "No public legal terms",
                "retention_window": "Unverified (no policy found)",
                "outside_hosts": "Unverified",
                "reason": "No public Terms of Service, Privacy Policy, or DPA found on this domain.",
            },
            {
                "id": "customer_data",
                "label": "Customer Data & PII",
                "status": "not_safe",
                "call": "No public legal terms",
                "retention_window": "Unverified (no policy found)",
                "outside_hosts": "Unverified",
                "reason": "No public Privacy Policy or DPA found on this domain.",
            },
            {
                "id": "regulated_legal",
                "label": "Regulated / Legal Files",
                "status": "not_safe",
                "call": "No public legal terms",
                "retention_window": "Unverified (no policy found)",
                "outside_hosts": "Unverified",
                "reason": "Regulated workloads require an executed DPA and verified retention terms.",
            },
            {
                "id": "public_eval",
                "label": "Public / Non-Sensitive",
                "status": "needs_contract",
                "call": "No public legal terms",
                "retention_window": "Unverified (no policy found)",
                "outside_hosts": "Unverified",
                "reason": "Domain publishes no commercial service terms or privacy disclosures.",
            },
        ]

    if dom == "openrouter.ai":
        return [
            {
                "id": "internal_code",
                "label": "Internal Code & Docs",
                "status": "needs_setting",
                "call": "Turn on ZDR routing",
                "retention_window": "0 days with ZDR on; provider default otherwise",
                "outside_hosts": "ZDR endpoints only when locked",
                "reason": "Default routing can send prompts to logging or training providers until ZDR routing and privacy settings are turned on.",
            },
            {
                "id": "customer_data",
                "label": "Customer Data & PII",
                "status": "needs_setting",
                "call": "Enforce ZDR + deny logging",
                "retention_window": "0 days with ZDR on (CSAM scan exception)",
                "outside_hosts": "Attested ZDR providers only",
                "reason": "Set request-level ZDR routing and turn off account prompt logging before sending customer data.",
            },
            {
                "id": "regulated_legal",
                "label": "Regulated / Legal Files",
                "status": "needs_contract",
                "call": "Sign DPA + Enterprise ZDR",
                "retention_window": "Requires signed DPA",
                "outside_hosts": "Contracted ZDR providers only",
                "reason": "Regulated or HIPAA workloads need an executed OpenRouter DPA and a zero-retention provider allowlist.",
            },
            {
                "id": "public_eval",
                "label": "Public / Non-Sensitive",
                "status": "safe_now",
                "call": "Safe to run now",
                "retention_window": "0 days with ZDR flag",
                "outside_hosts": "Selected model providers",
                "reason": "OpenRouter does not train on prompts by default and supports ZDR routing on public benchmarks.",
            },
        ]

    if dom == "anthropic.com":
        return [
            {
                "id": "internal_code",
                "label": "Internal Code & Docs",
                "status": "needs_setting",
                "call": "Use commercial API keys",
                "retention_window": "Up to 30 days (0 days with org ZDR)",
                "outside_hosts": "Anthropic API subprocessors",
                "reason": "Commercial API terms bar training on inputs. Keep Console feedback sharing off and avoid consumer claude.ai.",
            },
            {
                "id": "customer_data",
                "label": "Customer Data & PII",
                "status": "needs_contract",
                "call": "Request org ZDR addendum",
                "retention_window": "30 days default (longer if safety-flagged)",
                "outside_hosts": "Anthropic commercial subprocessors",
                "reason": "Standard API retains inputs up to 30 days (longer if flagged for safety review) unless an org ZDR agreement is approved.",
            },
            {
                "id": "regulated_legal",
                "label": "Regulated / Legal Files",
                "status": "needs_contract",
                "call": "Sign BAA + org ZDR",
                "retention_window": "30 days unless waived by ZDR",
                "outside_hosts": "HIPAA-eligible endpoints under BAA",
                "reason": "Health and regulated legal files require a signed Anthropic BAA and org-level ZDR approval.",
            },
            {
                "id": "public_eval",
                "label": "Public / Non-Sensitive",
                "status": "safe_now",
                "call": "Safe to run now",
                "retention_window": "Up to 30 days",
                "outside_hosts": "Anthropic API endpoints",
                "reason": "Commercial API terms bar training on Customer Content without permission. Website web trackers do not touch API traffic.",
            },
        ]

    if post_term_only:
        return [
            {
                "id": "internal_code",
                "label": "Internal Code & Docs",
                "status": "needs_contract",
                "call": "Check DPA schedule",
                "retention_window": "Governed by DPA (deletion on termination)",
                "outside_hosts": "Disclosed subprocessors",
                "reason": "DPA Section 3.1(h) covers return or deletion after termination, with exceptions for legal obligations.",
            },
            {
                "id": "customer_data",
                "label": "Customer Data & PII",
                "status": "needs_contract",
                "call": "Check DPA schedule",
                "retention_window": "Governed by DPA (deletion on termination)",
                "outside_hosts": "Disclosed DPA subprocessors",
                "reason": "Active processing retention follows the DPA and statutory financial record schedules; confirm your DPA schedule before sending PII.",
            },
            {
                "id": "regulated_legal",
                "label": "Regulated / Legal Files",
                "status": "needs_contract",
                "call": "Confirm signed DPA / PCI scope",
                "retention_window": "Check DPA schedule",
                "outside_hosts": "Disclosed DPA subprocessors",
                "reason": "Regulated payment, health, or legal records require confirming active DPA retention schedules and applicable addenda.",
            },
            {
                "id": "public_eval",
                "label": "Public / Non-Sensitive",
                "status": "safe_now",
                "call": "Safe for public tests",
                "retention_window": "Governed by DPA (deletion on termination)",
                "outside_hosts": "Disclosed subprocessors",
                "reason": "Public non-confidential test payloads carry no customer PII exposure.",
            },
        ]

    if data_sev == "clear":
        return [
            {
                "id": "internal_code",
                "label": "Internal Code & Docs",
                "status": "safe_now",
                "call": "Safe to use now",
                "retention_window": "0 days",
                "outside_hosts": "Disclosed subprocessors only",
                "reason": _clean_neutral_text(f"Public {plan_tier} terms commit to 0-day retention and zero model training."),
            },
            {
                "id": "customer_data",
                "label": "Customer Data & PII",
                "status": "safe_now",
                "call": "Safe to use now",
                "retention_window": "0 days",
                "outside_hosts": "Disclosed subprocessors only",
                "reason": "Customer inputs and outputs stay under 0-day retention with no training license.",
            },
            {
                "id": "regulated_legal",
                "label": "Regulated / Legal Files",
                "status": "needs_contract",
                "call": "Confirm BAA / DPA",
                "retention_window": "0 days under public terms",
                "outside_hosts": "Disclosed subprocessors only",
                "reason": "Attach a signed DPA or BAA if healthcare, payment, or regulated client rules apply.",
            },
            {
                "id": "public_eval",
                "label": "Public / Non-Sensitive",
                "status": "safe_now",
                "call": "Safe to use now",
                "retention_window": "0 days",
                "outside_hosts": "Disclosed subprocessors only",
                "reason": "Zero retention and zero training commitments apply.",
            },
        ]

    if data_sev == "setting_required" and zw.get("retention_period_unverified"):
        return [
            {
                "id": identifier,
                "label": label,
                "status": "safe_now" if identifier == "public_eval" else "needs_contract",
                "call": "Public tests only" if identifier == "public_eval" else "Check DPA schedule",
                "retention_window": "API retention unverified",
                "outside_hosts": "Check subprocessor schedule",
                "reason": "Use only synthetic or public data." if identifier == "public_eval"
                          else "Confirm the API log retention period and eligible endpoints in writing.",
            }
            for identifier, label in (
                ("internal_code", "Internal Code & Docs"),
                ("customer_data", "Customer Data & PII"),
                ("regulated_legal", "Regulated / Legal Files"),
                ("public_eval", "Public / Non-Sensitive"),
            )
        ]
    if data_sev == "setting_required":
        default_ret_lbl = f"up to {ret_days} days default" if (ret_days is not None and ret_days > 0) else "check DPA schedule"
        ret_str = f"0 days with ZDR toggle; {default_ret_lbl}"
        pub_ret_str = f"Up to {ret_days} days default" if (ret_days is not None and ret_days > 0) else "Check policy schedule"
        return [
            {
                "id": "internal_code",
                "label": "Internal Code & Docs",
                "status": "needs_setting",
                "call": "Flip privacy setting first",
                "retention_window": ret_str,
                "outside_hosts": "Disclosed subprocessors",
                "reason": "Turn off prompt logging and enable workspace privacy mode before pasting internal code.",
            },
            {
                "id": "customer_data",
                "label": "Customer Data & PII",
                "status": "needs_setting",
                "call": "Flip privacy setting first",
                "retention_window": ret_str,
                "outside_hosts": "Disclosed subprocessors",
                "reason": "Enable org ZDR settings and confirm the DPA covers your subprocessors before sending PII.",
            },
            {
                "id": "regulated_legal",
                "label": "Regulated / Legal Files",
                "status": "needs_contract",
                "call": "Sign DPA / ZDR rider",
                "retention_window": ret_str,
                "outside_hosts": "Contracted subprocessors only",
                "reason": "Regulated files require a signed DPA or Order Form locking 0-day retention.",
            },
            {
                "id": "public_eval",
                "label": "Public / Non-Sensitive",
                "status": "safe_now",
                "call": "Safe for public tests",
                "retention_window": pub_ret_str,
                "outside_hosts": "Standard API endpoints",
                "reason": "Public terms bar direct prompt training once commercial API keys are active.",
            },
        ]

    # Contract trap (telemetry training, prompt training, fail-open overflow, or unverified active retention window)
    bad_status = "not_safe" if (train_prompts or fail_open) else "needs_contract"
    ret_lbl = f"Up to {ret_days} days" if (ret_days is not None and ret_days > 0) else "Check DPA / policy schedule"
    if fail_open:
        host_lbl = "Unverified overflow hosts allowed on default route"
        reason_str = "Default gateway forwards overflow traffic to external hosts that retain error payloads."
        int_call = "Hold until contract rider"
    elif train_telem:
        host_lbl = "Vendor telemetry pipeline"
        reason_str = "Terms exclude diagnostic and error telemetry from Customer Data so the vendor can train models on telemetry."
        int_call = "Redline telemetry clause"
    elif train_prompts:
        host_lbl = "Vendor training and logging pipeline"
        reason_str = _clean_neutral_text(f"Default {plan_tier} terms permit prompt training or multi-day log storage without a written rider.")
        int_call = "Hold until contract rider"
    else:
        host_lbl = "Disclosed subprocessors (check DPA retention schedule)"
        if ret_days is not None and ret_days > 0:
            reason_str = _clean_neutral_text(
                f"Public {plan_tier} terms do not authorize model training on customer data, while operational logs may persist up to {ret_days} days without a ZDR addendum."
            )
        else:
            reason_str = _clean_neutral_text(
                f"Public {plan_tier} terms do not authorize model training on customer data, while active operational retention limits require confirming the DPA schedule."
            )
        int_call = "Confirm DPA retention schedule"
    return [
        {
            "id": "internal_code",
            "label": "Internal Code & Docs",
            "status": bad_status,
            "call": int_call,
            "retention_window": ret_lbl,
            "outside_hosts": host_lbl,
            "reason": reason_str,
        },
        {
            "id": "customer_data",
            "label": "Customer Data & PII",
            "status": "not_safe" if (train_prompts or train_telem or fail_open) else "needs_contract",
            "call": "Do not send without rider" if (train_prompts or train_telem or fail_open) else "Confirm DPA retention schedule",
            "retention_window": ret_lbl,
            "outside_hosts": host_lbl,
            "reason": reason_str,
        },
        {
            "id": "regulated_legal",
            "label": "Regulated / Legal Files",
            "status": "not_safe",
            "call": "Blocked without signed DPA",
            "retention_window": ret_lbl,
            "outside_hosts": host_lbl,
            "reason": "Fails zero-day custody and telemetry-exclusion requirements for regulated data.",
        },
        {
            "id": "public_eval",
            "label": "Public / Non-Sensitive",
            "status": "safe_now",
            "call": "Public tests only",
            "retention_window": ret_lbl,
            "outside_hosts": host_lbl,
            "reason": "Only non-confidential public benchmarks should run until contractual gaps are closed.",
        },
    ]


def build_decision_summary(
    *,
    headline_call: HeadlineCall,
    plain_english: str,
    dpa_gated: bool,
    fine_print_checks: list[dict[str, Any]],
    explicit_nda_gate: bool = False,
) -> dict[str, Any]:
    """Compute plain-English `decision_summary` from headline posture and 5 separated checks."""
    has_contract_trap = any(c.get("severity") == "contract_trap" for c in fine_print_checks)
    has_setting_req = any(c.get("severity") == "setting_required" for c in fine_print_checks)
    data_check = next((c for c in fine_print_checks if c.get("id") == "data_and_training"), {})
    data_sev = str(data_check.get("severity") or "")

    if data_check.get("source_kind") in {"pasted_draft", "uploaded_draft"}:
        verdict_label = "Review uploaded rider"
        can_fix = False
        req_contract = has_contract_trap
    elif data_sev == "unverified":
        verdict_label = "Data terms not confirmed"
        can_fix = False
        req_contract = False
    elif dpa_gated or data_sev in {"nda_gated", "schedule_unverified"}:
        verdict_label = "DPA behind NDA portal" if explicit_nda_gate else "DPA / schedule unverified"
        can_fix = False
        req_contract = True
    elif data_check.get("requires_retention_schedule"):
        verdict_label = "Check the DPA retention schedule"
        can_fix = False
        req_contract = True
    elif headline_call == "SAFE TO SIGN AS-IS" and not has_contract_trap and not has_setting_req:
        verdict_label = "Safe to use now"
        can_fix = False
        req_contract = False
    elif headline_call == "FLIP CONFIG BEFORE PRODUCTION" or data_sev == "setting_required":
        can_fix = True
        req_contract = bool(
            data_sev == "contract_trap"
            or any(
                c.get("severity") == "contract_trap" and c.get("id") in {"data_and_training", "output_and_ip", "renewal_and_term_changes"}
                for c in fine_print_checks
            )
        )
        if req_contract and headline_call == "HOLD · REQUEST DPA OR REDLINE FIRST":
            verdict_label = "Settings and contract edit needed"
        else:
            verdict_label = "Change settings before production"
    else:
        verdict_label = "Negotiate terms before signing"
        can_fix = any(bool(c.get("resolvable_by_setting")) for c in fine_print_checks)
        req_contract = True

    return {
        "verdict_label": verdict_label,
        "summary": _clean_neutral_text(plain_english),
        "can_fix_with_settings": can_fix,
        "requires_contract_edit": req_contract,
    }


def build_interactive_fix(
    audit: dict[str, Any],
    *,
    plan_tier: str,
    fine_print_checks: list[dict[str, Any]],
    redlines_applicable: bool,
    special_terms_override: str,
) -> dict[str, Any]:
    """Build interactive setting toggles and default Order Form override text."""
    dom = str(audit.get("domain") or "vendor.example").strip().lower()
    settings: list[dict[str, Any]] = []

    if dom in _SERVICE_RECORDS:
        settings.append({
            "id": "restrict_sensitive_fields",
            "label": "Tokenize payment data and limit webhook fields" if dom == "stripe.com" else "Redact sensitive fields from service logs",
            "detail": "Confirm the DPA retention periods separately.",
            "closes_checks": [],
            "default_applied": False,
        })
    elif dom == "openrouter.ai":
        settings.extend(
            [
                {
                    "id": "enforce_zdr_routing",
                    "label": 'Enforce request-level ZDR routing (`"provider": {"zdr": true, "data_collection": "deny"}`)',
                    "detail": "Routes inference strictly to Zero Data Retention endpoints and blocks logging providers.",
                    "closes_checks": ["data_and_training"],
                    "default_applied": False,
                },
                {
                    "id": "disable_prompt_logging",
                    "label": "Disable prompt and chat logging in OpenRouter Privacy Settings",
                    "detail": "Prevents opt-in Private Prompt Storage and logging licenses under Section 6.2 of Terms.",
                    "closes_checks": ["data_and_training"],
                    "default_applied": False,
                },
            ]
        )
    elif dom == "anthropic.com":
        settings.extend(
            [
                {
                    "id": "use_commercial_api_keys",
                    "label": "Route production traffic via commercial API keys with Console feedback sharing off",
                    "detail": "Applies Commercial Terms barring model training on Customer Content instead of consumer claude.ai rules.",
                    "closes_checks": ["data_and_training"],
                    "default_applied": False,
                },
            ]
        )
    else:
        data_c = next((c for c in fine_print_checks if c["id"] == "data_and_training"), {})
        if data_c.get("resolvable_by_setting"):
            settings.append(
                {
                    "id": str(data_c.get("default_setting_id") or "enable_workspace_zdr"),
                    "label": "Enable workspace Zero Data Retention and disable prompt logging",
                    "detail": str(data_c.get("action_text") or "Lock workspace privacy controls before production."),
                    "closes_checks": ["data_and_training"],
                    "default_applied": False,
                }
            )

    renewal_c = next((c for c in fine_print_checks if c["id"] == "renewal_and_term_changes"), {})
    if renewal_c.get("severity") in {"setting_required", "contract_trap"}:
        settings.append(
            {
                "id": "disable_auto_renewal",
                "label": "Disable billing auto-renewal and set advance non-renewal reminder",
                "detail": str(renewal_c.get("action_text") or "Cancel auto-renewal before notice cutoff."),
                "closes_checks": ["renewal_and_term_changes"],
                "default_applied": False,
            }
        )

    wire_c = next((c for c in fine_print_checks if c["id"] == "website_trackers"), {})
    if wire_c.get("severity") == "setting_required":
        settings.append(
            {
                "id": "block_marketing_trackers_csp",
                "label": "Call APIs from backend only and block marketing trackers via CSP",
                "detail": str(wire_c.get("action_text") or "Isolate authenticated web apps from marketing analytics scripts."),
                "closes_checks": ["website_trackers"],
                "default_applied": False,
            }
        )

    if not settings:
        settings.append(
            {
                "id": "lock_privacy_controls",
                "label": "Lock workspace privacy controls and run periodic ZDR verification",
                "detail": "Confirm admin privacy settings remain enforced across all production API keys.",
                "closes_checks": ["data_and_training"],
                "default_applied": False,
            }
        )

    default_clause = service_data_rider(dom) or special_terms_override or build_uploaded_paper_special_terms_override(audit, plan_tier=plan_tier)
    return {
        "settings": settings,
        "default_clause_override": default_clause,
        "redlines_applicable": redlines_applicable,
        "service_specific": dom in _SERVICE_RECORDS,
    }


def build_signoff_markdown(
    *,
    domain: str,
    display_name: str,
    plan_tier: str,
    decision_summary: dict[str, Any],
    data_clearance: list[dict[str, Any]],
    fine_print_checks: list[dict[str, Any]],
    exposure: dict[str, Any],
    config_fix: str,
    z3_verified: bool | None = None,
    has_uploaded_paper: bool = False,
) -> str:
    """Render a crisp 1-page markdown procurement sign-off sheet for Slack or legal counsel."""
    sev_labels = {
        "clear": "Clear",
        "setting_required": "Setting Required",
        "contract_trap": "Contract Edit Needed",
        "nda_gated": "Behind NDA Portal",
        "schedule_unverified": "Schedule unverified",
        "unverified": "Unverified",
    }
    status_labels = {
        "safe_now": "Safe Now",
        "needs_setting": "Needs Setting",
        "needs_contract": "Needs Contract",
        "not_safe": "Not Safe",
        "nda_gated": "NDA Gated",
        "schedule_unverified": "Schedule unverified",
    }
    lines = [
        f"# Vendor Sign-Off Sheet: {display_name} (`{domain}`)",
        "",
        *([f"> **{fine_print_checks[0]['source_label']}**", ""]
          if has_uploaded_paper and fine_print_checks and fine_print_checks[0].get("source_label") else []),
        *([f"> **{ENTERPRISE_BASELINE_WARNING}**", ""]
          if "enterprise" in plan_tier.lower() and not has_uploaded_paper else []),
        f"- **Requested plan:** {plan_tier}",
        f"- **Decision:** {decision_summary.get('verdict_label')}",
        f"- **Summary:** {decision_summary.get('summary')}",
        f"- **Outage & Renewal Exposure:** {exposure.get('plain_english_summary')}",
    ]
    if z3_verified is not None:
        lines.append(
            f"- **Clause Consistency Check:** {'Consistent across checked rules' if z3_verified else 'Open contract gaps remain'}"
        )
    lines.extend(
        [
            "",
            "## Data Clearance by Workload",
            "| Workload | Status | Action | Retention Window |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for row in data_clearance:
        st_lbl = status_labels.get(str(row.get("status")), str(row.get("status")))
        lines.append(
            f"| {row.get('label')} | {st_lbl} | {row.get('call')} | {row.get('retention_window')} |"
        )
    lines.extend(
        [
            "",
            "## Fine-Print Checks",
        ]
    )
    for chk in fine_print_checks:
        sv = sev_labels.get(str(chk.get("severity")), str(chk.get("severity")))
        b_term = chk.get("binding_term") if isinstance(chk.get("binding_term"), dict) else {}
        citation = "No source line supplied"
        if b_term.get("doc") and b_term.get("start_line") and b_term.get("quote"):
            first = int(b_term["start_line"])
            last = int(b_term.get("end_line") or first)
            ref = f"{b_term['doc']} L{first:04d}" + (f"-L{last:04d}" if last > first else "")
            url = str(b_term.get("url") or "")
            citation = f"[`{ref}`](<{url}>)" if re.fullmatch(r"https?://[^<>\s]+", url) else f"`{ref}`"
        lines.append(f"- **{chk.get('title')} ({sv}):** {chk.get('impact_summary')} *({citation})*")
    lines.extend(
        [
            "",
            "## Required Engineering Settings",
            config_fix,
            "",
            "_Prepared with Litil Clause Check. For internal review; not legal advice._",
        ]
    )
    return _clean_neutral_markdown("\n".join(lines))


def build_buyer_playbook(
    audit: dict[str, Any],
    *,
    plan_tier: str | None = None,
    has_negotiable_paper: bool | None = None,
    monthly_seat_usd: str | float | int | None = None,
    monthly_token_usage_usd: str | float | int | None = None,
    precomputed_exposure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate the posture-aware `buyer_playbook` separating clickwrap websites from negotiable uploaded paper."""
    effective_tier = str(
        plan_tier
        or audit.get("plan_tier_evaluated")
        or audit.get("plan_tier")
        or "Self-Serve Pro"
    ).strip()

    effective_has_paper = (
        bool(has_negotiable_paper)
        if has_negotiable_paper is not None
        else bool(
            audit.get("uploaded_paper")
            or ((audit.get("three_way_receipt") or {}).get("uploaded_paper_check") is not None and isinstance(audit.get("three_way_receipt"), dict))
        )
    )
    deal_posture = "NEGOTIABLE_PAPER_UPLOADED" if effective_has_paper else "CLICKWRAP_TAKE_IT_OR_LEAVE_IT"
    redlines_applicable = bool(effective_has_paper)
    public_baseline = "enterprise" in effective_tier.lower() and not effective_has_paper and not audit.get("is_self_owned_canary")
    evidence_tier = "Standard" if public_baseline else effective_tier

    exposure = precomputed_exposure or compute_vendor_dollar_exposure(
        audit,
        plan_tier=evidence_tier,
        monthly_seat_usd=monthly_seat_usd,
        monthly_token_usage_usd=monthly_token_usage_usd,
    )
    headline_call = _classify_headline_call(audit)
    plain_english = _build_plain_english_summary(
        audit,
        headline_call=headline_call,
        plan_tier=evidence_tier,
        exposure=exposure,
    )
    config_fix = _build_immediate_config_fix(
        audit,
        headline_call=headline_call,
        plan_tier=evidence_tier,
        exposure=exposure,
    )
    redline_sections, rider_md = _build_redline_sections_and_markdown(
        audit,
        headline_call=headline_call,
        plan_tier=effective_tier,
        exposure=exposure,
    )

    special_terms_override = ""
    if redlines_applicable:
        special_terms_override = service_data_rider(str(audit.get("domain") or "")) or str(audit.get("drafted_special_terms_override") or "").strip()
        if not special_terms_override:
            special_terms_override = build_uploaded_paper_special_terms_override(audit, plan_tier=effective_tier)
        cited_urls = _collect_cited_online_urls(audit)
        up = audit.get("uploaded_paper") if isinstance(audit.get("uploaded_paper"), dict) else {}
        ov = up.get("override_analysis") if isinstance(up.get("override_analysis"), dict) else {}
        verdict_tag = str(ov.get("verdict") or "PARTIAL_OVERRIDE_GAPS_REMAIN")
        paper_block = "\n".join(
            [
                "## Uploaded Paper Precedence & Special-Terms Override",
                f"- **Attached Contract:** `{up.get('filename', '00-uploaded-paper.md')}` (`{up.get('doc_kind', 'ORDER_FORM')}` · `{verdict_tag}`)",
                f"- **Online schedules to check:** {', '.join(f'`{u}`' for u in cited_urls)}",
                f"- **Insert Into Order Form Special Terms:** {special_terms_override}",
                "",
            ]
        )
        marker = "## Section 0. Order of Precedence & Anti-Browsewrap Override"
        if marker in rider_md:
            rider_md = rider_md.replace(marker, f"{paper_block}{marker}", 1)
        else:
            rider_md = f"{rider_md}\n\n{paper_block}"

    zdr_ax = _find_axis(audit, "DATA_RETENTION_AND_TRAINING")
    bot_blocked, nda_gated, readable_docs = _inspect_audit_gates(audit)
    dom_clean = str(audit.get("domain") or "").strip().lower()
    disp_clean = str(audit.get("display_name") or dom_clean or "this vendor")
    no_public_legal_docs = (
        str(audit.get("evidence_completeness") or "").strip().upper() == "INSUFFICIENT_PUBLIC_LEGAL_DOCS"
        or str(audit.get("overall_status") or "") == "INSUFFICIENT_PUBLIC_LEGAL_DOCS"
    )
    explicit_nda_gate = bool(nda_gated)
    dpa_gated = (
        not no_public_legal_docs
        and (
            str(audit.get("overall_grade") or "") == "GATED"
            or str(audit.get("overall_status") or "") == "DOC_GATED_BEHIND_CLICKWRAP"
            or str(zdr_ax.get("status") or "") == "DOC_GATED_BEHIND_CLICKWRAP"
            or bool(bot_blocked)
            or bool(nda_gated)
        )
    )
    fine_print_checks = build_fine_print_checks(
        audit,
        plan_tier=evidence_tier,
        exposure=exposure,
    )
    data_clearance = build_data_clearance(
        audit,
        plan_tier=evidence_tier,
        fine_print_checks=fine_print_checks,
    )
    decision_summary = build_decision_summary(
        headline_call=headline_call,
        plain_english=plain_english,
        dpa_gated=dpa_gated,
        fine_print_checks=fine_print_checks,
        explicit_nda_gate=explicit_nda_gate,
    )
    if _public_terms(audit):
        control = (zdr_ax.get("witness") or {}).get("configuration")
        claim = _verified_claim(zdr_ax)
        label = claim.partition(". ")[0].rstrip(".") or "Data terms unverified"
        if not audit.get("scraped_documents"):
            label = "Public legal terms could not be retrieved"
        elif dom_clean == "openrouter.ai" and control and effective_tier == "Developer API":
            label = "Change settings before production"
        decision_summary.update(verdict_label=label, can_fix_with_settings=bool(control), requires_contract_edit=False)
        exposure = {**exposure, "scenario_only": True, "plain_english_summary":
                    "Illustrative amounts only. Actual credits and renewal costs depend on eligible fees, the order and the incident."}
        if not control and not audit.get("gated_pages"):
            config_fix = _match_domain_config_recipe(dom_clean) or "Confirm the product, data categories, settings and retention exceptions that apply."
        has_public_docs = bool(audit.get("scraped_documents"))
        z_grade_up = str(zdr_ax.get("grade") or "").upper()
        z_is_clear = has_public_docs and str(zdr_ax.get("status") or "") == "VERIFIED_PUBLIC_CLAUSE" and z_grade_up in {"A", "A+"} and (zdr_ax.get("witness") or {}).get("ml_training_on_prompts") is False
        if dom_clean == "aws.amazon.com":
            pub_ret_window = "0-day Bedrock inference processing (no prompt logging or AWS model training)"
        elif dom_clean in {"whitecircle.com", "whitecircle.ai"}:
            pub_ret_window = "Deletion or return on written request at exit; DPA bars identifiable data training"
        elif dom_clean == "zoom.us":
            pub_ret_window = "30-day post-termination retrieval window followed by scheduled deletion"
        elif has_public_docs and (zdr_ax.get("witness") or {}).get("retention_period_unverified"):
            pub_ret_window = "Public non-training clause verified; confirm active retention schedule in DPA" if (zdr_ax.get("witness") or {}).get("ml_training_on_prompts") is False else (claim or "Confirm active retention schedule in DPA")
        else:
            pub_ret_window = claim or "Unverified"
        out_witness = _find_axis(audit, "OUTPUT_AND_BENCHMARK_RIGHTS").get("witness") or {}
        for item in data_clearance:
            item.update(
                retention_window=pub_ret_window,
                outside_hosts="Contracted cloud subprocessors" if has_public_docs else "Unverified",
            )
            if not has_public_docs:
                continue
            if item["id"] != "public_eval":
                if z_is_clear and item["id"] in {"internal_code", "customer_data"}:
                    item.update(
                        status="safe_now",
                        call="Verified commercial terms",
                        reason=zdr_ax.get("governing_reality") or "Commercial service terms prohibit prompt storage and model training.",
                    )
                elif z_is_clear and item["id"] == "regulated_legal":
                    item.update(
                        status="needs_contract",
                        call="Confirm DPA / BAA scope",
                        reason="Attach the applicable Data Processing Addendum or BAA for regulated workloads.",
                    )
                else:
                    item.update(
                        status="needs_setting" if control else "schedule_unverified",
                        call=control["label"] if control else "Confirm workload coverage",
                        reason=zdr_ax.get("governing_reality") or "Training and retention remain unverified.",
                    )
            elif out_witness.get("benchmark_publication_unverified"):
                item.update(
                    status="schedule_unverified",
                    call="Confirm publication rights",
                    reason="Public service terms verified; benchmark publication rules are not stated in the saved public excerpts.",
                )
            elif out_witness.get("can_publish_benchmarks_without_consent") is False:
                item.update(
                    status="needs_contract",
                    call="Internal non-sensitive tests only",
                    reason="Public service terms verified; prior written permission is required before disclosing comparative benchmark results to third parties.",
                )
            else:
                item.update(
                    status="safe_now",
                    call="Safe for public tests",
                    reason=zdr_ax.get("governing_reality") or "Public service terms verified for non-sensitive workloads.",
                )
    interactive_fix = build_interactive_fix(
        audit,
        plan_tier=effective_tier,
        fine_print_checks=fine_print_checks,
        redlines_applicable=redlines_applicable,
        special_terms_override=special_terms_override,
    )
    signoff_markdown = build_signoff_markdown(
        domain=dom_clean or "vendor.example",
        display_name=disp_clean,
        plan_tier=effective_tier,
        decision_summary=decision_summary,
        data_clearance=data_clearance,
        fine_print_checks=fine_print_checks,
        exposure=exposure,
        config_fix=config_fix,
        has_uploaded_paper=effective_has_paper,
    )
    if bot_blocked and nda_gated:
        gate_classification: str | None = "MIXED_BOT_AND_NDA_GATED"
    elif bot_blocked:
        gate_classification = "BOT_CHALLENGE_BLOCKED"
    elif nda_gated:
        gate_classification = "NDA_PORTAL_GATED"
    elif dpa_gated:
        gate_classification = "DPA_SCHEDULE_UNVERIFIED"
    else:
        gate_classification = None

    if redlines_applicable:
        upload_prompt: str | None = None
    elif bot_blocked and readable_docs > 0:
        upload_prompt = (
            f"Anti-bot protection blocked {len(bot_blocked)} URL(s) on {dom_clean} while {readable_docs} public "
            "page(s) loaded. Attach the vendor's .pdf or .docx Order Form or DPA to verify "
            "the blocked governing clauses."
        )
    elif bot_blocked:
        upload_prompt = (
            f"Anti-bot protection blocked automated crawling on {dom_clean}. Attach the vendor's .pdf or .docx "
            "Order Form, DPA, or MSA to audit governing clauses directly."
        )
    elif nda_gated:
        upload_prompt = (
            f"{disp_clean} gates its Data Processing Addendum behind an NDA portal. Request the DPA and attach "
            "the .pdf or .docx file here to check retention, subprocessors, and precedence."
        )
    elif dpa_gated:
        upload_prompt = f"Request the DPA and retention schedule from {disp_clean} or upload a copy for review."
    else:
        upload_prompt = "Attach an Order Form, DPA, or MSA (.pdf or .docx) to check precedence, flag gaps, and draft special terms."

    return {
        "domain": dom_clean,
        "display_name": str(audit.get("display_name") or audit.get("domain") or ""),
        "plan_tier": effective_tier,
        "evidence_tier": evidence_tier,
        "evidence_warning": ENTERPRISE_BASELINE_WARNING if public_baseline else None,
        "deal_posture": deal_posture,
        "redlines_applicable": redlines_applicable,
        "clickwrap_notice": None if redlines_applicable else CLICKWRAP_POSTURE_NOTICE,
        "upload_prompt": upload_prompt,
        "gate_classification": gate_classification,
        "order_form_special_terms_override": special_terms_override if redlines_applicable else None,
        "headline_call": headline_call,
        "what_breaks_in_plain_english": plain_english,
        "immediate_config_fix": config_fix,
        "dollar_exposure": exposure,
        "flagged_axes_count": sum(1 for s in redline_sections if s["axis"] != "ANTI_REGRESSION_LOCK"),
        "dpa_request_required": dpa_gated,
        "zdr_canary_recommended": dom_clean not in _NON_TOKEN_SAAS_DOMAINS,
        "redline_sections": redline_sections,
        "surgical_redline_rider": rider_md,
        "decision_summary": decision_summary,
        "data_clearance": data_clearance,
        "fine_print_checks": fine_print_checks,
        "interactive_fix": interactive_fix,
        "signoff_markdown": signoff_markdown,
    }


__all__ = [
    "BENCHMARK_JARGON_TOKENS",
    "CLICKWRAP_POSTURE_NOTICE",
    "HEADLINE_CALLS",
    "HeadlineCall",
    "VALID_HEADLINE_CALLS",
    "build_buyer_playbook",
    "build_data_clearance",
    "build_decision_summary",
    "build_fine_print_checks",
    "build_interactive_fix",
    "build_signoff_markdown",
    "build_uploaded_paper_special_terms_override",
    "compute_vendor_dollar_exposure",
]

HEADLINE_CALLS: tuple[HeadlineCall, ...] = (
    "SAFE TO SIGN AS-IS",
    "PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE",
    "PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS",
    "CHECK APPLICABLE TERMS",
    "FLIP CONFIG BEFORE PRODUCTION",
    "HOLD · REQUEST DPA OR REDLINE FIRST",
)
