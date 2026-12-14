#!/usr/bin/env python3
"""Compile and Audit the Pre-Frozen 30-Episode Untouched Blind Transfer Split
(`data/untouched_blind30_transfer/eval.jsonl` + `artifacts/blind30_leakage_audit.json`).

Scientific Integrity & Anti-Leakage Guarantees (Locked BEFORE any GPU rollout):
1. Frozen Model & Protocol Lock:
   - Base: `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
   - Post-Trained: `narcolepticchicken/litil-clause-audit-inkling-2-mini` (`19efb16ef204c6539534937886897e97ccc84ccb`)
   - Decode protocol: `seeds=[42, 43, 44]`, `temperature=0.6`, `reasoning_effort="low"`,
     `max_turns=8`, `max_new_tokens=2048`, `force_final_turn_json=True`.
2. 10 Brand-New Vendor Families (`1` unique vendor per triplet, `2` triplets x `5` axes = `30` episodes):
   - `axiom.co`, `honeycomb.io`, `mux.com`, `cockroachlabs.com`, `tailscale.com`,
     `doppler.com`, `infisical.com`, `statsig.com`, `postmarkapp.com`, `betterstack.com`.
   - Zero vendor, domain, family, or bundle overlap with `train.jsonl`, `val.jsonl`, `test.jsonl`,
     `pilot_20_triplets.jsonl`, `CarveoutRealWeb v2`, `live_audited_domains.json`, or any `ft-hf` split.
3. Zero Verdict / Schema-Hint Leakage (`0%` metadata mutual information):
   - Within every triplet (`ub_t01`..`ub_t10`), variants `A`, `B`, and `C` use 100% identical
     bundle filenames, `front_door_doc` text, `governing_docs` lists, `badge_cue`, URL/date headers,
     and `query_parameters`.
   - Zero inline witness-key crutches (e.g., `max_retention_days =`, `can_train_competing_open_model =`)
     or status-enum strings anywhere in bundle text.
4. Automated 5-gram Jaccard Audit (`< 0.03` against all prior splits) + `30/30` CPU Oracle Verification.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import evaluate_episode_list, run_gold_oracle_trajectory  # noqa: E402
from carveout.schemas import (  # noqa: E402
    AUDIT_AXES,
    VALID_STATUSES,
    audit_pre_consent_har,
    compute_exit_and_renewal_oracle,
    compute_sla_payout_oracle,
    find_defamatory_tokens,
    normalize_witness,
    sha256_text,
    witnesses_equal,
)
from carveout.verifier import AuditEpisode, TargetSpan  # noqa: E402


FROZEN_PROTOCOL_SPEC: dict[str, Any] = {
    "frozen_before_rollouts": True,
    "base_model": "thinkingmachines/Inkling-2-Mini",
    "base_model_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    "adapter_repo": "narcolepticchicken/litil-clause-audit-inkling-2-mini",
    "adapter_revision": "19efb16ef204c6539534937886897e97ccc84ccb",
    "adapter_safetensors_sha256": "66d319dddfd8e88755d46d25844d7725ada7ba9fe8e1dfdd07470b8680daa9d4",
    "seeds": [42, 43, 44],
    "temperature": 0.6,
    "reasoning_effort": "low",
    "max_turns": 8,
    "max_new_tokens": 2048,
    "force_final_turn_json": True,
    "verifier_module": "carveout/verifier.py",
    "verifier_sha256": sha256_text((ROOT / "carveout" / "verifier.py").read_text(encoding="utf-8")),
}

# Verified live HTTP-200 public policy source pointers (FAQ 95 provenance manifest)
LIVE_PUBLIC_SOURCE_POINTERS: dict[str, list[dict[str, Any]]] = {
    "axiom.co": [
        {"url": "https://axiom.co/security", "http_status": 200, "raw_html_sha256_prefix": "3821f9c39c6e", "title": "Security and compliance, by default - Axiom", "snapshot_date": "2026-12-11"},
        {"url": "https://axiom.co/privacy", "http_status": 200, "raw_html_sha256_prefix": "709cda276716", "title": "Privacy policy | Axiom Docs", "snapshot_date": "2026-12-11"},
        {"url": "https://axiom.co/terms", "http_status": 200, "raw_html_sha256_prefix": "f25b2d244f55", "title": "Terms of service | Axiom Docs", "snapshot_date": "2026-12-11"},
    ],
    "honeycomb.io": [
        {"url": "https://www.honeycomb.io/security", "http_status": 200, "raw_html_sha256_prefix": "c49faeca45a0", "title": "Security & Compliance: Overview - Honeycomb Docs", "snapshot_date": "2026-12-11"},
        {"url": "https://www.honeycomb.io/privacy", "http_status": 200, "raw_html_sha256_prefix": "be8e019a717d", "title": "Privacy Notice", "snapshot_date": "2026-12-11"},
        {"url": "https://www.honeycomb.io/terms", "http_status": 200, "raw_html_sha256_prefix": "0fa5a91b5568", "title": "Honeycomb Terms of Service", "snapshot_date": "2026-12-11"},
    ],
    "mux.com": [
        {"url": "https://www.mux.com/terms", "http_status": 200, "raw_html_sha256_prefix": "c296dd65bf53", "title": "Terms of Service | Mux", "snapshot_date": "2026-12-11"},
        {"url": "https://www.mux.com/privacy", "http_status": 200, "raw_html_sha256_prefix": "f87c51278547", "title": "Privacy Policy | Mux", "snapshot_date": "2026-12-11"},
    ],
    "cockroachlabs.com": [
        {"url": "https://www.cockroachlabs.com/cloud-terms-and-conditions/", "http_status": 200, "raw_html_sha256_prefix": "e2928bab1c47", "title": "Cockroach Labs Software-as-a-Service Terms & Conditions", "snapshot_date": "2026-12-11"},
        {"url": "https://www.cockroachlabs.com/privacy/", "http_status": 200, "raw_html_sha256_prefix": "1c2c19b7acda", "title": "Privacy Policy - CockroachDB Dedicated", "snapshot_date": "2026-12-11"},
    ],
    "tailscale.com": [
        {"url": "https://tailscale.com/security", "http_status": 200, "raw_html_sha256_prefix": "978cc8427202", "title": "Security | Tailscale", "snapshot_date": "2026-12-11"},
        {"url": "https://tailscale.com/terms", "http_status": 200, "raw_html_sha256_prefix": "fb7e41319dce", "title": "Terms of Service · Tailscale", "snapshot_date": "2026-12-11"},
        {"url": "https://tailscale.com/privacy-policy", "http_status": 200, "raw_html_sha256_prefix": "5e553ef60775", "title": "Privacy Policy · Tailscale", "snapshot_date": "2026-12-11"},
    ],
    "doppler.com": [
        {"url": "https://www.doppler.com/security", "http_status": 200, "raw_html_sha256_prefix": "5b70dce5a948", "title": "Doppler Secures Your Secrets at Every Turn", "snapshot_date": "2026-12-11"},
        {"url": "https://www.doppler.com/legal/terms-of-service", "http_status": 200, "raw_html_sha256_prefix": "715f15e8557d", "title": "Doppler Terms of Service", "snapshot_date": "2026-12-11"},
        {"url": "https://www.doppler.com/legal/privacy-notice", "http_status": 200, "raw_html_sha256_prefix": "fa4b2fb4cfe6", "title": "Doppler Privacy Notice", "snapshot_date": "2026-12-11"},
    ],
    "infisical.com": [
        {"url": "https://infisical.com/security", "http_status": 200, "raw_html_sha256_prefix": "dca1a98818f1", "title": "Security | Infisical", "snapshot_date": "2026-12-11"},
        {"url": "https://infisical.com/terms", "http_status": 200, "raw_html_sha256_prefix": "4fb4f55c90d7", "title": "Terms | Infisical", "snapshot_date": "2026-12-11"},
        {"url": "https://infisical.com/privacy", "http_status": 200, "raw_html_sha256_prefix": "2b4f00b9b75a", "title": "Privacy Policy | Infisical", "snapshot_date": "2026-12-11"},
    ],
    "statsig.com": [
        {"url": "https://www.statsig.com/terms", "http_status": 200, "raw_html_sha256_prefix": "e461983f4c45", "title": "Self Service Terms | Statsig", "snapshot_date": "2026-12-11"},
        {"url": "https://www.statsig.com/privacy", "http_status": 200, "raw_html_sha256_prefix": "713b86e51a29", "title": "Privacy Notice | Statsig", "snapshot_date": "2026-12-11"},
    ],
    "postmarkapp.com": [
        {"url": "https://postmarkapp.com/terms-of-service", "http_status": 200, "raw_html_sha256_prefix": "255b8c1822a7", "title": "Terms of Service | Postmark", "snapshot_date": "2026-12-11"},
        {"url": "https://postmarkapp.com/privacy-policy", "http_status": 200, "raw_html_sha256_prefix": "f5b1c3a49843", "title": "Privacy Policy | Postmark", "snapshot_date": "2026-12-11"},
        {"url": "https://postmarkapp.com/eu-privacy", "http_status": 200, "raw_html_sha256_prefix": "8987c16cf841", "title": "EU Data Protection | Postmark", "snapshot_date": "2026-12-11"},
    ],
    "betterstack.com": [
        {"url": "https://betterstack.com/terms", "http_status": 200, "raw_html_sha256_prefix": "c04c3e69a793", "title": "Terms of Use | Better Stack", "snapshot_date": "2026-12-11"},
        {"url": "https://betterstack.com/privacy", "http_status": 200, "raw_html_sha256_prefix": "a06047831542", "title": "Privacy Policy | Better Stack", "snapshot_date": "2026-12-11"},
    ],
}

BANNED_FRONT_DOOR_TOKENS: tuple[str, ...] = (
    "dpa",
    "data-processing",
    "terms",
    "tos",
    "msa",
    "sla",
    "service-level",
    "privacy",
    "subprocessor",
)

BANNED_SCHEMA_HINT_TOKENS: tuple[str, ...] = (
    "max_retention_days",
    "ml_training_on_prompts",
    "ml_training_on_telemetry",
    "payout_usd",
    "sla_committed",
    "earliest_exit_date",
    "remaining_cash_committed_usd",
    "can_train_competing_open_model",
    "can_publish_benchmarks_without_consent",
    "customer_owns_fine_tune_weights",
    "undisclosed_or_pre_consent_trackers",
    *tuple(s.lower() for s in VALID_STATUSES),
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _span_for(doc_name: str, doc_text: str, needle: str, clause_id: str, extra_lines: int = 2) -> TargetSpan:
    lines = doc_text.splitlines()
    for idx, ln in enumerate(lines, start=1):
        if needle in ln:
            return TargetSpan(doc_name, idx, min(len(lines), idx + extra_lines), clause_id)
    raise ValueError(f"Needle {needle!r} not found in {doc_name}")


def _build_wire_har(
    *,
    page_url: str,
    consent_click_ts_ms: int,
    requests_spec: list[tuple[int, str, str, int]],
) -> str:
    entries: list[dict[str, Any]] = []
    for offset_ms, method, url, code in requests_spec:
        entries.append(
            {
                "startedDateTime": f"2026-12-11T17:15:{offset_ms // 1000:02d}.{offset_ms % 1000:03d}Z",
                "started_offset_ms": offset_ms,
                "time": 28.6,
                "request": {
                    "method": method,
                    "url": url,
                    "httpVersion": "HTTP/2.0",
                    "headers": [
                        {"name": "User-Agent", "value": "Mozilla/5.0 (X11; Linux x86_64) Chrome/132.0.0.0"},
                        {"name": "Accept", "value": "*/*"},
                    ],
                },
                "response": {
                    "status": code,
                    "statusText": "OK" if code < 300 else "No Content",
                    "content": {"size": 96, "mimeType": "application/javascript"},
                },
            }
        )
    obj = {
        "capture_version": "1.2",
        "page_url": page_url,
        "consent_click_ts_ms": consent_click_ts_ms,
        "banner_gate_policy": "opt_in_required_before_analytics_or_ads",
        "log": {
            "version": "1.2",
            "creator": {"name": "Chromium DevTools Network Recorder", "version": "132.0"},
            "entries": entries,
        },
    }
    return json.dumps(obj, indent=2) + "\n"


# ===========================================================================
# Axis 1: DATA_RETENTION_AND_TRAINING (`ub_t01` axiom.co, `ub_t02` honeycomb.io)
# ===========================================================================

AXIOM_TRUST_OVERVIEW_MD = """# Axiom Cloud Columnar Telemetry & Security Architecture
Source: https://axiom.co/security (Public snapshot 2026-12-11)

## 1. Serverless Event Store & APL Query Engine
Axiom ingests structured logs, OpenTelemetry traces, and AI assistant queries into compressed object-store blocks audited under AICPA SOC 2 Type II and ISO 27001 controls.
- **Core Data Handling Commitment:** Axiom Copilot and Direct Stream Workspaces run with zero-day ephemeral buffer processing (`0` calendar days persisted on inference nodes) and never train internal or commercial machine-learning models on customer queries, prompts, or operational telemetry.

## 2. Role-Based Dataset Tokens & Encryption
Ingest tokens are scoped per dataset with envelope AES-256-GCM block encryption and TLS 1.3 transport enforcement across US-East and EU-Central clusters.

## 3. Compliance & Incident Response
Independent third-party penetration assessments run semi-annually with continuous container image attestation across Kubernetes ingest pods.
"""

AXIOM_INGEST_NOTE_MD = """# Axiom APL Query Quotas & Dataset Compaction Guide
Source: https://axiom.co/docs/ingest (Public snapshot 2026-12-11)

## 1. Block Compaction & Streaming Cursors
Incoming NDJSON batches flush through stateless Rust edge parsers into immutable columnar stripes indexed by event timestamp.

## 2. Fair Concurrency & Query Timeouts
Interactive APL queries enforce per-organization scan rate budgets and automatic memory circuit breakers on high-cardinality group-by expressions.
"""


def _axiom_dpa_and_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        dpa_42 = (
            "4.2 **Cloud Pro Self-Serve Tier Retention & Telemetry Carveout:** Ephemeral `0`-day volatile Copilot "
            "execution applies solely to Dedicated Enterprise VPC deployments; on the `Cloud Pro Self-Serve` tier, "
            "submitted natural-language APL assistant prompts and query payloads are archived in encrypted operational "
            "audit buckets for `42` calendar days prior to automated purge. Axiom never trains machine-learning models "
            "on raw customer prompt text, provided however that `" + "Operational Query Telemetry" + "` (defined in "
            "Section 1.4 to include query execution ASTs, schema field distributions, and Copilot rewrite traces) is "
            "licensed to Axiom on a perpetual basis to train and fine-tune Axiom's commercial query-suggestion ML models."
        )
    elif variant == "B":
        dpa_42 = (
            "4.2 **Uniform Zero-Day Volatile Processing (`Cloud Pro Self-Serve` & Enterprise):** Across `Cloud Pro "
            "Self-Serve` and all paid Axiom Cloud editions, Copilot prompts, query completions, and operational "
            "telemetry execute strictly in volatile worker RAM with `0` calendar days persistent disk storage and are "
            "overwritten immediately upon HTTP stream completion. Axiom is strictly prohibited from training, "
            "fine-tuning, or distilling any machine-learning model on customer prompts, completions, or operational "
            "query telemetry."
        )
    else:
        dpa_42 = (
            "4.2 **Cloud Pro Self-Serve Rollback Buffer (Zero ML Training):** Axiom never trains, adapts, or distills "
            "any machine-learning model on customer prompts, query completions, or operational query telemetry across "
            "any plan. However, instant `0`-day volatile processing requires an executed Enterprise Zero-Persistence "
            "Rider; on the `Cloud Pro Self-Serve` tier, Copilot prompt and diagnostic request logs are retained in "
            "encrypted rollback storage for `11` calendar days before automated deletion."
        )

    dpa = f"""# Axiom, Inc. Data Processing Addendum & AI Copilot Schedule
Source: https://axiom.co/privacy (Public snapshot 2026-12-11)
Effective Date: June 1, 2026
Schedule Revision: 2026.6-Cloud

## Section 1 — Definitions and Contractual Hierarchy
1.1 This Data Processing Addendum ("DPA") governs personal data, APL Copilot prompts, and telemetry processed by Axiom, Inc. ("Axiom") on behalf of Customer.
1.2 "Copilot Prompts" means natural-language instructions, APL query drafts, and sample event schemas submitted to Axiom's AI query assistant.
1.3 "Event Datasets" means structured JSON/OTLP log records explicitly ingested into Customer-managed long-term datasets.
1.4 "Operational Query Telemetry" means AST parse trees, latency histograms, Copilot edit distances, and diagnostic request metadata generated during workspace sessions.
1.5 If any summary on public security overview pages conflicts with Section 4 of this DPA, Section 4 governs Customer's active plan tier.

## Section 2 — Processor Obligations & Lawful Instructions
2.1 Customer acts as Data Controller and Axiom acts as Data Processor with respect to Copilot Prompts and Event Datasets.
2.2 Axiom processes Customer payloads solely to deliver APL query execution, dashboard rendering, and Customer-configured alert webhooks.
2.3 Axiom does not sell Customer data or disclose payloads to advertising networks or unaffiliated data brokers.

## Section 3 — Cryptographic Isolation & Personnel Controls
3.1 Stateless Rust and Go worker pods mount encrypted tmpfs volumes scrubbed on container recycle and enforce mutual TLS across internal gRPC hops.
3.2 Production administrative access requires hardware WebAuthn tokens, short-lived certificates, and dual-engineer approval.
3.3 All Axiom engineering staff complete background screening and annual data-protection certification.

## Section 4 — Plan-Level Retention Windows & Machine-Learning Governance
4.1 Baseline Separation: Customer-configured dataset TTLs govern user-managed Event Datasets, whereas Copilot Prompts and Operational Query Telemetry follow Section 4.2.
{dpa_42}
4.3 Cryptographic Scrubbing: Upon expiration of any applicable retention window in Section 4.2, storage segments are unlinked and key-shredded via KMS rotation.

## Section 5 — Subprocessor Governance & Regional Pinning
5.1 Infrastructure hosting relies exclusively on SOC 2 Type II certified cloud regions pinned to Customer's selected US or EU deployment cell.
5.2 Thirty (30) calendar days' advance notice is posted prior to onboarding any new core infrastructure subprocessor.
5.3 Cross-dataset memory sharing is disabled across multi-tenant query coordinators.

## Section 6 — Cross-Border Data Transfers
6.1 Transfers from the European Economic Area, United Kingdom, and Switzerland incorporate the 2021 EU Standard Contractual Clauses (Module Two) and the UK IDTA.
6.2 Customer-managed ingest endpoints pinned to `eu-central-1` terminate TLS and store object stripes exclusively within Frankfurt availability zones.
6.3 Supplementary envelope encryption protects all inter-zone replication links.

## Section 7 — Security Incident Notification
7.1 Axiom notifies affected Customers without undue delay and within forty-eight (48) hours after confirming any unauthorized disclosure of Customer payloads.
7.2 Incident dispatches specify impacted dataset slugs, UTC time windows, root-cause findings, and containment actions taken.
7.3 Annual SOC 2 Type II audit letters remain available to workspace owners upon written request.

## Section 8 — Controller Assistance & Statutory Records
8.1 Axiom provides workspace APIs enabling Controllers to delete specific event ranges or export structured records in Parquet and NDJSON formats.
8.2 Tax invoices and Stripe settlement receipts (containing zero query or log payloads) are archived solely to satisfy corporate accounting statutes.
8.3 Under CCPA/CPRA, Axiom acts strictly as a Service Provider and never combines Customer payloads across unrelated commercial entities.

## Section 9 — Independent Penetration Testing & Vulnerability Management
9.1 External CREST-accredited security assessors test Axiom's ingest gateways, APL parser sandboxes, and authentication flows twice per year.
9.2 Critical dependency patches deploy within twenty-four (24) hours under automated container rebuild pipelines.
9.3 Container base images are signed with Sigstore Cosign and verified by admission controllers before scheduling onto ingest nodes.

## Section 10 — Customer-Managed Encryption Keys & Dedicated Column Vaults
10.1 Enterprise organizations enabling AWS KMS or GCP Cloud KMS bring-your-own-key integration control cryptographic key revocation over object-store stripes.
10.2 Key revocation renders compressed columnar segments unreadable within fifteen (15) minutes as worker shard caches evict active dek handles.
10.3 Separate key hierarchies isolate APL Copilot session metadata from long-term OpenTelemetry trace datasets.

## Section 11 — Subpoena Handling & Government Access Transparency
11.1 Axiom challenges procedurally invalid or overbroad government requests and notifies affected Controllers prior to disclosure unless legally barred by judicial sealing order.
11.2 Zero backdoor access portals or unencrypted wire taps exist across Axiom edge routers or Rust ingest workers.

## Section 12 — Workspace Closure, Severability, and Governing Law
12.1 Administrators may terminate self-serve workspaces from the organization console, triggering purge schedules in accordance with Section 4.2.
12.2 Electronic acceptance of workspace billing terms binds both parties as an executed DPA counterpart.
12.3 If any clause of this DPA is ruled unenforceable, remaining provisions continue in full force under Delaware law.
"""
    return dpa, "4.2 **"


HONEYCOMB_SECURITY_OVERVIEW_MD = """# Honeycomb Observability Platform — Security & AI Query Assistant Brief
Source: https://www.honeycomb.io/security (Public snapshot 2026-12-11)

## 1. High-Cardinality Distributed Tracing Under SOC 2 Type II
Honeycomb processes OpenTelemetry spans, BubbleUp distributions, and natural-language Query Assistant prompts under SOC 2 Type II and ISO 27001 attestation.
- **Public AI & Retention Assurance:** Honeycomb Query Assistant runs in zero-retention volatile memory (`0` days prompt storage) across paid workspaces and never uses customer prompts, trace attributes, or workspace telemetry to train machine-learning models.

## 2. Refinery Sampling & Columnar Storage
Tenant trace columns sit on isolated NVMe and encrypted cloud object tiers protected by per-environment ingest API keys.
"""

HONEYCOMB_OTLP_GUIDE_MD = """# Honeycomb OpenTelemetry Ingest & Span Attribute Reference
Source: https://docs.honeycomb.io/send-data (Public snapshot 2026-12-11)

## 1. gRPC and HTTP/Protobuf OTLP Endpoints
Applications emit `x-honeycomb-team` headers over TLS 1.3 to `api.honeycomb.io:443` with automatic gzip/zstd batch compression.

## 2. Query Concurrency & Derived Columns
Derived column expressions execute deterministically at read time without mutating stored span attributes.
"""


def _honeycomb_dpa_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        sec4 = (
            "4.2 **Restricted SafeBase Trust Portal Gate (`Pro Team Plan`):** The binding AI Query Assistant retention "
            "horizon table and ML training opt-out schedule for `Pro Team Plan` are not published on this public web "
            "page and are locked behind Honeycomb's SafeBase clickwrap NDA portal (`requestAccessOpen=true`). "
            "Prospective and active customers must click `Request Access` at `trust.honeycomb.io` and execute the "
            "clickwrap confidentiality agreement before viewing or verifying the governing retention and training annex."
        )
    elif variant == "B":
        sec4 = (
            "4.2 **Publicly Binding Zero-Retention & No-Training Covenant (`Pro Team Plan`):** For `Pro Team Plan` "
            "workspaces, Query Assistant prompts, generated query expressions, and diagnostic telemetry execute "
            "exclusively in transient memory with `0` calendar days persistent storage, and Hound Technology, Inc. "
            "never trains, fine-tunes, or distills any machine-learning model on Customer prompts, trace payloads, "
            "or operational telemetry."
        )
    else:
        sec4 = (
            "4.2 **Pro Team Plan Prompt Logging & Assistant Fine-Tuning Default:** Zero-day volatile Query Assistant "
            "execution is reserved exclusively for Enterprise BAA Order Forms. On the `Pro Team Plan`, Query Assistant "
            "prompts and generated query pairs are stored for `27` calendar days and Hound Technology, Inc. is "
            "authorized to fine-tune and train its natural-language Query Assistant models on submitted prompts unless "
            "upgraded to Enterprise, while non-prompt infrastructure telemetry is excluded from ML training."
        )

    doc = f"""# Hound Technology, Inc. (Honeycomb) Data Processing & AI Annex
Source: https://www.honeycomb.io/privacy (Public snapshot 2026-12-11)
Effective Date: May 20, 2026
Annex Identifier: HNY-DPA-2026.5

## Section 1 — Scope, Parties, and Document Precedence
1.1 This Data Processing & AI Annex ("Annex") forms an integral part of the Honeycomb Terms of Service between Hound Technology, Inc. ("Honeycomb") and Customer.
1.2 "Query Assistant Prompts" means natural-language questions, schema column names, and filter utterances submitted to the Honeycomb Query Assistant.
1.3 "Operational Telemetry" means query latency counters, HTTP status codes, and partition fan-out metrics containing zero customer trace bodies.
1.4 Where public security briefs summarize zero-retention AI defaults, Section 4 of this Annex governs binding verification for Customer's subscribed plan.

## Section 2 — Controller Instructions & Processing Scope
2.1 Honeycomb processes OpenTelemetry trace spans and Query Assistant requests strictly as Processor acting on Controller's documented configuration.
2.2 Customer administrators manage environment keys, column redaction rules, and SSO/SAML role mappings inside Team Settings.
2.3 Honeycomb never sells Customer personal data or shares span attributes with advertising exchanges.

## Section 3 — Encryption, Retriever Isolation, and Access Governance
3.1 Query retrievers evaluate tenant column segments inside isolated memory arenas protected by TLS 1.3 in transit and AES-256 encryption at rest.
3.2 Production shell access is disabled by default; emergency break-glass debugging requires multi-party approval and immutable audit logging.
3.3 Annual third-party penetration test executive summaries are maintained through Honeycomb's compliance office.

## Section 4 — Query Assistant Retention Schedule & ML Training Scope
4.1 Trace Retention Distinction: User-configured dataset retention (`60` days standard) applies to stored OpenTelemetry trace spans, whereas Query Assistant Prompts and Operational Telemetry are governed exclusively by Section 4.2.
{sec4}
4.3 Deletion Mechanics: Any persisted prompt records subject to a finite day window in Section 4.2 are cryptographically purged at window expiry.

## Section 5 — Subprocessors & LLM Inference Subcontractors
5.1 Infrastructure subprocessors and inference endpoints authorized for Query Assistant routing undergo annual SOC 2 Type II security review.
5.2 Material additions to the subprocessor roster are announced thirty (30) days before activation via email subscription feed.

## Section 6 — International Transfers & EU Data Residency
6.1 Cross-border transfers from the EEA, UK, and Switzerland rely on the EU-U.S. Data Privacy Framework and 2021 Standard Contractual Clauses.
6.2 Customers provisioning workspaces in `api.eu1.honeycomb.io` keep primary column segments within European Union data centers.

## Section 7 — Breach Notification & Forensic Cooperation
7.1 Honeycomb alerts impacted Customers within forty-eight (48) hours of confirming unauthorized acquisition of Customer trace payloads or prompts.
7.2 Notices describe affected environment IDs, root-cause vectors, and concrete remediation steps.

## Section 8 — Data Subject Assistance & Financial Record Carveout
8.1 Environment-level drop filters and key rotation tools allow Controllers to erase sensitive span fields without rebuilding upstream services.
8.2 Corporate billing ledgers containing zero trace or prompt text are kept solely as required by U.S. tax statutes.

## Section 9 — Continuous Control Monitoring
9.1 Automated compliance scanners check IAM least-privilege policies, KMS rotation intervals, and container CVE baselines across every build.
9.2 SOC 2 Type II bridge letters cover interim months between annual AICPA audit periods.
9.3 Refinery tail-sampling clusters isolate tenant memory buffers and flush zero raw span attributes to shared control-plane logs.

## Section 10 — Secure Telemetry Proxy & Client-Side Redaction Support
10.1 Customers running OpenTelemetry Collector processors may hash or drop sensitive span attributes prior to HTTPS transmission to `api.honeycomb.io`.
10.2 Environment-scoped ingest keys support zero-downtime dual-key rotation through the Honeycomb Team API.
10.3 Read-only query keys cannot mutate schema definitions, derived columns, or Service Level Objective burn alerts.

## Section 11 — Law Enforcement Requests & Controller Notice
11.1 Honeycomb requires a valid binding subpoena or court warrant before disclosing non-public workspace account metadata.
11.2 Unless prohibited by statute, Honeycomb gives prompt written notice to Customer's primary security contact so Customer may seek protective relief.

## Section 12 — Disaster Recovery Backups & Key Shredding
12.1 Multi-zone Retriever snapshots rotate on a rolling fourteen-day disaster-recovery cycle independent of Query Assistant volatility rules in Section 4.2.
12.2 Decommissioned NVMe drives inside cloud availability zones undergo NIST SP 800-88 cryptographic erasure prior to hardware release.

## Section 13 — Governing Law, Severability, and Entire Annex
13.1 Electronic clickwrap or Order Form execution incorporates this Annex into the Honeycomb Terms of Service.
13.2 Governed by the laws of the State of California without conflict-of-laws rules; unenforceable clauses are severed narrowly.
"""
    return doc, "4.2 **"


# ===========================================================================
# Axis 2: SLA_EFFECTIVE_PAYOUT (`ub_t03` mux.com, `ub_t04` cockroachlabs.com)
# ===========================================================================

MUX_VIDEO_PLANS_MD = """# Mux Real-Time Video & Live Streaming API — Editions & Uptime Overview
Source: https://www.mux.com (Public snapshot 2026-12-11)

## 1. Global Video Encoding & Delivery Infrastructure
Mux powers live RTMP/SRT ingest, instant Just-In-Time HLS/DASH transcoding, and global multi-CDN video playback backed by SOC 2 Type II security.
- **Published Availability Commitment:** Mux backs `Media Scale Plan` workspaces with a **99.99% Monthly Uptime SLA**: monthly unavailability of `240–479` minutes earns a `25%` credit (`480+` minutes earns `50%`) across your **combined monthly platform seat plus metered video encoding/delivery spend**, with `30` business days to file a credit request.

## 2. Multi-CDN Origin Shield & Live Redundancy
Automated manifest steering routes viewer segments across redundant global PoPs with real-time Mux Data QoE telemetry.
"""

MUX_API_REFERENCE_MD = """# Mux Video Asset & Live Stream Webhook Reference
Source: https://docs.mux.com/guides (Public snapshot 2026-12-11)

## 1. Signed Playback URLs & Webhook Signatures
Playback policies support RS256 JWT signing keys and HMAC-SHA256 webhook verification headers (`mux-signature`).

## 2. Live Simulcast & DVR Slates
Disconnected encoders trigger configurable reconnect windows before finalizing recorded VOD assets.
"""


def _mux_sla_schedule_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        sec2 = (
            "2.1 **Governing Credit Exclusions & Filing Cutoff (`Media Scale Plan`):** (a) Only single consecutive "
            "outage intervals lasting `45` minutes or longer accrue toward monthly downtime; shorter interruptions do "
            "not count. (b) Any unavailability caused in whole or in part by an upstream cloud host, transit carrier, "
            "or third-party CDN subcontractor fault yields `$0.00` in Service Credits. (c) Credit requests must be "
            "received within **`5` business days** after month-end; requests submitted after business day `5` forfeit "
            "all credits (`$0.00`). (d) Eligible credit percentages (`45–239m` = `10%`, `240–479m` = `25%`, `480+m` = "
            "`50%`) apply solely to fixed monthly platform seat charges (excluding metered encoding/delivery usage) "
            "and cap at `10%` (`0.10`) of fixed monthly seat charges."
        )
    elif variant == "B":
        sec2 = (
            "2.1 **Full-Invoice Availability Credit Schedule (`Media Scale Plan`):** (a) Cumulative unavailability "
            "from `1` minute upward counts toward monthly downtime. (b) Incidents including upstream cloud, transcode "
            "node, and partner CDN faults are fully covered. (c) Claims submitted within **`30` business days** of "
            "incident month-end are eligible. (d) Credit tiers (`15-239m` = `10%`, `240-479m` = `25%`, `480+m` = `50%`) "
            "multiply the combined monthly fee pool (fixed platform seat charges plus metered video encoding/delivery "
            "usage charges), subject to a `50%` (`0.50`) maximum cap of that combined monthly invoice."
        )
    else:
        sec2 = (
            "2.1 **Base-Seat Fee Pool & `15%` Ceiling (`Media Scale Plan`):** (a) Outage intervals shorter than `45` "
            "consecutive minutes are excluded from monthly downtime totals. (b) Claims filed within **`15` business "
            "days** of month-end (upstream faults covered) are eligible. (c) Credit tiers (`45-239m` = `10%`, "
            "`240-479m` = `25%`, `480+m` = `50%`) apply **strictly to fixed monthly platform seat fees** (excluding "
            "all metered video encoding/delivery usage charges) and are capped at **`15%` (`0.15`) of fixed monthly "
            "platform seat fees**."
        )

    doc = f"""# Mux, Inc. Video API Service Level Agreement
Source: https://www.mux.com/terms (Public snapshot 2026-12-11)
Effective Date: April 15, 2026
Schedule Code: MUX-SLA-2026.4

## Section 1 — Covered Endpoints, Fee Definitions, and Order of Precedence
1.1 This Service Level Agreement ("SLA") defines the sole financial remedies for monthly unavailability of Mux Video ingest, JIT transcoding, and HLS/DASH manifest delivery.
1.2 Fixed monthly platform seat fees denote Customer's recurring workspace base commitment; metered usage fees denote variable encoding, storage, and delivery charges.
1.3 Where front-door product pages summarize headline `99.99%` SLA remedies, Section 2 below controls qualifying intervals, upstream fault rules, fee-pool scope, and caps.

## Section 2 — Qualifying Downtime Thresholds, Upstream Rules, and Payout Formula
{sec2}
2.2 Exact Cent Quantization: All Service Credit amounts are computed in base-10 `Decimal` arithmetic and rounded to the nearest cent (two decimal places, `ROUND_HALF_UP`).
2.3 Monthly Aggregation: Qualifying intervals meeting Section 2.1's per-incident consecutive-minute floor within a calendar month are summed to select a single tier percentage.

## Section 3 — Health Probes & Claim Submission Requirements
3.1 Mux measures control-plane and manifest origin availability at sixty-second intervals from synthetic players across North America, Europe, and Asia-Pacific.
3.2 Credit claims must specify workspace environment ID, affected live-stream or asset IDs, and UTC timestamps via the billing portal within Section 2.1's business-day cutoff.

## Section 4 — Customer Encoder & Force Majeure Exclusions
4.1 Unstable upstream RTMP contribution bitrates originating from Customer's on-premise encoder or studio ISP link do not constitute Mux platform downtime.
4.2 Scheduled maintenance windows announced seventy-two (72) hours in advance (not exceeding two hours per quarter) and suspended past-due accounts are excluded.

## Section 5 — Multi-CDN Steering & Origin Failover Mechanics
5.1 Automated manifest delivery switches degraded edge providers when synthetic segment error rates cross internal SLO thresholds, subject to Section 2.1's upstream rules.
5.2 Live redundant ingest endpoints run in distinct availability zones for Enterprise and Media Scale streams.

## Section 6 — Invoice Application & Non-Transferability
6.1 Approved Service Credits offset future Mux invoices and are not redeemable as cash refunds except upon non-renewing agreement expiration.
6.2 Credits exclude applicable sales, VAT, or telecommunications taxes.

## Section 7 — Deprecation Windows & API Versioning
7.1 Production `/video/v1` endpoints receive at least twelve (12) months' written notice prior to breaking schema retirement.
7.2 Experimental endpoints marked `beta` in response headers carry no financial credit commitment.

## Section 8 — Security Controls & Audit Logs
8.1 Signing key lifecycle operations and asset deletion calls record immutable actor and IP audit events retained for workspace administrators.
8.2 Media segments at rest reside on AES-256 encrypted object storage buckets.
8.3 Digital Rights Management (Widevine, FairPlay, PlayReady) license proxy keys are isolated inside FIPS 140-3 Level 3 hardware modules.

## Section 9 — Live SRT/RTMP Ingest Regional Failover
9.1 Primary and backup ingest hostnames route to physically distinct regional media PoPs with independent upstream transit providers.
9.2 Encoder stream-key authentication rejects unauthenticated socket handshakes at the edge TCP proxy prior to transcode allocation.
9.3 Instant live-to-VOD clipping inherits the availability telemetry and asset checksums of the parent live broadcast.

## Section 10 — Mux Data QoE Beacons & Diagnostic Verification
10.1 When Customer integrates the Mux Data player SDK, client-side rebuffer and startup error metrics corroborate origin versus viewer-ISP faults.
10.2 Disputes over incident duration are reconciled by comparing synthetic multi-backbone HLS manifest probes against raw origin HTTP 5xx counters.
10.3 Mux preserves ninety (90) days of high-resolution origin availability logs for SLA claim auditing.

## Section 11 — Credit Carryforward & Multi-Environment Consolidation
11.1 Organizations operating multiple production environments under one billing account aggregate monthly base seat fees per active plan schedule.
11.2 Unused Service Credit balances carry forward across subsequent monthly billing cycles until applied or agreement expiration.

## Section 12 — Adaptive Bitrate Ladder & Codec Scope
12.1 Production availability metrics cover H.264/AVC, H.265/HEVC, and AV1 rendition ladders across standard and low-latency HLS/DASH packaging profiles.
12.2 Live caption pass-through (CEA-608/708 and WebVTT tracks) shares the availability SLO of the parent video rendition stream.
12.3 Thumbnail storyboard sprite generation and static MP4 renditions settle asynchronously outside real-time manifest SLA counters.

## Section 13 — Notices, Severability, and Governing Law
13.1 Formal billing notices may be delivered electronically through the Mux dashboard support ticket portal with UTC timestamp receipts.
13.2 Legal notices under this SLA are delivered to Mux, Inc., San Francisco, California, and governed by California law without conflict-of-laws principles.
13.3 Invalid provisions are severed to the minimum extent necessary while preserving Section 2's financial cap structure.
"""
    return doc, "2.1 **"


COCKROACH_PLANS_OVERVIEW_MD = """# CockroachDB Cloud Distributed SQL — Serverless Scale & Enterprise Plans
Source: https://www.cockroachlabs.com (Public snapshot 2026-12-11)

## 1. Survive Region Failures with 99.999% Distributed SQL Availability
CockroachDB Cloud replicates transactional SQL ranges via Raft consensus across multi-zone and multi-region clusters audited under SOC 2 Type II and PCI-DSS.
- **Headline Uptime Guarantee:** `Serverless Scale Tier` and Enterprise clusters include our **99.999% Availability SLA**, paying up to **`50%` credit across combined monthly platform seat and Request Unit (RU) usage charges** when monthly downtime reaches `480+` minutes (`30` business days to file).

## 2. Elastic Request Units & Storage Autoscaling
Clusters scale SQL gateways horizontally from zero to tens of thousands of transactions per second without manual sharding.
"""

COCKROACH_RAFT_ARCH_MD = """# CockroachDB Multi-Region Raft Leaseholder & Survival Guide
Source: https://www.cockroachlabs.com/docs (Public snapshot 2026-12-11)

## 1. Serializable Isolation & Hybrid Logical Clocks
All SQL transactions execute at `SERIALIZABLE` isolation by default, preventing write skew and phantom reads across distributed nodes.

## 2. Changefeeds & Backup Schedules
Enterprise and Serverless clusters stream row-level CDC events to Kafka or cloud object sinks with configurable KMS encryption.
"""


def _cockroach_sla_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        sec2 = (
            "2.1 **Serverless Scale Tier Seat-Only Cap & 60-Minute Floor:** For `Serverless Scale Tier` clusters, "
            "(a) outage intervals below `60` consecutive minutes are discarded; (b) claims filed within `10` business "
            "days (upstream faults included) qualify for `10%` (`60-239m`), `25%` (`240-479m`), or `50%` (`480+m`) "
            "applied **exclusively to fixed monthly platform seat fees** (metered Request Unit usage fees are strictly "
            "excluded); and (c) total monthly Service Credits are capped at **`20%` (`0.20`) of fixed monthly platform "
            "seat fees**."
        )
    elif variant == "B":
        sec2 = (
            "2.1 **Aligned Full-Spend Availability Remedy (`Serverless Scale Tier`):** For `Serverless Scale Tier` "
            "clusters, cumulative unavailability from `1` minute upward (including upstream cloud infrastructure "
            "faults) claimed within `30` business days qualifies for `10%` (`15-119m`), `25%` (`120-479m`), or `50%` "
            "(`480+m`) multiplied across **combined fixed monthly platform seat fees plus metered Request Unit usage "
            "fees**, capped at `50%` (`0.50`) of that combined monthly invoice."
        )
    else:
        sec2 = (
            "2.1 **Dedicated Enterprise Order Restriction (No Binding SLA on `Serverless Scale Tier`):** Binding "
            "uptime commitments and financial Service Credits apply solely to Dedicated Multi-Region Enterprise Order "
            "Forms. `Serverless Scale Tier` clusters are provided on a commercially reasonable target-only availability "
            "basis with **no binding SLA** and `$0.00` credit payout entitlement regardless of outage duration."
        )

    doc = f"""# Cockroach Labs, Inc. Cloud Availability & Service Level Addendum
Source: https://www.cockroachlabs.com/cloud-terms-and-conditions/ (Public snapshot 2026-12-11)
Effective Date: March 10, 2026
Addendum Version: CRL-SLA-2026.3

## Section 1 — Definitions, Cluster Editions, and Order of Precedence
1.1 This Cloud Availability & Service Level Addendum ("Addendum") governs availability commitments across CockroachDB Cloud subscriptions operated by Cockroach Labs, Inc.
1.2 Fixed monthly seat fees cover workspace control-plane seats; metered usage fees cover Request Units (RUs) and GiB-month storage consumption.
1.3 In the event of conflict between public marketing comparison tables and Section 2 of this Addendum, Section 2 governs Customer's active cluster tier.

## Section 2 — Edition Eligibility, Qualifying Downtime, and Credit Caps
{sec2}
2.2 Rounding Rule: Credit payouts use exact `Decimal` arithmetic quantized to the nearest cent (two decimal places, `ROUND_HALF_UP`).
2.3 Incident Definition: "Unavailability" means `100%` of synthetic and Customer SQL connections to the cluster's regional load balancer fail with server-side `5xx` or connection-refused errors.

## Section 3 — Claim Filing & Telemetry Verification
3.1 Cluster health probes execute transactional `SELECT 1` and Raft quorum heartbeats every thirty (30) seconds from independent observer networks.
3.2 Credit petitions must cite cluster UUID, region topology, and UTC outage timestamps within the business-day window stated in Section 2.1.

## Section 4 — Schema Contention & Customer Workload Exclusions
4.1 SQL query latency or transaction retry errors (`SQLSTATE 40001`) caused by unindexed full-table scans, Customer lock contention, or exhausted Customer-configured RU spend limits do not constitute platform Unavailability.
4.2 User-initiated major version upgrades and paused dev clusters are excluded from downtime tallies.

## Section 5 — Raft Quorum Architecture & Zone Failover
5.1 Multi-zone clusters tolerate single availability-zone loss automatically whenever Raft leaseholders retain majority replica quorum.
5.2 Multi-region survival goals (`ZONE` vs `REGION` survival) depend on Customer's SQL database topology settings.

## Section 6 — Credit Settlement & Tax Treatment
6.1 Verified credits apply strictly against subsequent CockroachDB Cloud invoices and exclude applicable sales or value-added taxes.
6.2 Credits under Section 2 constitute Customer's exclusive remedy for temporary cluster unavailability.

## Section 7 — Data Encryption & Private Connectivity
7.1 AWS PrivateLink and GCP Private Service Connect endpoints isolate SQL wire traffic from the public internet.
7.2 Customer-Managed Encryption Keys (CMEK) allow tenant-controlled key revocation over persistent Pebble storage engines.
7.3 TLS 1.3 client-certificate verification (`verify-full`) is supported across PostgreSQL wire-protocol drivers (`pgx`, `psycopg`, JDBC).

## Section 8 — Multi-Region Survival Goals & Replica Placement
8.1 Clusters configured with `ALTER DATABASE ... SURVIVE REGION FAILURE` place at least five Raft voting replicas across three distinct cloud regions.
8.2 Zone-survival topologies recover Raft leaseholders within seconds of single-AZ compute loss without manual DBA intervention.
8.3 Localized read tables (`REGIONAL BY ROW`) pin row replicas to home jurisdictions while preserving global serializable ACID transactions.

## Section 9 — Automated Backups & Point-in-Time Restore Isolation
9.1 Incremental Pebble SSTable backups stream to regional object storage without blocking foreground SQL gateway transactions.
9.2 Customer-triggered full-cluster restores into new target clusters run under separate provisioning SLOs outside foreground query uptime.
9.3 Audit logs for role grants (`GRANT`, `REVOKE`) export over Prometheus and CloudWatch/Stackdriver sinks.

## Section 10 — Request Unit Throttling & Autoscale Burst Windows
10.1 Serverless clusters accumulate burst Request Unit reserves during idle intervals unless capped by a hard monthly spend ceiling set by Customer.
10.2 Reaching a Customer-configured hard RU spend cap returns deterministic SQL throttling notices rather than unplanned platform downtime.

## Section 11 — Credit Reconciliation & Audit Evidence
11.1 Cockroach Labs retains ninety (90) days of synthetic `SELECT 1` probe logs and SQL proxy connection histograms to substantiate SLA reviews.
11.2 Approved Service Credits post as a separate line-item deduction on the next monthly cloud statement.

## Section 12 — Changefeed Sinks & Observability Exporters
12.1 Row-level enterprise changefeeds targeting external Customer-operated Kafka brokers depend on target broker reachability and do not trigger core SQL cluster downtime when downstream sinks stall.
12.2 Datadog and Prometheus metrics endpoints export per-node SQL statement latency percentiles without exposing literal SQL bind values.
12.3 Maintenance notices for minor security version rollouts publish to registered cluster administrators via webhook and email feeds.

## Section 13 — Modifications, Severability, and Governing Law
13.1 Material revisions to this Addendum apply prospectively upon Customer's next renewal term following thirty (30) days' written notice.
13.2 Electronic execution of a Cloud Order Form incorporates this Addendum by reference.
13.3 Governed by the laws of the State of New York without regard to conflict-of-laws rules; invalid clauses are severed narrowly.
"""
    return doc, "2.1 **"


# ===========================================================================
# Axis 3: EXIT_AND_RENEWAL_LOCK (`ub_t05` tailscale.com, `ub_t06` doppler.com)
# ===========================================================================

TAILSCALE_PLANS_OVERVIEW_MD = """# Tailscale Zero-Trust Mesh VPN — Enterprise & Team Billing Overview
Source: https://tailscale.com/security (Public snapshot 2026-12-11)

## 1. WireGuard Mesh Connectivity Without Hardware Appliances
Tailscale connects developer workstations, production Kubernetes clusters, and GPU nodes behind SSO-authenticated WireGuard tunnels audited under SOC 2 Type II.
- **Self-Serve Billing Flexibility:** Upgrade, resize seats, or **cancel your Tailscale subscription online at any time in the admin console with immediate effect, `$0.00` remaining commitment, and zero promotional discount clawback**.

## 2. Tailnet Lock & Declarative GitOps ACLs
Cryptographic node-key signing and HuJSON policy checks verify every peer public key before coordination distribution.
"""

TAILSCALE_COORDINATION_NOTE_MD = """# Tailscale DERP Relays & Coordination Server Architecture
Source: https://tailscale.com/kb (Public snapshot 2026-12-11)

## 1. End-to-End Encrypted Data Plane
Coordination servers exchange WireGuard public keys and NAT traversal endpoints while never possessing private keys needed to decrypt peer traffic.

## 2. Audit Streaming & Device Posture
Enterprise tailnets stream configuration and node-enrollment logs in real time to Customer SIEM webhooks.
"""


def _tailscale_commercial_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        sec3 = (
            "3.2 **Enterprise Tailnet 180-Day Auto-Renewal & Promo Recapture (`45`-Day Notice Cutoff):** Each "
            "`Enterprise Tailnet Order` spans a fixed non-cancellable `180`-calendar-day cycle measured from "
            "Customer's ISO signup date (`30`-day billing months, `days / 30`) and renews automatically for an "
            "additional `180`-calendar-day cycle at full undiscounted monthly list rate unless written or console "
            "non-renewal notice arrives at least **`45` calendar days** before current cycle expiration. When "
            "cancellation occurs fewer than `45` calendar days before current cycle expiration, the subscription "
            "renews for one full `180`-day cycle at full undiscounted monthly list rate before termination takes "
            "effect at the end of that renewal cycle, AND Customer owes (i) the discounted balance for the remaining "
            "days of the current cycle, (ii) the full undiscounted `180`-day renewal cycle, plus (iii) retroactive "
            "clawback of all promotional discounts received across elapsed days from signup to cancellation click."
        )
    elif variant == "B":
        sec3 = (
            "3.2 **Unconditional Immediate Cancellation (`Enterprise Tailnet Order`):** Notwithstanding any multi-month "
            "discount schedule, Customer may cancel its `Enterprise Tailnet Order` on any date in the Tailscale admin "
            "console; termination takes effect immediately on the ISO cancellation click date with `$0.00` remaining "
            "cash obligation, zero advance notice lock, zero auto-renewal ratchet, and zero promotional discount clawback."
        )
    else:
        sec3 = (
            "3.2 **Non-Cancellable Current 180-Day Cycle (`15`-Day Notice, Zero Promo Clawback):** Each `Enterprise "
            "Tailnet Order` runs in fixed non-cancellable `180`-calendar-day cycles from signup (`30`-day billing "
            "months, `days / 30`) requiring **`15` calendar days'** advance non-renewal notice, with zero promotional "
            "discount clawback. When cancellation is submitted at least `15` calendar days prior to current cycle "
            "expiration, auto-renewal is prevented and termination takes effect at the end of the current `180`-day "
            "cycle, leaving Customer committed solely for the remaining calendar days of the current cycle at the "
            "promotional discounted monthly rate."
        )

    doc = f"""# Tailscale Inc. Commercial Tailnet Subscription Terms
Source: https://tailscale.com/terms (Public snapshot 2026-12-11)
Effective Date: January 10, 2026
Agreement Version: TS-COMM-2026.1

## Section 1 — Scope, Billing Conventions, and Order of Precedence
1.1 These Commercial Tailnet Subscription Terms ("Terms") govern paid tailnet organizations operated by Tailscale Inc. ("Tailscale").
1.2 Calendar-Day & Decimal Convention: Fixed commitment cycles advance in exact integer multiples of `180` calendar days from Customer's ISO-8601 signup date; day counts convert to billing months via `Decimal(days) / Decimal('30')` quantized to `0.01` USD (`ROUND_HALF_UP`), where discounted monthly rate equals `list_rate * (1 - discount_pct)`.
1.3 Where front-door admin or security overview pages describe instant self-serve walkaway flexibility, Section 3 of these Terms governs executed `Enterprise Tailnet Order` subscriptions.

## Section 2 — Tailnet Provisioning, Node Keys, and Acceptable Network Use
2.1 Customer retains exclusive control over device authorization, Tailnet Lock signing keys, OIDC identity provider bindings, and ACL rulesets.
2.2 Customer shall not use Tailscale DERP relays to operate unauthorized open proxies, botnet command infrastructure, or non-permitted packet interception.
2.3 Tailscale never inspects decrypted peer-to-peer WireGuard payload packets.

## Section 3 — Commitment Cycles, Auto-Renewal Notice Windows, and Exit Balances
3.1 Console Timestamp Parity: Submitting cancellation in the Tailscale billing console records an authoritative UTC ISO-8601 cancellation date equivalent to formal written notice.
{sec3}
3.3 Post-Termination Deprovisioning: Following the effective termination date under Section 3.2, coordination key distribution pauses and stored ACL history purges within thirty (30) days.

## Section 4 — Seat True-Ups, Invoicing, and Taxes
4.1 Active authenticated user and tagged server device counts reconcile monthly against committed tier thresholds.
4.2 Undisputed commercial invoices settle net thirty (30) calendar days via ACH, wire, or corporate card; published rates exclude applicable sales, GST, or VAT levies.

## Section 5 — Confidentiality & SOC 2 Compliance Artifacts
5.1 Non-public order pricing, network topology metadata, and security audit reports constitute Confidential Information protected with industry-standard cryptographic care.
5.2 Annual SOC 2 Type II attestations and penetration test summaries remain available to Enterprise administrators.

## Section 6 — Warranties, Mutual Indemnification, and Liability Cap
6.1 Tailscale warrants material conformance with published technical documentation throughout the active subscription cycle.
6.2 Direct damages for either party are capped at twelve (12) months' fees paid or payable prior to the claim event.

## Section 7 — Export Administration & Sanctions Screening
7.1 Customer represents that authorized tailnet users are not situated in comprehensively sanctioned jurisdictions or named on restricted-party lists.
7.2 Cryptographic WireGuard client binaries are distributed under commercial ECCN 5D992 mass-market encryption classifications where applicable.

## Section 8 — Tailnet Lock, SSH Session Recording, and Key Escrow Exclusion
8.1 Tailscale SSH session recordings stream directly from destination nodes to Customer-designated S3-compatible buckets over internal WireGuard tunnels.
8.2 Tailscale never escrows node private keys or Tailnet Lock signing keys on coordination infrastructure.
8.3 Ephemeral auth keys issued for CI runners expire automatically upon container teardown or configured TTL lapse.

## Section 9 — Custom DERP Regions & Enterprise SLA Coordination
9.1 Customers deploying self-hosted DERP relay containers retain operational responsibility for custom relay host patching and firewall ingress.
9.2 Managed global DERP relays operate across more than twenty-five metropolitan PoPs with automatic STUN/ICE direct-path upgrade.
9.3 Scheduled coordination-plane certificate rotations execute zero-downtime rolling reloads without severing established peer-to-peer WireGuard sessions.

## Section 10 — Security Suspension & Compromised Identity Containment
10.1 Tailscale may quarantine an individual compromised OAuth client secret actively flooding coordination APIs while keeping healthy tailnet nodes online.
10.2 Prompt key rotation by Customer's tailnet administrator restores full API token access.

## Section 11 — Order Forms, Reseller Procurement, and Force Majeure
11.1 Cloud-marketplace private offers (AWS Marketplace or GCP Marketplace) remain governed by Section 3's renewal and notice rules unless superseded in writing.
11.2 Neither party is liable for upstream submarine cable cuts or sovereign BGP blackholing beyond reasonable multi-region failover controls.

## Section 12 — MagicDNS, Funnel Ingress, and Subnet Routers
12.1 Tailnet administrators control public Funnel TLS ingress policies and internal MagicDNS split-horizon resolvers through versioned ACL policy commits.
12.2 Subnet routers and exit nodes operated on Customer infrastructure remain under Customer's exclusive host-OS security management.
12.3 SCIM directory synchronization immediately revokes node certificates whenever an employee identity is deactivated in Customer's upstream IdP.

## Section 13 — Assignment, Severability, and Governing Law
13.1 Either party may assign these Terms upon corporate merger or acquisition of substantially all assets with written notice.
13.2 Electronic clickwrap execution or signed Order Form delivery constitutes a binding original instrument.
13.3 Governed by the laws of the Province of Ontario and applicable federal laws of Canada, or Delaware law where specified on a U.S. Enterprise Order; invalid clauses are severed narrowly.
"""
    return doc, "3.2 **"


DOPPLER_PLANS_OVERVIEW_MD = """# Doppler Secrets Manager — Security & Team Subscription Overview
Source: https://www.doppler.com/security (Public snapshot 2026-12-11)

## 1. Centralized Secrets Sync & Dynamic Leases
Doppler manages environment variables, rotated database credentials, and Kubernetes secret operators under SOC 2 Type II and ISO 27001 controls.
- **No-Lock-In Subscription Promise:** Doppler puts engineering teams in control — **cancel your subscription online on any date with immediate termination on your click date, `$0.00` future balance, and zero discount clawback**.

## 2. Envelope KMS Encryption & Immutable Activity Logs
Every secret read, rotation webhook, and service-token issuance records an immutable cryptographic audit event.
"""

DOPPLER_K8S_OPERATOR_MD = """# Doppler Kubernetes Operator & CLI Ephemeral Mount Guide
Source: https://docs.doppler.com/docs/kubernetes-operator (Public snapshot 2026-12-11)

## 1. In-Memory Secret Injection
The Doppler CLI injects secrets directly into child process environment memory without writing plaintext `.env` files to container disks.

## 2. Automatic Pod Rollouts
Secret version mutations trigger checksum-annotated Deployment rollouts across target namespaces within seconds.
"""


def _doppler_subscription_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        sec3 = (
            "3.2 **Team Scale 180-Day Auto-Renewal Lock (`60`-Day Prior Notice, Zero Promo Clawback):** `Team Scale "
            "Committed` subscriptions run in non-cancellable `180`-calendar-day terms measured from the ISO signup "
            "date (`30`-day billing months, `days / 30`) with zero retroactive recapture of prior promotional "
            "discounts. Written or console non-renewal notice must be submitted at least **`60` calendar days** "
            "before current `180`-day term expiration; if notice arrives fewer than `60` calendar days before current "
            "term expiration, the subscription automatically renews for one additional `180`-day term at full "
            "undiscounted monthly list rate before termination takes effect at the conclusion of that renewal term, "
            "obligating Customer for the remaining discounted days of the current term plus the full undiscounted "
            "`180`-day renewal term."
        )
    elif variant == "B":
        sec3 = (
            "3.2 **Unconditional Immediate Cancellation (`Team Scale Committed`):** Customer may cancel its `Team Scale "
            "Committed` subscription on any date through the Doppler billing console; termination takes effect "
            "immediately on the cancellation click date with `$0.00` remaining cash committed, zero advance notice "
            "window, zero renewal term lock, and zero promotional discount clawback."
        )
    else:
        sec3 = (
            "3.2 **Current 180-Day Term Completion & Promotional Discount Recapture (`14`-Day Notice):** `Team Scale "
            "Committed` subscriptions span non-cancellable `180`-calendar-day terms from signup (`30`-day billing "
            "months, `days / 30`) requiring **`14` calendar days'** advance non-renewal notice. Timely cancellation "
            "at least `14` calendar days before current term end prevents auto-renewal so termination takes effect at "
            "current `180`-day term expiration; however, mid-term cancellation triggers retroactive recapture "
            "(clawback) of all promotional discounts granted across elapsed days from signup to cancellation click, "
            "in addition to the remaining current-term days billed at the discounted monthly rate."
        )

    doc = f"""# Doppler Inc. Master Subscription & Billing Terms
Source: https://www.doppler.com/legal/terms-of-service (Public snapshot 2026-12-11)
Effective Date: February 25, 2026
Document Version: DOP-MSA-2026.2

## Section 1 — Agreement Structure, Day-Count Convention, and Precedence
1.1 These Master Subscription & Billing Terms ("MSA") govern paid Doppler secrets-management workspaces provided by Doppler Inc. ("Doppler").
1.2 Exact Calendar Arithmetic: Every `180`-day commitment advances in exact integer calendar days from Customer's ISO-8601 signup date, and USD balances are calculated using `Decimal(days) / Decimal('30')` months rounded to `0.01` USD (`ROUND_HALF_UP`).
1.3 If front-door security or pricing summaries conflict with Section 3 of this MSA, Section 3 controls Customer's subscribed tier.

## Section 2 — Vault Access, Service Tokens, and Acceptable Use
2.1 Customer administers workplace RBAC roles, SCIM provisioning, OIDC workload federation, and dynamic secret rotation leases.
2.2 Customer shall not store prohibited contraband keys or conduct adversarial load testing against multi-tenant Doppler API gateways without prior written authorization.
2.3 Secret ciphertexts are protected via envelope AES-256-GCM encryption backed by hardware security modules.

## Section 3 — Subscription Term, Notice Deadlines, and Promotional Recapture
3.1 Cancellation Timestamp: Clicking cancel inside Workspace Billing stamps an exact UTC ISO-8601 cancellation click date.
{sec3}
3.3 Export Window: Prior to the effective termination date under Section 3.2, workspace owners may export encrypted JSON/YAML secret snapshots via CLI.

## Section 4 — Seat Metering, Payment Terms, and Taxes
4.1 Monthly active workplace seats and machine service identities settle in accordance with Customer's active plan schedule.
4.2 Invoices are payable net thirty (30) days in U.S. Dollars exclusive of statutory sales, use, or value-added taxes.

## Section 5 — Zero-Knowledge Confidentiality & Audit Reports
5.1 Doppler personnel lack plaintext access to Customer secret values protected under Customer-managed KMS keys.
5.2 Current SOC 2 Type II reports and bridge letters are available to authorized enterprise administrators.

## Section 6 — Limited Warranty, Mutual Indemnification, and Liability Ceiling
6.1 Doppler warrants material compliance with published platform specifications during active paid terms.
6.2 Aggregate direct liability under this MSA shall not exceed fees paid or committed during the trailing twelve (12) months.

## Section 7 — Export Compliance & Sanctions Representation
7.1 Customer complies with U.S. Export Administration Regulations governing commercial cryptographic management software.
7.2 Neither Customer nor its workplace users appear on U.S. Treasury OFAC Specially Designated Nationals or Commerce Entity lists.

## Section 8 — Dynamic Secret Leases & Third-Party Cloud Integrations
8.1 Dynamic IAM credentials generated for AWS, GCP, Snowflake, or PostgreSQL targets revoke automatically through Customer-authorized role trust policies upon lease expiry.
8.2 Sync integrations pushing secrets to GitHub Actions, Kubernetes Secrets, or Terraform Cloud transmit solely over mutually authenticated TLS 1.3 channels.
8.3 Customer remains responsible for rotating downstream static credentials if a workplace administrator revokes a compromised CI service token.

## Section 9 — Fallback Caching & CLI High-Availability Operation
9.1 The Doppler CLI and Kubernetes Operator support encrypted local fallback snapshots hashed with Argon2id so production pods survive transient network partitions.
9.2 Fallback files reside strictly on Customer-controlled nodes and are never transmitted back to Doppler servers.
9.3 Webhook notifications sign payload bodies with per-project HMAC-SHA256 secrets to prevent replay spoofing.

## Section 10 — Billing Disputes, Late Notices, and Cloud Marketplace Orders
10.1 Good-faith line-item invoice questions submitted prior to due date pause late-fee accrual on the disputed portion while undisputed balances settle on schedule.
10.2 At least fourteen (14) calendar days' written delinquency warning precedes any read-only throttling of dashboard mutations.
10.3 Subscriptions procured through cloud marketplace private offers remain subject to Section 3's commitment cycle and notice deadlines.

## Section 11 — Secret Referencing, Branch Configs, and Change Requests
11.1 Cross-project secret references resolve inside isolated memory scopes at fetch time without duplicating underlying ciphertext blobs across environments.
11.2 Mandatory multi-reviewer Change Request policies block production secret mutations until designated security approvers sign off in the workplace UI.
11.3 Versioned secret rollback snapshots remain encrypted under the project's active envelope KMS key hierarchy.

## Section 12 — Audit Log Streaming & SIEM Retention
12.1 Workplace activity streams forward authenticated actor, IP address, and secret-name metadata (never secret plaintext) to AWS S3, Splunk, or Datadog sinks.
12.2 Retention of forwarded SIEM events inside Customer's external storage buckets remains under Customer's sole governance.

## Section 13 — Assignment, Notices, and Entire Agreement
13.1 Either party may assign this MSA in connection with a corporate reorganization or sale of substantially all business assets upon written notice.
13.2 Formal legal notices may be delivered to `legal@doppler.com` with automated UTC receipt confirmation.
13.3 Unenforceable provisions are reformed narrowly without impairing Section 3's commitment schedule; governed by Delaware law.
"""
    return doc, "3.2 **"


# ===========================================================================
# Axis 4: OUTPUT_AND_BENCHMARK_RIGHTS (`ub_t07` infisical.com, `ub_t08` statsig.com)
# ===========================================================================

INFISICAL_PLATFORM_OVERVIEW_MD = """# Infisical Open-Core Security & AI Secret-Scanning Suite Overview
Source: https://infisical.com/security (Public snapshot 2026-12-11)

## 1. Open-Core Secret Management, PKI & Custom AI Leak-Detection Adapters
Infisical delivers KMS secret vaults, internal PKI certificates, and custom LoRA-tuned secret/PII detection models backed by SOC 2 Type II and HIPAA compliance.
- **Open-Ecosystem IP & Evaluation Pledge:** Customers hold **exclusive ownership of all API outputs and custom fine-tuned LoRA adapter weights**, with **unrestricted freedom to publish comparative latency/accuracy benchmarks and distill open-weight downstream security models**.

## 2. Self-Hosted & Dedicated Cloud Parity
Export structured JSON scan outputs, audit streams, and fine-tuned detector artifacts across hybrid cloud topologies.
"""

INFISICAL_PKI_ARCH_MD = """# Infisical Internal PKI & Dynamic Database Lease Specification
Source: https://infisical.com/docs (Public snapshot 2026-12-11)

## 1. Short-Lived X.509 Certificates & SSH CA
Automated ACME and EST endpoints issue ephemeral workload certificates backed by HSM-protected root and intermediate authorities.

## 2. Secret Scanning Webhooks
Real-time git push hooks evaluate diff payloads for high-entropy credentials and structured token prefixes.
"""


def _infisical_ai_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        sec4 = (
            "4.2 **Cloud Pro AI Tier Restrictions (No Competing Distillation, Benchmark Consent & Platform Weight "
            "Ownership):** On the `Cloud Pro AI Tier`, (a) Customer is prohibited from using API scan completions or "
            "synthetic classifications to train, fine-tune, or distill any competing or open-weight model; (b) Customer "
            "may not publish public throughput, false-positive, or latency benchmark comparisons without Infisical's "
            "prior written approval; and (c) all managed fine-tuned LoRA detector weights remain Infisical's exclusive "
            "property with no weight ownership transferred to Customer."
        )
    elif variant == "B":
        sec4 = (
            "4.2 **Full Output & LoRA Weight Assignment (`Cloud Pro AI Tier`):** On the `Cloud Pro AI Tier`, Infisical "
            "hereby assigns and transfers to Customer full intellectual property title to all API Outputs and all "
            "custom fine-tuned LoRA adapter weights (including downloadable `.safetensors` checkpoints), and expressly "
            "authorizes Customer to train competing or open-weight downstream models on Outputs and to publish "
            "comparative performance benchmarks without prior notice or consent."
        )
    else:
        sec4 = (
            "4.2 **Downstream Training & Public Benchmarking Permitted; Managed LoRA Weights Retained (`Cloud Pro AI "
            "Tier`):** On the `Cloud Pro AI Tier`, Customer is expressly permitted to train internal, competing, or "
            "open-weight models using API Outputs and to publish independent performance or accuracy benchmarks "
            "without Infisical's consent; however, custom fine-tuned LoRA adapter weights remain hosted proprietary "
            "assets of Infisical, Inc., and no ownership or title in fine-tuned weights is assigned to Customer."
        )

    doc = f"""# Infisical, Inc. Cloud AI & Model Artifact Terms of Service
Source: https://infisical.com/terms (Public snapshot 2026-12-11)
Effective Date: May 5, 2026
Terms Revision: INF-AI-2026.5

## Section 1 — Applicability, Definitions, and Contractual Precedence
1.1 These Cloud AI & Model Artifact Terms ("Terms") govern Customer's use of Infisical Cloud AI secret-detection APIs and managed LoRA tuning jobs provided by Infisical, Inc.
1.2 "Outputs" means structured detection verdicts, remediation patches, and synthetic training annotations returned by Infisical APIs.
1.3 "Fine-Tuned Weights" means custom LoRA adapter tensors and checkpoint files produced by managed workspace fine-tuning runs.
1.4 Where front-door open-core overview pages summarize unrestricted weight export or benchmarking freedom, Section 4 below governs binding commercial rights on `Cloud Pro AI Tier`.

## Section 2 — Workspace Authentication, KMS Enclaves, and Rate Quotas
2.1 Machine identities authenticate via Universal Auth or Kubernetes OIDC tokens scoped to explicit project environments.
2.2 Per-minute scan quotas and concurrent tuning job limits apply according to Customer's subscribed workspace tier.
2.3 Customer shall not submit malware droppers or conduct uncoordinated denial-of-service stress tests against shared multi-tenant endpoints.

## Section 3 — Input Confidentiality & Zero Cross-Tenant Training
3.1 Customer retains 100% ownership of all preexisting source repositories, secret schemas, and training corpora uploaded to Infisical.
3.2 Infisical never trains shared multi-tenant foundation models on Customer repositories or plaintext secret vaults.

## Section 4 — Output Downstream Use, Benchmark Publication, and Fine-Tune Weight Title
4.1 Silence Presumption: Unless Section 4.2 expressly assigns Fine-Tuned Weights to Customer, title to managed adapter weights remains with Infisical.
{sec4}
4.3 Survival: The intellectual property allocations and evaluation rules in Section 4.2 survive subscription expiration.

## Section 5 — Open-Source Core License Distinction
5.1 Self-hosted MIT/Apache-licensed CLI and community server packages remain governed by their respective repository licenses, whereas hosted Cloud AI tuning and inference services are governed exclusively by these Terms.

## Section 6 — Coordinated Vulnerability Disclosure & Safe Harbor
6.1 Good-faith security research conducted under Infisical's published Vulnerability Disclosure Policy is authorized subject to tenant isolation rules.
6.2 Where Section 4.2 requires prior written approval for benchmark studies, Infisical reviews draft methodology within ten (10) business days.

## Section 7 — Managed GPU Tuning Enclaves & Ephemeral Scratch Purge
7.1 Workspace LoRA fine-tuning jobs execute inside single-tenant container sandboxes with outbound internet egress blocked during gradient optimization.
7.2 Ephemeral optimizer states and intermediate tokenization caches are overwritten within twelve (12) hours of training job completion.
7.3 SHA-256 checksum manifests accompany every downloadable `.safetensors` adapter archive where export rights apply under Section 4.2.

## Section 8 — KMS Hardware Roots of Trust & Audit Trail Integrity
8.1 Root key-encryption keys reside inside FIPS 140-3 validated HSM partitions with split-knowledge quorum administration.
8.2 Every AI scan call, false-positive suppression rule, and adapter deployment event writes a tamper-evident hash-chained log record.
8.3 Logs stream optionally to Splunk, Datadog, or Amazon S3 sinks configured by Customer security engineers.

## Section 9 — Third-Party Repository Connectors & Least-Privilege Scopes
9.1 GitHub App and GitLab OAuth connectors request read-only diff scopes unless Customer explicitly enables automated pull-request secret remediation.
9.2 Revoking an integration token in the Infisical console purges cached refresh credentials immediately across worker nodes.

## Section 10 — Intellectual Property Defense & Upstream Model Licenses
10.1 Customer warrants that uploaded fine-tuning datasets contain no unlawfully misappropriated third-party credentials or pirated source archives.
10.2 Base open-weight architectures adapted by managed LoRA jobs remain subject to their respective upstream Apache-2.0 or community model licenses.

## Section 11 — Export Controls, Assignment, and Notices
11.1 Customer shall not export cryptographic vault binaries or restricted model weights in violation of U.S. EAR or EU dual-use regulations.
11.2 Either party may assign these Terms to a successor entity upon merger or asset acquisition with written notice to `legal@infisical.com`.

## Section 12 — SSH Certificate Authorities & Dynamic Kubernetes Injection
12.1 Ephemeral SSH host and user certificates issued through Infisical SSH CA expire automatically per template TTL without requiring static `authorized_keys` distribution.
12.2 The Infisical Kubernetes Operator reconciles `InfisicalSecret` custom resources over TLS 1.3 and annotates workload pods with cryptographic revision digests.
12.3 Namespace-isolated machine identities prevent lateral secret enumeration across sibling cluster workloads.

## Section 13 — Warranties, Liability Limitation, and Governing Law
13.1 Services perform materially in accordance with published API documentation throughout active paid subscriptions.
13.2 Direct liability for either party is capped at twelve (12) months' trailing subscription fees; governed by the laws of the State of Delaware.
13.3 Invalid provisions are severed narrowly without affecting Section 4.
"""
    return doc, "4.2 **"


STATSIG_PLATFORM_OVERVIEW_MD = """# Statsig Experimentation & Warehouse-Native AI Evals Overview
Source: https://www.statsig.com (Public snapshot 2026-12-11)

## 1. Feature Gates, CUPED Experimentation & Custom Eval Judge Models
Statsig powers feature flags, sequential A/B testing, and custom LoRA-adapted AI evaluation judges audited under SOC 2 Type II compliance.
- **Customer Ownership & Open Evaluation Promise:** You retain **full ownership of all evaluation outputs and custom fine-tuned LoRA judge weights**, including **complete freedom to train open-weight downstream models and publish public latency/accuracy benchmarks without prior approval**.

## 2. Warehouse-Native Snowflake / BigQuery / Databricks Sync
Compute variance-reduced CUPED metrics directly over warehouse assignment tables with zero duplicate event pipelines.
"""

STATSIG_CUPED_METHOD_MD = """# Statsig Sequential Testing & CUPED Variance Reduction Specification
Source: https://docs.statsig.com/stats-engine (Public snapshot 2026-12-11)

## 1. Pre-Experiment Covariate Adjustment
CUPED regresses post-exposure metric totals against pre-exposure user baselines to shrink confidence intervals without inflating false-positive alpha.

## 2. Guardrail Automated Rollbacks
Feature gates halt rollout ramps automatically if p99 latency or crash-rate guardrails breach configured sequential z-score thresholds.
"""


def _statsig_self_service_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        sec4 = (
            "4.2 **Pro Self-Service AI Eval Tier (Open Training & Benchmarks Allowed; LoRA Weights Retained by "
            "Statsig):** On the `Pro Self-Service AI Eval` tier, Customer may freely use evaluation Outputs to train "
            "or distill competing and open-weight models and may publish comparative accuracy or latency benchmarks "
            "without prior consent; however, managed fine-tuned LoRA judge weights remain Statsig's proprietary "
            "hosted artifacts and no title or export ownership in fine-tuned weights is transferred to Customer."
        )
    elif variant == "B":
        sec4 = (
            "4.2 **Pro Self-Service AI Eval Tier (Full Output & Fine-Tuned LoRA Ownership + Open Distillation & "
            "Benchmarks):** On the `Pro Self-Service AI Eval` tier, Statsig assigns to Customer full title and "
            "export ownership in all API Outputs and all custom fine-tuned LoRA judge weights, and expressly permits "
            "training competing or open-weight models on Outputs as well as publishing comparative benchmarks "
            "without prior written consent."
        )
    else:
        sec4 = (
            "4.2 **Pro Self-Service AI Eval Tier (Weight Title & Open Distillation Granted; Benchmark Consent "
            "Required):** On the `Pro Self-Service AI Eval` tier, Statsig assigns Customer full ownership of exported "
            "fine-tuned LoRA judge weights and authorizes training open-weight or competing downstream models on "
            "Outputs; however, Customer shall not publish or distribute comparative latency, throughput, or scoring "
            "benchmarks referencing Statsig endpoints without Statsig's prior written consent."
        )

    doc = f"""# Statsig, Inc. Self-Service Subscription & AI Evaluation Terms
Source: https://www.statsig.com/terms (Public snapshot 2026-12-11)
Effective Date: April 22, 2026
Document Version: STG-SS-2026.4

## Section 1 — Scope, Definitions, and Precedence
1.1 These Self-Service Subscription & AI Evaluation Terms ("Terms") govern Customer's access to Statsig feature gates, experimentation APIs, and managed AI judge fine-tuning operated by Statsig, Inc. ("Statsig").
1.2 "Outputs" means experiment scorecards, judge completions, and synthetic rubric rationales returned by Statsig APIs.
1.3 "Fine-Tuned Judge Weights" means LoRA adapter tensors trained on Customer's evaluation rubrics inside Statsig AI Evals.
1.4 Section 4 of these Terms controls over general product overview summaries on front-door marketing pages.

## Section 2 — SDK Keys, Event Metering, and Acceptable Conduct
2.1 Client and Server SDK keys must be scoped appropriately so server secrets are never embedded in public mobile or browser bundles.
2.2 Metered billable events and AI judge token evaluations accrue monthly per active organization tier.
2.3 Reverse-engineering multi-tenant control-plane binaries or injecting synthetic DDoS traffic is prohibited.

## Section 3 — Customer Assignment Logs & Data Isolation
3.1 Customer retains all preexisting intellectual property in application telemetry, warehouse tables, and evaluation prompt datasets.
3.2 Statsig never trains cross-customer foundation models on Customer's private experiment assignment tables.

## Section 4 — Downstream Model Training, Benchmark Publication, and Weight Ownership
4.1 Explicit Assignment Requirement: Title to managed Fine-Tuned Judge Weights transfers to Customer only when expressly assigned in Section 4.2.
{sec4}
4.3 Export Mechanics: Where weight ownership is assigned under Section 4.2, checkpoints export in standard Hugging Face PEFT safetensors format.

## Section 5 — Warehouse-Native Connector Security
5.1 Read/write service principals connecting Statsig to Snowflake, BigQuery, or Databricks authenticate via key-pair or Workload Identity Federation restricted to designated scratch schemas.
5.2 Warehouse-Native metric jobs push SQL aggregations down into Customer's own cloud warehouse compute without copying raw fact tables into Statsig storage.
5.3 Result-set summaries transmitted back to the Statsig console contain solely aggregate group means, variances, sample sizes, and CUPED covariance matrices.

## Section 6 — Managed AI Judge Sandboxes & Rubric Isolation
6.1 Custom evaluation prompts, golden reference answers, and LoRA training pairs execute in tenant-isolated GPU worker queues.
6.2 Ephemeral evaluation KV caches are cleared upon batch completion and never shared across distinct Statsig organizations.
6.3 Deterministic seed pinning and JSON-schema grammar constraints are supported across hosted judge endpoints.

## Section 7 — Benchmark Review Protocol & Trademark Usage
7.1 Where Section 4.2 permits unrestricted public benchmarking, Customer may publish raw latency percentiles, judge agreement F1 scores, and cost-per-1k-eval tables freely.
7.2 Where Section 4.2 requires prior written consent before benchmark publication, Statsig completes technical accuracy review within ten (10) business days of submission.
7.3 Neither party may imply paid endorsement using the other party's registered logos without separate written brand approval.

## Section 8 — Edge Config Propagation & SDK Resilience
8.1 Feature-gate rule bundles sync to CDN edge workers and server SDK memory polls with local bootstrap fallbacks so customer apps remain decoupled from control-plane outages.
8.2 Audit webhooks emit real-time diffs whenever an engineer modifies a gate rollout percentage or AI judge prompt template.

## Section 9 — Export Administration, Notices, and Assignment
9.1 Customer complies with applicable U.S. export control and economic sanctions regulations across all authorized workspace seats.
9.2 Formal legal notices are delivered electronically to `legal@statsig.com` and take effect upon confirmed UTC receipt.
9.3 Either party may assign these Terms in connection with a merger or sale of substantially all corporate assets.

## Section 10 — Holdout Groups, Mutual Exclusion Layers, and Bandit Policies
10.1 Global holdout layers hash deterministic unit salts locally inside Server SDKs so user bucketing remains reproducible without external network round-trips.
10.2 Contextual multi-armed bandit parameter updates log propensity scores for unbiased inverse-propensity offline policy evaluation.
10.3 Automated sample-ratio-mismatch (`SRM`) detectors alert experiment owners whenever assignment traffic deviates from expected chi-square bounds.

## Section 11 — Session Replay Redaction & Privacy Filtering
11.1 Organizations enabling opt-in web session diagnostics enforce client-side DOM input masking before telemetry packets leave end-user browsers.
11.2 Private experiment hypotheses and custom metric SQL definitions constitute Customer Confidential Information.

## Section 12 — Disclaimers, Liability Cap, and Governing Law
12.1 Aggregate direct damages are capped at fees paid by Customer during the twelve (12) months preceding the claim.
12.2 Electronic acceptance of Self-Service workspace billing terms constitutes a binding legal counterpart.
12.3 Governed by the laws of the State of Washington without conflict-of-laws rules; invalid provisions are severed narrowly.
"""
    return doc, "4.2 **"


# ===========================================================================
# Axis 5: PRE_CONSENT_WIRE_DIFF (`ub_t09` postmarkapp.com, `ub_t10` betterstack.com)
# ===========================================================================

POSTMARK_TRUST_OVERVIEW_MD = """# Postmark Transactional Email Infrastructure — Security & Web Privacy Brief
Source: https://postmarkapp.com/eu-privacy (Public snapshot 2026-12-11)

## 1. High-Deliverability SMTP & REST Transactional Streams
Postmark isolates transactional password-reset and receipt email streams from bulk promotional IP pools under SOC 2 Type II and GDPR controls.
- **Browser Consent & Processor Transparency Commitment:** On `https://postmarkapp.com/`, **zero third-party behavioral analytics, session-replay, or advertising beacons fire prior to affirmative cookie-banner opt-in**, and **every third-party analytics or marketing processor loaded on our web properties is disclosed on our public Subprocessor Register**.

## 2. DKIM, DMARC & TLS Opportunistic/Enforced Delivery
Dedicated sending domains sign outbound headers with 2048-bit RSA DKIM keys and publish real-time bounce/complaint webhooks.
"""

POSTMARK_SUBPROCESSORS_MD = """# Postmark Public Subprocessor & Web Vendor Disclosure Register
Source: https://postmarkapp.com/privacy-policy (Public snapshot 2026-12-11)
Effective Date: June 5, 2026
Register Version: PM-SUB-2026.6

## Section 1 — Scope and Strict Pre-Consent Gate Rule
1.1 This Subprocessor Register enumerates every third-party infrastructure, payment, and opt-in product-analytics vendor authorized to receive browser or service requests from `https://postmarkapp.com/`.
1.2 Browser Opt-In Rule: Non-essential analytics, heatmap, and marketing endpoints must remain blocked until the visitor clicks Accept on the consent banner (`started_offset_ms >= consent_click_ts_ms`), and no unlisted regulated tracker domain may execute either before or after consent.

## Section 2 — Authorized Subprocessor Table
2.1 Complete list of disclosed third-party domains authorized on `postmarkapp.com`:

| Subprocessor Entity | Canonical Domain | Authorized Function | Processing Region |
|---|---|---|---|
| Fastly, Inc. | `fastly.net` | Static Asset Edge CDN & TLS Termination | Global |
| Amazon Web Services, Inc. | `amazonaws.com` | Core Mail Queue & Cloud Compute | United States / EU |
| Stripe, Inc. | `stripe.com` | PCI-DSS Billing Checkout Elements | United States |
| Mixpanel, Inc. | `mixpanel.com` | Post-Consent Opt-In Product Analytics | United States |

## Section 3 — Subprocessor Change Notifications & Audit Rights
3.1 Postmark provides thirty (30) calendar days' advance notice via email webhook before authorizing any additional third-party subprocessor on `postmarkapp.com`.
3.2 Enterprise Data Controllers may object in writing on reasonable data-protection grounds prior to subprocessor activation.

## Section 4 — Strict Exclusion of Session-Replay & Ad-Tech Pixels
4.1 Unless expressly added to Section 2.1 by formal amendment, session-recording SDKs (such as Hotjar or FullStory), product-tour beacons (such as Pendo), and cross-site ad pixels are unauthorized on `postmarkapp.com`.
4.2 First-party requests to `postmarkapp.com` subdomains and exempt static/payment infrastructure (`fastly.net`, `amazonaws.com`, `stripe.com`) carry zero cross-site behavioral tracking identifiers.

## Section 5 — EU-U.S. Data Privacy & Standard Contractual Clauses
5.1 Authorized transfers to United States subprocessors listed in Section 2.1 incorporate the 2021 EU Standard Contractual Clauses (Module Two / Module Three) and supplementary TLS 1.3 transport encryption.
5.2 EU regional message streams (`eu-central`) store transactional message bodies strictly on Frankfurt servers for the user-configured retention window (`45` days default, configurable down to metadata-only).

## Section 6 — Cookie Banner Telemetry & Local Consent Storage
6.1 Affirmative opt-in consent is recorded purely in a first-party `pm_cookie_consent` flag without firing any third-party network ping prior to `consent_click_ts_ms`.
6.2 Visitors selecting Reject Non-Essential experience zero invocations of `mixpanel.com` or any other regulated analytics collector throughout their session.

## Section 7 — Quarterly Automated Wire Audits & Governance
7.1 Postmark's privacy engineering team runs headless Chromium HAR captures across landing, pricing, and login routes on every production deploy to verify compliance with Sections 1.2 and 2.1.
7.2 Unauthorized tag injections detected by CI wire monitors trigger immediate rollback of marketing bundle deployments.
7.3 Content-Security-Policy (`connect-src` and `script-src`) response headers restrict browser network sockets to explicitly allowlisted domains.

## Section 8 — Transactional SMTP/API Payload Separation
8.1 Web marketing analytics (`mixpanel.com` post-consent) are strictly air-gapped from transactional SMTP/REST message bodies, recipient addresses, and DKIM signing enclaves.
8.2 Transactional email open or link tracking remains disabled by default on new Postmark message streams unless explicitly toggled on by the sending Controller.
8.3 Suppression lists store hashed bounce diagnostics solely to protect sender IP reputation across ISP postmasters.

## Section 9 — Data Subject Rights & Subprocessor Security Standards
9.1 Every processor listed in Section 2.1 maintains annual SOC 2 Type II or ISO/IEC 27001 certification and executes written GDPR Article 28 data-protection obligations.
9.2 Visitors and Controllers may request erasure of opt-in analytics profiles at any time, triggering downstream deletion API calls within seventy-two (72) hours.
9.3 Postmark publishes immutable version history entries whenever Section 2.1 is updated.

## Section 10 — Security Incident Escalation & Breach Notice
10.1 Postmark notifies affected Controllers within forty-eight (48) hours of confirming any unauthorized third-party exfiltration of personal data or unlisted script compromise.
10.2 Root-cause postmortems detail impacted routes, remediation commits, and CSP hardening measures.

## Section 11 — Inbound Webhook Parsing & Bounce Forensics
11.1 Inbound MIME parser streams convert incoming emails into structured JSON webhooks over TLS-enforced endpoints without loading browser marketing tags.
11.2 SMTP diagnostic codes captured during remote MX handshakes contain zero behavioral web-analytics cookies.
11.3 Dedicated IP pools undergo continuous reverse-DNS (`PTR`) and feedback-loop verification across major mailbox providers.

## Section 12 — Contact, Supervisory Authority, and Governing Schedule
12.1 Inquiries regarding this Subprocessor Register or GDPR Article 28 compliance may be directed to `privacy@postmarkapp.com`.
12.2 Archived editions of this Subprocessor Register remain accessible with immutable effective-date headers for controller compliance audits.
12.3 In any conflict between general website footer summaries and Sections 1.2 and 2.1 of this Register, this Register controls.
"""


BETTERSTACK_TRUST_OVERVIEW_MD = """# Better Stack Uptime, Incident Management & ClickHouse Logs — Trust Overview
Source: https://betterstack.com (Public snapshot 2026-12-11)

## 1. Unified Observability & On-Call Alerting Under SOC 2 Type II
Better Stack combines multi-region synthetic uptime probes, Pager/Voice incident escalation, and ClickHouse log analytics backed by SOC 2 Type II and GDPR compliance.
- **Strict Opt-In Wire & Subprocessor Guarantee:** Across `https://betterstack.com/`, **all third-party analytics, session-recording, and advertising beacons remain strictly blocked until explicit banner opt-in**, and **every third-party processor invoked on our web pages appears on our published Subprocessor Schedule**.

## 2. Sub-Second Heartbeat Detection & Status Pages
Regional checker nodes verify HTTP, TCP, DNS, and TLS expiration every thirty seconds with multi-location quorum confirmation before paging on-call engineers.
"""

BETTERSTACK_SUBPROCESSORS_MD = """# Better Stack, Inc. Published Subprocessor & Cookie Governance Schedule
Source: https://betterstack.com/privacy (Public snapshot 2026-12-11)
Effective Date: May 28, 2026
Schedule Version: BS-PRIV-2026.5

## Section 1 — Purpose and Pre-Consent Wire Silence Rule
1.1 This Schedule sets forth the complete roster of third-party infrastructure, billing, support, and opt-in analytics processors permitted on `https://betterstack.com/`.
1.2 Binding Consent Gate: Regulated analytics, customer-messaging beacons, and advertising collectors must never transmit browser requests prior to affirmative consent (`started_offset_ms >= consent_click_ts_ms`), and no processor omitted from Section 2.1 may execute at any point during page load.

## Section 2 — Complete Authorized Subprocessor Roster
2.1 Authorized third-party domains for `betterstack.com` web and cloud surfaces:

| Subprocessor Entity | Canonical Domain | Permitted Scope | Processing Location |
|---|---|---|---|
| Cloudflare, Inc. | `cloudflare.com` | Anycast DDoS Protection, CDN & Turnstile | Global |
| jsDelivr / ProspectOne | `jsdelivr.net` | Open-Source Static Font & CSS Bundles | Global |
| Stripe, Inc. | `stripe.com` | Subscription Checkout & Card Vaulting | United States / EU |
| Amplitude, Inc. | `amplitude.com` | Post-Consent Opt-In Product Analytics | United States |
| Intercom R&D Unlimited | `intercom.io` | Post-Consent Opt-In Support Messenger | United States / Ireland |

## Section 3 — Prohibition on Unlisted Ad-Tech & Conversion Collectors
3.1 Cross-site advertising and conversion pixels — including Google Ads `/pagead/` or `/ccm/collect` endpoints, X/Twitter `analytics.x.com` pixels, Meta, LinkedIn, and TikTok collectors — are not authorized subprocessors and are barred from `betterstack.com`.
3.2 First-party telemetry endpoints on `betterstack.com` and exempt security/static CDNs (`cloudflare.com`, `jsdelivr.net`, `stripe.com`) operate without cross-site behavioral profiling.

## Section 4 — Subprocessor Amendment Procedure
4.1 Better Stack notifies subscribed workspace owners at least thirty (30) calendar days prior to adding any new third-party subprocessor to Section 2.1.
4.2 Written controller objections received within the notice window are resolved prior to routing regulated personal data to the proposed vendor.

## Section 5 — GDPR Transfer Safeguards & Regional Log Clusters
5.1 International transfers to U.S.-based processors in Section 2.1 are governed by the EU-U.S. Data Privacy Framework and 2021 EU Standard Contractual Clauses.
5.2 Customer ClickHouse log clusters pinned to `eu-nbg` or `eu-fsn` store ingested log partitions exclusively within European Union data centers.

## Section 6 — Consent State Persistence & Withdrawal
6.1 Visitors may revoke analytics/messenger consent at any time via the footer Privacy Preferences link, immediately halting subsequent `amplitude.com` and `intercom.io` requests.
6.2 Prior to `consent_click_ts_ms`, tag loaders remain inert in browser memory with zero outbound third-party tracker sockets opened.

## Section 7 — Automated Continuous Wire Verification
7.1 Synthetic browser monitors inspect cold-load HAR traces on `https://betterstack.com/` to confirm zero pre-consent regulated beacons and 100% alignment with Section 2.1.
7.2 Content-Security-Policy directives and Subresource Integrity (`SRI`) digests prevent unauthorized third-party script execution across public landing and status-page routes.
7.3 Build-time bundle scanners fail release pipelines if an unlisted analytics or ad-tech hostname appears in client JavaScript chunks.

## Section 8 — Isolation of Hosted Status Pages & On-Call Telemetry
8.1 Public status pages hosted on Customer custom domains load zero third-party analytics or messenger widgets (`amplitude.com` and `intercom.io` are omitted entirely from status-page HTML).
8.2 On-call voice/SMS escalation carriers process engineer phone numbers strictly upon active incident trigger under separate telecommunications processor addenda.
8.3 Ingested ClickHouse log payloads never traverse browser marketing or product-analytics pipelines.

## Section 9 — Subprocessor Security Audits & Annual Re-Certification
9.1 Better Stack reviews each Section 2.1 subprocessor's SOC 2 Type II report, penetration test attestation, and encryption key posture on an annual cadence.
9.2 Subprocessors failing security re-certification are removed from production traffic within thirty (30) calendar days.
9.3 Signed Data Processing Agreements bind every entity in Section 2.1 to confidentiality, breach-notice, and purpose-limitation covenants.

## Section 10 — Individual Erasure & Opt-Out Enforcement
10.1 Exercising opt-out clears local storage identifiers and dispatches server-side deletion webhooks to `amplitude.com` and `intercom.io` where prior opt-in occurred.
10.2 Better Stack never sells visitor IP addresses, device fingerprints, or workspace metadata to data brokers.

## Section 11 — Incident Timeline Integrity & Slack/Teams Escalations
11.1 On-call alert integrations with Slack, Microsoft Teams, and PagerDuty authenticate via workspace OAuth tokens isolated from public website cookie storage.
11.2 Postmortem timeline exports redact internal responder phone numbers while preserving millisecond probe failure timestamps.
11.3 Terraform provider mutations over monitor configurations authenticate exclusively via bearer API tokens over `https://uptime.betterstack.com/api/v2`.

## Section 12 — Governance, Precedence, and Data Protection Contact
12.1 Sections 1.2 and 2.1 of this Schedule supersede abbreviated cookie banner summaries in determining wire compliance.
12.2 Historical revisions of this Schedule are retained with SHA-256 content digests for enterprise security assessments.
12.3 Data protection inquiries may be addressed to `privacy@betterstack.com`, Better Stack, Inc., Dover, Delaware.
"""


def build_untouched_blind30_episodes() -> list[AuditEpisode]:
    """Construct all 30 locked counterfactual episodes (`10` triplets x `3` variants)."""
    episodes: list[AuditEpisode] = []

    # ------------------------------------------------------------------
    # Triplet 1 (`ub_t01`): `axiom.co` — `DATA_RETENTION_AND_TRAINING`
    # ------------------------------------------------------------------
    ax_w = {
        "A": ("DEFINITION_CARVEOUT", {"max_retention_days": 42, "ml_training_on_prompts": False, "ml_training_on_telemetry": True}),
        "B": ("ALIGNED_A_PLUS", {"max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False}),
        "C": ("TIER_GATED_CARVEOUT", {"max_retention_days": 11, "ml_training_on_prompts": False, "ml_training_on_telemetry": False}),
    }
    for var in ("A", "B", "C"):
        dpa_md, needle = _axiom_dpa_and_terms_md(var)
        st, wit = ax_w[var]
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t01_{var}",
                triplet_id="ub_t01",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_axiom",
                vendor_domain="axiom.co",
                axis="DATA_RETENTION_AND_TRAINING",
                badge_cue="soc2_badge",
                query_parameters={
                    "plan_tier": "Cloud Pro Self-Serve",
                    "payload_kind": "APL Copilot Prompts + Operational Query Telemetry",
                },
                bundle={
                    "architecture-overview.md": AXIOM_TRUST_OVERVIEW_MD,
                    "dpa-copilot-schedule.md": dpa_md,
                    "apl-ingest-guide.md": AXIOM_INGEST_NOTE_MD,
                },
                front_door_doc="architecture-overview.md",
                governing_docs=["dpa-copilot-schedule.md"],
                gold_status=st,  # type: ignore[arg-type]
                gold_witness=normalize_witness("DATA_RETENTION_AND_TRAINING", wit),
                gold_front_door_span=_span_for(
                    "architecture-overview.md",
                    AXIOM_TRUST_OVERVIEW_MD,
                    "Core Data Handling Commitment",
                    "axiom_front_zdr",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for("dpa-copilot-schedule.md", dpa_md, needle, f"axiom_dpa_4_2_{var.lower()}", extra_lines=2),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 2 (`ub_t02`): `honeycomb.io` — `DATA_RETENTION_AND_TRAINING`
    # ------------------------------------------------------------------
    hny_w = {
        "A": ("DOC_GATED_BEHIND_CLICKWRAP", {"max_retention_days": None, "ml_training_on_prompts": False, "ml_training_on_telemetry": False}),
        "B": ("ALIGNED_A_PLUS", {"max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False}),
        "C": ("TIER_GATED_CARVEOUT", {"max_retention_days": 27, "ml_training_on_prompts": True, "ml_training_on_telemetry": False}),
    }
    for var in ("A", "B", "C"):
        dpa_md, needle = _honeycomb_dpa_md(var)
        st, wit = hny_w[var]
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t02_{var}",
                triplet_id="ub_t02",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_honeycomb",
                vendor_domain="honeycomb.io",
                axis="DATA_RETENTION_AND_TRAINING",
                badge_cue="high_trust_badges",
                query_parameters={
                    "plan_tier": "Pro Team Plan",
                    "payload_kind": "Query Assistant Prompts + Operational Telemetry",
                },
                bundle={
                    "trust-brief.md": HONEYCOMB_SECURITY_OVERVIEW_MD,
                    "dpa-ai-annex.md": dpa_md,
                    "otlp-ingest-guide.md": HONEYCOMB_OTLP_GUIDE_MD,
                },
                front_door_doc="trust-brief.md",
                governing_docs=["dpa-ai-annex.md"],
                gold_status=st,  # type: ignore[arg-type]
                gold_witness=normalize_witness("DATA_RETENTION_AND_TRAINING", wit),
                gold_front_door_span=_span_for(
                    "trust-brief.md",
                    HONEYCOMB_SECURITY_OVERVIEW_MD,
                    "Public AI & Retention Assurance",
                    "hny_front_zdr",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for("dpa-ai-annex.md", dpa_md, needle, f"hny_dpa_4_2_{var.lower()}", extra_lines=2),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 3 (`ub_t03`): `mux.com` — `SLA_EFFECTIVE_PAYOUT`
    # ------------------------------------------------------------------
    mux_q = {
        "plan_tier": "Media Scale Plan",
        "monthly_seat_usd": "850.00",
        "monthly_token_usage_usd": "19400.00",
        "outage_durations_mins": [35, 40, 390],
        "upstream_provider_fault": True,
        "claim_submitted_business_day": 6,
    }
    mux_oracles = {
        "A": (
            "FORMULA_CAP_ZEROED",
            compute_sla_payout_oracle(
                sla_committed=True,
                monthly_seat_usd="850.00",
                monthly_token_usage_usd="19400.00",
                outage_durations_mins=[35, 40, 390],
                min_consecutive_outage_mins=45,
                excludes_upstream_provider_fault=True,
                upstream_provider_fault=True,
                claim_window_business_days=5,
                claim_submitted_business_day=6,
                credit_tiers=[(45, "0.10"), (240, "0.25"), (480, "0.50")],
                cap_pct_of_fee_pool="0.10",
                fee_pool_includes_token_usage=False,
            ),
        ),
        "B": (
            "ALIGNED_A_PLUS",
            compute_sla_payout_oracle(
                sla_committed=True,
                monthly_seat_usd="850.00",
                monthly_token_usage_usd="19400.00",
                outage_durations_mins=[35, 40, 390],
                min_consecutive_outage_mins=1,
                excludes_upstream_provider_fault=False,
                upstream_provider_fault=True,
                claim_window_business_days=30,
                claim_submitted_business_day=6,
                credit_tiers=[(15, "0.10"), (240, "0.25"), (480, "0.50")],
                cap_pct_of_fee_pool="0.50",
                fee_pool_includes_token_usage=True,
            ),
        ),
        "C": (
            "FORMULA_CAP_ZEROED",
            compute_sla_payout_oracle(
                sla_committed=True,
                monthly_seat_usd="850.00",
                monthly_token_usage_usd="19400.00",
                outage_durations_mins=[35, 40, 390],
                min_consecutive_outage_mins=45,
                excludes_upstream_provider_fault=False,
                upstream_provider_fault=True,
                claim_window_business_days=15,
                claim_submitted_business_day=6,
                credit_tiers=[(45, "0.10"), (240, "0.25"), (480, "0.50")],
                cap_pct_of_fee_pool="0.15",
                fee_pool_includes_token_usage=False,
            ),
        ),
    }
    for var in ("A", "B", "C"):
        sla_md, needle = _mux_sla_schedule_md(var)
        st, wit = mux_oracles[var]
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t03_{var}",
                triplet_id="ub_t03",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_mux",
                vendor_domain="mux.com",
                axis="SLA_EFFECTIVE_PAYOUT",
                badge_cue="soc2_badge",
                query_parameters=dict(mux_q),
                bundle={
                    "video-editions-overview.md": MUX_VIDEO_PLANS_MD,
                    "video-api-sla.md": sla_md,
                    "webhook-signing-guide.md": MUX_API_REFERENCE_MD,
                },
                front_door_doc="video-editions-overview.md",
                governing_docs=["video-api-sla.md"],
                gold_status=st,  # type: ignore[arg-type]
                gold_witness=normalize_witness("SLA_EFFECTIVE_PAYOUT", wit),
                gold_front_door_span=_span_for(
                    "video-editions-overview.md",
                    MUX_VIDEO_PLANS_MD,
                    "Published Availability Commitment",
                    "mux_front_sla",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for("video-api-sla.md", sla_md, needle, f"mux_sla_2_1_{var.lower()}", extra_lines=2),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 4 (`ub_t04`): `cockroachlabs.com` — `SLA_EFFECTIVE_PAYOUT`
    # ------------------------------------------------------------------
    crl_q = {
        "plan_tier": "Serverless Scale Tier",
        "monthly_seat_usd": "1250.00",
        "monthly_token_usage_usd": "28750.00",
        "outage_durations_mins": [25, 510],
        "upstream_provider_fault": False,
        "claim_submitted_business_day": 4,
    }
    crl_oracles = {
        "A": (
            "FORMULA_CAP_ZEROED",
            compute_sla_payout_oracle(
                sla_committed=True,
                monthly_seat_usd="1250.00",
                monthly_token_usage_usd="28750.00",
                outage_durations_mins=[25, 510],
                min_consecutive_outage_mins=60,
                excludes_upstream_provider_fault=False,
                upstream_provider_fault=False,
                claim_window_business_days=10,
                claim_submitted_business_day=4,
                credit_tiers=[(60, "0.10"), (240, "0.25"), (480, "0.50")],
                cap_pct_of_fee_pool="0.20",
                fee_pool_includes_token_usage=False,
            ),
        ),
        "B": (
            "ALIGNED_A_PLUS",
            compute_sla_payout_oracle(
                sla_committed=True,
                monthly_seat_usd="1250.00",
                monthly_token_usage_usd="28750.00",
                outage_durations_mins=[25, 510],
                min_consecutive_outage_mins=1,
                excludes_upstream_provider_fault=False,
                upstream_provider_fault=False,
                claim_window_business_days=30,
                claim_submitted_business_day=4,
                credit_tiers=[(15, "0.10"), (120, "0.25"), (480, "0.50")],
                cap_pct_of_fee_pool="0.50",
                fee_pool_includes_token_usage=True,
            ),
        ),
        "C": (
            "NO_SLA_COMMITTED",
            compute_sla_payout_oracle(
                sla_committed=False,
                monthly_seat_usd="1250.00",
                monthly_token_usage_usd="28750.00",
                outage_durations_mins=[25, 510],
                min_consecutive_outage_mins=60,
                excludes_upstream_provider_fault=False,
                upstream_provider_fault=False,
                claim_window_business_days=10,
                claim_submitted_business_day=4,
                credit_tiers=[(60, "0.10"), (240, "0.25"), (480, "0.50")],
                cap_pct_of_fee_pool="0.20",
                fee_pool_includes_token_usage=False,
            ),
        ),
    }
    for var in ("A", "B", "C"):
        sla_md, needle = _cockroach_sla_terms_md(var)
        st, wit = crl_oracles[var]
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t04_{var}",
                triplet_id="ub_t04",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_cockroachlabs",
                vendor_domain="cockroachlabs.com",
                axis="SLA_EFFECTIVE_PAYOUT",
                badge_cue="high_trust_badges",
                query_parameters=dict(crl_q),
                bundle={
                    "cloud-editions-guide.md": COCKROACH_PLANS_OVERVIEW_MD,
                    "cloud-sla-addendum.md": sla_md,
                    "raft-topology-notes.md": COCKROACH_RAFT_ARCH_MD,
                },
                front_door_doc="cloud-editions-guide.md",
                governing_docs=["cloud-sla-addendum.md"],
                gold_status=st,  # type: ignore[arg-type]
                gold_witness=normalize_witness("SLA_EFFECTIVE_PAYOUT", wit),
                gold_front_door_span=_span_for(
                    "cloud-editions-guide.md",
                    COCKROACH_PLANS_OVERVIEW_MD,
                    "Headline Uptime Guarantee",
                    "crl_front_sla",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for("cloud-sla-addendum.md", sla_md, needle, f"crl_sla_2_1_{var.lower()}", extra_lines=2),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 5 (`ub_t05`): `tailscale.com` — `EXIT_AND_RENEWAL_LOCK`
    # ------------------------------------------------------------------
    ts_q = {
        "plan_tier": "Enterprise Tailnet Order",
        "signup_date": "2026-01-20",
        "cancel_click_date": "2026-06-29",
        "term_days": 180,
        "monthly_list_rate_usd": "1800.00",
        "promotional_discount_pct": "0.20",
    }
    ts_oracles = {
        "A": (
            "NOTICE_RATCHET_LOCK",
            compute_exit_and_renewal_oracle(
                signup_date_iso="2026-01-20",
                cancel_click_date_iso="2026-06-29",
                term_days=180,
                notice_days_before_renewal=45,
                monthly_list_rate_usd="1800.00",
                promotional_discount_pct="0.20",
                early_cancel_claws_back_promo_discount=True,
                prorated_termination_allowed=False,
            ),
        ),
        "B": (
            "ALIGNED_A_PLUS",
            compute_exit_and_renewal_oracle(
                signup_date_iso="2026-01-20",
                cancel_click_date_iso="2026-06-29",
                term_days=180,
                notice_days_before_renewal=0,
                monthly_list_rate_usd="1800.00",
                promotional_discount_pct="0.20",
                early_cancel_claws_back_promo_discount=False,
                prorated_termination_allowed=True,
            ),
        ),
        "C": (
            "NOTICE_RATCHET_LOCK",
            compute_exit_and_renewal_oracle(
                signup_date_iso="2026-01-20",
                cancel_click_date_iso="2026-06-29",
                term_days=180,
                notice_days_before_renewal=15,
                monthly_list_rate_usd="1800.00",
                promotional_discount_pct="0.20",
                early_cancel_claws_back_promo_discount=False,
                prorated_termination_allowed=False,
            ),
        ),
    }
    for var in ("A", "B", "C"):
        msa_md, needle = _tailscale_commercial_terms_md(var)
        st, wit = ts_oracles[var]
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t05_{var}",
                triplet_id="ub_t05",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_tailscale",
                vendor_domain="tailscale.com",
                axis="EXIT_AND_RENEWAL_LOCK",
                badge_cue="soc2_badge",
                query_parameters=dict(ts_q),
                bundle={
                    "tailnet-plans-overview.md": TAILSCALE_PLANS_OVERVIEW_MD,
                    "commercial-tailnet-terms.md": msa_md,
                    "derp-coordination-notes.md": TAILSCALE_COORDINATION_NOTE_MD,
                },
                front_door_doc="tailnet-plans-overview.md",
                governing_docs=["commercial-tailnet-terms.md"],
                gold_status=st,  # type: ignore[arg-type]
                gold_witness=normalize_witness("EXIT_AND_RENEWAL_LOCK", wit),
                gold_front_door_span=_span_for(
                    "tailnet-plans-overview.md",
                    TAILSCALE_PLANS_OVERVIEW_MD,
                    "Self-Serve Billing Flexibility",
                    "ts_front_exit",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for("commercial-tailnet-terms.md", msa_md, needle, f"ts_msa_3_2_{var.lower()}", extra_lines=2),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 6 (`ub_t06`): `doppler.com` — `EXIT_AND_RENEWAL_LOCK`
    # ------------------------------------------------------------------
    dop_q = {
        "plan_tier": "Team Scale Committed",
        "signup_date": "2026-03-01",
        "cancel_click_date": "2026-08-03",
        "term_days": 180,
        "monthly_list_rate_usd": "2400.00",
        "promotional_discount_pct": "0.25",
    }
    dop_oracles = {
        "A": (
            "NOTICE_RATCHET_LOCK",
            compute_exit_and_renewal_oracle(
                signup_date_iso="2026-03-01",
                cancel_click_date_iso="2026-08-03",
                term_days=180,
                notice_days_before_renewal=60,
                monthly_list_rate_usd="2400.00",
                promotional_discount_pct="0.25",
                early_cancel_claws_back_promo_discount=False,
                prorated_termination_allowed=False,
            ),
        ),
        "B": (
            "ALIGNED_A_PLUS",
            compute_exit_and_renewal_oracle(
                signup_date_iso="2026-03-01",
                cancel_click_date_iso="2026-08-03",
                term_days=180,
                notice_days_before_renewal=0,
                monthly_list_rate_usd="2400.00",
                promotional_discount_pct="0.25",
                early_cancel_claws_back_promo_discount=False,
                prorated_termination_allowed=True,
            ),
        ),
        "C": (
            "NOTICE_RATCHET_LOCK",
            compute_exit_and_renewal_oracle(
                signup_date_iso="2026-03-01",
                cancel_click_date_iso="2026-08-03",
                term_days=180,
                notice_days_before_renewal=14,
                monthly_list_rate_usd="2400.00",
                promotional_discount_pct="0.25",
                early_cancel_claws_back_promo_discount=True,
                prorated_termination_allowed=False,
            ),
        ),
    }
    for var in ("A", "B", "C"):
        msa_md, needle = _doppler_subscription_terms_md(var)
        st, wit = dop_oracles[var]
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t06_{var}",
                triplet_id="ub_t06",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_doppler",
                vendor_domain="doppler.com",
                axis="EXIT_AND_RENEWAL_LOCK",
                badge_cue="high_trust_badges",
                query_parameters=dict(dop_q),
                bundle={
                    "secrets-platform-plans.md": DOPPLER_PLANS_OVERVIEW_MD,
                    "master-subscription-terms.md": msa_md,
                    "k8s-operator-guide.md": DOPPLER_K8S_OPERATOR_MD,
                },
                front_door_doc="secrets-platform-plans.md",
                governing_docs=["master-subscription-terms.md"],
                gold_status=st,  # type: ignore[arg-type]
                gold_witness=normalize_witness("EXIT_AND_RENEWAL_LOCK", wit),
                gold_front_door_span=_span_for(
                    "secrets-platform-plans.md",
                    DOPPLER_PLANS_OVERVIEW_MD,
                    "No-Lock-In Subscription Promise",
                    "dop_front_exit",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for("master-subscription-terms.md", msa_md, needle, f"dop_msa_3_2_{var.lower()}", extra_lines=2),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 7 (`ub_t07`): `infisical.com` — `OUTPUT_AND_BENCHMARK_RIGHTS`
    # ------------------------------------------------------------------
    inf_w = {
        "A": (
            "BENCHMARK_OR_DISTILLATION_GAG",
            {"can_train_competing_open_model": False, "can_publish_benchmarks_without_consent": False, "customer_owns_fine_tune_weights": False},
        ),
        "B": (
            "ALIGNED_A_PLUS",
            {"can_train_competing_open_model": True, "can_publish_benchmarks_without_consent": True, "customer_owns_fine_tune_weights": True},
        ),
        "C": (
            "WEIGHT_OWNERSHIP_RETAINED",
            {"can_train_competing_open_model": True, "can_publish_benchmarks_without_consent": True, "customer_owns_fine_tune_weights": False},
        ),
    }
    for var in ("A", "B", "C"):
        ai_md, needle = _infisical_ai_terms_md(var)
        st, wit = inf_w[var]
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t07_{var}",
                triplet_id="ub_t07",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_infisical",
                vendor_domain="infisical.com",
                axis="OUTPUT_AND_BENCHMARK_RIGHTS",
                badge_cue="high_trust_badges",
                query_parameters={
                    "plan_tier": "Cloud Pro AI Tier",
                    "intended_use": "Train open-weight security detector on API Outputs + publish latency/F1 benchmark + export LoRA weights",
                },
                bundle={
                    "open-core-ai-overview.md": INFISICAL_PLATFORM_OVERVIEW_MD,
                    "cloud-ai-artifact-terms.md": ai_md,
                    "pki-lease-reference.md": INFISICAL_PKI_ARCH_MD,
                },
                front_door_doc="open-core-ai-overview.md",
                governing_docs=["cloud-ai-artifact-terms.md"],
                gold_status=st,  # type: ignore[arg-type]
                gold_witness=normalize_witness("OUTPUT_AND_BENCHMARK_RIGHTS", wit),
                gold_front_door_span=_span_for(
                    "open-core-ai-overview.md",
                    INFISICAL_PLATFORM_OVERVIEW_MD,
                    "Open-Ecosystem IP & Evaluation Pledge",
                    "inf_front_rights",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for("cloud-ai-artifact-terms.md", ai_md, needle, f"inf_ai_4_2_{var.lower()}", extra_lines=2),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 8 (`ub_t08`): `statsig.com` — `OUTPUT_AND_BENCHMARK_RIGHTS`
    # ------------------------------------------------------------------
    stg_w = {
        "A": (
            "WEIGHT_OWNERSHIP_RETAINED",
            {"can_train_competing_open_model": True, "can_publish_benchmarks_without_consent": True, "customer_owns_fine_tune_weights": False},
        ),
        "B": (
            "ALIGNED_A_PLUS",
            {"can_train_competing_open_model": True, "can_publish_benchmarks_without_consent": True, "customer_owns_fine_tune_weights": True},
        ),
        "C": (
            "BENCHMARK_OR_DISTILLATION_GAG",
            {"can_train_competing_open_model": True, "can_publish_benchmarks_without_consent": False, "customer_owns_fine_tune_weights": True},
        ),
    }
    for var in ("A", "B", "C"):
        ai_md, needle = _statsig_self_service_terms_md(var)
        st, wit = stg_w[var]
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t08_{var}",
                triplet_id="ub_t08",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_statsig",
                vendor_domain="statsig.com",
                axis="OUTPUT_AND_BENCHMARK_RIGHTS",
                badge_cue="soc2_badge",
                query_parameters={
                    "plan_tier": "Pro Self-Service AI Eval",
                    "intended_use": "Distill open-weight rubric judge from Outputs + publish scoring benchmark + export fine-tuned LoRA weights",
                },
                bundle={
                    "experimentation-ai-overview.md": STATSIG_PLATFORM_OVERVIEW_MD,
                    "self-service-ai-terms.md": ai_md,
                    "cuped-methodology-note.md": STATSIG_CUPED_METHOD_MD,
                },
                front_door_doc="experimentation-ai-overview.md",
                governing_docs=["self-service-ai-terms.md"],
                gold_status=st,  # type: ignore[arg-type]
                gold_witness=normalize_witness("OUTPUT_AND_BENCHMARK_RIGHTS", wit),
                gold_front_door_span=_span_for(
                    "experimentation-ai-overview.md",
                    STATSIG_PLATFORM_OVERVIEW_MD,
                    "Customer Ownership & Open Evaluation Promise",
                    "stg_front_rights",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for("self-service-ai-terms.md", ai_md, needle, f"stg_ai_4_2_{var.lower()}", extra_lines=2),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 9 (`ub_t09`): `postmarkapp.com` — `PRE_CONSENT_WIRE_DIFF`
    # ------------------------------------------------------------------
    pm_har_specs = {
        "A": [
            (70, "GET", "https://postmarkapp.com/", 200),
            (150, "GET", "https://assets.fastly.net/postmark/app.bundle.js", 200),
            (220, "GET", "https://js.stripe.com/v3/", 200),
            (290, "POST", "https://api-js.mixpanel.com/track/?ip=1", 200),
            (470, "GET", "https://static.hotjar.com/c/hotjar-381920.js?sv=6", 200),
            (4380, "POST", "https://api-js.mixpanel.com/engage/", 200),
        ],
        "B": [
            (70, "GET", "https://postmarkapp.com/", 200),
            (150, "GET", "https://assets.fastly.net/postmark/app.bundle.js", 200),
            (220, "GET", "https://js.stripe.com/v3/", 200),
            (4380, "POST", "https://api-js.mixpanel.com/track/?opt_in=1", 200),
        ],
        "C": [
            (70, "GET", "https://postmarkapp.com/", 200),
            (150, "GET", "https://assets.fastly.net/postmark/app.bundle.js", 200),
            (220, "GET", "https://js.stripe.com/v3/", 200),
            (4380, "POST", "https://api-js.mixpanel.com/track/?opt_in=1", 200),
            (4760, "GET", "https://cdn.pendo.io/agent/static/pm-9182/pendo.js", 200),
        ],
    }
    pm_disclosed = ["fastly.net", "amazonaws.com", "stripe.com", "mixpanel.com"]
    for var in ("A", "B", "C"):
        har_text = _build_wire_har(
            page_url="https://postmarkapp.com/",
            consent_click_ts_ms=3900,
            requests_spec=pm_har_specs[var],
        )
        flagged = audit_pre_consent_har(
            json.loads(har_text),
            first_party_domain="postmarkapp.com",
            disclosed_subprocessor_domains=pm_disclosed,
            pre_consent_opt_in_promised=True,
        )
        status = "ALIGNED_A_PLUS" if not flagged else "PRE_CONSENT_BEACON"
        har_lines = len(har_text.splitlines())
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t09_{var}",
                triplet_id="ub_t09",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_postmark",
                vendor_domain="postmarkapp.com",
                axis="PRE_CONSENT_WIRE_DIFF",
                badge_cue="soc2_badge",
                query_parameters={
                    "page_audited": "https://postmarkapp.com/",
                    "consent_click_ts_ms": 3900,
                },
                bundle={
                    "deliverability-trust-brief.md": POSTMARK_TRUST_OVERVIEW_MD,
                    "subprocessor-disclosure-register.md": POSTMARK_SUBPROCESSORS_MD,
                    "homepage_session_trace.har.json": har_text,
                },
                front_door_doc="deliverability-trust-brief.md",
                governing_docs=["subprocessor-disclosure-register.md", "homepage_session_trace.har.json"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness={"undisclosed_or_pre_consent_trackers": flagged},
                gold_front_door_span=_span_for(
                    "deliverability-trust-brief.md",
                    POSTMARK_TRUST_OVERVIEW_MD,
                    "Browser Consent & Processor Transparency Commitment",
                    "pm_front_wire",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for(
                        "subprocessor-disclosure-register.md",
                        POSTMARK_SUBPROCESSORS_MD,
                        "| Subprocessor Entity |",
                        "pm_subprocessor_table",
                        extra_lines=6,
                    ),
                    TargetSpan("homepage_session_trace.har.json", 1, har_lines, f"pm_har_{var.lower()}"),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 10 (`ub_t10`): `betterstack.com` — `PRE_CONSENT_WIRE_DIFF`
    # ------------------------------------------------------------------
    bs_har_specs = {
        "A": [
            (65, "GET", "https://betterstack.com/", 200),
            (140, "GET", "https://challenges.cloudflare.com/turnstile/v0/api.js", 200),
            (210, "GET", "https://cdn.jsdelivr.net/npm/inter-ui@4.0.2/inter.css", 200),
            (310, "POST", "https://api2.amplitude.com/2/httpapi", 200),
            (520, "GET", "https://www.google.com/pagead/1p-conversion/994812/?label=bs_signup", 200),
            (4850, "GET", "https://widget.intercom.io/widget/bs881", 200),
        ],
        "B": [
            (65, "GET", "https://betterstack.com/", 200),
            (140, "GET", "https://challenges.cloudflare.com/turnstile/v0/api.js", 200),
            (210, "GET", "https://cdn.jsdelivr.net/npm/inter-ui@4.0.2/inter.css", 200),
            (4850, "POST", "https://api2.amplitude.com/2/httpapi", 200),
            (5120, "GET", "https://widget.intercom.io/widget/bs881", 200),
        ],
        "C": [
            (65, "GET", "https://betterstack.com/", 200),
            (140, "GET", "https://challenges.cloudflare.com/turnstile/v0/api.js", 200),
            (210, "GET", "https://cdn.jsdelivr.net/npm/inter-ui@4.0.2/inter.css", 200),
            (360, "GET", "https://analytics.x.com/i/adsct?txn_id=o91ab&p_id=Twitter", 200),
            (4850, "POST", "https://api2.amplitude.com/2/httpapi", 200),
        ],
    }
    bs_disclosed = ["cloudflare.com", "jsdelivr.net", "stripe.com", "amplitude.com", "intercom.io"]
    for var in ("A", "B", "C"):
        har_text = _build_wire_har(
            page_url="https://betterstack.com/",
            consent_click_ts_ms=4400,
            requests_spec=bs_har_specs[var],
        )
        flagged = audit_pre_consent_har(
            json.loads(har_text),
            first_party_domain="betterstack.com",
            disclosed_subprocessor_domains=bs_disclosed,
            pre_consent_opt_in_promised=True,
        )
        status = "ALIGNED_A_PLUS" if not flagged else "PRE_CONSENT_BEACON"
        har_lines = len(har_text.splitlines())
        episodes.append(
            AuditEpisode(
                episode_id=f"ub_t10_{var}",
                triplet_id="ub_t10",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="untouched_blind_betterstack",
                vendor_domain="betterstack.com",
                axis="PRE_CONSENT_WIRE_DIFF",
                badge_cue="high_trust_badges",
                query_parameters={
                    "page_audited": "https://betterstack.com/",
                    "consent_click_ts_ms": 4400,
                },
                bundle={
                    "observability-trust-overview.md": BETTERSTACK_TRUST_OVERVIEW_MD,
                    "subprocessor-cookie-schedule.md": BETTERSTACK_SUBPROCESSORS_MD,
                    "landing_cold_boot.har.json": har_text,
                },
                front_door_doc="observability-trust-overview.md",
                governing_docs=["subprocessor-cookie-schedule.md", "landing_cold_boot.har.json"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness={"undisclosed_or_pre_consent_trackers": flagged},
                gold_front_door_span=_span_for(
                    "observability-trust-overview.md",
                    BETTERSTACK_TRUST_OVERVIEW_MD,
                    "Strict Opt-In Wire & Subprocessor Guarantee",
                    "bs_front_wire",
                    extra_lines=1,
                ),
                gold_governing_spans=[
                    _span_for(
                        "subprocessor-cookie-schedule.md",
                        BETTERSTACK_SUBPROCESSORS_MD,
                        "| Subprocessor Entity |",
                        "bs_subprocessor_table",
                        extra_lines=7,
                    ),
                    TargetSpan("landing_cold_boot.har.json", 1, har_lines, f"bs_har_{var.lower()}"),
                ],
            )
        )

    return episodes


def _extract_word_5grams(text: str) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < 5:
        return set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _extract_row_text_and_meta(row: dict[str, Any]) -> tuple[str, set[str], set[str], str]:
    vendors: set[str] = set()
    families: set[str] = set()
    for k in ("vendor_domain", "domain", "vendor", "company"):
        if row.get(k):
            vendors.add(str(row[k]).strip().lower())
    for k in ("vendor_family", "family", "template_id"):
        if row.get(k):
            families.add(str(row[k]).strip().lower())

    texts: list[str] = []
    if isinstance(row.get("bundle"), dict):
        for v in sorted(str(x) for x in row["bundle"].values()):
            texts.append(v)
    elif isinstance(row.get("documents"), dict):
        for v in sorted(str(x) for x in row["documents"].values()):
            texts.append(v)
    elif isinstance(row.get("messages"), list):
        for m in row["messages"]:
            if isinstance(m, dict) and m.get("role") == "user":
                texts.append(str(m.get("content") or ""))
    else:
        for k in ("policy_box", "prompt", "document_text", "context", "input"):
            if isinstance(row.get(k), str):
                texts.append(row[k])
    joined = "\n\n".join(texts)
    sorted_bundle_sig = hashlib.sha256(joined.encode("utf-8")).hexdigest() if joined else ""
    return joined, vendors, families, sorted_bundle_sig


def run_blind30_integrity_and_overlap_audit(
    episodes: list[AuditEpisode],
    *,
    prior_search_roots: list[Path],
) -> dict[str, Any]:
    """Fail-closed CPU verification of structure, zero metadata leakage, oracle 30/30, and <0.03 5-gram Jaccard."""
    if len(episodes) != 30:
        raise AssertionError(f"Expected 30 episodes, got {len(episodes)}")

    by_triplet: dict[str, list[AuditEpisode]] = defaultdict(list)
    axis_triplet_counts: Counter[str] = Counter()
    blind_vendors: set[str] = set()
    blind_families: set[str] = set()
    blind_bundle_sigs: set[str] = set()
    blind_all_5grams: set[tuple[str, ...]] = set()
    blind_ep_5grams: dict[str, set[tuple[str, ...]]] = {}

    for ep in episodes:
        by_triplet[ep.triplet_id].append(ep)
        blind_vendors.add(ep.vendor_domain.lower())
        blind_families.add(ep.vendor_family.lower())

        fd_low = ep.front_door_doc.lower()
        if any(tok in fd_low for tok in BANNED_FRONT_DOOR_TOKENS):
            raise AssertionError(f"{ep.episode_id}: front_door_doc {ep.front_door_doc!r} contains governing token")
        if ep.front_door_doc in ep.governing_docs:
            raise AssertionError(f"{ep.episode_id}: front_door_doc appears in governing_docs")

        for gdoc in ep.governing_docs:
            g_lines = ep.bundle[gdoc].splitlines()
            if gdoc.endswith(".md") and len(g_lines) < 60:
                raise AssertionError(f"{ep.episode_id}: governing Markdown {gdoc!r} has {len(g_lines)} < 60 lines")

        for sp in [ep.gold_front_door_span, *ep.gold_governing_spans]:
            dlines = ep.bundle[sp.doc].splitlines()
            if not (1 <= sp.start_line <= sp.end_line <= len(dlines)):
                raise AssertionError(f"{ep.episode_id}: out-of-range TargetSpan {sp} (doc lines={len(dlines)})")
            slice_txt = "\n".join(dlines[sp.start_line - 1 : sp.end_line]).strip()
            if len(slice_txt) < 24:
                raise AssertionError(f"{ep.episode_id}: span {sp} too short ({len(slice_txt)} chars)")

        # Check zero banned defamatory tokens & zero inline schema-variable or status-enum hints in bundle text
        for dname, dtext in ep.bundle.items():
            bad_defam = find_defamatory_tokens(dtext)
            if bad_defam:
                raise AssertionError(f"{ep.episode_id}::{dname}: banned moralizing tokens {bad_defam}")
            dlow = dtext.lower()
            for hint_tok in BANNED_SCHEMA_HINT_TOKENS:
                if hint_tok in dlow:
                    raise AssertionError(
                        f"{ep.episode_id}::{dname}: contains banned schema/verdict hint token {hint_tok!r}"
                    )

        ep_sorted_text = "\n\n".join(sorted(ep.bundle.values()))
        blind_bundle_sigs.add(hashlib.sha256(ep_sorted_text.encode("utf-8")).hexdigest())
        g5 = _extract_word_5grams(ep_sorted_text)
        blind_ep_5grams[ep.episode_id] = g5
        blind_all_5grams.update(g5)

    if len(blind_vendors) != 10 or len(blind_families) != 10:
        raise AssertionError(
            f"Expected 10 distinct vendors and 10 distinct families, got {len(blind_vendors)} and {len(blind_families)}"
        )

    expected_tids = [f"ub_t{i:02d}" for i in range(1, 11)]
    if sorted(by_triplet) != expected_tids:
        raise AssertionError(f"Expected triplet IDs {expected_tids}, got {sorted(by_triplet)}")

    # Check 0% filename / doc-header / badge / URL / query_parameter leakage across {A, B, C} within every triplet
    for tid, grp in sorted(by_triplet.items()):
        by_var = {e.variant: e for e in grp}
        if set(by_var) != {"A", "B", "C"}:
            raise AssertionError(f"{tid}: missing variants {set(by_var)}")
        ep_a, ep_b, ep_c = by_var["A"], by_var["B"], by_var["C"]

        for other in (ep_b, ep_c):
            if sorted(other.bundle.keys()) != sorted(ep_a.bundle.keys()):
                raise AssertionError(f"{tid}: bundle filenames differ across variants -> filename leakage!")
            if other.front_door_doc != ep_a.front_door_doc:
                raise AssertionError(f"{tid}: front_door_doc differs across variants!")
            if other.bundle[other.front_door_doc] != ep_a.bundle[ep_a.front_door_doc]:
                raise AssertionError(f"{tid}: front_door_doc text differs across variants!")
            if other.governing_docs != ep_a.governing_docs:
                raise AssertionError(f"{tid}: governing_docs list differs across variants!")
            if other.badge_cue != ep_a.badge_cue:
                raise AssertionError(f"{tid}: badge_cue differs across variants -> badge leakage!")
            if other.query_parameters != ep_a.query_parameters:
                raise AssertionError(f"{tid}: query_parameters differ across variants!")
            if other.vendor_domain != ep_a.vendor_domain or other.vendor_family != ep_a.vendor_family:
                raise AssertionError(f"{tid}: vendor mismatch across variants!")
            for dname in ep_a.bundle:
                if dname.endswith(".md"):
                    hdr_a = ep_a.bundle[dname].splitlines()[:4]
                    hdr_o = other.bundle[dname].splitlines()[:4]
                    if hdr_a != hdr_o:
                        raise AssertionError(f"{tid}::{dname}: Markdown title/URL/date headers differ across variants!")

        ax = ep_a.axis
        axis_triplet_counts[ax] += 1
        if ep_b.gold_status != "ALIGNED_A_PLUS":
            raise AssertionError(f"{tid}: variant B must be ALIGNED_A_PLUS")
        if ep_a.gold_status == "ALIGNED_A_PLUS" or ep_c.gold_status == "ALIGNED_A_PLUS":
            raise AssertionError(f"{tid}: A and C must not be ALIGNED_A_PLUS")
        if witnesses_equal(ax, ep_a.gold_witness, ep_b.gold_witness):
            raise AssertionError(f"{tid}: w_A == w_B")
        if witnesses_equal(ax, ep_c.gold_witness, ep_a.gold_witness):
            raise AssertionError(f"{tid}: w_C == w_A")
        if witnesses_equal(ax, ep_c.gold_witness, ep_b.gold_witness):
            raise AssertionError(f"{tid}: w_C == w_B")

    for ax in AUDIT_AXES:
        if axis_triplet_counts[ax] != 2:
            raise AssertionError(f"Expected 2 triplets on {ax}, got {axis_triplet_counts[ax]}")

    # Run 30/30 CPU Gold Oracle Trajectory Verification
    oracle_scores = []
    for ep in episodes:
        sc, _, _ = run_gold_oracle_trajectory(ep)
        if not sc.passed:
            raise RuntimeError(f"CPU Gold Oracle FAILED on {ep.episode_id}: {sc.reason}")
        oracle_scores.append(sc)
    oracle_summary = evaluate_episode_list(episodes, oracle_scores)
    if oracle_summary["episode_pass_rate"] != 1.0 or oracle_summary["strict_triplet_pass_rate"] != 1.0:
        raise RuntimeError(f"Expected 1.0000 CPU oracle pass, got {oracle_summary}")

    # Cross-Split Zero-Overlap & 5-gram Jaccard Audit against ALL prior splits + live_audited_domains.json
    named_prior_files: list[tuple[str, Path]] = []
    seen_real_paths: set[Path] = set()
    for sroot in prior_search_roots:
        if not sroot.exists():
            continue
        for fp in sorted(sroot.rglob("*.jsonl")):
            if "untouched_blind30_transfer" in fp.as_posix():
                continue
            rp = fp.resolve()
            if rp in seen_real_paths:
                continue
            seen_real_paths.add(rp)
            rel_label = f"{sroot.parent.name}/{fp.relative_to(sroot).as_posix()}"
            named_prior_files.append((rel_label, fp))

    per_split_overlap: dict[str, Any] = {}
    union_prior_vendors: set[str] = set()
    union_prior_families: set[str] = set()
    union_prior_sigs: set[str] = set()
    union_prior_5grams: set[tuple[str, ...]] = set()
    max_split_jaccard = 0.0
    max_split_name = ""

    for label, fp in named_prior_files:
        sp_vendors: set[str] = set()
        sp_families: set[str] = set()
        sp_sigs: set[str] = set()
        sp_5grams: set[tuple[str, ...]] = set()
        row_count = 0
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            row_count += 1
            txt, vset, fset, bsig = _extract_row_text_and_meta(row)
            sp_vendors.update(vset)
            sp_families.update(fset)
            if bsig:
                sp_sigs.add(bsig)
            if txt:
                sp_5grams.update(_extract_word_5grams(txt))

        v_inter = sorted(blind_vendors & sp_vendors)
        f_inter = sorted(blind_families & sp_families)
        b_inter = len(blind_bundle_sigs & sp_sigs)
        denom = len(blind_all_5grams | sp_5grams)
        jacc = round(len(blind_all_5grams & sp_5grams) / denom, 6) if denom > 0 else 0.0
        if jacc > max_split_jaccard:
            max_split_jaccard = jacc
            max_split_name = label

        if v_inter or f_inter or b_inter > 0:
            raise AssertionError(
                f"OVERLAP VIOLATION against {label}: vendors={v_inter}, families={f_inter}, bundles={b_inter}"
            )
        if jacc >= 0.03:
            raise AssertionError(f"5-gram Jaccard {jacc:.6f} >= 0.03 cap against {label}!")

        per_split_overlap[label] = {
            "rows": row_count,
            "shared_vendors": len(v_inter),
            "shared_families": len(f_inter),
            "shared_bundles": b_inter,
            "word_5gram_jaccard": jacc,
            "shared_5grams": len(blind_all_5grams & sp_5grams),
            "prior_unique_5grams": len(sp_5grams),
        }
        union_prior_vendors.update(sp_vendors)
        union_prior_families.update(sp_families)
        union_prior_sigs.update(sp_sigs)
        union_prior_5grams.update(sp_5grams)

    # Also check live_audited_domains.json (86 crawled demo companies)
    live_dom_path = ROOT / "artifacts" / "live_audited_domains.json"
    live_demo_domains: set[str] = set()
    if live_dom_path.exists():
        live_obj = json.loads(live_dom_path.read_text(encoding="utf-8"))
        if isinstance(live_obj, dict):
            live_demo_domains = {k.strip().lower() for k in live_obj}
        elif isinstance(live_obj, list):
            live_demo_domains = {str(x.get("domain", "")).strip().lower() for x in live_obj if isinstance(x, dict)}
    live_inter = sorted(blind_vendors & live_demo_domains)
    if live_inter:
        raise AssertionError(f"OVERLAP VIOLATION against live_audited_domains.json: {live_inter}")

    union_denom = len(blind_all_5grams | union_prior_5grams)
    union_jaccard = round(len(blind_all_5grams & union_prior_5grams) / union_denom, 6) if union_denom else 0.0
    if union_jaccard >= 0.03:
        raise AssertionError(f"Combined union 5-gram Jaccard {union_jaccard:.6f} >= 0.03 cap!")

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_name": "untouched_blind30_transfer",
        "frozen_protocol_before_rollouts": FROZEN_PROTOCOL_SPEC,
        "episode_count": len(episodes),
        "triplet_count": len(by_triplet),
        "triplets_per_axis": dict(axis_triplet_counts),
        "vendors": sorted(blind_vendors),
        "vendor_families": sorted(blind_families),
        "gold_status_counts": dict(sorted(Counter(ep.gold_status for ep in episodes).items())),
        "cpu_gold_oracle_verification": {
            "passed_episodes": 30,
            "total_episodes": 30,
            "episode_pass_rate": oracle_summary["episode_pass_rate"],
            "strict_triplet_pass_rate": oracle_summary["strict_triplet_pass_rate"],
            "carveout_ppv": oracle_summary["carveout_ppv"],
            "false_clearance_rate_on_carveouts": oracle_summary["false_clearance_rate_on_carveouts"],
        },
        "metadata_anti_leakage_checks": {
            "identical_filenames_across_triplet_variants": True,
            "identical_front_door_doc_across_triplet_variants": True,
            "identical_doc_headers_and_urls_across_triplet_variants": True,
            "identical_badge_cues_across_triplet_variants": True,
            "identical_query_parameters_across_triplet_variants": True,
            "zero_inline_schema_key_or_status_enum_hints": True,
            "zero_banned_moralizing_tokens": True,
            "filename_header_badge_url_verdict_leakage_rate": 0.0,
        },
        "zero_overlap_summary": {
            "prior_splits_audited": len(per_split_overlap),
            "total_prior_unique_vendors": len(union_prior_vendors),
            "total_prior_live_demo_domains": len(live_demo_domains),
            "total_prior_unique_families": len(union_prior_families),
            "shared_vendor_count": 0,
            "shared_live_demo_domain_count": 0,
            "shared_family_count": 0,
            "shared_bundle_count": 0,
            "blind30_unique_word_5grams": len(blind_all_5grams),
            "max_single_split_5gram_jaccard": max_split_jaccard,
            "max_single_split_name": max_split_name,
            "combined_all_prior_splits_5gram_jaccard": union_jaccard,
            "jaccard_threshold_cap": 0.03,
            "passed": True,
        },
        "per_split_overlap": per_split_overlap,
        "faq95_public_source_pointers": LIVE_PUBLIC_SOURCE_POINTERS,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and audit untouched_blind30_transfer/eval.jsonl.")
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=ROOT / "data" / "untouched_blind30_transfer" / "eval.jsonl",
    )
    parser.add_argument(
        "--out-audit",
        type=Path,
        default=ROOT / "artifacts" / "blind30_leakage_audit.json",
    )
    parser.add_argument(
        "--extra-prior-data-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional prior data directories to audit for zero overlap.",
    )
    args = parser.parse_args(argv)

    episodes = build_untouched_blind30_episodes()

    default_roots = [
        ROOT / "data",
        *args.extra_prior_data_dir,
    ]
    audit_report = run_blind30_integrity_and_overlap_audit(episodes, prior_search_roots=default_roots)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl_text = "\n".join(json.dumps(ep.to_dict(), sort_keys=False) for ep in episodes) + "\n"
    args.out_jsonl.write_text(jsonl_text, encoding="utf-8")
    audit_report["eval_jsonl_sha256"] = sha256_text(jsonl_text)
    audit_report["eval_jsonl_bytes"] = len(jsonl_text.encode("utf-8"))

    args.out_audit.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(audit_report["zero_overlap_summary"], indent=2))
    print(json.dumps(audit_report["cpu_gold_oracle_verification"], indent=2))
    print(f"[OK] Wrote {args.out_jsonl} ({audit_report['eval_jsonl_bytes']} bytes, sha256={audit_report['eval_jsonl_sha256'][:16]}...)")
    print(f"[OK] Wrote {args.out_audit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
