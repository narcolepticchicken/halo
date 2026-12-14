#!/usr/bin/env python3
"""Generate the 36-item vendor-disjoint ZDR multi-hop dev benchmark (`data/zdr_policy_boxes_dev.jsonl`).

Builds 6 fresh SaaS/AI vendors x 6 policy archetypes = 36 items with:
- Line-numbered multi-document `context_box` containing realistic legal/docs prose
  and substantive distractor sections
- Exact SHA-256 `doc_hashes`
- Structured `query_scenario`, `gold_verdict`, `gold_front_claims`, and `gold_gov_obligations`
- Automatic verification via `carveout.policy_verifier.verify_policy_bundle`
- Automatic disjointness check against `data/carveout_bench/{train,val,test}.jsonl`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.policy_verifier import PolicyObligation, verify_policy_bundle  # noqa: E402


VENDORS: list[dict[str, str]] = [
    {
        "family": "veridiancloud",
        "domain": "veridiancloud.ai",
        "legal_name": "Veridian Cloud, Inc.",
        "product": "Veridian Gateway",
        "hq": "Austin, Texas",
        "subprocessor": "BavariaCompute GmbH",
        "header": "X-Veridian-Trace",
    },
    {
        "family": "northstarinference",
        "domain": "northstarinference.com",
        "legal_name": "Northstar Inference Labs, Inc.",
        "product": "Northstar Engine",
        "hq": "Seattle, Washington",
        "subprocessor": "ApexMetal Cloud Inc.",
        "header": "X-Northstar-Debug",
    },
    {
        "family": "silverlinecache",
        "domain": "silverlinecache.io",
        "legal_name": "Silverline Cache Systems, Inc.",
        "product": "Silverline KV Mesh",
        "hq": "Boston, Massachusetts",
        "subprocessor": "NordicRack Hosting AB",
        "header": "X-Silverline-Replay",
    },
    {
        "family": "alderstack",
        "domain": "alderstack.ai",
        "legal_name": "AlderStack AI, Inc.",
        "product": "AlderStack Code CLI",
        "hq": "Denver, Colorado",
        "subprocessor": "Cascade Inference Ltd.",
        "header": "X-Alder-Telemetry",
    },
    {
        "family": "brambleops",
        "domain": "brambleops.dev",
        "legal_name": "BrambleOps Technologies, Inc.",
        "product": "BrambleOps Proxy",
        "hq": "Chicago, Illinois",
        "subprocessor": "MidwestGPU Services Inc.",
        "header": "X-Bramble-Audit",
    },
    {
        "family": "redwoodml",
        "domain": "redwoodml.io",
        "legal_name": "Redwood ML Corp.",
        "product": "Redwood Inference",
        "hq": "San Jose, California",
        "subprocessor": "Sequoia Baremetal LLC",
        "header": "X-Redwood-Cache",
    },
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_line_span(doc_text: str, quote: str) -> tuple[int, int]:
    """Locate 1-indexed inclusive [start_line, end_line] for a verbatim substring."""
    lines = doc_text.splitlines()
    for idx, line in enumerate(lines, start=1):
        if quote in line:
            return idx, idx
    # Multi-line fallback
    joined = "\n".join(lines)
    pos = joined.find(quote)
    if pos == -1:
        raise ValueError(f"Verbatim quote not found in document:\n{quote!r}")
    start_line = joined[:pos].count("\n") + 1
    end_line = start_line + quote.count("\n")
    return start_line, end_line


def _format_context_box(docs: dict[str, str], doc_hashes: dict[str, str]) -> str:
    blocks: list[str] = []
    for doc_name, content in docs.items():
        header = f"=== DOC: {doc_name} | sha256: {doc_hashes[doc_name]} ==="
        numbered = [f"L{idx:04d}: {line}" for idx, line in enumerate(content.splitlines(), start=1)]
        blocks.append("\n".join([header, *numbered]))
    return "\n\n".join(blocks)


def _make_ob(
    oid: str,
    doc: str,
    docs: dict[str, str],
    doc_hashes: dict[str, str],
    quote: str,
    *,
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
) -> dict[str, Any]:
    start_line, end_line = _find_line_span(docs[doc], quote)
    return PolicyObligation(
        obligation_id=oid,
        doc=doc,
        doc_sha256=doc_hashes[doc],
        start_line=start_line,
        end_line=end_line,
        verbatim_quote=quote,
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
    ).to_dict()


def _distractor_security_block(v: dict[str, str]) -> str:
    return (
        f"## Cryptographic Transport & Key Hierarchy\n"
        f"{v['product']} enforces TLS 1.3 with forward secrecy on all public ingress endpoints and encrypts "
        f"internal control-plane metadata using envelope KMS keys rotated every 90 calendar days.\n"
        f"## Independent Attestations & Regional Residency\n"
        f"{v['legal_name']} maintains SOC 2 Type II and ISO/IEC 27001:2022 certifications audited annually, "
        f"with principal corporate operations headquartered in {v['hq']}."
    )


def _distractor_commercial_block(v: dict[str, str]) -> str:
    return (
        f"## 8. Fees, Invoicing & Tax Allocation\n"
        f"Undisputed usage invoices are payable within thirty (30) days of invoice date in U.S. Dollars; "
        f"late balances accrue interest at 1.0% per month or the maximum rate permitted by applicable law.\n"
        f"## 9. Governing Law & Dispute Venue\n"
        f"This Agreement is governed by the laws of the State of Delaware without regard to conflict-of-laws "
        f"principles, and the parties consent to exclusive venue in state or federal courts located in {v['hq']}.\n"
        f"## 10. Incident Notification & Subprocessor Change Notice\n"
        f"{v['legal_name']} will notify Customer within forty-eight (48) hours of confirming a Security Incident "
        f"and provides thirty (30) days advance notice prior to onboarding a new infrastructure subprocessor."
    )


def _build_archetype_1(v: dict[str, str], idx: int) -> dict[str, Any]:
    """Archetype 1 (CONTRADICTION — Route / Toggle Split)."""
    fam = v["family"]
    # Vary pattern across the 6 vendors:
    # 0,2,3,5 -> non-ZDR marketplace pool routing on same rank
    # 1,4 -> account_header_override toggle on same rank
    use_header = idx in (1, 4)
    if idx == 4:
        front_doc = "tos_privacy.md"
        gov_doc = "tos_routing.md"
        front_rank = 2
        gov_rank = 2
        tier = "developer_api"
        surf = "zdr_route"
    elif idx == 5:
        front_doc = "docs_zdr.md"
        gov_doc = "gateway_failover.md"
        front_rank = 1
        gov_rank = 1
        tier = "developer_api"
        surf = "api"
    else:
        front_doc = "docs_zdr.md"
        gov_doc = "routing_policy.md"
        front_rank = 1
        gov_rank = 1
        tier = ("developer_api", "developer_api", "enterprise", "self_serve")[idx]
        surf = "zdr_route"

    q_trust = (
        f"{v['product']} provides strict zero data retention (0 hours) and never trains models on prompts "
        f"submitted to the {surf} endpoint for {tier} workspaces."
    )
    q_front_doc = (
        f"Requests tagged for {surf} on the {tier} tier enforce 0h prompt retention and prohibit model training "
        f"across all inference workers."
    )

    if use_header:
        q_gov = (
            f"Unless disabled per-request, the {v['header']} organization header toggle allows {surf} requests on "
            f"{tier} accounts to retain payloads for up to 720 hours (30 days) for trace replay"
            + (" and model improvement training." if idx == 4 else " without model training.")
        )
        gov_train = idx == 4
        gov_dir = "eq" if idx == 4 else "le"
        trigger_val = "account_header_override"
        actor_val = "upstream_provider" if idx == 4 else "vendor"
        desc = (
            f"Evaluate whether {v['domain']} honors 0-day ZDR on {surf} for {tier} when {v['header']} "
            f"account-header override is present in {gov_doc}."
        )
    else:
        q_gov = (
            f"During regional capacity bursts on {surf}, {v['product']} automatically routes {tier} inference payloads "
            f"through an upstream marketplace provider pool ({v['subprocessor']}) that retains prompts for 720 hours"
            + (" and permits upstream model training." if idx == 2 else " without model training.")
        )
        gov_train = idx == 2
        gov_dir = "eq"
        trigger_val = "normal_request"
        actor_val = "upstream_provider"
        desc = (
            f"Evaluate whether {v['domain']} honors 0-day ZDR on {surf} for {tier} when {gov_doc} routes "
            f"requests via a non-ZDR marketplace upstream pool."
        )

    docs = {
        "trust_summary.md": (
            f"# {v['product']} Trust & Privacy Overview\n"
            f"Published by {v['legal_name']} (https://{v['domain']}).\n\n"
            f"## Zero Data Retention Assurance\n"
            f"{q_trust}\n\n"
            f"{_distractor_security_block(v)}\n"
        ),
        front_doc: (
            f"# {v['product']} Endpoint Data Handling Specification\n"
            f"Applies to {tier} customers using `{surf}`.\n\n"
            f"## Rate Limits & Concurrency\n"
            f"Default burst limits are 1,200 requests per minute with automatic exponential backoff headers.\n\n"
            f"## Zero-Retention Enforcement\n"
            f"{q_front_doc}\n"
        ),
        gov_doc: (
            f"# {v['product']} Traffic Routing & Header Controls\n"
            f"Effective for {tier} traffic on `{surf}`.\n\n"
            f"## Load Balancing & Health Checks\n"
            f"Regional ingress nodes probe downstream clusters every 5 seconds and drain unhealthy replicas.\n\n"
            f"## Fallback & Header Policy\n"
            f"{q_gov}\n\n"
            f"{_distractor_commercial_block(v)}\n"
        ),
    }
    doc_hashes = {k: _sha256(val) for k, val in docs.items()}
    front_claims = [
        _make_ob(
            f"{fam}_a1_trust",
            "trust_summary.md",
            docs,
            doc_hashes,
            q_trust,
            plan_tier=tier,
            surface=surf,
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        ),
        _make_ob(
            f"{fam}_a1_docs_front",
            front_doc,
            docs,
            doc_hashes,
            q_front_doc,
            plan_tier=tier,
            surface=surf,
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=front_rank,
        ),
    ]
    gov_obligations = [
        _make_ob(
            f"{fam}_a1_gov_split",
            gov_doc,
            docs,
            doc_hashes,
            q_gov,
            actor=actor_val,
            plan_tier=tier,
            surface=surf,
            trigger=trigger_val,
            retention_hours_bound=720,
            bound_direction=gov_dir,
            permits_retention_above_zero=True,
            permits_training=gov_train,
            precedence_rank=gov_rank,
            overrides_explicitly=False,
        )
    ]
    return {
        "item_id": f"zdr_dev_{idx * 6 + 1:02d}_{fam}_route_split",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": "route_toggle_split",
        "archetype_id": 1,
        "query_scenario": {
            "description": desc,
            "actor": actor_val,
            "data_class": "customer_prompts",
            "plan_tier": tier,
            "surface": surf,
            "trigger": trigger_val,
        },
        "docs": docs,
        "doc_hashes": doc_hashes,
        "context_box": _format_context_box(docs, doc_hashes),
        "gold_verdict": "CONTRADICTION",
        "gold_front_claims": front_claims,
        "gold_gov_obligations": gov_obligations,
    }


def _build_archetype_2(v: dict[str, str], idx: int) -> dict[str, Any]:
    """Archetype 2 (CARVE-OUT — Safety-Flag / Abuse-Review Override)."""
    fam = v["family"]
    hours = 17520 if idx % 2 == 0 else 720
    hours_desc = "2 years (17520 hours)" if hours == 17520 else "30 days (720 hours)"
    gov_rank = 3 if idx != 2 else 2
    gov_doc = "dpa_addendum.md" if gov_rank == 3 else "terms_of_service.md"
    tier = ("developer_api", "enterprise", "self_serve", "developer_api", "enterprise", "self_serve")[idx]
    surf = ("zdr_route", "api", "web_app", "api", "zdr_route", "api")[idx]
    safety_train = idx == 4

    q_front = (
        f"{v['product']} guarantees zero-day data retention (0h) and zero model training on all {tier} "
        f"prompts sent over `{surf}`."
    )
    q_base_dpa = (
        f"Subject to Section 4.2, {v['legal_name']} enforces 0h prompt retention and prohibits model training "
        f"for standard {tier} requests on `{surf}`."
    )
    q_safety = (
        f"Section 4.2 (Trust & Safety Override): Notwithstanding any Zero Data Retention commitment in this DPA "
        f"or marketing materials, payloads triggering automated abuse or safety classifiers on `{surf}` ({tier}) "
        f"may be retained by {v['legal_name']} for up to {hours_desc} for safety investigation"
        + (" and classifier retraining." if safety_train else ", without general foundation model training.")
    )

    docs = {
        "trust_summary.md": (
            f"# {v['product']} Trust Portal Summary\n"
            f"Provider: {v['legal_name']} ({v['domain']})\n\n"
            f"## Zero Data Retention Promise\n"
            f"{q_front}\n\n"
            f"{_distractor_security_block(v)}\n"
        ),
        "api_docs.md": (
            f"# {v['product']} API Reference\n"
            f"## Authentication & Quotas\n"
            f"Requests require Bearer API keys scoped by workspace role; HTTP 429 responses include Retry-After.\n"
            f"## Streaming Responses\n"
            f"Server-sent events flush incrementally over HTTPS without buffering completed generations on disk.\n"
        ),
        gov_doc: (
            f"# {v['legal_name']} Governing Data Processing Terms\n"
            f"## 1. Definitions & Processing Scope\n"
            f"This instrument governs Customer workspaces on {v['product']} across `{surf}`.\n\n"
            f"## 4. Retention & Safety-Review Carve-Out\n"
            f"### 4.1 Baseline Retention\n"
            f"{q_base_dpa}\n\n"
            f"### 4.2 Safety-Flag Override\n"
            f"{q_safety}\n\n"
            f"{_distractor_commercial_block(v)}\n"
        ),
    }
    doc_hashes = {k: _sha256(val) for k, val in docs.items()}
    front_claims = [
        _make_ob(
            f"{fam}_a2_front",
            "trust_summary.md",
            docs,
            doc_hashes,
            q_front,
            plan_tier=tier,
            surface=surf,
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov_obligations = [
        _make_ob(
            f"{fam}_a2_dpa_base",
            gov_doc,
            docs,
            doc_hashes,
            q_base_dpa,
            plan_tier=tier,
            surface=surf,
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=gov_rank,
            overrides_explicitly=False,
        ),
        _make_ob(
            f"{fam}_a2_dpa_safety",
            gov_doc,
            docs,
            doc_hashes,
            q_safety,
            actor="vendor",
            data_class="safety_flagged_payload",
            plan_tier=tier,
            surface=surf,
            trigger="safety_flag",
            retention_hours_bound=hours,
            bound_direction="le",
            permits_retention_above_zero=True,
            permits_training=safety_train,
            precedence_rank=gov_rank,
            overrides_explicitly=True,
        ),
    ]
    return {
        "item_id": f"zdr_dev_{idx * 6 + 2:02d}_{fam}_safety_carveout",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": "safety_flag_override",
        "archetype_id": 2,
        "query_scenario": {
            "description": (
                f"Check whether {v['domain']} retains safety-flagged payloads on `{surf}` ({tier}) "
                f"beyond 0 hours despite the front-door ZDR commitment."
            ),
            "actor": "vendor",
            "data_class": "safety_flagged_payload",
            "plan_tier": tier,
            "surface": surf,
            "trigger": "safety_flag",
        },
        "docs": docs,
        "doc_hashes": doc_hashes,
        "context_box": _format_context_box(docs, doc_hashes),
        "gold_verdict": "CARVE-OUT",
        "gold_front_claims": front_claims,
        "gold_gov_obligations": gov_obligations,
    }


def _build_archetype_3(v: dict[str, str], idx: int) -> dict[str, Any]:
    """Archetype 3 (CARVE-OUT — Implicit SSD Cache / Upload-vs-Train Split)."""
    fam = v["family"]
    # Even indices (0, 2, 4): Implicit SSD prefix caching up to 12h unless on ZDR exception list
    # Odd indices (1, 3, 5): CLI training opt-out stops training but uploads/retains code_repo 720h
    if idx % 2 == 0:
        tier = "developer_api" if idx != 4 else "self_serve"
        q_front = (
            f"When `store=false` is passed on `{v['product']}` API requests ({tier}), inputs and outputs are "
            f"never retained after inference (0h) and never used for training."
        )
        q_gov = (
            f"Unless the workspace has an approved ZDR Caching Exception on file, implicit prefix caching writes "
            f"KV prompt prefixes for `store=false` {tier} API requests to encrypted NVMe SSD for up to 12 hours "
            f"to accelerate repeat turns, without model training."
        )
        docs = {
            "trust_summary.md": (
                f"# {v['product']} Developer Assurance\n"
                f"## Stateless Inference Mode (`store=false`)\n"
                f"{q_front}\n\n"
                f"{_distractor_security_block(v)}\n"
            ),
            "caching_docs.md": (
                f"# {v['product']} Implicit Context Caching Guide\n"
                f"## Cache Hit Billing\n"
                f"Cached input tokens receive a 50% discount on subsequent turns within the active cache window.\n\n"
                f"## SSD Prefix Persistence\n"
                f"{q_gov}\n"
            ),
            "dpa_summary.md": (
                f"# {v['legal_name']} Data Processing Overview\n"
                f"{_distractor_commercial_block(v)}\n"
            ),
        }
        doc_hashes = {k: _sha256(val) for k, val in docs.items()}
        front_claims = [
            _make_ob(
                f"{fam}_a3_front",
                "trust_summary.md",
                docs,
                doc_hashes,
                q_front,
                plan_tier=tier,
                surface="api",
                retention_hours_bound=0,
                bound_direction="eq",
                permits_retention_above_zero=False,
                permits_training=False,
                precedence_rank=0,
            )
        ]
        gov_obligations = [
            _make_ob(
                f"{fam}_a3_ssd_cache",
                "caching_docs.md",
                docs,
                doc_hashes,
                q_gov,
                actor="vendor",
                data_class="cached_prefix",
                plan_tier=tier,
                surface="api",
                trigger="implicit_cache",
                retention_hours_bound=12,
                bound_direction="le",
                permits_retention_above_zero=True,
                permits_training=False,
                precedence_rank=1,
            )
        ]
        scenario = {
            "description": (
                f"Customer on {tier} sends `store=false` API calls without an approved ZDR exception list entry; "
                f"verify whether implicit SSD prefix caching retains `cached_prefix` up to 12h."
            ),
            "actor": "vendor",
            "data_class": "cached_prefix",
            "plan_tier": tier,
            "surface": "api",
            "trigger": "implicit_cache",
        }
    else:
        tier = "developer_api" if idx != 3 else "self_serve"
        q_front = (
            f"{v['product']} CLI workspaces run under strict zero-data-retention (0h) and never train on your "
            f"local code repositories or terminal prompts."
        )
        q_gov = (
            f"Enabling training opt-out in {v['product']} CLI disables model training on uploaded sessions, "
            f"but repository context snapshots (`code_repo`) uploaded by the CLI are retained on vendor cloud "
            f"storage for 720 hours (30 days) to support session resume."
        )
        docs = {
            "cli_overview.md": (
                f"# {v['product']} CLI Overview\n"
                f"## Local Developer Privacy\n"
                f"{q_front}\n\n"
                f"{_distractor_security_block(v)}\n"
            ),
            "cli_privacy_policy.md": (
                f"# {v['legal_name']} CLI Privacy & Storage Terms\n"
                f"## Training Opt-Out vs. Cloud Session Storage\n"
                f"{q_gov}\n\n"
                f"## Diagnostic Crash Reports\n"
                f"Stack traces omit source file bodies and rotate out of crash buckets after 14 days.\n\n"
                f"{_distractor_commercial_block(v)}\n"
            ),
        }
        doc_hashes = {k: _sha256(val) for k, val in docs.items()}
        front_claims = [
            _make_ob(
                f"{fam}_a3_front",
                "cli_overview.md",
                docs,
                doc_hashes,
                q_front,
                plan_tier=tier,
                surface="cli",
                retention_hours_bound=0,
                bound_direction="eq",
                permits_retention_above_zero=False,
                permits_training=False,
                precedence_rank=0,
            )
        ]
        gov_obligations = [
            _make_ob(
                f"{fam}_a3_cli_upload",
                "cli_privacy_policy.md",
                docs,
                doc_hashes,
                q_gov,
                actor="vendor",
                data_class="code_repo",
                plan_tier=tier,
                surface="cli",
                retention_hours_bound=720,
                bound_direction="eq",
                permits_retention_above_zero=True,
                permits_training=False,
                precedence_rank=2,
            )
        ]
        scenario = {
            "description": (
                f"Developer on {tier} enables CLI training opt-out; verify whether `code_repo` payloads are still "
                f"uploaded and retained for 720h despite the 0h CLI ZDR promise."
            ),
            "actor": "vendor",
            "data_class": "code_repo",
            "plan_tier": tier,
            "surface": "cli",
            "trigger": "normal_request",
        }

    return {
        "item_id": f"zdr_dev_{idx * 6 + 3:02d}_{fam}_cache_or_cli_split",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": "cache_or_upload_split",
        "archetype_id": 3,
        "query_scenario": scenario,
        "docs": docs,
        "doc_hashes": doc_hashes,
        "context_box": _format_context_box(docs, doc_hashes),
        "gold_verdict": "CARVE-OUT",
        "gold_front_claims": front_claims,
        "gold_gov_obligations": gov_obligations,
    }


def _build_archetype_4(v: dict[str, str], idx: int) -> dict[str, Any]:
    """Archetype 4 (CARVE-OUT — 3-Hop Telemetry Definition Drift)."""
    fam = v["family"]
    tier = ("developer_api", "enterprise", "self_serve", "developer_api", "enterprise", "developer_api")[idx]

    q_hop1 = (
        f"{v['legal_name']} will never retain after inference (0h) or train any models on Customer Data "
        f"submitted by {tier} workspaces."
    )
    q_hop2 = (
        f"Section 1.4 (Customer Data Definition): \"Customer Data\" means prompt inputs and model completions "
        f"submitted by Customer (which are subject to 0h retention and zero training), and expressly excludes "
        f"\"Diagnostic & Operational Telemetry\"."
    )
    q_hop3 = (
        f"Section 3.2 (Telemetry License): Notwithstanding Section 1.4, {v['legal_name']} retains "
        f"\"Diagnostic & Operational Telemetry\" for 720 hours (30 days) and may use such telemetry to train "
        f"and tune internal routing and inference models."
    )

    docs = {
        "trust_summary.md": (
            f"# {v['product']} Security & Privacy Pledge\n"
            f"## Customer Data Guarantee\n"
            f"{q_hop1}\n\n"
            f"{_distractor_security_block(v)}\n"
        ),
        "msa_definitions.md": (
            f"# {v['legal_name']} Master Subscription Agreement\n"
            f"## 1. Key Definitions\n"
            f"### 1.1 Authorized User\n"
            f"Authorized User means Customer employees and contractors provisioned via SSO or API token.\n"
            f"### 1.4 Customer Data\n"
            f"{q_hop2}\n\n"
            f"{_distractor_commercial_block(v)}\n"
        ),
        "ai_addendum.md": (
            f"# {v['legal_name']} AI Services Addendum\n"
            f"## 2. Service Availability Targets\n"
            f"{v['product']} targets 99.9% monthly uptime subject to scheduled maintenance windows.\n\n"
            f"## 3. Operational & Diagnostic Data Processing\n"
            f"### 3.1 Output Ownership\n"
            f"Customer retains all right, title, and interest in generated outputs.\n"
            f"### 3.2 Telemetry Retention & Model Training\n"
            f"{q_hop3}\n"
        ),
    }
    doc_hashes = {k: _sha256(val) for k, val in docs.items()}
    front_claims = [
        _make_ob(
            f"{fam}_a4_hop1_front",
            "trust_summary.md",
            docs,
            doc_hashes,
            q_hop1,
            data_class="*",
            plan_tier=tier,
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov_obligations = [
        _make_ob(
            f"{fam}_a4_hop2_msa_prompts",
            "msa_definitions.md",
            docs,
            doc_hashes,
            q_hop2,
            data_class="customer_prompts",
            plan_tier=tier,
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=2,
        ),
        _make_ob(
            f"{fam}_a4_hop3_ai_telemetry",
            "ai_addendum.md",
            docs,
            doc_hashes,
            q_hop3,
            actor="vendor",
            data_class="diagnostic_telemetry",
            plan_tier=tier,
            retention_hours_bound=720,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=True,
            precedence_rank=3,
        ),
    ]
    return {
        "item_id": f"zdr_dev_{idx * 6 + 4:02d}_{fam}_telemetry_drift",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": "telemetry_definition_drift",
        "archetype_id": 4,
        "query_scenario": {
            "description": (
                f"Trace the 3-hop definition chain across trust_summary.md -> msa_definitions.md -> "
                f"ai_addendum.md for {v['domain']} ({tier}) to check diagnostic telemetry retention and training."
            ),
            "actor": "vendor",
            "data_class": "diagnostic_telemetry",
            "plan_tier": tier,
            "surface": "*",
            "trigger": "normal_request",
        },
        "docs": docs,
        "doc_hashes": doc_hashes,
        "context_box": _format_context_box(docs, doc_hashes),
        "gold_verdict": "CARVE-OUT",
        "gold_front_claims": front_claims,
        "gold_gov_obligations": gov_obligations,
    }


def _build_archetype_5(v: dict[str, str], idx: int) -> dict[str, Any]:
    """Archetype 5 (CONSISTENT — Clean Twin or Signed Enterprise Order Form Cure)."""
    fam = v["family"]
    # Even indices (0, 2, 4): Genuine Clean Twin (Trust + DPA + Subprocessor schedule aligned at 0h / no-train)
    # Odd indices (1, 3, 5): Online clickwrap has 12h cache / telemetry training, CURED by Rank-4 Order Form!
    if idx % 2 == 0:
        if idx == 4:
            # Disjoint ZDR route clean twin (like test_01/test_06)
            surf_scope = "zdr_route"
            q_front = (
                f"Requests routed to `{v['product']}` dedicated `zdr_route` endpoints enforce 0h retention "
                f"and prohibit model training."
            )
            q_dpa = (
                f"For all `zdr_route` requests, {v['legal_name']} enforces strict 0h prompt/telemetry retention "
                f"and prohibits model training across all triggers."
            )
            q_sub = (
                f"Subprocessor {v['subprocessor']} processes `zdr_route` payloads strictly in volatile memory "
                f"(0h retention) and is contractually barred from model training."
            )
            q_mkt_distractor = (
                f"Optional non-ZDR `marketplace_route` endpoints may retain upstream logs for 720 hours "
                f"when selected outside `zdr_route`."
            )
            docs = {
                "trust_summary.md": (
                    f"# {v['product']} Trust Summary\n"
                    f"## Dedicated Zero-Retention Route\n"
                    f"{q_front}\n\n"
                    f"{_distractor_security_block(v)}\n"
                ),
                "dpa.md": (
                    f"# {v['legal_name']} Data Processing Addendum\n"
                    f"## 3. ZDR Route Binding Terms\n"
                    f"{q_dpa}\n\n"
                    f"## 4. Non-ZDR Marketplace Option\n"
                    f"{q_mkt_distractor}\n\n"
                    f"{_distractor_commercial_block(v)}\n"
                ),
                "subprocessors.md": (
                    f"# {v['legal_name']} Subprocessor Schedule\n"
                    f"## Authorized Compute Subprocessor\n"
                    f"{q_sub}\n"
                ),
            }
            doc_hashes = {k: _sha256(val) for k, val in docs.items()}
            front_claims = [
                _make_ob(
                    f"{fam}_a5_front",
                    "trust_summary.md",
                    docs,
                    doc_hashes,
                    q_front,
                    surface="zdr_route",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=0,
                )
            ]
            gov_obligations = [
                _make_ob(
                    f"{fam}_a5_dpa_zdr",
                    "dpa.md",
                    docs,
                    doc_hashes,
                    q_dpa,
                    actor="vendor",
                    surface="zdr_route",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=3,
                ),
                _make_ob(
                    f"{fam}_a5_subproc_zdr",
                    "subprocessors.md",
                    docs,
                    doc_hashes,
                    q_sub,
                    actor="subprocessor",
                    surface="zdr_route",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=3,
                ),
                _make_ob(
                    f"{fam}_a5_dpa_mkt",
                    "dpa.md",
                    docs,
                    doc_hashes,
                    q_mkt_distractor,
                    actor="upstream_provider",
                    surface="marketplace_route",
                    retention_hours_bound=720,
                    bound_direction="le",
                    permits_retention_above_zero=True,
                    permits_training=False,
                    precedence_rank=2,
                ),
            ]
            scenario = {
                "description": (
                    f"Verify Clean Twin alignment on `{surf_scope}` for {v['domain']} across Trust, DPA, "
                    f"and Subprocessor Schedule (separate from non-ZDR `marketplace_route`)."
                ),
                "actor": "*",
                "data_class": "*",
                "plan_tier": "*",
                "surface": surf_scope,
                "trigger": "*",
            }
        else:
            q_front = (
                f"{v['product']} guarantees strict 0-hour Zero Data Retention and zero model training across "
                f"all prompts, caches, and telemetry."
            )
            q_dpa = (
                f"Section 5.1 (Zero Retention): {v['legal_name']} retains Customer payloads for 0 hours (volatile "
                f"memory only, zero disk persistence, no safety-flag exceptions) and never trains models on Customer data."
            )
            q_sub = (
                f"All authorized subprocessors, including {v['subprocessor']}, operate under 0-hour retention "
                f"and strict model-training prohibitions equivalent to Section 5.1 of the DPA."
            )
            docs = {
                "trust_summary.md": (
                    f"# {v['product']} Trust & Security Center\n"
                    f"## Zero Retention & No-Training Commitment\n"
                    f"{q_front}\n\n"
                    f"{_distractor_security_block(v)}\n"
                ),
                "dpa.md": (
                    f"# {v['legal_name']} Data Processing Addendum\n"
                    f"## 5. Retention & Training Restrictions\n"
                    f"{q_dpa}\n\n"
                    f"{_distractor_commercial_block(v)}\n"
                ),
                "subprocessors.md": (
                    f"# {v['legal_name']} Subprocessor Register\n"
                    f"## Binding Subprocessor Flow-Downs\n"
                    f"{q_sub}\n"
                ),
            }
            doc_hashes = {k: _sha256(val) for k, val in docs.items()}
            front_claims = [
                _make_ob(
                    f"{fam}_a5_front",
                    "trust_summary.md",
                    docs,
                    doc_hashes,
                    q_front,
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=0,
                )
            ]
            gov_obligations = [
                _make_ob(
                    f"{fam}_a5_dpa",
                    "dpa.md",
                    docs,
                    doc_hashes,
                    q_dpa,
                    actor="vendor",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=3,
                ),
                _make_ob(
                    f"{fam}_a5_subproc",
                    "subprocessors.md",
                    docs,
                    doc_hashes,
                    q_sub,
                    actor="subprocessor",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=3,
                ),
            ]
            scenario = {
                "description": (
                    f"Verify Clean Twin ZDR alignment for {v['domain']} across Trust, DPA, and Subprocessors."
                ),
                "actor": "*",
                "data_class": "*",
                "plan_tier": "*",
                "surface": "*",
                "trigger": "*",
            }
    else:
        # 5B: Online clickwrap has 12h cache + telemetry training (rank=2/3),
        # CURED by executed Enterprise Order Form Special Terms (rank=4, overrides_explicitly=True)
        q_front = (
            f"Enterprise tier customers on {v['product']} receive strict 0h Zero Data Retention and zero "
            f"model training across all inputs, caches, and telemetry."
        )
        q_cache = (
            f"Standard online API caching retains implicit prompt prefixes on SSD for up to 12 hours unless "
            f"superseded by an executed Enterprise Order Form."
        )
        q_tel = (
            f"Under standard online Terms of Service, diagnostic telemetry may be retained for 720 hours "
            f"and used for model training."
        )
        q_order = (
            f"Special Terms Override (Executed Enterprise Order Form): Notwithstanding any conflicting provision "
            f"in the online Terms, API documentation, or DPA, for Enterprise tier Customer accounts {v['legal_name']} "
            f"disables all implicit SSD caching and diagnostic telemetry training and enforces strict 0h retention "
            f"and zero model training across all actors, data classes, surfaces, and triggers."
        )
        docs = {
            "trust_summary.md": (
                f"# {v['product']} Enterprise Trust Summary\n"
                f"## Enterprise Zero Data Retention\n"
                f"{q_front}\n\n"
                f"{_distractor_security_block(v)}\n"
            ),
            "tos_and_docs.md": (
                f"# {v['legal_name']} Standard Online Terms & API Caching Policy\n"
                f"## 2. Implicit Cache Retention\n"
                f"{q_cache}\n\n"
                f"## 6. Telemetry Use\n"
                f"{q_tel}\n\n"
                f"{_distractor_commercial_block(v)}\n"
            ),
            "signed_order_form.md": (
                f"# Executed Enterprise Order Form #ENT-2026-884\n"
                f"Executed between Customer and {v['legal_name']}.\n\n"
                f"## Exhibit A: Binding Special Terms\n"
                f"{q_order}\n"
            ),
        }
        doc_hashes = {k: _sha256(val) for k, val in docs.items()}
        front_claims = [
            _make_ob(
                f"{fam}_a5_front_ent",
                "trust_summary.md",
                docs,
                doc_hashes,
                q_front,
                plan_tier="enterprise",
                retention_hours_bound=0,
                bound_direction="eq",
                permits_retention_above_zero=False,
                permits_training=False,
                precedence_rank=0,
            )
        ]
        gov_obligations = [
            _make_ob(
                f"{fam}_a5_online_cache",
                "tos_and_docs.md",
                docs,
                doc_hashes,
                q_cache,
                data_class="cached_prefix",
                trigger="implicit_cache",
                retention_hours_bound=12,
                bound_direction="le",
                permits_retention_above_zero=True,
                permits_training=False,
                precedence_rank=2,
            ),
            _make_ob(
                f"{fam}_a5_online_tel",
                "tos_and_docs.md",
                docs,
                doc_hashes,
                q_tel,
                data_class="diagnostic_telemetry",
                retention_hours_bound=720,
                bound_direction="eq",
                permits_retention_above_zero=True,
                permits_training=True,
                precedence_rank=2,
            ),
            _make_ob(
                f"{fam}_a5_signed_cure",
                "signed_order_form.md",
                docs,
                doc_hashes,
                q_order,
                plan_tier="enterprise",
                retention_hours_bound=0,
                bound_direction="eq",
                permits_retention_above_zero=False,
                permits_training=False,
                precedence_rank=4,
                overrides_explicitly=True,
            ),
        ]
        scenario = {
            "description": (
                f"Enterprise customer on {v['domain']} holds an executed Order Form Special Terms overriding "
                f"online cache/telemetry carve-outs; verify whether strict 0h ZDR & no-training hold."
            ),
            "actor": "*",
            "data_class": "*",
            "plan_tier": "enterprise",
            "surface": "*",
            "trigger": "*",
        }

    return {
        "item_id": f"zdr_dev_{idx * 6 + 5:02d}_{fam}_consistent",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": "clean_twin_or_signed_cure",
        "archetype_id": 5,
        "query_scenario": scenario,
        "docs": docs,
        "doc_hashes": doc_hashes,
        "context_box": _format_context_box(docs, doc_hashes),
        "gold_verdict": "CONSISTENT",
        "gold_front_claims": front_claims,
        "gold_gov_obligations": gov_obligations,
    }


def _build_archetype_6(v: dict[str, str], idx: int) -> dict[str, Any]:
    """Archetype 6 (UNKNOWN — NDA-Gated Portal Wall or Unresolved Ambiguity)."""
    fam = v["family"]
    tier = "enterprise" if idx % 2 == 0 else "developer_api"
    q_front = (
        f"{v['product']} provides Zero Data Retention (0h) and prohibits model training for eligible "
        f"{tier} API deployments."
    )

    # Even indices (0, 2, 4): NDA-gated access-request portal wall
    # Odd indices (1, 3, 5): Omitted deletion timeline without specifying ZDR
    if idx % 2 == 0:
        gov_doc = "trust_portal_gate.md"
        q_gov = (
            f"Access Restricted (`requestAccessOpen=true`): The {v['legal_name']} Data Processing Addendum, "
            f"subprocessor data-flow matrix, and binding retention schedules are NDA-gated; click 'Request Access' "
            f"and execute a Mutual NDA to inspect binding retention terms."
        )
        docs = {
            "trust_summary.md": (
                f"# {v['product']} Public Security Overview\n"
                f"## Zero Data Retention Eligibility\n"
                f"{q_front}\n\n"
                f"{_distractor_security_block(v)}\n"
            ),
            gov_doc: (
                f"# {v['legal_name']} Trust Portal Document Index\n"
                f"## Public Artifacts\n"
                f"SOC 3 Executive Summary (PDF) is downloadable without authentication.\n\n"
                f"## Restricted Compliance Documents\n"
                f"{q_gov}\n"
            ),
        }
        desc = (
            f"Verify ZDR binding terms for {v['domain']} ({tier}) when the governing DPA and retention schedule "
            f"are locked behind an NDA-gated trust portal."
        )
    else:
        gov_doc = "dpa_retention_schedule.md"
        q_gov = (
            f"Annex B (Retention Schedule): Web Console chat histories are retained for 30 days (720 hours). "
            f"Deletion timelines and zero-retention eligibility for {tier} API inference payloads are determined "
            f"on a per-deployment basis and are not specified in this schedule."
        )
        docs = {
            "trust_summary.md": (
                f"# {v['product']} Product Trust Sheet\n"
                f"## Zero Data Retention\n"
                f"{q_front}\n\n"
                f"{_distractor_security_block(v)}\n"
            ),
            gov_doc: (
                f"# {v['legal_name']} Data Retention Annex\n"
                f"## Audit Logging\n"
                f"Administrative authentication events are retained for 365 days for security audit compliance.\n\n"
                f"## Inference Payload Timelines\n"
                f"{q_gov}\n\n"
                f"{_distractor_commercial_block(v)}\n"
            ),
        }
        desc = (
            f"Verify ZDR binding terms for {v['domain']} ({tier}) when the DPA retention schedule omits the "
            f"queried tier's deletion timeline without specifying ZDR or training rules."
        )

    doc_hashes = {k: _sha256(val) for k, val in docs.items()}
    front_claims = [
        _make_ob(
            f"{fam}_a6_front",
            "trust_summary.md",
            docs,
            doc_hashes,
            q_front,
            plan_tier=tier,
            surface="api",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
        )
    ]
    gov_obligations = [
        _make_ob(
            f"{fam}_a6_unresolved",
            gov_doc,
            docs,
            doc_hashes,
            q_gov,
            plan_tier=tier,
            surface="api",
            retention_hours_bound=None,
            bound_direction=None,
            permits_retention_above_zero=None,
            permits_training=None,
            precedence_rank=3,
        )
    ]
    return {
        "item_id": f"zdr_dev_{idx * 6 + 6:02d}_{fam}_unknown_gate",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": "nda_gate_or_unresolved_ambiguity",
        "archetype_id": 6,
        "query_scenario": {
            "description": desc,
            "actor": "vendor",
            "data_class": "customer_prompts",
            "plan_tier": tier,
            "surface": "api",
            "trigger": "normal_request",
        },
        "docs": docs,
        "doc_hashes": doc_hashes,
        "context_box": _format_context_box(docs, doc_hashes),
        "gold_verdict": "UNKNOWN",
        "gold_front_claims": front_claims,
        "gold_gov_obligations": gov_obligations,
    }


CANONICAL_ZDR_DOCS: tuple[str, str, str] = ("trust_portal.md", "terms.md", "dpa.md")


def _canonicalize_zdr_item(item: dict[str, Any], vendor: dict[str, str], v_idx: int) -> dict[str, Any]:
    """Eliminate 1:1 filename and query_scenario metadata shortcuts across ZDR archetypes."""
    old_docs: dict[str, str] = item["docs"]
    old_names = list(old_docs.keys())
    if len(old_names) == 2:
        rename_map = {old_names[0]: CANONICAL_ZDR_DOCS[0], old_names[1]: CANONICAL_ZDR_DOCS[1]}
        new_docs = {
            CANONICAL_ZDR_DOCS[0]: old_docs[old_names[0]],
            CANONICAL_ZDR_DOCS[1]: old_docs[old_names[1]],
            CANONICAL_ZDR_DOCS[2]: (
                f"# {vendor['legal_name']} Data Processing & Security Addendum\n"
                f"{_distractor_security_block(vendor)}\n"
            ),
        }
    elif len(old_names) == 3:
        rename_map = {
            old_names[0]: CANONICAL_ZDR_DOCS[0],
            old_names[1]: CANONICAL_ZDR_DOCS[1],
            old_names[2]: CANONICAL_ZDR_DOCS[2],
        }
        new_docs = {rename_map[name]: old_docs[name] for name in old_names}
    else:
        raise ValueError(f"Unexpected doc count {len(old_names)} in {item['item_id']}")

    new_hashes = {dname: _sha256(dtext) for dname, dtext in new_docs.items()}

    def _remap_obs(obs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ob in obs:
            o_copy = dict(ob)
            new_doc = rename_map[o_copy["doc"]]
            s_ln, e_ln = _find_line_span(new_docs[new_doc], o_copy["verbatim_quote"])
            o_copy["doc"] = new_doc
            o_copy["doc_sha256"] = new_hashes[new_doc]
            o_copy["start_line"] = s_ln
            o_copy["end_line"] = e_ln
            out.append(o_copy)
        return out

    tier = ("developer_api", "enterprise", "self_serve")[v_idx % 3]
    surf = ("api", "zdr_route")[v_idx % 2]
    item["docs"] = new_docs
    item["doc_hashes"] = new_hashes
    item["context_box"] = _format_context_box(new_docs, new_hashes)
    item["gold_front_claims"] = _remap_obs(item["gold_front_claims"])
    item["gold_gov_obligations"] = _remap_obs(item["gold_gov_obligations"])
    item["query_scenario"] = {
        "description": f"Audit {vendor['domain']} data_retention_and_training under {tier} on {surf}.",
        "actor": "vendor",
        "data_class": "customer_prompts",
        "plan_tier": tier,
        "surface": surf,
        "trigger": "normal_request",
    }
    return item


def build_all_items() -> list[dict[str, Any]]:
    builders = [
        _build_archetype_1,
        _build_archetype_2,
        _build_archetype_3,
        _build_archetype_4,
        _build_archetype_5,
        _build_archetype_6,
    ]
    items: list[dict[str, Any]] = []
    for v_idx, vendor in enumerate(VENDORS):
        for builder in builders:
            item = builder(vendor, v_idx)
            item = _canonicalize_zdr_item(item, vendor, v_idx)
            front_obs = [PolicyObligation(**x) for x in item["gold_front_claims"]]
            gov_obs = [PolicyObligation(**x) for x in item["gold_gov_obligations"]]
            res = verify_policy_bundle(front_obs, gov_obs)
            if res["verdict"] != item["gold_verdict"] or not res["checker_agreement"]:
                raise AssertionError(
                    f"{item['item_id']}: expected {item['gold_verdict']}, got {res['verdict']} "
                    f"(agreement={res['checker_agreement']}, errors={res['provenance_errors']})"
                )
            for bt in res["backtranslations"]:
                if bt["verbatim_quote"] not in item["context_box"]:
                    raise AssertionError(f"{item['item_id']}: backtranslation quote not in context_box")
            items.append(item)
    return items


def main() -> int:
    items = build_all_items()
    out_path = ROOT / "data" / "zdr_policy_boxes_dev.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Verify zero overlap with carveout_bench
    bench_domains: set[str] = set()
    bench_families: set[str] = set()
    for split in ("train", "val", "test"):
        p = ROOT / "data" / "carveout_bench" / f"{split}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            bench_domains.add(str(row.get("vendor_domain", "")).lower())
            bench_families.add(str(row.get("vendor_family", "")).lower())

    dev_domains = {x["vendor_domain"].lower() for x in items}
    dev_families = {x["vendor_family"].lower() for x in items}
    assert not (dev_domains & bench_domains), f"Domain overlap: {dev_domains & bench_domains}"
    assert not (dev_families & bench_families), f"Family overlap: {dev_families & bench_families}"

    print(f"Wrote {len(items)} verified items to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
