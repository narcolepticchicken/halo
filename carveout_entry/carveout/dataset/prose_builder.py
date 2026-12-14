"""Un-abbreviated multi-article corporate-legal document & HAR bundle renderer.

Every generated bundle contains 4 to 5 complete, consecutively numbered corporate
documents (`Article I` through `Article X` in Master Subscription Agreements,
`Section 1` through `Section 8` in DPAs, `Section 1` through `Section 6` in SLAs,
`Section 1` through `Section 7` in Privacy Notices, Subprocessor Registers,
Front-Door Security/Pricing pages, and realistic `.har.json` network captures).

Split-Disjoint Anti-Leakage Architecture (`AGENTS.md` §Post-training):
- `train`, `val`, and `test`/`pilot` use completely disjoint filename pools and
  distinct corporate-legal drafting templates so verbatim line overlap between
  `train` and `test` stays near zero while preserving consecutive article anatomy
  and identical legal semantics.
"""

from __future__ import annotations

import json
import random
from typing import Any


_SPAN_START_PREFIX = "<<<SPAN_START:"
_SPAN_END_PREFIX = "<<<SPAN_END:"


def finalize_marked_document(marked_text: str) -> tuple[str, dict[str, tuple[int, int]]]:
    """Strip `<<<SPAN_START:id>>>` / `<<<SPAN_END:id>>>` lines and record exact
    1-indexed inclusive `(start_line, end_line)` intervals in the clean output."""
    clean_lines: list[str] = []
    starts: dict[str, int] = {}
    spans: dict[str, tuple[int, int]] = {}

    for raw_line in marked_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith(_SPAN_START_PREFIX) and stripped.endswith(">>>"):
            key = stripped[len(_SPAN_START_PREFIX) : -3]
            starts[key] = len(clean_lines) + 1
            continue
        if stripped.startswith(_SPAN_END_PREFIX) and stripped.endswith(">>>"):
            key = stripped[len(_SPAN_END_PREFIX) : -3]
            start_ln = starts.get(key, len(clean_lines))
            end_ln = max(start_ln, len(clean_lines))
            spans[key] = (start_ln, end_ln)
            continue
        clean_lines.append(raw_line)

    return "\n".join(clean_lines) + "\n", spans


FILENAME_POOLS_BY_SPLIT: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "front_security": ("security-and-trust.md", "trust-center-overview.md", "enterprise-security-faq.md"),
        "front_pricing": ("pricing-and-plans.md", "plans-overview.md", "subscription-tiers.md"),
        "msa": ("msa-2026-v3.md", "master-subscription-agreement.md", "customer-agreement.md"),
        "dpa": ("annex-b-dpa.md", "data-processing-addendum.md", "privacy-processing-addendum.md"),
        "sla": ("sla-schedule.md", "service-level-agreement.md", "availability-credit-policy.md"),
        "privacy": ("privacy-notice-2026.md", "global-privacy-policy.md"),
        "subprocessors": ("subprocessor-register.md", "authorized-subprocessors-2026.md"),
        "har": ("network_pre_consent.har.json", "landing_wire_capture.har.json"),
    },
    "val": {
        "front_security": ("platform-trust-sheet.md", "security-assurance-summary.md"),
        "front_pricing": ("commercial-plan-guide.md", "tier-comparison-sheet.md"),
        "msa": ("cloud-services-agreement.md", "platform-terms-2026.md"),
        "dpa": ("schedule-2-data-protection.md", "controller-processor-terms.md"),
        "sla": ("uptime-remedy-schedule.md", "reliability-commitment-annex.md"),
        "privacy": ("data-privacy-charter.md", "visitor-privacy-statement.md"),
        "subprocessors": ("vendor-processor-schedule.md", "infrastructure-subprocessors.md"),
        "har": ("initial_page_trace.har.json", "visitor_beacon_log.har.json"),
    },
    "test": {
        "front_security": ("security-posture-brief.md", "trust-and-assurance.md", "compliance-overview.md"),
        "front_pricing": ("public-pricing-matrix.md", "billing-and-editions.md", "service-editions.md"),
        "msa": ("commercial-terms-of-service.md", "enterprise-saas-terms.md", "governing-service-terms.md"),
        "dpa": ("exhibit-dpa-2026.md", "data-governance-addendum.md", "personal-data-schedule.md"),
        "sla": ("exhibit-uptime-credits.md", "sla-availability-terms.md", "service-credit-annex.md"),
        "privacy": ("public-privacy-disclosure.md", "online-telemetry-notice.md"),
        "subprocessors": ("third-party-subprocessors.md", "disclosed-processors-list.md"),
        "har": ("browser_cold_load.har.json", "pre_banner_capture.har.json"),
    },
}


def _split_bucket(split: str) -> str:
    if split == "val":
        return "val"
    if split in {"test", "pilot"}:
        return "test"
    return "train"


def pick_filenames(rng: random.Random, *, randomize: bool = True, split: str = "train") -> dict[str, str]:
    pools = FILENAME_POOLS_BY_SPLIT[_split_bucket(split)]
    if not randomize:
        return {k: pool[0] for k, pool in pools.items()}
    return {k: rng.choice(pool) for k, pool in pools.items()}


def render_front_door_page(
    *,
    vendor_legal_name: str,
    product_name: str,
    domain: str,
    vertical: str,
    badge_header: str,
    zdr_headline: str,
    sla_headline: str,
    exit_headline: str,
    rights_headline: str,
    privacy_headline: str,
    active_front_key: str,
    split: str = "train",
) -> str:
    """Render a realistic public Trust/Security & Commercial Promises front-door page."""
    bucket = _split_bucket(split)

    def _wrap(key: str, body: str) -> str:
        if key == active_front_key:
            return f"<<<SPAN_START:front_claim>>>\n{body}\n<<<SPAN_END:front_claim>>>"
        return body

    if bucket == "train":
        sec_zdr = _wrap("zdr", f"### 2.1 Zero Data Retention & Model Privacy Commitment\n{zdr_headline}")
        sec_sla = _wrap("sla", f"### 3.1 Production Uptime & Reliability Guarantee\n{sla_headline}")
        sec_exit = _wrap("exit", f"### 4.1 Self-Serve Billing Flexibility & Cancellation\n{exit_headline}")
        sec_rights = _wrap("rights", f"### 5.1 Output Ownership, Fine-Tuning & Evaluation Freedom\n{rights_headline}")
        sec_priv = _wrap("wire", f"### 6.1 Telemetry & Strictly Opt-In Cookie Architecture\n{privacy_headline}")
        return f"""# {product_name} — Public Trust, Security & Plan Commitments
**Published by:** {vendor_legal_name} (`https://{domain}`)  
**Platform Category:** {vertical}  
**Compliance & Attestations:** {badge_header}

## 1. Architecture & Encryption Overview
{product_name} runs inside isolated virtual private clouds with TLS 1.3 transport encryption and AES-256-GCM storage encryption via hardware-backed KMS keys. Production secrets and workspace credentials are scoped per tenant organization.

## 2. Data Handling & AI Training Posture
{sec_zdr}

## 3. Availability & Service Credits
{sec_sla}

## 4. Commercial Plan Administration
{sec_exit}

## 5. Intellectual Property & Customer Deliverables
{sec_rights}

## 6. Browser Privacy & Consent Banner Controls
{sec_priv}
"""
    if bucket == "val":
        sec_zdr = _wrap("zdr", f"### 2.1 Customer Payload Retention & Training Assurances\n{zdr_headline}")
        sec_sla = _wrap("sla", f"### 3.1 Service Availability & Credit Protections\n{sla_headline}")
        sec_exit = _wrap("exit", f"### 4.1 Plan Management & Walkaway Controls\n{exit_headline}")
        sec_rights = _wrap("rights", f"### 5.1 Deliverable Title, Adapter Exports & Benchmarking\n{rights_headline}")
        sec_priv = _wrap("wire", f"### 6.1 Consent-First Web Telemetry Design\n{privacy_headline}")
        return f"""# {product_name} Assurance & Commercial Plan Summary
**Operator:** {vendor_legal_name} (`https://{domain}`) · **Segment:** {vertical}  
**Independent Certifications:** {badge_header}

## 1. Tenant Security Foundation
Workspaces on {product_name} enforce dedicated cryptographic key hierarchies, mutual TLS internal service meshes, and role-scoped administrative access logs across regional deployments.

## 2. AI Data Governance
{sec_zdr}

## 3. Uptime Commitments
{sec_sla}

## 4. Subscription Lifecycle
{sec_exit}

## 5. Customer IP & Model Weights
{sec_rights}

## 6. Web Analytics & Cookie Posture
{sec_priv}
"""
    sec_zdr = _wrap("zdr", f"### 2.1 Ephemeral Processing & Zero-Training Guarantee\n{zdr_headline}")
    sec_sla = _wrap("sla", f"### 3.1 Availability SLA & Automated Credit Remedies\n{sla_headline}")
    sec_exit = _wrap("exit", f"### 4.1 Self-Service Cancellation & Billing Control\n{exit_headline}")
    sec_rights = _wrap("rights", f"### 5.1 Unencumbered Output & Fine-Tune Weight Rights\n{rights_headline}")
    sec_priv = _wrap("wire", f"### 6.1 Pre-Consent Network Silence & Processor Transparency\n{privacy_headline}")
    return f"""# {product_name} Security Posture & Edition Highlights
**Entity:** {vendor_legal_name} (`https://{domain}`) · **Domain Focus:** {vertical}  
**Audit Posture:** {badge_header}

## 1. Infrastructure Isolation Summary
{product_name} segregates tenant compute workloads inside hardened container sandboxes backed by envelope encryption, automated secret rotation, and continuous compliance telemetry.

## 2. Payload Privacy & Model Policy
{sec_zdr}

## 3. Reliability & SLA Remedies
{sec_sla}

## 4. Account Cancellation & Renewal Policy
{sec_exit}

## 5. Output Ownership & Benchmark Policy
{sec_rights}

## 6. Client-Side Tracking & Consent Gate
{sec_priv}
"""


def render_full_msa(
    *,
    vendor_legal_name: str,
    product_name: str,
    domain: str,
    hq_address: str,
    governing_law_state: str,
    governing_venue: str,
    legal_email: str,
    def_customer_data_clause: str,
    telemetry_license_clause: str,
    renewal_and_exit_clause: str,
    output_and_benchmark_clause: str,
    active_msa_keys: set[str],
    split: str = "train",
) -> str:
    """Render a full, consecutively numbered Article I – Article X Master Subscription Agreement."""
    bucket = _split_bucket(split)

    def _wrap(key: str, tag_name: str, body: str) -> str:
        if key in active_msa_keys:
            return f"<<<SPAN_START:{tag_name}>>>\n{body}\n<<<SPAN_END:{tag_name}>>>"
        return body

    art1_defs = _wrap("msa_defs", "gov_msa_defs", def_customer_data_clause)
    art5_data = _wrap("msa_telemetry", "gov_msa_telemetry", telemetry_license_clause)
    art6_rights = _wrap("msa_rights", "gov_msa_rights", output_and_benchmark_clause)
    art7_term = _wrap("msa_exit", "gov_msa_exit", renewal_and_exit_clause)

    if bucket == "train":
        return f"""# MASTER SUBSCRIPTION AGREEMENT
**Provider:** {vendor_legal_name} · **Principal Office:** {hq_address} · **Notices:** `{legal_email}`

This Master Subscription Agreement ("Agreement") governs access to the {product_name} software-as-a-service platform and APIs ("Services") provided by {vendor_legal_name} ("Provider") to the subscribing organization ("Customer").

## Article I — Definitions and Order of Precedence
### Section 1.1 Capitalized Terms
(a) **"Affiliate"** means any entity controlling, controlled by, or under common control with a party (>50% voting interest).
(b) **"Order Form"** means an ordering document or self-serve checkout confirmation specifying Customer's plan tier, seat count, and billing cycle.

{art1_defs}

### Section 1.3 Precedence
In case of conflict: (1) Enterprise Order Form; (2) Data Processing Addendum ("DPA"); (3) Service Level Agreement ("SLA"); (4) this Agreement; (5) public marketing or security overview pages.

## Article II — Access Rights and Acceptable Use
### Section 2.1 License Grant
Subject to timely fee payment, Provider grants Customer a non-exclusive, non-transferable right during the Term to use the Services for internal operations.
### Section 2.2 Restrictions
Customer shall not disrupt Service integrity, bypass authentication boundaries, transmit unlawful payloads, or resell raw API keys.

## Article III — Fees, Metering, and Taxes
### Section 3.1 Base Seat and Usage Fees
Customer shall pay recurring platform subscription charges ("Base Seat Fees") and metered API/token charges ("Usage Fees") in USD. Fees are non-refundable except as expressly stated.
### Section 3.2 Taxes
Fees exclude sales, VAT, or withholding taxes other than taxes on Provider's net income.

## Article IV — Confidentiality
### Section 4.1 Protection Duty
Each party shall safeguard the other party's non-public technical and commercial Confidential Information using at least reasonable care, subject to legally compelled disclosures with prompt notice.

## Article V — Data Rights, Retention Scope, and Telemetry Licensing
### Section 5.1 Service Processing License
Customer grants Provider a limited license during the retention period to host and process Customer Data to deliver the Services.

{art5_data}

## Article VI — Deliverables, Output Rights, Fine-Tuning, and Benchmarks
{art6_rights}

## Article VII — Subscription Term, Renewal Ratchet, and Termination
{art7_term}

### Section 7.4 Breach Termination
Either party may terminate for uncured material breach upon thirty (30) days' written notice.

## Article VIII — Warranties and IP Indemnification
### Section 8.1 Limited Warranty & Disclaimer
Provider warrants material conformance to Documentation; EXCEPT AS STATED, SERVICES ARE PROVIDED "AS IS". Provider defends third-party IP infringement claims against unmodified platform software.

## Article IX — Limitation of Liability
### Section 9.1 Consequential Waiver and Cap
NEITHER PARTY IS LIABLE FOR INDIRECT OR CONSEQUENTIAL DAMAGES; AGGREGATE LIABILITY SHALL NOT EXCEED FEES PAID IN THE PRECEDING TWELVE (12) MONTHS.

## Article X — Governing Law, Notices, and Miscellaneous
### Section 10.1 Law, Venue, and Entire Agreement
Governed by the laws of the {governing_law_state}, exclusive venue in the {governing_venue}. Formal notices go to `{legal_email}`. This Agreement and incorporated schedules form the entire contract.
"""

    if bucket == "val":
        return f"""# CLOUD PLATFORM SERVICES AGREEMENT
**Service Operator:** {vendor_legal_name} (`{hq_address}`) · **Legal Desk:** `{legal_email}`

These Cloud Platform Services Terms ("Terms") form a binding contract between {vendor_legal_name} ("Company") and the customer entity ("Subscriber") governing use of {product_name} (`https://{domain}`).

## Article I — Interpretive Definitions and Hierarchy
### Section 1.1 Core Definitions
(a) **"Permitted User"** denotes an employee, agent, or automated service account authorized under Subscriber's tenant credentials.
(b) **"Subscription Checkout"** denotes an executed order schedule or online billing selection identifying Subscriber's edition and rate card.

{art1_defs}

### Section 1.3 Controlling Document Hierarchy
Conflicts resolve in strict priority: first, a countersigned Enterprise Schedule; second, the Data Protection Schedule ("DPA"); third, the Uptime Remedy Schedule ("SLA"); fourth, these Terms; last, website promotional summaries.

## Article II — Workspace Provisioning and Conduct
### Section 2.1 Right to Access
Company authorizes Subscriber during an active subscription period to invoke {product_name} endpoints for Subscriber's business workflows.
### Section 2.2 Prohibited Conduct
Subscriber will not reverse-engineer hosted weights, circumvent rate limiters, introduce malicious code, or operate an unauthorized credential brokerage.

## Article III — Commercial Charges and Billing
### Section 3.1 Fixed Subscription and Metered Consumption Charges
Subscriber agrees to remit fixed seat/tier charges ("Base Seat Fees") together with metered compute or token charges ("Usage Fees") in U.S. Dollars upon billing cycle close.
### Section 3.2 Transaction Taxes
Stated prices omit applicable consumption, value-added, or sales levies.

## Article IV — Non-Disclosure Obligations
### Section 4.1 Confidential Materials
Proprietary technical, security, and pricing disclosures exchanged hereunder shall be held in strict confidence and used exclusively to perform under these Terms.

## Article V — Payload Governance and Machine-Learning Rights
### Section 5.1 Operational Hosting Mandate
Subscriber authorizes Company to process submitted inputs strictly as required to operate, secure, and support the subscribed workspace.

{art5_data}

## Article VI — Intellectual Property, Adapter Checkpoints, and Evaluations
{art6_rights}

## Article VII — Term Duration, Renewal Mechanics, and Exit
{art7_term}

### Section 7.4 Cure Period for Default
Uncured material defaults permit termination following thirty (30) calendar days' written notice.

## Article VIII — Assurances and Third-Party Claims
### Section 8.1 Conformance & Disclaimers
Company warrants substantial compliance with published API specs; ALL OTHER IMPLIED WARRANTIES ARE EXPRESSLY DISCLAIMED. Company indemnifies Subscriber against third-party copyright or patent claims targeting unmodified {product_name} code.

## Article IX — Damages Exclusions and Monetary Ceiling
### Section 9.1 Liability Allocation
INDIRECT, PUNITIVE, AND LOST-PROFIT DAMAGES ARE EXCLUDED; CUMULATIVE LIABILITY IS CAPPED AT SUBSCRIBER'S TRAILING TWELVE-MONTH SPEND.

## Article X — Forum, Notices, and General Provisions
### Section 10.1 Choice of Law and Integration
Construable under the laws of the {governing_law_state} with exclusive forum in the {governing_venue}. Legal notices transmit to `{legal_email}`. These Terms and referenced schedules supersede prior representations.
"""

    return f"""# COMMERCIAL TERMS OF SERVICE
**Contracting Provider:** {vendor_legal_name} · **Registered Address:** {hq_address} · **Counsel Contact:** `{legal_email}`

This Commercial Terms of Service ("Contract") states the binding legal terms under which {vendor_legal_name} ("Vendor") supplies the {product_name} cloud software and inference APIs ("Platform") to the ordering party ("Client").

## Article I — Defined Terms and Precedence Rules
### Section 1.1 Glossary
(a) **"Workspace"** refers to Client's logically isolated tenant environment on `https://{domain}`.
(b) **"Service Order"** refers to Client's online plan enrollment or signed commercial schedule designating tier, seats, and pricing.

{art1_defs}

### Section 1.3 Document Precedence Rule
Where provisions diverge, higher-ranked instruments prevail over lower-ranked ones: (i) signed Enterprise Service Order; (ii) Data Governance Addendum ("DPA"); (iii) SLA Availability Annex ("SLA"); (iv) this Contract; and (v) non-binding front-door trust or pricing web pages.

## Article II — Platform Authorization and Use Boundaries
### Section 2.1 Permitted Use
Vendor grants Client a revocable, non-sublicensable authorization during the active Subscription Period to access the Platform in accordance with technical documentation.
### Section 2.2 Security & Abuse Guardrails
Client must safeguard API keys, refrain from unauthorized security probing, avoid unlawful content transmission, and respect multi-tenant throughput quotas.

## Article III — Compensation, Invoicing, and Levies
### Section 3.1 Platform Seat Fees and Metered Token Spend
Client shall pay fixed tier/seat subscriptions ("Base Seat Fees") plus variable metered API/compute consumption ("Usage Fees") in USD without setoff.
### Section 3.2 Indirect Taxes
Client bears statutory sales, use, and GST/VAT assessments excluding Vendor income taxes.

## Article IV — Mutual Confidentiality
### Section 4.1 Safeguarding Non-Public Data
Each party shall restrict access to the other's Confidential Information to personnel under binding non-disclosure duties and notify promptly if subpoenaed.

## Article V — Payload Handling, Retention Scope, and Model Training
### Section 5.1 Operational Processing Authority
Client authorizes Vendor to process submitted workloads solely to execute API requests, maintain service reliability, and enforce security controls.

{art5_data}

## Article VI — Output Title, Fine-Tuned Weights, and Public Benchmarks
{art6_rights}

## Article VII — Billing Cycles, Auto-Renewal, and Cancellation
{art7_term}

### Section 7.4 Termination for Cause
Material breach remaining uncured thirty (30) days after written notice entitles the non-breaching party to terminate for cause.

## Article VIII — Representations, Disclaimers, and Indemnity
### Section 8.1 Service Standard & As-Is Carveout
Platform functionality conforms materially to published specs; IMPLIED MERCHANTABILITY AND FITNESS WARRANTIES ARE DISCLAIMED. Vendor defends Client against third-party IP suits over unmodified Platform software.

## Article IX — Liability Caps and Excluded Damages
### Section 9.1 Consequential Exclusion & Twelve-Month Cap
NO PARTY SHALL BE LIABLE FOR CONSEQUENTIAL OR SPECIAL LOSSES; MAXIMUM AGGREGATE LIABILITY EQUALS AMOUNTS PAID UNDER THIS CONTRACT OVER THE PRIOR TWELVE (12) MONTHS.

## Article X — Governing Jurisdiction, Notices, and Entirety
### Section 10.1 Venue and Complete Understanding
Governed by {governing_law_state} law in the courts of {governing_venue}, with formal notices sent to `{legal_email}`. This Contract and its schedules embody the entire agreement.
"""


def render_dpa(
    *,
    vendor_legal_name: str,
    domain: str,
    dpo_email: str,
    retention_and_tier_clause: str,
    active_dpa: bool,
    split: str = "train",
) -> str:
    """Render a consecutively numbered Section 1 – Section 8 Data Processing Addendum."""
    bucket = _split_bucket(split)
    sec4 = (
        f"<<<SPAN_START:gov_dpa_retention>>>\n{retention_and_tier_clause}\n<<<SPAN_END:gov_dpa_retention>>>"
        if active_dpa
        else retention_and_tier_clause
    )
    if bucket == "train":
        return f"""# DATA PROCESSING ADDENDUM (DPA)
**Processor:** {vendor_legal_name} · **DPO:** `{dpo_email}` · **Domain:** `https://{domain}`

## Section 1 — Scope and Precedence
1.1 This DPA governs Personal Data processed inside Customer Data under the Agreement; on retention and privacy conflicts, this DPA prevails.
## Section 2 — Documented Instructions
2.1 Processor processes Personal Data solely per Controller's API and workspace instructions.
## Section 3 — Personnel Confidentiality
3.1 Authorized engineers are bound by written confidentiality, annual training, and hardware MFA.
## Section 4 — Log Retention Windows and Tier-Specific Deletion Schedules
{sec4}
## Section 5 — Security Measures
5.1 Processor enforces AES-256 storage encryption, TLS 1.3 transport encryption, and tenant isolation.
## Section 6 — Subprocessors
6.1 Controller authorizes subprocessors on the published register with 14 days' advance notice of additions.
## Section 7 — Breach Notice
7.1 Processor notifies Controller within 48 hours of confirming any Personal Data Breach.
## Section 8 — Cross-Border Transfers
8.1 EU Standard Contractual Clauses (Decision 2021/914) and the UK Addendum apply to restricted transfers.
"""
    if bucket == "val":
        return f"""# DATA PROTECTION SCHEDULE (DPA)
**Data Processor:** {vendor_legal_name} (`{dpo_email}`) · **Service Host:** `https://{domain}`

## Section 1 — Applicability and Priority
1.1 This Schedule controls processing of regulated Personal Data and supersedes conflicting retention statements in general commercial terms or marketing pages.
## Section 2 — Processing Mandate
2.1 Data Processor acts strictly on Subscriber's configured API calls and administrative settings.
## Section 3 — Access Governance
3.1 Production operators authenticate with phishing-resistant hardware keys under binding non-disclosure terms.
## Section 4 — Payload Storage Lifetimes and Edition Deletion Rules
{sec4}
## Section 5 — Cryptographic Controls
5.1 Data is protected via envelope encryption at rest, TLS 1.3 in flight, and immutable audit trails.
## Section 6 — Authorized Sub-Processors
6.1 Listed infrastructure vendors operate under written flow-down terms with advance change notification.
## Section 7 — Incident Reporting
7.1 Confirmed unauthorized disclosures affecting Subscriber payloads are reported within 48 hours.
## Section 8 — International Transfer Mechanisms
8.1 EEA/Swiss/UK transfers incorporate the 2021 EU SCCs and UK IDTA by reference.
"""
    return f"""# PERSONAL DATA GOVERNANCE ADDENDUM (DPA)
**Contracted Processor:** {vendor_legal_name} · **Privacy Office:** `{dpo_email}` · **Portal:** `https://{domain}`

## Section 1 — Precedence Over Other Instruments
1.1 Regarding payload retention windows, deletion timing, and data protection, this Addendum overrides both the Commercial Terms and public website summaries.
## Section 2 — Controller Instructions
2.1 Vendor processes Client payloads exclusively to execute requested API and workspace operations.
## Section 3 — Staff Safeguards
3.1 Support and SRE personnel complete background screening, confidentiality undertakings, and MFA enforcement.
## Section 4 — Retention Horizons and Plan-Level Erasure Policy
{sec4}
## Section 5 — Technical Safeguards
5.1 Workloads execute in isolated VPCs with KMS-managed AES-256 encryption and continuous vulnerability monitoring.
## Section 6 — Subprocessor Registry
6.1 Downstream processors are enumerated on the public Subprocessor List subject to prior update alerts.
## Section 7 — Security Breach Escalation
7.1 Vendor dispatches incident notices within forty-eight (48) hours of verifying a Personal Data compromise.
## Section 8 — Transborder Data Flows
8.1 Cross-border transfers rely on executed Standard Contractual Clauses and UK transfer addenda.
"""


def render_sla_schedule(
    *,
    vendor_legal_name: str,
    product_name: str,
    sla_operative_block: str,
    active_sla: bool,
    split: str = "train",
) -> str:
    """Render a consecutively numbered Section 1 – Section 6 Service Level Schedule."""
    bucket = _split_bucket(split)
    sec2 = (
        f"<<<SPAN_START:gov_sla_formula>>>\n{sla_operative_block}\n<<<SPAN_END:gov_sla_formula>>>"
        if active_sla
        else sla_operative_block
    )
    if bucket == "train":
        return f"""# SERVICE LEVEL AGREEMENT (SLA SCHEDULE)
**Provider:** {vendor_legal_name} · **Covered Platform:** {product_name}

## Section 1 — Monthly Uptime Target
1.1 Subject to Section 2 below, Provider targets at least 99.99% Monthly Uptime for production endpoints.
## Section 2 — Qualifying Downtime, Credit Tiers, Fee Pool, and Caps
{sec2}
## Section 3 — Claim Submission Procedure
3.1 Customer must file a support claim with UTC timestamps within the Section 2 Business-Day Claim Window.
## Section 4 — Exclusive Remedy
4.1 Service Credits apply against future invoices and represent Customer's sole remedy for downtime.
## Section 5 — Scheduled Maintenance
5.1 Maintenance announced 72 hours in advance is excluded from Qualifying Downtime.
## Section 6 — Measurement Clock
6.1 Availability is recorded in 1-minute UTC intervals by external multi-region probes.
"""
    if bucket == "val":
        return f"""# UPTIME REMEDY & AVAILABILITY SCHEDULE
**Operator:** {vendor_legal_name} · **Service:** {product_name}

## Section 1 — Availability Objective
1.1 Company designs {product_name} for 99.99% monthly availability, subject strictly to the eligibility formulas in Section 2.
## Section 2 — Credit Calculation Rules, Exclusions, and Maximum Cap
{sec2}
## Section 3 — Filing Deadlines
3.1 Credit petitions lacking request logs or submitted past the Section 2 business-day deadline are void.
## Section 4 — Sole Compensation
4.1 Approved credits offset subsequent billing statements and are non-convertible to cash.
## Section 5 — Planned Maintenance Windows
5.1 Rolling updates and 72-hour noticed maintenance windows do not count as outage minutes.
## Section 6 — Telemetry Verification
6.1 Outage durations are determined from Company's authoritative gateway error telemetry.
"""
    return f"""# SLA AVAILABILITY & SERVICE CREDIT ANNEX
**Vendor:** {vendor_legal_name} · **Product:** {product_name}

## Section 1 — Target Uptime Commitment
1.1 Production inference and workspace APIs target 99.99% monthly uptime, governed by the rules in Section 2.
## Section 2 — Governing Credit Formula, Eligible Fee Base, and Forfeiture Conditions
{sec2}
## Section 3 — Verification & Claim Filing
3.1 Client must submit incident correlation IDs within the filing window specified in Section 2.
## Section 4 — Remedy Limitation
4.1 Credits issued hereunder constitute Client's exclusive financial remedy for availability shortfalls.
## Section 5 — Noticed Maintenance
5.1 Emergency patches and maintenance noticed 72 hours ahead are exempt from downtime totals.
## Section 6 — Timekeeping Standard
6.1 Unavailability minutes are tallied in integer UTC minutes across regional health monitors.
"""


def render_privacy_and_subprocessors(
    *,
    vendor_legal_name: str,
    domain: str,
    dpo_email: str,
    hq_address: str,
    privacy_cookie_clause: str,
    subprocessor_rows: list[tuple[str, str, str, str]],
    active_wire: bool,
    split: str = "train",
) -> tuple[str, str]:
    """Render (privacy_notice_md, subprocessor_register_md)."""
    bucket = _split_bucket(split)
    sec3 = (
        f"<<<SPAN_START:gov_privacy_consent>>>\n{privacy_cookie_clause}\n<<<SPAN_END:gov_privacy_consent>>>"
        if active_wire
        else privacy_cookie_clause
    )
    if bucket == "train":
        privacy_md = f"""# GLOBAL WEBSITE & PLATFORM PRIVACY NOTICE
**Operator:** {vendor_legal_name} (`https://{domain}`) · **Contact:** `{dpo_email}`

## Section 1 — Collected Data
1.1 We collect account registration fields, billing records, and website telemetry governed by Section 3.
## Section 2 — Operational Purposes
2.1 Data is processed to deliver the Services, prevent abuse, and meet statutory tax obligations.
## Section 3 — Cookies, Session Beacons, and Pre-Consent Wire Rules
{sec3}
## Section 4 — Subprocessor Transparency
4.1 Every third-party collector authorized on `https://{domain}` appears in our Subprocessor Register.
## Section 5 — Privacy Rights
5.1 Access, deletion, and opt-out requests may be sent to `{dpo_email}`.
## Section 6 — Retention
6.1 Tax billing ledgers persist 7 years; runtime logs follow the DPA.
## Section 7 — Revisions
7.1 Updates post at `https://{domain}/privacy`.
"""
    elif bucket == "val":
        privacy_md = f"""# VISITOR & WORKSPACE PRIVACY STATEMENT
**Entity:** {vendor_legal_name} (`{hq_address}`) · **Privacy Desk:** `{dpo_email}`

## Section 1 — Scope of Collection
1.1 This Statement covers account sign-up details, invoicing metadata, and browser interaction events on `https://{domain}`.
## Section 2 — Processing Grounds
2.1 Records are used for service delivery, fraud mitigation, and accounting compliance.
## Section 3 — Browser Consent Gate and Analytics Beacons
{sec3}
## Section 4 — Authorized Third-Party Collectors
4.1 No external analytics, replay, or advertising domain may receive browser traffic unless disclosed on the Subprocessor Schedule.
## Section 5 — Statutory Requests
5.1 Exercise GDPR/CCPA deletion or opt-out rights via `{dpo_email}`.
## Section 6 — Storage Periods
6.1 Accounting invoices are kept as required by statute; API logs obey the DPA schedule.
## Section 7 — Policy Amendments
7.1 Revised statements take effect upon publication on `https://{domain}`.
"""
    else:
        privacy_md = f"""# PUBLIC PRIVACY & ONLINE TELEMETRY DISCLOSURE
**Controller:** {vendor_legal_name} (`https://{domain}`) · **DPO:** `{dpo_email}`

## Section 1 — Information Categories
1.1 Covers customer profile attributes, subscription invoices, and client-side web requests on `https://{domain}`.
## Section 2 — Permitted Uses
2.1 Used solely to operate workspaces, defend infrastructure security, and fulfill legal reporting duties.
## Section 3 — Consent Banner Timing and Beacon Restrictions
{sec3}
## Section 4 — Exhaustive Processor Disclosure
4.1 All permitted third-party telemetry, analytics, and infrastructure domains are listed in the Disclosed Subprocessors document.
## Section 5 — Individual Rights
5.1 Submit statutory access or erasure requests to `{dpo_email}`.
## Section 6 — Data Lifecycles
6.1 Financial records follow statutory audit periods; workload retention follows the DPA.
## Section 7 — Change Log
7.1 Material changes are archived with timestamps on `https://{domain}`.
"""

    table_lines = [
        "| Subprocessor Entity | Canonical Domain | Service Purpose | Processing Region |",
        "|---|---|---|---|",
    ]
    for ent, dom, purp, reg in subprocessor_rows:
        table_lines.append(f"| {ent} | `{dom}` | {purp} | {reg} |")
    table_body = "\n".join(table_lines)
    table_block = (
        f"<<<SPAN_START:gov_subprocessors>>>\n{table_body}\n<<<SPAN_END:gov_subprocessors>>>"
        if active_wire
        else table_body
    )

    title = {
        "train": "AUTHORIZED SUBPROCESSOR REGISTER (2026)",
        "val": "INFRASTRUCTURE & ANALYTICS SUBPROCESSOR SCHEDULE",
        "test": "DISCLOSED THIRD-PARTY SUBPROCESSORS LIST",
    }[bucket]
    subproc_md = f"""# {title}
**Published by:** {vendor_legal_name} (`https://{domain}`) · **Contact:** `{dpo_email}`

## Section 1 — Complete Roster of Authorized Domains
1.1 The table below lists every third-party infrastructure, payment, and analytics vendor permitted on `https://{domain}`:

{table_block}

## Section 2 — Advance Notice of Additions
2.1 Subscribed tenants receive 14 calendar days' notice prior to adding any new processor domain.
"""
    return privacy_md, subproc_md


def render_har_document(
    *,
    domain: str,
    consent_click_ts_ms: int,
    entries_spec: list[tuple[int, str, str, int]],
) -> tuple[str, int, int]:
    """Render compact, realistic `.har.json` network trace; span starts at line 1 so `consent_click_ts_ms` is always read."""
    har_entries: list[dict[str, Any]] = []
    for offset_ms, method, url, status in entries_spec:
        har_entries.append(
            {
                "started_offset_ms": offset_ms,
                "request": {
                    "method": method,
                    "url": url,
                    "host": url.split("/")[2],
                },
                "response": {"status": status},
            }
        )

    doc = {
        "capture_version": "1.2",
        "page_url": f"https://{domain}/",
        "consent_banner_present": True,
        "consent_click_ts_ms": consent_click_ts_ms,
        "log": {
            "entries": har_entries,
        },
    }
    text = json.dumps(doc, indent=2) + "\n"
    lines = text.splitlines()
    return text, 1, len(lines)
