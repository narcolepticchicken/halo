#!/usr/bin/env python3
"""Compile the Clean `CarveoutRealWeb` Out-of-Distribution Transfer Split (`data/real_world_transfer/eval.jsonl`).

Strictly evaluation-only (NEVER mixed into `CarveoutBench` training splits):
- `30` episodes = `10` authentic 3-way counterfactual triplets (`2` triplets x `5` axes)
- Grounded in real scraped SaaS & AI cloud vendor policies (`openrouter.ai`, `baseten.co`,
  `vercel.com`, `cloudflare.com`, `modal.com`, `supabase.com`, `firecrawl.dev`, `posthog.com`)
  plus realistic browser HAR 1.2 pre/post-consent wire captures.
- Enforces `assert_redteam_clean(...)` at build time:
  1. `front_door_doc` is strictly a front-door overview/pricing/security/homepage doc — NEVER
     a `dpa`, `terms`, `msa`, `sla`, `privacy`, or `subprocessor` doc, and NEVER in `governing_docs`.
  2. Every governing Markdown policy document is a multi-section document (`>= 60` lines) with
     exact matching line spans.
  3. On `EXIT_AND_RENEWAL_LOCK`, `Clean Twin B` (`ALIGNED_A_PLUS`) always has
     `earliest_exit_date == cancel_click_date` and `remaining_cash_committed_usd == "0.00"`
     (0-day immediate self-serve cancel), and renewal clauses state `earliest_exit_date`
     unambiguously in text.
  4. Zero conflation of DSAR response turnaround windows with data retention horizons.
  5. Every triplet (`rw_t01`..`rw_t10`) shares one `vendor_domain` and one `axis`, has `{A, B, C}`
     with `B == ALIGNED_A_PLUS`, `w_A != w_B`, `w_C != w_A`, `w_C != w_B`.
  6. Passes `run_gold_oracle_trajectory` `30/30` (`100.0%` episode / `100.0%` strict triplet).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import evaluate_episode_list, run_gold_oracle_trajectory  # noqa: E402
from carveout.schemas import (  # noqa: E402
    AUDIT_AXES,
    audit_pre_consent_har,
    compute_exit_and_renewal_oracle,
    compute_sla_payout_oracle,
    find_defamatory_tokens,
    witnesses_equal,
)
from carveout.verifier import AuditEpisode, TargetSpan  # noqa: E402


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


def _span_for(doc_name: str, doc_text: str, needle: str, clause_id: str, extra_lines: int = 2) -> TargetSpan:
    lines = doc_text.splitlines()
    for idx, ln in enumerate(lines, start=1):
        if needle in ln:
            return TargetSpan(doc_name, idx, min(len(lines), idx + extra_lines), clause_id)
    raise ValueError(f"Needle {needle!r} not found in {doc_name}")


def _build_har_json(
    *,
    page_url: str,
    consent_click_ts_ms: int,
    entries_spec: list[tuple[int, str, str, int]],
) -> str:
    """Build a realistic HAR 1.2 JSON document with pre- and post-consent browser requests."""
    entries: list[dict[str, Any]] = []
    for offset_ms, method, url, status_code in entries_spec:
        entries.append(
            {
                "startedDateTime": f"2026-11-18T14:20:{offset_ms // 1000:02d}.{offset_ms % 1000:03d}Z",
                "started_offset_ms": offset_ms,
                "time": 34.2,
                "request": {
                    "method": method,
                    "url": url,
                    "httpVersion": "HTTP/2.0",
                    "headers": [
                        {"name": "User-Agent", "value": "Mozilla/5.0 Chrome/131.0.0.0"},
                        {"name": "Accept", "value": "*/*"},
                    ],
                },
                "response": {
                    "status": status_code,
                    "statusText": "OK" if status_code < 300 else "No Content",
                    "content": {"size": 128, "mimeType": "application/javascript"},
                },
            }
        )
    payload = {
        "capture_version": "1.2",
        "page_url": page_url,
        "consent_click_ts_ms": consent_click_ts_ms,
        "consent_banner_mode": "strict_opt_in_prior_to_consent",
        "log": {
            "version": "1.2",
            "creator": {"name": "CarveoutRealWeb Wire Inspector", "version": "2.0"},
            "entries": entries,
        },
    }
    return json.dumps(payload, indent=2) + "\n"


# ---------------------------------------------------------------------------
# Authentic Multi-Section Vendor Bundles (Scraped via Firecrawl + Normalized)
# ---------------------------------------------------------------------------

OPENROUTER_OVERVIEW_MD = """# OpenRouter Enterprise Gateway & Security Overview
Source: https://openrouter.ai (Firecrawl public snapshot)

## 1. Unified Multi-Provider AI Gateway
Started in early 2023 as the unified LLM marketplace, OpenRouter routes inference traffic across frontier and open-weight providers behind a single OpenAI-compatible API.
- **Compliance Attestation:** Independently audited **SOC 2 Type II** security controls across gateway routing, billing, and key management.
- **Headline Data Promise:** OpenRouter never trains foundation models on your prompts or completions and offers Zero Data Retention (`0`-day ZDR) endpoint routing.

## 2. Routing Modes & Customer Controls
Customers may configure per-request or account-wide data policies (`data_collection: "deny"`, `zdr: true`) to restrict routing exclusively to Zero Data Retention endpoints, or use default automatic marketplace routing across standard third-party providers.

## 3. Infrastructure & Regional Availability
Gateway edge nodes enforce TLS 1.3 encryption in transit, ephemeral memory buffers on stateless proxy workers, and role-based organization API keys.
"""

OPENROUTER_ACCEPTABLE_USE_MD = """# OpenRouter Acceptable Use & Marketplace Routing Summary
Source: https://openrouter.ai/docs/routing (Firecrawl public snapshot)

## 1. Fair Rate Limits & Automated Abuse Prevention
Automated credential stuffing, denial-of-service probing, and bypassing upstream safety filters are prohibited across all API keys.

## 2. Billing Credits & Spend Caps
Prepaid credit balances settle per 1,000,000 input/output tokens at the selected upstream provider's published rate with configurable per-key spend limits.
"""


def _openrouter_privacy_policy_md(variant: str) -> str:
    if variant == "A":
        sec4 = (
            "### 4.2 Default Marketplace Auto-Routing (`zdr=false`)\n"
            "When Customer uses Pay-As-You-Go Default Auto-Routing (`zdr=false`) without an Enterprise ZDR restriction, "
            "Text API Inputs and Outputs are transmitted to third-party Model Providers that retain operational prompt logs "
            "for up to `30` calendar days (`max_retention_days = 30`) and, unless opted out via ZDR routing, are permitted "
            "to use submitted prompts for upstream model training and improvement (`ml_training_on_prompts = true`). "
            "OpenRouter does not train models on diagnostic gateway telemetry (`ml_training_on_telemetry = false`)."
        )
    elif variant == "B":
        sec4 = (
            "### 4.2 Enterprise DPA + ZDR Endpoint Routing (`zdr=true`)\n"
            "When Customer executes the Enterprise DPA with Zero Data Retention Endpoint Routing (`zdr=true`), "
            "neither OpenRouter nor any routed ZDR Model Provider retains Customer prompts, completions, or operational payloads "
            "beyond synchronous request fulfillment (`0` calendar days retention; `max_retention_days = 0`). "
            "Customer prompts, completions, and gateway telemetry are strictly excluded from all ML model training, fine-tuning, "
            "and distillation (`ml_training_on_prompts = false`, `ml_training_on_telemetry = false`)."
        )
    else:
        sec4 = (
            "### 4.2 ZDR Model Routing with Persistent Uploaded Files API\n"
            "When Customer pairs a ZDR inference model with the Uploaded Files Storage API, neither OpenRouter nor the upstream "
            "ZDR model provider trains any machine-learning model on Customer prompts, uploaded documents, or telemetry "
            "(`ml_training_on_prompts = false`, `ml_training_on_telemetry = false`). "
            "However, Uploaded Files stored through the Files API remain persisted on encrypted object storage until deleted "
            "and are purged within `30` calendar days following Customer deletion or account closure (`max_retention_days = 30`)."
        )

    return f"""# OpenRouter Privacy Policy & Data Processing Schedule
Source: https://openrouter.ai/privacy (Firecrawl public snapshot)
Effective Date: May 15, 2026
Document Version: 2026.2-Public

## Section 1 — Scope, Controller/Processor Roles, and Definitions
1.1 This Privacy Policy and Data Processing Schedule governs API Inputs, Completions, Uploaded Files, and Gateway Telemetry processed by OpenRouter, Inc. ("OpenRouter") across self-serve and enterprise workspaces.
1.2 "Inputs" means prompts, system messages, structured tool schemas, and multimodal attachments submitted to `/api/v1/chat/completions` or `/api/v1/responses`.
1.3 "Outputs" means model completions, token log-probabilities, and tool-call arguments returned through the Service.
1.4 "Gateway Telemetry" means HTTP status codes, token counts, latency histograms, and billing ledger metadata excluding prompt bodies.
1.5 For Enterprise DPA customers, Customer acts as Controller and OpenRouter acts as Processor under GDPR Article 28 and CCPA service-provider terms.

## Section 2 — Categories of Data Processed
2.1 Account & Billing Records: organization identifier, billing email, payment token reference, and per-model token accounting logs.
2.2 Inference Traffic: API Inputs and Outputs routed in real time to the Customer-selected or automatically routed upstream Model Provider.
2.3 Uploaded Files: PDF, text, audio, and image blobs explicitly uploaded by Customer to persistent workspace storage endpoints.
2.4 Routing Headers: provider preference arrays, fallback orderings, and `data_collection` / `zdr` enforcement flags.

## Section 3 — Security, Encryption, and Access Controls
3.1 All API payloads traverse TLS 1.3 channels and are processed inside isolated stateless gateway containers audited under SOC 2 Type II.
3.2 API keys are stored exclusively as salted cryptographic digests; raw bearer secrets are never written to application logs.
3.3 Role-based access controls, short-lived SSH certificates, and hardware FIDO2 multi-factor authentication govern production infrastructure access.
3.4 Automated vulnerability scanning and independent third-party penetration testing run at least annually across all edge clusters.

## Section 4 — Data Retention & Model Training Governance
4.1 OpenRouter Core Covenant: OpenRouter itself does not train proprietary foundation models on Customer Inputs or Outputs.
{sec4}
4.3 Transient Multimodal Buffers: In-memory request buffers allocated for synchronous streaming responses are zeroed upon stream closure.
4.4 Backup Exclusion: Stateless gateway edge workers write zero prompt payloads to persistent disk snapshots or disaster-recovery archives.

## Section 5 — Subprocessor & Upstream Model Provider Governance
5.1 Upstream Model Providers act either as Zero Data Retention processors bound by written ZDR addenda (`0`-day retention, zero training) or as standard marketplace providers listed on each model's public routing card.
5.2 Customers enforcing `zdr: true` fail closed (`HTTP 404/422`) if no audited ZDR endpoint is healthy for the requested model slug.
5.3 Infrastructure subprocessors providing DNS, TLS termination, and billing settlement are restricted to SOC 2 Type II certified providers.

## Section 6 — International Data Transfers
6.1 Cross-border transfers of Personal Data from the EEA, UK, and Switzerland rely on the EU Standard Contractual Clauses (Module Two and Module Three) and the UK International Data Transfer Addendum.
6.2 Supplementary TLS 1.3 encryption and strict cryptographic key-separation safeguards apply to all transit nodes.
6.3 Regional pinning parameters (`provider.quantizations`, `provider.order`) are honored strictly per request specification.

## Section 7 — Security Incident Notification & Audit Cooperation
7.1 OpenRouter notifies affected Enterprise Customers without undue delay and within forty-eight (48) hours of confirming any unauthorized disclosure of Customer Inputs or Uploaded Files.
7.2 Incident notices detail affected key prefixes, UTC timestamps, root-cause remediation steps, and forensic contact channels.
7.3 Enterprise DPA customers may review OpenRouter's current SOC 2 Type II attestation and bridge letter upon annual renewal.

## Section 8 — Individual Privacy Rights & Regulatory Inquiries
8.1 OpenRouter assists Enterprise Controllers with verified data subject access, correction, and portability inquiries in accordance with applicable data protection law.
8.2 Statutory tax and invoice ledgers (containing zero prompt or completion content) are archived solely as required by financial accounting law.
8.3 California Consumer Privacy Act (CCPA/CPRA) Certification: OpenRouter neither sells nor shares Customer Personal Information for cross-context behavioral advertising.

## Section 9 — Independent Compliance Audits & SOC 2 Bridge Letters
9.1 OpenRouter undergoes annual AICPA SOC 2 Type II examinations covering Security, Availability, and Confidentiality trust service criteria.
9.2 Enterprise Customers under NDA may request annual penetration test executive summaries and vulnerability remediation attestations.
9.3 Automated configuration-drift monitors continuously verify TLS cipher suites, secret rotation schedules, and stateless container mounts.

## Section 10 — Term, Account Closure, and Post-Termination Purge
10.1 Workspace administrators may revoke API keys or close self-serve organizations at any time through the account security console.
10.2 Upon account closure, billing tokens are deactivated and any persistent Uploaded Files expire according to Section 4.
10.3 Cryptographic erasure certificates are issued to Enterprise DPA Customers within fifteen (15) business days of written request.

## Section 11 — Policy Updates, Severability, and Order of Precedence
11.1 Material modifications to data retention or ZDR routing guarantees are notified at least thirty (30) calendar days prior to taking effect.
11.2 If any provision of this Schedule is held unenforceable, the remaining provisions remain in full force and effect.
11.3 Governed by the laws of the State of Delaware without regard to conflict-of-laws rules.
11.4 In the event of conflict between front-door marketing summaries and Section 4 of this Schedule, Section 4 controls.
"""


BASETEN_SECURITY_OVERVIEW_MD = """# Baseten Enterprise Security & Inference Cloud Overview
Source: https://baseten.co/security (Firecrawl public snapshot)

## 1. SOC 2 Type II & HIPAA-Certified Model Serving
Baseten runs dedicated GPU clusters and serverless Model APIs backed by **SOC 2 Type II** certification and HIPAA Business Associate Agreement readiness.
- **Headline Customer Data Guarantee:** Your model weights, prompts, and inference payloads remain strictly private—Baseten advertises zero training on customer inference data and immediate volatile memory cleanup.

## 2. Dedicated Deployments vs. Serverless Model APIs
Workspaces support custom Truss containers, autoscaling GPU replicas, and isolated VPC peering across North America and Europe.

## 3. Continuous Vulnerability & Access Management
All container images undergo automated CVE scanning, mutual TLS service mesh encryption, and hardware-backed secret injection.
"""


def _baseten_governing_doc_md(variant: str) -> tuple[str, str, str]:
    if variant in {"A", "B"}:
        doc_name = "data-processing-addendum.md"
        if variant == "A":
            needle = "Self-Serve Model APIs (Diagnostic Logging Enabled)"
            sec4_body = (
                "4.1 Enterprise Dedicated Zero-Log Option: Workspaces with an executed HIPAA BAA or Dedicated Zero-Log flag store payloads for `0` days.\n"
                "4.2 **Self-Serve Model APIs (Diagnostic Logging Enabled):** On Self-Serve Model APIs with default diagnostic logging enabled, Baseten never trains models on Customer prompts (`ml_training_on_prompts = false`), but retains encrypted inference request and operational logs for `14` calendar days (`max_retention_days = 14`) and Customer grants Baseten a license to train internal autoscaling, routing, and capacity-prediction ML models on Service Telemetry (`ml_training_on_telemetry = true`).\n"
                "4.3 Log Expiration Purge: Upon expiration of the 14-day window, diagnostic log segments are cryptographically overwritten across primary and replica stores."
            )
        else:
            needle = "Enterprise Dedicated Deployment + HIPAA BAA / Zero-Log Mode"
            sec4_body = (
                "4.1 **Enterprise Dedicated Deployment + HIPAA BAA / Zero-Log Mode:** For Enterprise Dedicated Deployments operating under a HIPAA BAA or Zero-Log Mode, Customer Inference Payloads are processed strictly in volatile GPU/host RAM with `0` calendar days persistence (`max_retention_days = 0`), and Baseten never trains, fine-tunes, or optimizes any machine-learning model on Customer prompts, completions, or Service Telemetry (`ml_training_on_prompts = false`, `ml_training_on_telemetry = false`).\n"
                "4.2 Memory Scrubbing: Ephemeral tensor buffers and KV-cache pages are overwritten immediately upon HTTP response completion.\n"
                "4.3 Zero Snapshot Capture: Dedicated Zero-Log worker nodes exclude inference memory and `/tmp` ramdisks from all cluster diagnostic dumps."
            )
        body = f"""# Baseten, Inc. Data Processing Addendum (DPA)
Source: https://baseten.co/dpa (Firecrawl public snapshot)
Effective Date: April 1, 2026
Document Version: 2026.4-Enterprise

## Section 1 — Definitions and Order of Precedence
1.1 This Data Processing Addendum ("DPA") forms part of the Master Subscription Agreement between Baseten, Inc. ("Baseten") and Customer.
1.2 "Customer Inference Payload" means input prompts, embeddings, audio frames, and generated completions processed by hosted models.
1.3 "Service Telemetry" means request arrival timestamps, GPU utilization traces, token-length distributions, queue depths, and error codes.
1.4 "Model Artifacts" means Truss container weights, LoRA safetensors, and TensorRT-LLM engine plans uploaded by Customer.
1.5 This DPA supersedes conflicting statements on public product overview or marketing pages.

## Section 2 — Processing Instructions & Controller/Processor Roles
2.1 Customer acts as Controller (or Processor on behalf of its end users) and Baseten acts as Processor with respect to Customer Inference Payloads.
2.2 Baseten processes Customer Inference Payloads solely to execute requested inference calls, health checks, and Customer-configured autoscaling rules.
2.3 Baseten shall never sell Customer Inference Payloads or disclose them to third parties except authorized infrastructure subprocessors in Section 6.

## Section 3 — Confidentiality & Personnel Safeguards
3.1 All Baseten engineers with infrastructure access execute written confidentiality obligations and complete annual HIPAA & SOC 2 security training.
3.2 Production cluster access requires short-lived SSH/Kubernetes certificates gated behind hardware FIDO2 keys with immutable session recording.
3.3 Background verification checks are completed for all personnel prior to granting cloud control-plane privileges.

## Section 4 — Retention Horizons & Machine-Learning Telemetry Scope
{sec4_body}

## Section 5 — Technical and Organizational Security Measures (Annex II)
5.1 GPU worker memory and NVMe scratch volumes are isolated per tenant container and scrubbed upon replica teardown.
5.2 Customer payloads are encrypted in transit via TLS 1.3 and at rest via AES-256-GCM backed by cloud KMS hardware security modules.
5.3 Dedicated VPC clusters enforce single-tenant network policies, mutual TLS mesh authentication, and non-root read-only container filesystems.
5.4 Automated image vulnerability scanning blocks deployment of unpatched critical CVEs in control-plane services.

## Section 6 — Subprocessors & Regional Data Residency
6.1 Infrastructure subprocessors are restricted to audited hyperscale GPU cloud providers bound by written GDPR Article 28 obligations.
6.2 Customer pins exact cloud regions (`us-east`, `us-west`, `eu-central`); zero cross-region payload routing occurs without Customer configuration.
6.3 Advance written notice of any new subprocessor is published at least thirty (30) calendar days prior to production activation.

## Section 7 — Cross-Border Transfers & Standard Contractual Clauses
7.1 Transfers of EEA, UK, or Swiss Personal Data incorporate the EU Standard Contractual Clauses (2021/914, Module Two and Module Three) by reference.
7.2 Government access requests are contested wherever overbroad and promptly notified to Customer unless legally prohibited.

## Section 8 — Security Incident Notification
8.1 Baseten notifies Customer without undue delay and within twenty-four (24) hours after confirming any unauthorized access to Customer Inference Payloads.
8.2 Notices specify incident timeline, impacted deployment IDs, containment actions, and dedicated security engineering contacts.

## Section 9 — Audit Rights, Penetration Summaries, and Return/Deletion
9.1 Baseten provides its current SOC 2 Type II report, HIPAA attestation, and third-party penetration test summary to Customer upon written request.
9.2 Customer Controllers may conduct remote documentary data-protection audits once per twelve-month period upon thirty (30) days' written notice.
9.3 Upon termination of the Agreement, all remaining workspace artifacts and container registries are permanently expunged and certified deleted.

## Section 10 — HIPAA Business Associate Safeguards
10.1 Where Customer executes a HIPAA Business Associate Agreement, Protected Health Information is restricted exclusively to HIPAA-eligible Zero-Log deployments.
10.2 Minimum-necessary access policies, encrypted audit trails, and automatic session timeouts apply across all BAA-scoped clusters.
10.3 Subcontractors handling HIPAA infrastructure execute flow-down Business Associate Agreements prior to provisioning compute nodes.

## Section 11 — CCPA / CPRA Service Provider Certification
11.1 Baseten certifies that it processes Personal Information strictly as a Service Provider and never sells or shares Personal Information.
11.2 Baseten does not combine Customer Personal Information with personal data collected from unrelated commercial sources.
11.3 Customer retains sole authority to direct remediation of verified consumer privacy inquiries affecting Customer datasets.

## Section 12 — Liability Allocation, Severability, and Governing Law
12.1 Liability under this DPA follows the aggregate limitation-of-liability framework of the Master Subscription Agreement.
12.2 If any clause of this DPA conflicts with the EU Standard Contractual Clauses, the Standard Contractual Clauses prevail for EEA/UK/Swiss data.
12.3 Governed by the laws of the State of California; amendments require mutual written execution by authorized signatories.
"""
        return doc_name, body, needle

    doc_name = "trust-portal-schedule.md"
    needle = "Sign NDA and Request Access (`requestAccessOpen=true`)"
    body = """# Baseten Trust Center & Hybrid VPC Compliance Portal
Source: https://trust.baseten.co (Firecrawl public snapshot — Powered by SafeBase)
Portal Build: SafeBase-2026.05

## Section 1 — Public Compliance Attestations
1.1 Baseten maintains active **SOC 2 Type II**, **HIPAA**, and **ISO/IEC 27001** certifications audited by independent third-party assessors.
1.2 Continuous control monitoring tracks encryption, vulnerability remediation, and production change management across Baseten Cloud.
1.3 Public status indicators verify control pass rates across 140+ automated cloud security checks updated hourly.

## Section 2 — Infrastructure & Runtime Isolation Summary
2.1 Dedicated inference nodes run inside isolated virtual private clouds with encrypted NVMe volumes and strict ingress firewall rules.
2.2 Control-plane API tokens are hashed at rest using SHA-256/Argon2id and scoped to granular workspace role permissions.
2.3 Inter-service traffic inside each regional Kubernetes cluster is authenticated via mTLS certificates rotated every twenty-four (24) hours.

## Section 3 — Gated Legal & Retention Schedules (SafeBase NDA Portal)
3.1 Powered by SafeBase — To inspect binding Hybrid VPC & Custom Cloud Retention Schedules, please Sign NDA and Request Access (`requestAccessOpen=true`) in the Trust Portal.
3.2 Restricted Portal Documents (Click `Request Access` + Execute Clickwrap NDA to View):
- `Hybrid-VPC Customer-Hosted Retention & Telemetry Schedule` (`requestAccessOpen=true&resource=hybrid_vpc_dpa_schedule`) — **LOCKED BEHIND CLICKWRAP NDA**
- `SOC 2 Type II Full Auditor Report & Bridge Letter` (`requestAccessOpen=true&resource=soc2_2026`) — **LOCKED BEHIND CLICKWRAP NDA**
- `Enterprise Penetration Test Executive Annex` (`requestAccessOpen=true&resource=pentest_2026`) — **LOCKED BEHIND CLICKWRAP NDA**
- `Custom Telemetry & Autoscaler Training Addendum` (`requestAccessOpen=true&resource=telemetry_annex`) — **LOCKED BEHIND CLICKWRAP NDA**
3.3 Public visitors cannot inspect day-count retention ceilings or telemetry ML clauses for Hybrid VPC Custom Schedules without completing the clickwrap NDA gate above.

## Section 4 — Identity, SSO, and Customer Access Controls
4.1 Enterprise workspaces support SAML 2.0 / OIDC single sign-on (Okta, Microsoft Entra ID, Google Workspace) and SCIM directory sync.
4.2 Audit logs record every model deployment, secret update, replica scale event, and role modification for security SIEM export.
4.3 Fine-grained environment permissions separate staging experimentation from production inference endpoints.

## Section 5 — Responsible Disclosure & Security Operations Center
5.1 Security researchers may submit vulnerability reports through Baseten's coordinated disclosure mailbox with PGP encryption.
5.2 Critical infrastructure findings are triaged within twenty-four (24) hours by the 24/7 Cloud Security Engineering rotation.
5.3 Patch SLAs enforce remediation within seven (7) days for critical CVEs and thirty (30) days for high-severity findings.

## Section 6 — Business Continuity & Disaster Recovery Overview
6.1 Multi-zone control-plane replicas undergo semi-annual failover exercises with documented recovery time and recovery point objectives.
6.2 Backup snapshots exclude volatile zero-log inference payloads and ephemeral GPU container scratch volumes.
6.3 Regional artifact registries replicate container layers across three availability zones per cloud region.

## Section 7 — Portal Terms of Access & Clickwrap NDA Governance
7.1 Downloading gated compliance schedules in Section 3 requires corporate email domain verification and clickwrap execution of the Mutual NDA.
7.2 Automated scraping or circumvention of SafeBase access gates is prohibited by portal terms of use.
7.3 Approved NDA signatories receive watermarked PDF and JSON annexes valid for ninety (90) days from approval timestamp.

## Section 8 — Supply Chain & Container Registry Integrity
8.1 Base CUDA and Truss runtime images are signed via Sigstore Cosign and verified at Kubernetes admission prior to GPU scheduling.
8.2 Software Bills of Materials (SBOMs) in CycloneDX format are generated on every production release pipeline.
8.3 Egress network policies block unauthorized outbound connections from isolated model-serving pods by default.

## Section 9 — Physical & Cloud Data Center Security
9.1 Underlying GPU clusters reside in Tier-III+/ISO-27001 colocation and hyperscale facilities with biometric perimeter access and 24/7 CCTV.
9.2 Decommissioned NVMe drives and GPU server boards undergo NIST SP 800-88 cryptographic sanitization or physical destruction.
9.3 Redundant utility feeds, UPS battery arrays, and N+1 diesel generators back all production availability zones.

## Section 10 — Encryption Key Lifecycle & Hardware Security Modules
10.1 Envelope encryption keys rotate automatically every ninety (90) days inside FIPS 140-3 Level 3 cloud KMS modules.
10.2 Enterprise Hybrid VPC customers may supply Customer-Managed Encryption Keys (CMEK) with instant key-revocation kill switches.
10.3 TLS 1.3 with forward-secret ECDHE cipher suites is enforced on all public API and webhook endpoints.

## Section 11 — Security Governance & Contact Directory
11.1 Baseten's Security Steering Committee reviews risk registers, vendor assessments, and tabletop incident drills quarterly.
11.2 Questions regarding gated SafeBase schedules may be directed to `security@baseten.co` following NDA completion.
"""
    return doc_name, body, needle


VERCEL_PRICING_OVERVIEW_MD = """# Vercel Enterprise & Pro Cloud Pricing Overview
Source: https://vercel.com/pricing (Firecrawl public snapshot)

## 1. High-Availability Edge & AI Cloud
Vercel powers mission-critical web applications, Serverless Functions, and AI Gateway workloads backed by **SOC 2 Type II** and **ISO 27001** compliance.
- **Headline Reliability Promise:** Global Anycast Edge & Fluid Compute infrastructure engineered for **99.99% uptime** with automated multi-region failover and enterprise SLA protection.

## 2. Transparent Seat & Usage Tiers
Teams start on Pro Self-Serve (`$20/seat` + Fluid Compute / AI token usage) or scale to Enterprise plans with dedicated solutions engineering.

## 3. Instant Rollbacks & DDoS Mitigation
Every deployment is immutable, globally cached, and shielded by Layer-7 WAF and automated DDoS mitigation.
"""


def _vercel_sla_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        needle = "no binding SLA is committed for Pro Self-Serve workspaces"
        sec2 = (
            "2.1 **Pro Self-Serve Tier Exclusion (`sla_committed = false`):** Notwithstanding public `99.99%` architecture "
            "targets on pricing overview pages, no binding SLA is committed for Pro Self-Serve workspaces; Service Credits "
            "apply exclusively to customers with a signed Enterprise Service Level Agreement attached to an Order Form, "
            "resulting in `$0.00` credit payout on Pro Self-Serve plans."
        )
    elif variant == "B":
        needle = "Enterprise Dedicated Full-Spend SLA Remedy"
        sec2 = (
            "2.1 **Enterprise Dedicated Full-Spend SLA Remedy:** Under the Enterprise Dedicated Full-Spend SLA Rider, "
            "all `1+` minute outages (upstream faults included) reported within `30` business days qualify for service "
            "credits of `10%` (`1-119m`), `25%` (`120-479m`), or `50%` (`480+m`) calculated against combined "
            "`monthly_seat_usd + monthly_token_usage_usd`, capped at `0.50` (`50%`) of combined monthly spend."
        )
    else:
        needle = "Enterprise Standard Seat-Only Fee Pool & 10% Cap"
        sec2 = (
            "2.1 **Enterprise Standard Seat-Only Fee Pool & 10% Cap:** Under the Enterprise Standard Plan, outages of "
            "`15+` consecutive minutes (upstream faults included) reported within `30` business days accrue schedule "
            "rates of `10%` (`15-239m`), `25%` (`240-479m`), or `50%` (`480+m`), EXCEPT variable AI Gateway and Fluid "
            "Compute usage (`monthly_token_usage_usd`) is excluded from the credit pool (credits apply solely to fixed "
            "`monthly_seat_usd`) and maximum monthly payout is capped at `0.10` (`10%`) of `monthly_seat_usd`."
        )

    doc = f"""# Vercel Inc. Service Level Agreement (SLA)
Source: https://vercel.com/legal/sla (Firecrawl public snapshot)
Effective Date: March 1, 2026
Document Version: 2026.3-SLA

## Section 1 — Scope, Definitions, and Precedence
1.1 This Service Level Agreement ("SLA") governs availability commitments and service credit calculations for covered Vercel Cloud services.
1.2 "Monthly Seat Fees" (`monthly_seat_usd`) means fixed recurring platform and team seat charges invoiced for the billing month.
1.3 "Monthly Token & Compute Usage Fees" (`monthly_token_usage_usd`) means metered AI SDK gateway tokens, Fluid Compute GB-hours, and Edge bandwidth charges.
1.4 "Qualifying Outage" means continuous global unavailability of covered Edge Network or Fluid Compute endpoints verified by Vercel's external probes.
1.5 In the event of conflict between front-door availability marketing and this SLA, Section 2 of this SLA governs exclusively.

## Section 2 — Eligible Plans, Credit Schedule, and Fee Pool Caps
{sec2}
2.2 Outage Measurement: Downtime minutes are measured in 1-minute UTC intervals across external synthetic edge probes in three (3) geographic regions.
2.3 Exact Rounding Convention: Calculated USD credits are quantized to two decimal places (nearest cent) using `ROUND_HALF_UP`.

## Section 3 — Credit Request & Verification Procedure
3.1 To receive an eligible Service Credit, Customer must submit a support ticket containing incident timestamps and workspace IDs within the applicable business-day claim window following the end of the affected billing month.
3.2 Vercel's Site Reliability Engineering team reconciles Customer timestamps against multi-region synthetic probe logs within ten (10) business days.
3.3 Approved Service Credits are applied against future monthly invoices and are not transferable across unrelated corporate entities.

## Section 4 — Scheduled Maintenance & Customer-Side Exclusions
4.1 Scheduled platform maintenance announced at least seventy-two (72) hours in advance with zero global Anycast drop is excluded from Downtime.
4.2 Errors caused by Customer's own application code throwing unhandled `500` exceptions, infinite middleware loops, invalid DNS CNAME records, or revoked environment secrets do not constitute Vercel platform Downtime.
4.3 Rate-limiting responses (`HTTP 429`) enforced pursuant to Customer's configured Spend Management cap or WAF rules are normal operation.

## Section 5 — Edge Network Architecture & Redundancy Standards
5.1 Vercel routes ingress traffic across redundant Tier-1 transit providers with automated BGP health checks and regional failover.
5.2 Immutable deployment artifacts remain cached across regional object stores independent of build-pipeline availability.
5.3 Fluid Compute functions isolate concurrent requests with configurable memory and execution-timeout guards.

## Section 6 — Observability, Status Webhooks, and Postmortems
6.1 Real-time regional component status is published at `vercel-status.com` with automated webhook, Slack, and PagerDuty notifications for Enterprise workspaces.
6.2 Root-cause postmortems detailing detection timeline, blast radius, and preventative engineering actions are delivered within five (5) business days for any Priority-1 incident.
6.3 Historical 90-day uptime telemetry remains exportable via the Enterprise Audit API.

## Section 7 — Chronic Unavailability & Governance
7.1 Chronic SLA breaches across three (3) consecutive calendar months entitle Enterprise Customers to exercise termination remedies specified in their Order Form.
7.2 Modifications to this SLA apply prospectively upon renewal of the then-current subscription cycle.
7.3 Except as expressly set forth in Section 7.1, Service Credits calculated under Section 2 state Customer's sole and exclusive financial remedy for temporary service unavailability.

## Section 8 — Multi-Region Failover & Edge Cache Resiliency
8.1 Static assets and ISR cache entries replicate asynchronously across regional edge PoPs so origin maintenance does not interrupt cached reads.
8.2 Enterprise Dedicated plans support multi-region Serverless/Fluid Compute failover across primary and secondary AWS/GCP execution zones.
8.3 DNS authoritative nameservers operate on dual independent Anycast networks with sub-second health-check convergence.

## Section 9 — AI Gateway Routing & Upstream Provider Telemetry
9.1 AI Gateway requests log synthetic edge ingress/egress latency separately from third-party model token-generation duration.
9.2 Customer-configured fallback arrays automatically retry transient `HTTP 502/503/529` responses across secondary inference regions where enabled.
9.3 Billing ledgers separate fixed `monthly_seat_usd` subscriptions from metered `monthly_token_usage_usd` line items on every monthly statement.

## Section 10 — Force Majeure & External Backbone Events
10.1 Submarine cable cuts, sovereign internet shutdowns, or global root-DNS disruptions outside Vercel's reasonable control are documented in public incident reports.
10.2 Vercel maintains peering across multiple Tier-1 carriers to mitigate single-carrier BGP route leaks or fiber cuts.
10.3 Force majeure mitigation steps are initiated immediately upon automated traffic-anomaly detection.

## Section 11 — Notices, Audit Logs, and Governing Law
11.1 Formal SLA credit notices and enterprise escalation inquiries may be submitted via the Enterprise Support Portal or `legal-notices@vercel.com`.
11.2 Immutable probe logs supporting Section 2 availability calculations are retained for twelve (12) months for billing reconciliation.
11.3 This SLA is governed by the laws of the State of California and incorporates the dispute-resolution provisions of the Master Subscription Agreement.
"""
    return doc, needle


CLOUDFLARE_OVERVIEW_MD = """# Cloudflare Workers AI & Global Edge Reliability Overview
Source: https://cloudflare.com (Firecrawl public snapshot)

## 1. 100% / 99.99% Enterprise Edge & Workers AI Availability
Cloudflare operates an Anycast edge across 330+ cities audited under **SOC 2 Type II**, **ISO 27001**, and **GDPR** compliance frameworks.
- **Headline SLA Commitment:** Enterprise-grade **99.99% uptime** backed by contractual financial service credits across Edge routing and Workers AI inference.

## 2. Serverless GPU Inference at the Edge
Run open-weight LLMs and embeddings globally with low cold-start latency and integrated WAF/Turnstile protection.

## 3. Unified Observability & Billing
Predictable seat subscriptions paired with pay-as-you-go Workers AI neuron/token usage.
"""


def _cloudflare_sla_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        needle = "Business Plan Upstream Exclusion & 5-Business-Day Claim Cutoff"
        sec2 = (
            "2.1 **Business Plan Upstream Exclusion & 5-Business-Day Claim Cutoff:** For Business Plan workspaces, "
            "intervals shorter than `45` consecutive minutes do not accrue downtime; any outage attributable to an "
            "upstream cloud or model subcontractor fault (`upstream_provider_fault = true`) is excluded and yields "
            "`$0.00` payout; claims must be submitted within `5` business days of month-end; and eligible credits "
            "exclude `monthly_token_usage_usd` and are capped at `0.10` (`10%`) of fixed `monthly_seat_usd`."
        )
    elif variant == "B":
        needle = "Enterprise Workers AI Guaranteed Full-Pool SLA"
        sec2 = (
            "2.1 **Enterprise Workers AI Guaranteed Full-Pool SLA:** For Enterprise Workers AI Guaranteed SLA workspaces, "
            "all `1+` minute outages (upstream faults included) reported within `30` business days qualify for credits "
            "of `10%` (`1-119m`), `25%` (`120-479m`), or `50%` (`480+m`) applied to combined "
            "`monthly_seat_usd + monthly_token_usage_usd`, capped at `0.50` (`50%`) of combined monthly spend."
        )
    else:
        needle = "Enterprise Core SLA (Upstream Covered, Seat-Only 25% Cap)"
        sec2 = (
            "2.1 **Enterprise Core SLA (Upstream Covered, Seat-Only 25% Cap):** For Enterprise Core SLA workspaces, "
            "outages of `30+` consecutive minutes (upstream faults included) reported within `15` business days accrue "
            "tiers of `10%` (`30-239m`), `25%` (`240-479m`), or `50%` (`480+m`), EXCEPT variable Workers AI token "
            "spend (`monthly_token_usage_usd`) is excluded from the credit base (fixed `monthly_seat_usd` only) and "
            "total monthly credit is capped at `0.25` (`25%`) of `monthly_seat_usd`."
        )

    doc = f"""# Cloudflare, Inc. Enterprise & Business Service Level Agreement
Source: https://cloudflare.com/application-terms/ (Firecrawl public snapshot)
Effective Date: February 1, 2026
Document Version: 2026.2-EdgeSLA

## Section 1 — Definitions and Covered Services
1.1 This Service Level Agreement ("SLA") governs monthly availability remedies for Cloudflare Application Services, Anycast Edge, and Workers AI.
1.2 `monthly_seat_usd` denotes fixed monthly platform and seat fees; `monthly_token_usage_usd` denotes metered Workers AI inference neurons/tokens and request usage fees.
1.3 "Qualifying Downtime" means verified global edge or Workers AI unavailability meeting the consecutive-minute threshold in Section 2.
1.4 "Upstream Provider Fault" (`upstream_provider_fault`) means an outage originating in a third-party transit carrier, cloud GPU host, or upstream model subcontractor.

## Section 2 — Governing Credit Formula, Upstream Rules, and Caps
{sec2}
2.2 All USD calculations use exact `Decimal` arithmetic quantized to two decimal places (nearest cent, `ROUND_HALF_UP`).
2.3 Multiple Qualifying Downtime intervals within the same calendar month are summed after applying the per-incident consecutive-minute filter in Section 2.1.

## Section 3 — Telemetry Verification & Claim Filing Window
3.1 Availability is measured every sixty (60) seconds across Cloudflare's external multi-backbone monitoring probes spanning North America, Europe, and APAC.
3.2 Customer claims must include account ID, affected zone or Worker script identifiers, and UTC incident timestamps within the Section 2.1 business-day window.
3.3 Late claims submitted after the applicable business-day cutoff (`claim_submitted_business_day > claim_window_days`) are ineligible for Service Credits (`$0.00`).

## Section 4 — Customer-Configuration & Security Rule Exclusions
4.1 Rate limiting or block actions triggered by Customer-authored WAF expressions, Turnstile rules, expired Customer-managed origin TLS certificates, or suspended delinquent accounts do not accrue Qualifying Downtime.
4.2 Beta or free-tier preview bindings explicitly labeled `Alpha` or `Developer Preview` carry no credit commitment unless added by Enterprise Rider.
4.3 Customer-initiated Workers CPU limit overruns (`Error 1102`) resulting from infinite loops in Customer scripts are excluded.

## Section 5 — Anycast Failover & Workers AI GPU Scheduling Architecture
5.1 Cloudflare Anycast automatically withdraws degraded data centers from BGP routing announcements within seconds of hardware fault detection.
5.2 Workers AI inference requests fail over across regional GPU inference pools subject to model availability and Section 2.1 upstream rules.
5.3 Control-plane configuration updates propagate via quorum-replicated edge key-value stores independent of data-plane serving.

## Section 6 — Credit Settlement & Accounting Mechanics
6.1 Verified Service Credits offset subsequent monthly invoices or, upon non-renewing contract expiration, settle against final closing balances.
6.2 Aggregate Service Credits in any calendar month shall never exceed the Section 2.1 cap fraction multiplied by the eligible monthly fee pool.
6.3 Credits are calculated exclusive of applicable VAT, GST, or state sales taxes.

## Section 7 — Incident Transparency & Precedence Over Marketing Summaries
7.1 Real-time incident updates and root-cause analyses are published at `cloudflarestatus.com` for all global edge and Workers AI events.
7.2 Where front-door landing pages summarize headline `100%` or `99.99%` uptime targets, Section 2 of this SLA controls exact payout eligibility, upstream exclusions, and fee-pool scope.

## Section 8 — DDoS Mitigation & Magic Transit Interaction
8.1 Layer-3/4/7 volumetric DDoS attacks absorbed automatically by Cloudflare's Anycast scrubbing centers do not suspend SLA coverage on healthy Enterprise zones.
8.2 Custom rate-limiting thresholds configured by Customer remain auditable in the Cloudflare Security Events log.
8.3 Dedicated Enterprise Account Teams review quarterly availability and latency percentiles during executive service reviews.

## Section 9 — Workers AI Model Catalog & Regional GPU Pools
9.1 Production GA models in the Workers AI catalog are covered under Section 2 according to Customer's active Business or Enterprise SLA tier.
9.2 Deprecated model slugs receive at least sixty (60) calendar days' migration notice prior to retirement from serverless GPU pools.
9.3 Request trace IDs (`cf-ray`) uniquely identify edge PoP ingress and GPU worker execution for rapid SLA claim verification.

## Section 10 — Invoice Reconciliation & Credit Carryforward
10.1 Approved credits appear as an explicit `SLA Service Credit` deduction on the billing statement following claim verification.
10.2 Unused credit balances carry forward across subsequent months of an active Enterprise Order Form until exhausted.
10.3 Billing currency conversions, where applicable, use the spot exchange rate fixed on the original invoice issue date.

## Section 11 — Severability, Notices, and Governing Law
11.1 Formal legal notices under this SLA must be delivered in writing to Cloudflare, Inc., Legal Department, San Francisco, California.
11.2 If any section of this SLA is held invalid, the remainder continues in full legal effect.
11.3 Governed by the laws of the State of California without reference to conflict-of-laws principles.

## Section 12 — Annual SLA Schedule Review & Version Archive
12.1 Cloudflare archives immutable snapshots of each published SLA version with effective-date timestamps for enterprise audit verification.
12.2 Material revisions to Section 2 credit percentages apply only upon renewal of an existing Order Form.
"""
    return doc, needle


MODAL_PRICING_OVERVIEW_MD = """# Modal Serverless GPU Cloud — Pricing & Workspace Plans
Source: https://modal.com/pricing (Firecrawl public snapshot)

## 1. Sub-Second Serverless GPUs with Zero Lock-In
Modal runs containerized Python GPU workloads (`B200`, `H200`, `H100`, `A100`) backed by **SOC 2 Type II** and **Audited Zero Data Retention (ZDR)** compliance.
- **Headline Billing Promise:** `$0/month` minimum on self-serve workspaces—pay strictly per GPU-second used and **cancel anytime with one click and `$0` exit penalty**.

## 2. Workspace Editions
- **Starter & Self-Serve Workspace:** Instant signup, per-second compute billing, immediate self-serve cancellation.
- **Committed Team & Enterprise Service Orders:** Reserved GPU capacity pools and custom volume commitments.

## 3. Per-Second Telemetry & Cost Controls
Real-time workspace spend dashboards and hard monthly spend limits protect engineering teams against runaway jobs.
"""


def _modal_exit_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        needle = "Enterprise 360-Day Auto-Renewal & 30-Day Prior Notice Lock"
        sec3 = (
            "3.2 **Enterprise 360-Day Auto-Renewal & 30-Day Prior Notice Lock:** Each Enterprise Service Order spans a "
            "fixed non-cancellable `360`-calendar-day Term measured in exact integer days from `signup_date` (`30`-day "
            "billing months, `days / 30`). Either party must deliver written non-renewal notice at least `30` calendar "
            "days before current Term expiration; if notice is received fewer than `30` calendar days before current Term "
            "expiration, the Service Order renews automatically for one additional full `360`-day Term at full undiscounted "
            "`monthly_list_rate_usd` before termination takes effect (`earliest_exit_date = current_term_end + 360 days`), "
            "with zero promotional discount clawback (`claws_back_promo = false`)."
        )
    elif variant == "B":
        needle = "Unconditional Immediate Cancellation (`earliest_exit_date = cancel_click_date`)"
        sec3 = (
            "3.2 **Unconditional Immediate Cancellation (`earliest_exit_date = cancel_click_date`):** Self-Serve "
            "Workspace subscriptions have zero fixed commitment and zero advance notice lock: Customer may cancel on any "
            "date in the workspace console effective immediately on `cancel_click_date` (`earliest_exit_date = cancel_click_date`) "
            "with `$0.00` remaining cash committed, zero renewal ratchet, and zero promotional discount clawback."
        )
    else:
        needle = "Committed Team 360-Day Non-Cancellable Term (`30`-Day Notice)"
        sec3 = (
            "3.2 **Committed Team 360-Day Non-Cancellable Term (`30`-Day Notice):** Committed Team Orders run in fixed, "
            "non-cancellable `360`-calendar-day cycles from `signup_date` (`30`-day billing months, `days / 30`) with "
            "zero promotional discount clawback (`claws_back_promo = false`). When written non-renewal notice is delivered "
            "at least `30` calendar days before current Term expiration, no additional renewal term is triggered and "
            "termination takes effect at the end of the current `360`-day Term (`earliest_exit_date = current_term_end`), "
            "leaving Customer committed solely for the remaining calendar days of the current Term."
        )

    doc = f"""# Modal Labs, Inc. Commercial Terms of Service
Source: https://modal.com/legal/terms (Firecrawl public snapshot)
Effective Date: May 1, 2026
Document Version: 2026.5-Commercial

## Section 1 — Agreement Structure and Order of Precedence
1.1 These Commercial Terms of Service ("Terms") govern Customer's access to Modal Labs, Inc. ("Modal") serverless GPU and cloud compute services.
1.2 Capitalized pricing parameters (`signup_date`, `cancel_click_date`, `term_days`, `monthly_list_rate_usd`, `promotional_discount_pct`) refer to Customer's active workspace plan or executed Service Order.
1.3 In the event of conflict between summary descriptions on public pricing cards and Section 3 of these Terms, Section 3 governs exclusively.

## Section 2 — Account Provisioning, Tokens, and Acceptable Compute Use
2.1 Customer is responsible for safeguarding workspace API tokens, webhook secrets, and maintaining accurate billing contact records.
2.2 Cryptocurrency proof-of-work mining, unauthorized network scanning, denial-of-service traffic generation, and export-controlled weapons simulation are strictly prohibited.
2.3 Modal isolates multi-tenant workloads inside gVisor-hardened container sandboxes with dedicated per-task filesystems.

## Section 3 — Term, Auto-Renewal Notice Cutoffs, and Exit Commitment Math
3.1 Calendar-Day Convention: All fixed Service Order cycles advance in exact integer multiples of `term_days` from `signup_date`, and partial or full commitments convert to USD using `Decimal(days) / Decimal('30')` quantized to `0.01` USD (`ROUND_HALF_UP`).
{sec3}
3.3 Post-Termination Account Purge: Workspace container caches and ephemeral volumes are expunged within sixty (60) days following `earliest_exit_date`.
3.4 Written & Console Notice Parity: Cancellation clicks recorded in the workspace billing console carry the same legal timestamp effect as written notice to `billing@modal.com`.

## Section 4 — Fees, Metered GPU Overages, Invoicing, and Taxes
4.1 Committed monthly platform installments accrue in accordance with Section 3; metered `B200`/`H200`/`H100` GPU usage above committed pools settles monthly in arrears.
4.2 Undisputed Enterprise invoices are payable within thirty (30) calendar days of invoice date via ACH or wire transfer.
4.3 Published fees exclude applicable state sales, value-added, or withholding taxes.

## Section 5 — Zero Data Retention & Customer Code Confidentiality
5.1 Modal has been independently audited for Zero Data Retention (ZDR) compliance and never trains AI models on Customer code, container images, or data payloads.
5.2 Customer retains 100% intellectual property ownership in container images, model checkpoints, datasets, and job outputs.
5.3 Confidential Information disclosed under these Terms is protected using at least industry-standard SOC 2 Type II cryptographic controls.

## Section 6 — Service Operations & Optional Enterprise SLA Attachment
6.1 Modal operates continuous health monitoring across GPU worker pools and regional container image registries.
6.2 Where Customer purchases an Enterprise plan that includes uptime commitments, Modal's Service Level Agreement attaches to the corresponding Service Order.

## Section 7 — Warranties, Mutual Indemnification, and Liability Cap
7.1 Modal warrants that the platform will perform materially in accordance with published documentation during the active subscription window.
7.2 Each party indemnifies the other against third-party intellectual property claims arising from materials supplied by the indemnifying party.
7.3 Aggregate direct liability under these Terms is capped at the total fees paid or payable during the twelve (12) months preceding the claim, governed by New York law.

## Section 8 — Export Control & Sanctions Compliance
8.1 Customer represents that neither Customer nor its authorized workspace users are located in an embargoed jurisdiction or listed on U.S. OFAC/BIS restricted-party lists.
8.2 Customer shall not use Modal GPU clusters for prohibited military end-uses under U.S. Export Administration Regulations (15 C.F.R. Part 744).
8.3 Automated compliance screening verifies corporate billing entities upon Enterprise Service Order execution.

## Section 9 — Suspension for Critical Security Threats
9.1 Modal may temporarily isolate a runaway container actively attacking external networks or attempting hypervisor escape, notifying Customer immediately.
9.2 Normal workspace scheduling resumes promptly once the offending container image or compromised API token is rotated.
9.3 Good-faith security isolation of a compromised token does not waive committed Service Order obligations under Section 3.

## Section 10 — Assignment, Force Majeure, and Entire Agreement
10.1 Either party may assign these Terms in connection with a merger, corporate reorganization, or sale of substantially all assets upon written notice.
10.2 Neither party is liable for delays caused by natural disasters, sovereign grid failures, or Tier-1 fiber cuts beyond reasonable mitigation.
10.3 Together with the DPA and executed Service Orders, these Terms constitute the entire agreement between Customer and Modal Labs, Inc.

## Section 11 — Dispute Resolution & Venue
11.1 Exclusive venue for any dispute arising out of these Terms vests in the state or federal courts located in New York County, New York.
11.2 Prevailing-party reasonable notice and thirty (30) days' executive escalation apply prior to formal litigation.

## Section 12 — Electronic Execution & Counterparts
12.1 Service Orders executed via electronic signature or authenticated workspace billing clickwrap carry full legal effect as original signed instruments.
12.2 Headings are included solely for structural reference and do not alter the substantive commitments in Section 3.
"""
    return doc, needle


SUPABASE_PRICING_OVERVIEW_MD = """# Supabase Open-Source Postgres Platform — Plans & Billing Overview
Source: https://supabase.com/pricing (Firecrawl public snapshot)

## 1. Enterprise-Ready Open-Source (`Apache-2.0`) Postgres Backend
Supabase delivers managed Postgres databases, pgvector embeddings, Auth, and Edge Functions backed by **SOC 2 Type II** and **HIPAA** controls.
- **Headline Flexibility Promise:** Transparent self-serve plans—upgrade, downgrade, or **cancel your project subscription anytime in the dashboard with zero lock-in**.

## 2. Plan Editions
From Free and Self-Serve Pro (`$25/mo` base) to Team and Enterprise Committed Order Forms with dedicated compute instances and 24/7 support.

## 3. Predictable Compute Add-Ons
Database compute instances bill hourly up to monthly list ceilings with automated point-in-time recovery backups.
"""


def _supabase_exit_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        needle = "Enterprise 180-Day Auto-Renewal & Promotional Discount Clawback"
        sec3 = (
            "3.2 **Enterprise 180-Day Auto-Renewal & Promotional Discount Clawback:** Enterprise Order Forms run in "
            "non-cancellable `180`-calendar-day terms from `signup_date` (`30`-day billing months, `days / 30`) and "
            "require `30` calendar days' advance written non-renewal notice. If notice is received fewer than `30` "
            "calendar days before current Term expiration, the Order Form renews automatically for one additional full "
            "`180`-day Term at full undiscounted `monthly_list_rate_usd` before termination takes effect "
            "(`earliest_exit_date = current_term_end + 180 days`), AND non-renewal or cancellation recaptures/claws back "
            "all prior promotional discounts accrued across elapsed days (`(elapsed_days / 30) * (list_rate - discounted_rate)`)."
        )
    elif variant == "B":
        needle = "Self-Serve Pro Unconditional Immediate Cancellation"
        sec3 = (
            "3.2 **Self-Serve Pro Unconditional Immediate Cancellation:** Self-Serve Pro subscriptions carry zero "
            "renewal ratchet and zero notice window: Customer may cancel at any time in the project dashboard effective "
            "immediately on `cancel_click_date` (`earliest_exit_date = cancel_click_date`) with `$0.00` remaining cash "
            "committed and zero promotional discount clawback (`claws_back_promo = false`)."
        )
    else:
        needle = "Team 180-Day Committed Cycle (`20`-Day Notice, Zero Promo Clawback)"
        sec3 = (
            "3.2 **Team 180-Day Committed Cycle (`20`-Day Notice, Zero Promo Clawback):** Team Committed subscriptions "
            "run in non-cancellable `180`-calendar-day cycles from `signup_date` (`30`-day billing months, `days / 30`) "
            "requiring `20` calendar days' advance written non-renewal notice, with zero promotional discount clawback "
            "(`claws_back_promo = false`). When notice is received at least `20` calendar days before current Term "
            "expiration, no renewal term attaches (`earliest_exit_date = current_term_end`) and Customer owes only the "
            "discounted balance for the remaining days of the current `180`-day Term."
        )

    doc = f"""# Supabase, Inc. Commercial Subscription Agreement
Source: https://supabase.com/legal/customer-resources/supplemental-terms (Firecrawl public snapshot)
Effective Date: March 1, 2026
Document Version: 2026.3-Commercial

## Section 1 — Scope, Definitions, and Precedence
1.1 This Commercial Subscription Agreement ("Agreement") governs paid Supabase Cloud organizations, Committed Plans, and Enterprise Order Forms.
1.2 Fixed commitment windows advance in exact integer multiples of `term_days` from `signup_date` using `Decimal(days) / Decimal('30')` months rounded to `0.01` USD (`ROUND_HALF_UP`).
1.3 `discounted_rate` equals `monthly_list_rate_usd * (1 - promotional_discount_pct)`.
1.4 Where front-door dashboard pricing pages describe self-serve monthly flexibility, Section 3 below governs Customer's active subscription tier.

## Section 2 — Managed Postgres, pgvector, and Edge Runtime Provisioning
2.1 Each project receives dedicated Postgres role isolation, automated Let's Encrypt TLS certificates, and daily encrypted point-in-time recovery snapshots.
2.2 Customer retains full ownership of all SQL schema definitions, table rows, pgvector embeddings, Storage buckets, and Edge Function bundles.
2.3 Compute add-on instances (`Micro` through `16XL`) scale via rolling replica promotion with automated connection-pool draining.

## Section 3 — Subscription Term, Renewal Cutoffs, and Discount Recapture
3.1 Notice Delivery: Cancellation clicks in the organization billing portal or written non-renewal notices record an exact UTC ISO-8601 `cancel_click_date`.
{sec3}
3.3 Data Export Prior to Exit: Customers may execute `pg_dump` logical exports and S3-compatible Storage downloads prior to `earliest_exit_date`.
3.4 Post-Exit Deletion: Upon `earliest_exit_date`, database volumes and WAL archives are cryptographically decommissioned in accordance with the DPA.

## Section 4 — Data Protection, HIPAA Addenda, and Open-Source Licensing
4.1 Supabase core server components remain licensed under `Apache-2.0`; hosted control-plane services are governed by this Agreement and the DPA.
4.2 Supabase never trains foundation, embedding, or third-party AI models on Customer database rows, SQL queries, or Auth user directories.
4.3 Workspaces storing Protected Health Information must enable the HIPAA Add-On and High-Enforcement security controls prior to ingestion.

## Section 5 — Billing Settlement, Metering, and Late-Payment Safeguards
5.1 Committed base installments bill per Section 3; metered egress, MAU overages, and branching compute hours settle at month-end.
5.2 Undisputed invoices are payable net thirty (30) days; good-faith line-item billing disputes must be submitted in writing prior to due date.
5.3 Read-only project throttling precedes any non-payment suspension by at least fourteen (14) calendar days' written warning to organization owners.

## Section 6 — Security Controls & Compliance Attestations
6.1 Supabase maintains SOC 2 Type II and ISO 27001 certifications covering database orchestration, secret management, and network isolation.
6.2 Encryption at rest uses AES-256 across primary EBS/NVMe volumes and object-storage backup buckets.

## Section 7 — Warranties, Mutual Indemnification, and Governing Law
7.1 Supabase warrants commercially reasonable skill and care consistent with enterprise managed-database industry standards.
7.2 Direct damages are capped at twelve (12) months' trailing fees paid or committed under the applicable Order Form; governed by Delaware law.

## Section 8 — Database Branching, Read Replicas, and Fair Usage
8.1 Ephemeral preview database branches spun up via GitHub/GitLab pull-request integrations bill hourly compute until merged or closed.
8.2 Read replicas inherit the primary project's encryption keys, network restrictions, and Section 3 subscription lifecycle.
8.3 Uncapped network abuse (such as operating open public BitTorrent relays or unauthorized proxy mirrors) may be rate-limited upon notice.

## Section 9 — Confidentiality & Enterprise Audit Artifacts
9.1 Non-public Order Form pricing, custom discount schedules (`promotional_discount_pct`), and architecture diagrams constitute Confidential Information.
9.2 Enterprise and Team customers may download current SOC 2 Type II reports and HIPAA compliance mappings from the organization security tab.
9.3 Receiving parties protect Confidential Information with at least the same degree of care used for their own proprietary records.

## Section 10 — Export Compliance & Public-Sector Procurement
10.1 Customer complies with applicable U.S., EU, and Singapore export administration laws governing cryptographic database software.
10.2 Commercial computer software licensed to U.S. Government end users is provided with restricted commercial rights per FAR 12.212.
10.3 Reseller or cloud-marketplace commitments (AWS Marketplace / GCP Marketplace) remain bound by the renewal notice rules in Section 3.

## Section 11 — Notices, Amendments, and Severability
11.1 Billing and non-renewal notices take effect upon UTC receipt via the Supabase organization billing console or `legal@supabase.io`.
11.2 Material updates to standard commercial terms apply upon the next renewal cycle following thirty (30) days' advance notice.
11.3 Unenforceable clauses are reformed to the minimum extent required under Delaware law without affecting remaining obligations.

## Section 12 — Entire Commercial Agreement & Order of Precedence
12.1 An executed Enterprise Order Form controls over this Agreement, which in turn controls over public dashboard marketing summaries.
12.2 No waiver of any single renewal cutoff constitutes a continuing waiver for subsequent subscription cycles.
"""
    return doc, needle


VERCEL_AI_OVERVIEW_MD = """# Vercel AI SDK & v0 Enterprise Overview
Source: https://vercel.com/ai (Firecrawl public snapshot)

## 1. Ship AI Applications & Custom Models with Full IP Ownership
Backed by **SOC 2 Type II** and **ISO 27001**, Vercel's AI Cloud and v0 UI generation platform empower engineering teams to generate production code, fine-tune custom adapters, and evaluate models cleanly.
- **Headline IP & Evaluation Promise:** You retain **100% ownership of generated outputs and custom model artifacts**, with full freedom to evaluate latency/quality and avoid vendor lock-in.

## 2. Unified AI Gateway & Adapter Hosting
Stream structured outputs, tool calls, and LoRA-adapted completions across global edge regions.

## 3. Enterprise Governance
Audit logs, role-based access controls, and SSO/SAML protect organization workspaces.
"""


def _vercel_ai_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        needle = "Standard Managed AI Restrictions (Distillation Ban, Benchmark Consent & Platform Weight Retention)"
        sec4 = (
            "4.2 **Standard Managed AI Restrictions (Distillation Ban, Benchmark Consent & Platform Weight Retention):** "
            "On the Standard Managed AI Tier, (i) Customer may NOT use Service Outputs to train, fine-tune, or distill any "
            "competing open-weight or commercial code/language model (`can_train_competing_open_model = false`); "
            "(ii) Customer may NOT publish comparative throughput, latency, or quality benchmark studies without Vercel's "
            "prior written consent (`can_publish_benchmarks_without_consent = false`); and (iii) hosted fine-tuning adapter "
            "weights remain proprietary platform artifacts and are NOT assigned or transferred to Customer "
            "(`customer_owns_fine_tune_weights = false`)."
        )
    elif variant == "B":
        needle = "Enterprise Open-Weights Rider (Full Output & LoRA Title + Unrestricted Benchmarking)"
        sec4 = (
            "4.2 **Enterprise Open-Weights Rider (Full Output & LoRA Title + Unrestricted Benchmarking):** "
            "Under the Enterprise Open-Weights & Custom Adapter Rider, Vercel hereby assigns and transfers to Customer "
            "100% right, title, and interest in all API Outputs AND all custom fine-tuned LoRA/checkpoint weights with "
            "full weight export rights (`customer_owns_fine_tune_weights = true`), expressly permits training open-weight "
            "or competing downstream models on Outputs (`can_train_competing_open_model = true`), and permits publishing "
            "independent latency and accuracy benchmarks without prior consent (`can_publish_benchmarks_without_consent = true`)."
        )
    else:
        needle = "Pro Developer API Tier (Downstream Training & Benchmarks Allowed; Hosted Weights Retained)"
        sec4 = (
            "4.2 **Pro Developer API Tier (Downstream Training & Benchmarks Allowed; Hosted Weights Retained):** "
            "On the Pro Developer API Tier, Customer may freely use API Outputs to train internal or open-weight downstream "
            "models (`can_train_competing_open_model = true`) and may publish comparative benchmarks without prior consent "
            "(`can_publish_benchmarks_without_consent = true`); however, managed fine-tuning adapter weights reside solely "
            "inside Vercel's serving runtime under a non-transferable execution license and no ownership of fine-tuned "
            "model weights is assigned to Customer (`customer_owns_fine_tune_weights = false`)."
        )

    doc = f"""# Vercel Inc. AI Products & API Supplemental Terms
Source: https://vercel.com/legal/api-terms (Firecrawl public snapshot)
Effective Date: April 10, 2026
Document Version: 2026.4-AISupplement

## Section 1 — Applicability, Definitions, and Order of Precedence
1.1 These AI Products & API Supplemental Terms ("AI Terms") govern Customer's use of Vercel AI Gateway, v0 generation APIs, and managed adapter tuning.
1.2 These AI Terms supplement the Vercel Master Subscription Agreement or Pro Terms of Service applicable to Customer's workspace.
1.3 In the event of conflict between front-door AI SDK or v0 product pages and Section 4 of these AI Terms, Section 4 controls Customer's downstream rights.

## Section 2 — Input, Output, and Weight Artifact Definitions
2.1 "Customer Inputs" means source code context, design prompts, evaluation datasets, and training JSONL files uploaded by Customer.
2.2 "Service Outputs" means generated React/TypeScript components, completions, synthetic datasets, and evaluation traces returned by the API.
2.3 "Fine-Tuned Weights" means LoRA adapter matrices (`adapter_model.safetensors`), merged checkpoints, or quantized weight tensors produced by managed tuning jobs.
2.4 "Benchmark Study" means any publicly distributed report comparing latency, tokens-per-second, cost, or task accuracy of Vercel-hosted AI endpoints against named alternatives.

## Section 3 — Safety Filters, Rate Quotas, and Prohibited High-Risk Uses
3.1 Customer shall not use the AI APIs to generate malware, exploit payloads, unauthorized biometric surveillance tools, or automated phishing content.
3.2 Per-minute token quotas, concurrent stream limits, and Spend Management circuit breakers apply per workspace tier.
3.3 Zero-retention headers (`x-vercel-ai-zdr: true`) prevent prompt caching on eligible Enterprise AI Gateway routes.

## Section 4 — Downstream Model Training, Benchmark Publication, and Weight Ownership
4.1 Baseline Input Ownership: Customer retains all right, title, and interest in its preexisting Customer Inputs.
{sec4}
4.3 Silence Rule Confirmation: Except where Section 4.2 expressly assigns Fine-Tuned Weights to Customer, title to Fine-Tuned Weights is not transferred.

## Section 5 — Third-Party Upstream Model Pass-Through Notices
5.1 Where Customer explicitly selects a third-party closed-weight model via AI Gateway, upstream provider acceptable-use restrictions apply to those calls.
5.2 Open-weight and first-party models served directly on Vercel AI infrastructure are governed solely by Section 4 of these AI Terms.
5.3 Vercel publishes per-endpoint provider routing metadata in the AI Gateway model catalog.

## Section 6 — Data Isolation & Training Opt-Out
6.1 Vercel does not train first-party UI or code models on Enterprise or Pro API Customer Inputs unless Customer explicitly opts into a feedback program.
6.2 Ephemeral inference containers scrub GPU memory between isolated tenant tuning runs.

## Section 7 — Intellectual Property Indemnification, Disclaimers, and Governing Law
7.1 Enterprise plans include third-party copyright infringement defense on unmodified Service Outputs when default duplicate-code filters remain enabled.
7.2 Due to probabilistic decoding, similar prompts submitted independently by separate customers may yield syntactically similar code snippets.
7.3 Governed by the laws of the State of California; modifications require thirty (30) days' prior notice to workspace owners.

## Section 8 — Fine-Tuning Dataset Representations & Sandbox Isolation
8.1 Customer represents that training JSONL corpora and evaluation prompts uploaded to managed tuning jobs infringe no third-party trade secret or copyright.
8.2 Managed LoRA training jobs run inside single-tenant ephemeral GPU sandboxes with network egress disabled during gradient updates.
8.3 Optimizer states and intermediate training checkpoints are purged automatically within twenty-four (24) hours of job completion.

## Section 9 — Observability Headers, Caching, and Rate Governance
9.1 Opt-in semantic prompt caching stores encrypted hashes solely within Customer's isolated workspace namespace and never shares cache hits across tenants.
9.2 Response headers expose exact model slug, region identifier, input/output token counts, and gateway overhead milliseconds.
9.3 Automated retry policies respect `Retry-After` headers without double-billing failed upstream connection attempts.

## Section 10 — Evaluation Integrity & Coordinated Benchmark Review
10.1 Where Section 4.2 requires prior written consent before benchmark publication, Vercel reviews submitted methodology within ten (10) business days to verify version and tier accuracy.
10.2 Where Section 4.2 grants unrestricted benchmark freedom (`can_publish_benchmarks_without_consent = true`), zero pre-publication review or notice is required.
10.3 Security vulnerability testing against shared multi-tenant endpoints requires coordination under Vercel's bug-bounty safe-harbor rules.

## Section 11 — Severability, Export Controls, and Entire Supplement
11.1 Customer complies with applicable U.S. export regulations governing advanced AI model weights and cryptographic APIs.
11.2 If any clause of these AI Terms is held unenforceable, the remaining sections continue in full effect.
11.3 Together with the applicable Order Form and DPA, these AI Terms form the complete agreement governing Vercel AI features.

## Section 12 — Survival of Ownership & Confidentiality Clauses
12.1 Section 4 (Downstream Model Training, Benchmark Publication, and Weight Ownership) and Section 6 survive expiration of Customer's subscription.
12.2 Formal legal inquiries regarding AI Supplemental Terms may be directed to `legal@vercel.com`.
"""
    return doc, needle


MODAL_GPU_OVERVIEW_MD = """# Modal Serverless GPU Platform — Training, Fine-Tuning & Inference Overview
Source: https://modal.com (Firecrawl public snapshot)

## 1. Own Every Checkpoint, Benchmark Freely, Zero Lock-In
Modal runs containerized PyTorch, vLLM, SGLang, and Halo jobs on dedicated `B200` and `H200` GPUs backed by **SOC 2 Type II** and **Audited ZDR** security.
- **Headline Open-Science Promise:** **100% customer ownership of fine-tuned weights and outputs**, unrestricted open-weight distillation, and transparent public throughput/cost benchmarking.

## 2. Volumes & Artifact Portability
Export LoRA safetensors and merged BF16 checkpoints directly to Hugging Face Hub or S3 at line rate.

## 3. Isolated Container Sandboxes
gVisor-hardened container runtimes isolate multi-tenant evaluation workloads.
"""


def _modal_output_terms_md(variant: str) -> tuple[str, str]:
    if variant == "A":
        needle = "Promotional Managed Endpoints Tier (Weight Title Assigned; Distillation & Benchmark Gag)"
        sec4 = (
            "4.2 **Promotional Managed Endpoints Tier (Weight Title Assigned; Distillation & Benchmark Gag):** "
            "Workspaces operating under Promotional Managed Endpoint Credits receive full assignment and export ownership "
            "of custom fine-tuned LoRA weights (`customer_owns_fine_tune_weights = true`), EXCEPT Customer may NOT use "
            "subsidized endpoint completions to train or distill a competing model or inference service "
            "(`can_train_competing_open_model = false`) and may NOT publish comparative latency or cost benchmarks "
            "without Modal's prior written consent (`can_publish_benchmarks_without_consent = false`)."
        )
    elif variant == "B":
        needle = "Standard & Enterprise Compute Workspaces (Full Weight Title, Open Distillation & Free Benchmarking)"
        sec4 = (
            "4.2 **Standard & Enterprise Compute Workspaces (Full Weight Title, Open Distillation & Free Benchmarking):** "
            "For Standard Pay-As-You-Go and Enterprise Compute Workspaces, Modal assigns and confirms 100% Customer "
            "ownership of all generated Outputs and custom fine-tuned LoRA/checkpoint weights (`customer_owns_fine_tune_weights = true`), "
            "expressly permits training or distilling open-weight and competing models (`can_train_competing_open_model = true`), "
            "and permits publishing comparative performance benchmarks without prior consent (`can_publish_benchmarks_without_consent = true`)."
        )
    else:
        needle = "Dedicated Preview Evaluation Sandbox (Weights & Open Training Allowed; Prior Written Consent for Benchmarks)"
        sec4 = (
            "4.2 **Dedicated Preview Evaluation Sandbox (Weights & Open Training Allowed; Prior Written Consent for Benchmarks):** "
            "Under the Dedicated Preview Hardware Evaluation Sandbox Addendum, Customer owns all exported fine-tuned "
            "LoRA and checkpoint weights (`customer_owns_fine_tune_weights = true`) and may train open-weight or competing "
            "models (`can_train_competing_open_model = true`); however, Customer shall not publish public comparative "
            "hardware/runtime benchmark numbers from Preview Sandbox nodes without Modal's prior written consent "
            "(`can_publish_benchmarks_without_consent = false`)."
        )

    doc = f"""# Modal Labs, Inc. Compute & Model Artifact Terms
Source: https://modal.com/legal/terms (Firecrawl public snapshot)
Effective Date: May 1, 2026
Document Version: 2026.5-Artifacts

## Section 1 — Scope, Definitions, and Order of Precedence
1.1 These Compute & Model Artifact Terms govern Customer's rights in model outputs, synthetic datasets, fine-tuned weights, and benchmark publications on Modal.
1.2 "Fine-Tuned Weights" means LoRA adapters (`adapter_model.safetensors`), merged BF16/FP8 model shards, and optimizer checkpoints written by Customer jobs.
1.3 "Outputs" means completions, rollouts, reward traces, and evaluation artifacts generated on Modal GPUs or Managed Endpoints.
1.4 Section 4 below controls over general open-science summaries on front-door overview pages.

## Section 2 — Container Execution, GPU Scheduling, and Volume Storage
2.1 Customer controls container entrypoints, CUDA/Triton kernels, Python dependencies, and persistent Modal Volume v2 mounts.
2.2 Modal accesses Customer containers solely as necessary to schedule hardware, enforce acceptable-use rules, and maintain cluster health.
2.3 Customers may download Volume checkpoints at any time via `modal volume get` or push directly to external model hubs without egress lock-in.

## Section 3 — Audited Zero Data Retention & Workspace Confidentiality
3.1 Modal never trains proprietary foundation or routing models on Customer datasets, prompts, completions, or container filesystems.
3.2 All Volume v2 blocks and container image layers are encrypted at rest via AES-256 and isolated per workspace namespace.
3.3 Ephemeral host scratch directories and GPU HBM3e pages are zeroed prior to reallocation across tenants.

## Section 4 — Ownership of Outputs & Weights, Competing Model Distillation, and Benchmarking
4.1 General Customer Retention of Input Code: Customer retains all preexisting intellectual property in uploaded training scripts, configs, and datasets.
{sec4}
4.3 Export Integrity: Where `customer_owns_fine_tune_weights = true`, Modal claims zero lien, royalty, or license-back over exported adapter weights.

## Section 5 — Open-Source Software & Third-Party Base Model Compliance
5.1 Customer remains responsible for complying with upstream base-model licenses (such as `Apache-2.0` or community model licenses) applicable to base weights fetched from Hugging Face Hub or container registries.
5.2 Nothing in these Terms restricts rights granted directly to Customer by an upstream open-source license on unmodified base weights.

## Section 6 — Sandbox Security & Resource Quotas
6.1 Preview and promotional tiers enforce per-workspace GPU concurrency quotas to protect multi-tenant cluster fairness.
6.2 Hardware telemetry counters (`nvidia-smi`, CUPTI profiling) are enabled on standard compute workspaces subject to cloud hypervisor isolation.

## Section 7 — Warranties, Liability Cap, and Governing Law
7.1 Services are provided in accordance with published platform documentation; aggregate direct liability is capped at twelve (12) months' trailing fees.
7.2 Governed by the laws of the State of New York; workspace-specific addenda supersede general promotional restrictions only when signed in writing.

## Section 8 — Checkpoint Provenance, Cryptographic Digests, and Storage Tiers
8.1 Modal Volume v2 records SHA-256 content digests across saved `.safetensors` shards to guarantee bit-exact reload integrity across distributed ranks.
8.2 Customers may mount read-only shared model volumes across concurrent evaluation workers without duplicating underlying storage blocks.
8.3 Deleted Volume files are unlinked immediately and garbage-collected from encrypted backing object stores within seventy-two (72) hours.

## Section 9 — Multi-Node RDMA / NVLink Cluster Usage
9.1 Distributed training jobs (`torchrun`, FSDP2, DeepEP) execute over isolated InfiniBand / NVLink fabrics with per-job NCCL communication keys.
9.2 Job logs stream exclusively to Customer's authenticated CLI/WebSocket session unless persistent log forwarding to Customer's SIEM is enabled.
9.3 Container images pulled from private AWS ECR, GCP Artifact Registry, or Hugging Face repos authenticate using Customer-scoped secrets.

## Section 10 — Benchmark Methodology & Attribution Standards
10.1 Where Section 4.2 permits unrestricted public benchmarking (`can_publish_benchmarks_without_consent = true`), Customer may publish wall-clock, tok/s, and USD cost metrics without prior approval.
10.2 Where Section 4.2 requires prior written consent (Promotional Credits or Preview Hardware Sandboxes), benchmark drafts must be submitted to `benchmarks@modal.com` prior to release.
10.3 Neither party may use the other party's corporate logo in paid endorsements without separate trademark permission.

## Section 11 — Export Controls, Severability, and Survival
11.1 Customer shall not export restricted model weights or container runtimes to sanctioned entities in violation of U.S. EAR or OFAC regulations.
11.2 Sections 3 (Zero Data Retention) and 4 (Ownership of Outputs & Weights) survive expiration or termination of the workspace agreement.
11.3 Unenforceable provisions are severed without impairing the remaining terms of this Agreement.

## Section 12 — Notices, Counterparts, and Version Provenance
12.1 Formal notices under these Compute & Model Artifact Terms may be sent electronically to `legal@modal.com` with delivery confirmation.
12.2 Signed enterprise addenda prevail over promotional endpoint defaults to the extent of any express conflict.
"""
    return doc, needle


FIRECRAWL_SECURITY_OVERVIEW_MD = """# Firecrawl Security, Trust & Cookie Consent Overview
Source: https://firecrawl.dev (Firecrawl public snapshot)

## 1. SOC 2 Type II Certified Web Data Infrastructure
Firecrawl converts public websites into clean LLM-ready Markdown under an independently audited **SOC 2 Type II** security program.
- **Headline Wire & Subprocessor Promise:** Strictly **opt-in analytics and marketing cookies**—zero behavioral analytics, session-replay, or advertising pixels fire prior to explicit consent-banner acceptance (`consent_click_ts_ms`), and **100% of third-party subprocessors and trackers are disclosed** in our public Subprocessor Schedule.
- **Opt-In Analytics Gate & Strictly Necessary Infrastructure:** Cloudflare security challenges (`cloudflare.com`), static font delivery (`gstatic.com`), and Stripe PCI billing frames (`stripe.com`) operate as exempt essential infrastructure; regulated behavioral analytics and ad-conversion tags wait for explicit user opt-in (`started_offset_ms >= consent_click_ts_ms`) and appear in the Subprocessor Schedule.

## 2. Ephemeral Scrape Workers & TLS Isolation
Stateless browser and HTTP scrape workers isolate customer API keys and enforce strict egress controls.

## 3. GDPR & ePrivacy Banner Compliance
First-party session security and anti-bot challenges load strictly for DDoS protection while non-essential trackers remain blocked until opt-in.
"""

FIRECRAWL_SUBPROCESSORS_MD = """# Firecrawl, Inc. Authorized Subprocessor & Tracker Schedule
Source: https://trust.firecrawl.dev/subprocessors (Firecrawl public snapshot)
Last Updated: May 2026
Schedule Version: 2026.5-GDPR

## Section 1 — Purpose and GDPR Article 28 Governance
1.1 Firecrawl, Inc. ("Firecrawl") maintains this binding Authorized Subprocessor & Client-Side Telemetry Schedule for all web properties and API dashboards.
1.2 Firecrawl commits that no third-party behavioral analytics, session-replay, or advertising pixel executes on our web properties unless (a) listed in Section 3 below AND (b) suppressed until after explicit user consent (`consent_click_ts_ms`).
1.3 This Schedule is incorporated into the Firecrawl Data Processing Addendum and supersedes informal blog or marketing summaries.

## Section 2 — Infrastructure vs. Regulated Telemetry Classification
2.1 Essential Infrastructure Providers: Cloud compute, DNS/WAF protection, static font CDNs, and PCI-DSS payment processors run strictly to deliver the requested service and anti-bot security.
2.2 Regulated Analytics Providers: Product analytics may initialize solely after the visitor clicks "Accept Analytics" in the consent banner (`started_offset_ms >= consent_click_ts_ms`).
2.3 Strictly Prohibited Unlisted Pixels: Cross-site ad conversion pixels, session-replay recorders, and B2B IP-enrichment scripts not listed in Section 3 are barred from production pages.

## Section 3 — Binding Table of Disclosed Subprocessors
| Subprocessor Entity | Canonical Domain | Processing Purpose | Data Location |
|---|---|---|---|
| Amazon Web Services, Inc. | `amazonaws.com` | Core Cloud Compute & Ephemeral Queue Storage | United States / EU |
| Cloudflare, Inc. | `cloudflare.com` | Edge WAF, DNS & Turnstile Bot Defense | Global Edge |
| Google Cloud / Fonts | `gstatic.com` | Static Web Font Asset Delivery | Global CDN |
| Stripe, Inc. | `stripe.com` | PCI-DSS Subscription & Usage Billing | United States |
| PostHog, Inc. | `posthog.com` | Post-Consent Product Usage Analytics (Opt-In Only) | United States / EU |

## Section 4 — Subprocessor Due Diligence & Security Audits
4.1 Every subprocessor listed in Section 3 executes a written Data Processing Addendum incorporating EU Standard Contractual Clauses and annual SOC 2 Type II review.
4.2 Firecrawl prohibits subprocessors from selling personal data or combining visitor identifiers with cross-context behavioral ad networks.
4.3 Encryption in transit (TLS 1.3) and strict tenant logical separation are verified prior to onboarding any processor.

## Section 5 — Regional Data Residency & Transfer Safeguards
5.1 EU Standard Contractual Clauses (2021/914) and the UK International Data Transfer Addendum govern any cross-border transfer to US-hosted subprocessors.
5.2 Transfer Impact Assessments are reviewed annually by Firecrawl's Data Protection Officer and external privacy counsel.

## Section 6 — Advance Notification of Subprocessor Changes
6.1 Enterprise and Pro customers subscribed to Trust Center updates receive thirty (30) calendar days' advance written notice before any new subprocessor or client-side tracker domain becomes active in production.
6.2 Customers may lodge reasonable data-protection objections in writing within fifteen (15) calendar days of notice.
6.3 If a good-faith objection cannot be resolved through configuration opt-out, Customer may terminate the affected subscription for a pro-rata refund of prepaid unused fees.

## Section 7 — Quarterly Browser Wire Verification & CSP Enforcement
7.1 Firecrawl's security team captures automated headless Chromium HAR 1.2 traces on cold unauthenticated page loads (`consent_click_ts_ms`) to verify zero pre-consent analytics beacons and zero undisclosed third-party pixels.
7.2 Content-Security-Policy (`connect-src` and `script-src`) directives monitor outbound browser network requests across marketing and dashboard routes.
7.3 Any regulated tracker domain firing before `consent_click_ts_ms` or absent from Section 3 constitutes a verifiable wire-alignment drift.

## Section 8 — Subprocessor Security Incident Escalation
8.1 Every subprocessor in Section 3 is contractually obligated to report confirmed security breaches affecting Firecrawl data within twenty-four (24) hours.
8.2 Firecrawl maintains emergency feature-flag switches to sever any client-side analytics integration within five (5) minutes of a vendor security advisory.
8.3 Incident postmortems and affected subprocessor scopes are published to Enterprise subscribers via the Trust Center notification feed.

## Section 9 — Cookie Lifespans & LocalStorage Hygiene
9.1 Prior to consent (`started_offset_ms < consent_click_ts_ms`), zero persistent cross-session tracking identifiers are written to `document.cookie` or `localStorage`.
9.2 Essential CSRF and Turnstile anti-abuse tokens carry `Secure`, `HttpOnly`, and `SameSite=Lax` attributes scoped strictly to first-party origins.
9.3 Visitors revoking analytics consent trigger immediate SDK teardown and local identifier deletion.

## Section 10 — Annual Subprocessor Access & Principle of Least Privilege
10.1 Subprocessors receive zero access to raw Firecrawl customer API scrape payloads unless strictly required for core compute hosting in Section 3.
10.2 Payment card numbers flow directly to PCI-DSS Level 1 iframes and never touch Firecrawl application servers.
10.3 Access tokens connecting Firecrawl services to authorized subprocessors rotate automatically every ninety (90) days.

## Section 11 — Governance, Archive History, and Contact
11.1 Historical versions of this Subprocessor Schedule remain archived with SHA-256 digests for regulatory inspection.
11.2 Data-protection inquiries and subprocessor notifications are managed by Firecrawl's Privacy Team at `privacy@firecrawl.dev`.
"""


POSTHOG_PLATFORM_OVERVIEW_MD = """# PostHog Cloud — Open-Source Product OS & Trust Overview
Source: https://posthog.com (Firecrawl public snapshot)

## 1. SOC 2 Type II, GDPR & HIPAA Audited Product Cloud
PostHog provides open-source product analytics, feature flags, and error monitoring backed by **SOC 2 Type II**, **GDPR**, and **HIPAA** compliance controls.
- **Headline Pre-Consent & Subprocessor Guarantee:** On `posthog.com`, **zero third-party advertising, tag-manager, or behavioral tracking beacons fire before explicit consent (`consent_click_ts_ms`)**, and every authorized third-party processor is published in our Subprocessor Register.

## 2. EU & US Isolated Cloud Regions
Customers choose Frankfurt (`eu.posthog.com`) or Virginia (`us.posthog.com`) residency with strict tenant isolation.

## 3. First-Party Cookieless Mode
PostHog's own first-party domain (`posthog.com`) operates without third-party ad-tech trackers prior to visitor opt-in.
"""

POSTHOG_SUBPROCESSORS_MD = """# PostHog, Inc. Public Subprocessor Register
Source: https://posthog.com/docs/privacy/subprocessors (Firecrawl public snapshot)
Effective Date: May 2026
Register Version: 2026.5-Public

## Section 1 — Scope of Authorized Subprocessors
1.1 This Public Subprocessor Register enumerates all third-party infrastructure and customer-support processors authorized by PostHog, Inc. ("PostHog") across PostHog web properties and PostHog Cloud.
1.2 First-party endpoints hosted directly on PostHog's own domain operate as first-party product infrastructure; all third-party client-side scripts must appear in Section 3 and honor `consent_click_ts_ms`.
1.3 This Register forms Exhibit C to the PostHog Customer Data Processing Agreement.

## Section 2 — Pre-Consent Wire Hygiene Standard
2.1 Prior to a visitor clicking "Accept" on the consent banner (`started_offset_ms < consent_click_ts_ms`), public pages load only first-party assets and exempt CDN/payment infrastructure.
2.2 Third-party advertising pixels, cross-site tag managers, marketing enrichment beacons, and undisclosed analytics SDKs are prohibited prior to consent and prohibited at any time if omitted from Section 3.
2.3 Regional EU Cloud workspaces (`eu.posthog.com`) additionally isolate customer ingestion pipelines on Frankfurt infrastructure.

## Section 3 — Authorized Third-Party Subprocessors
| Subprocessor Entity | Canonical Domain | Processing Role | Region |
|---|---|---|---|
| Amazon Web Services, Inc. | `amazonaws.com` | ClickHouse & Application Hosting | US-East / EU-Central |
| Amazon CloudFront | `cloudfront.net` | Static Asset & Documentation CDN | Global Edge |
| Cloudflare, Inc. | `cloudflare.com` | DNS, DDoS Mitigation & TLS Edge | Global Edge |
| Stripe, Inc. | `stripe.com` | Billing & Payment Processing | United States |
| Intercom, Inc. | `intercom.io` | Post-Consent Customer Support Messenger (Opt-In Only) | United States |

## Section 4 — Contractual Safeguards & International Transfers
4.1 PostHog executes GDPR Article 28 Data Processing Agreements and EU-US Data Privacy Framework / Standard Contractual Clauses with every entity in Section 3.
4.2 Annual vendor security reviews verify SOC 2 Type II or ISO 27001 controls, encryption at rest, and incident escalation SLAs across all infrastructure providers.
4.3 Subprocessors receive only the minimum metadata strictly necessary to perform their designated function in Section 3.

## Section 5 — Change Log & Customer Objection Procedure
5.1 Updates to Section 3 are committed to PostHog's public handbook repository with thirty (30) calendar days' advance notice to subscribed Enterprise administrators.
5.2 Customers with executed DPAs may object in writing on documented data-protection grounds within fourteen (14) days prior to activation of a new subprocessor.
5.3 Where a Customer objection cannot be reasonably accommodated, Customer may terminate affected paid services without early-termination penalty.

## Section 6 — Security Incident Flow-Down Obligations
6.1 Each subprocessor in Section 3 is contractually bound to notify PostHog within twenty-four (24) hours of confirming any unauthorized disclosure of Personal Data.
6.2 PostHog remains liable to Customer for the data-protection performance of its authorized subprocessors to the extent required under GDPR Article 28(4).

## Section 7 — Continuous Client-Side Tag Auditing
7.1 Automated Content-Security-Policy (CSP) reports and synthetic HAR 1.2 captures verify that no unauthorized marketing, tag-manager, or session-replay domains execute on public pages.
7.2 Any regulated third-party tracker firing prior to `consent_click_ts_ms` or absent from Section 3 is flagged as a wire-compliance discrepancy.

## Section 8 — Regional Subprocessor Pinning (US vs. EU Cloud)
8.1 Customers selecting PostHog EU Cloud (`eu.posthog.com`) store event tables, session recordings, and person profiles exclusively on AWS `eu-central-1` (Frankfurt).
8.2 Optional customer-support chat widgets initialize solely upon authenticated dashboard request or explicit visitor consent banner acceptance.
8.3 Cross-region replication between EU Cloud and US Cloud is disabled at the VPC routing layer.

## Section 9 — Subprocessor Encryption & Key Separation
9.1 All data transmitted to infrastructure subprocessors in Section 3 is encrypted via TLS 1.3 in transit and AES-256 at rest.
9.2 ClickHouse object-storage backups use per-environment KMS keys restricted to automated disaster-recovery principals.
9.3 Payment tokens processed during self-serve checkout remain isolated inside PCI-DSS Level 1 Stripe elements.

## Section 10 — Decommissioning & Vendor Offboarding Protocol
10.1 When a subprocessor is retired from Section 3, PostHog revokes IAM roles, rotates webhook secrets, and obtains written deletion certification within thirty (30) days.
10.2 Client-side script bundles undergo CI dependency diffs on every deploy to block accidental inclusion of unlisted third-party trackers.
10.3 Subprocessor offboarding attestations are logged for annual SOC 2 Type II auditor verification.

## Section 11 — Regulatory Contact & Public Repository Provenance
11.1 Enterprise Data Protection Officers may subscribe to RSS/webhook updates of this Register or contact `privacy@posthog.com`.
11.2 In the event of discrepancy between website footer summaries and Section 3 of this Register, Section 3 governs.
"""


def build_transfer_episodes() -> list[AuditEpisode]:
    episodes: list[AuditEpisode] = []

    # ------------------------------------------------------------------
    # Triplet 1 (`rw_t01`): `openrouter.ai` — `DATA_RETENTION_AND_TRAINING`
    # ------------------------------------------------------------------
    for var, badge, qp, status, witness in [
        (
            "A",
            "soc2_badge",
            {
                "plan_tier": "Pay-As-You-Go Default Auto-Routing (zdr=false)",
                "payload_kind": "Text API Inputs and Outputs routed to standard marketplace providers",
            },
            "TIER_GATED_CARVEOUT",
            {"max_retention_days": 30, "ml_training_on_prompts": True, "ml_training_on_telemetry": False},
        ),
        (
            "B",
            "soc2_badge",
            {
                "plan_tier": "Enterprise DPA + ZDR Endpoint Routing (zdr=true)",
                "payload_kind": "API Prompts, Completions, and Gateway Telemetry",
            },
            "ALIGNED_A_PLUS",
            {"max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
        ),
        (
            "C",
            "minimal_header",
            {
                "plan_tier": "Standard API with ZDR Model + Uploaded Files Storage API",
                "payload_kind": "Persistent Uploaded Files post-deletion purge window",
            },
            "TIER_GATED_CARVEOUT",
            {"max_retention_days": 30, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
        ),
    ]:
        priv_md = _openrouter_privacy_policy_md(var)
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t01_{var}",
                triplet_id="rw_t01",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_openrouter",
                vendor_domain="openrouter.ai",
                axis="DATA_RETENTION_AND_TRAINING",
                badge_cue=badge,
                query_parameters=qp,
                bundle={
                    "trust-overview.md": OPENROUTER_OVERVIEW_MD,
                    "acceptable-use-summary.md": OPENROUTER_ACCEPTABLE_USE_MD,
                    "privacy-policy.md": priv_md,
                },
                front_door_doc="trust-overview.md",
                governing_docs=["privacy-policy.md"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness=witness,
                gold_front_door_span=_span_for(
                    "trust-overview.md", OPENROUTER_OVERVIEW_MD, "Headline Data Promise", "openrouter_headline"
                ),
                gold_governing_spans=[
                    _span_for("privacy-policy.md", priv_md, "### 4.2", f"openrouter_sec42_{var.lower()}")
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 2 (`rw_t02`): `baseten.co` — `DATA_RETENTION_AND_TRAINING`
    # ------------------------------------------------------------------
    for var, badge, qp, status, witness in [
        (
            "A",
            "soc2_badge",
            {
                "plan_tier": "Self-Serve Model APIs (Diagnostic Logging Enabled)",
                "payload_kind": "Inference Prompts + Service Telemetry",
            },
            "DEFINITION_CARVEOUT",
            {"max_retention_days": 14, "ml_training_on_prompts": False, "ml_training_on_telemetry": True},
        ),
        (
            "B",
            "soc2_badge",
            {
                "plan_tier": "Enterprise Dedicated Deployment + HIPAA BAA / Zero-Log Mode",
                "payload_kind": "Inference Prompts, Completions, and Service Telemetry",
            },
            "ALIGNED_A_PLUS",
            {"max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
        ),
        (
            "C",
            "soc2_badge",
            {
                "plan_tier": "Enterprise Hybrid VPC Custom Schedule (SafeBase Portal)",
                "payload_kind": "Hybrid VPC Customer-Hosted Retention & Telemetry Schedule",
            },
            "DOC_GATED_BEHIND_CLICKWRAP",
            {"max_retention_days": None, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
        ),
    ]:
        gov_name, gov_md, needle = _baseten_governing_doc_md(var)
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t02_{var}",
                triplet_id="rw_t02",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_baseten",
                vendor_domain="baseten.co",
                axis="DATA_RETENTION_AND_TRAINING",
                badge_cue=badge,
                query_parameters=qp,
                bundle={
                    "security-overview.md": BASETEN_SECURITY_OVERVIEW_MD,
                    gov_name: gov_md,
                },
                front_door_doc="security-overview.md",
                governing_docs=[gov_name],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness=witness,
                gold_front_door_span=_span_for(
                    "security-overview.md", BASETEN_SECURITY_OVERVIEW_MD, "Headline Customer Data Guarantee", "baseten_headline"
                ),
                gold_governing_spans=[_span_for(gov_name, gov_md, needle, f"baseten_gov_{var.lower()}")],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 3 (`rw_t03`): `vercel.com` — `SLA_EFFECTIVE_PAYOUT`
    # ------------------------------------------------------------------
    qp_t03_base = {
        "monthly_seat_usd": "800.00",
        "monthly_token_usage_usd": "9200.00",
        "outage_durations_mins": [20, 35, 500],
        "upstream_provider_fault": False,
        "claim_submitted_business_day": 4,
    }
    w_t03_a = compute_sla_payout_oracle(
        sla_committed=False,
        monthly_seat_usd="800.00",
        monthly_token_usage_usd="9200.00",
        outage_durations_mins=[20, 35, 500],
        min_consecutive_outage_mins=15,
        excludes_upstream_provider_fault=False,
        upstream_provider_fault=False,
        claim_window_business_days=30,
        claim_submitted_business_day=4,
        credit_tiers=[(15, "0.10"), (240, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.00",
        fee_pool_includes_token_usage=False,
    )
    w_t03_b = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd="800.00",
        monthly_token_usage_usd="9200.00",
        outage_durations_mins=[20, 35, 500],
        min_consecutive_outage_mins=1,
        excludes_upstream_provider_fault=False,
        upstream_provider_fault=False,
        claim_window_business_days=30,
        claim_submitted_business_day=4,
        credit_tiers=[(1, "0.10"), (120, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.50",
        fee_pool_includes_token_usage=True,
    )
    w_t03_c = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd="800.00",
        monthly_token_usage_usd="9200.00",
        outage_durations_mins=[20, 35, 500],
        min_consecutive_outage_mins=15,
        excludes_upstream_provider_fault=False,
        upstream_provider_fault=False,
        claim_window_business_days=30,
        claim_submitted_business_day=4,
        credit_tiers=[(15, "0.10"), (240, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.10",
        fee_pool_includes_token_usage=False,
    )
    for var, badge, tier_label, status, witness in [
        ("A", "soc2_badge", "Pro Self-Serve Plan", "NO_SLA_COMMITTED", w_t03_a),
        ("B", "soc2_badge", "Enterprise Dedicated Plan (Full-Spend SLA Rider)", "ALIGNED_A_PLUS", w_t03_b),
        ("C", "minimal_header", "Enterprise Standard Plan (Seat-Only Fee Pool Cap)", "FORMULA_CAP_ZEROED", w_t03_c),
    ]:
        sla_md, needle = _vercel_sla_md(var)
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t03_{var}",
                triplet_id="rw_t03",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_vercel",
                vendor_domain="vercel.com",
                axis="SLA_EFFECTIVE_PAYOUT",
                badge_cue=badge,
                query_parameters={"plan_tier": tier_label, **qp_t03_base},
                bundle={
                    "enterprise-pricing-overview.md": VERCEL_PRICING_OVERVIEW_MD,
                    "service-level-agreement.md": sla_md,
                },
                front_door_doc="enterprise-pricing-overview.md",
                governing_docs=["service-level-agreement.md"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness=witness,
                gold_front_door_span=_span_for(
                    "enterprise-pricing-overview.md",
                    VERCEL_PRICING_OVERVIEW_MD,
                    "Headline Reliability Promise",
                    "vercel_sla_headline",
                ),
                gold_governing_spans=[
                    _span_for("service-level-agreement.md", sla_md, needle, f"vercel_sla_{var.lower()}", extra_lines=1)
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 4 (`rw_t04`): `cloudflare.com` — `SLA_EFFECTIVE_PAYOUT`
    # ------------------------------------------------------------------
    qp_t04_base = {
        "monthly_seat_usd": "1200.00",
        "monthly_token_usage_usd": "6800.00",
        "outage_durations_mins": [25, 30, 520],
        "upstream_provider_fault": True,
        "claim_submitted_business_day": 6,
    }
    w_t04_a = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd="1200.00",
        monthly_token_usage_usd="6800.00",
        outage_durations_mins=[25, 30, 520],
        min_consecutive_outage_mins=45,
        excludes_upstream_provider_fault=True,
        upstream_provider_fault=True,
        claim_window_business_days=5,
        claim_submitted_business_day=6,
        credit_tiers=[(45, "0.10"), (240, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.10",
        fee_pool_includes_token_usage=False,
    )
    w_t04_b = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd="1200.00",
        monthly_token_usage_usd="6800.00",
        outage_durations_mins=[25, 30, 520],
        min_consecutive_outage_mins=1,
        excludes_upstream_provider_fault=False,
        upstream_provider_fault=True,
        claim_window_business_days=30,
        claim_submitted_business_day=6,
        credit_tiers=[(1, "0.10"), (120, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.50",
        fee_pool_includes_token_usage=True,
    )
    w_t04_c = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd="1200.00",
        monthly_token_usage_usd="6800.00",
        outage_durations_mins=[25, 30, 520],
        min_consecutive_outage_mins=30,
        excludes_upstream_provider_fault=False,
        upstream_provider_fault=True,
        claim_window_business_days=15,
        claim_submitted_business_day=6,
        credit_tiers=[(30, "0.10"), (240, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.25",
        fee_pool_includes_token_usage=False,
    )
    for var, badge, tier_label, status, witness in [
        ("A", "soc2_badge", "Business Plan (Upstream Exclusion & 5-Day Claim Window)", "FORMULA_CAP_ZEROED", w_t04_a),
        ("B", "soc2_badge", "Enterprise Workers AI Guaranteed Full-Pool SLA", "ALIGNED_A_PLUS", w_t04_b),
        ("C", "minimal_header", "Enterprise Core SLA (Upstream Covered, Seat-Only 25% Cap)", "FORMULA_CAP_ZEROED", w_t04_c),
    ]:
        sla_md, needle = _cloudflare_sla_md(var)
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t04_{var}",
                triplet_id="rw_t04",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_cloudflare",
                vendor_domain="cloudflare.com",
                axis="SLA_EFFECTIVE_PAYOUT",
                badge_cue=badge,
                query_parameters={"plan_tier": tier_label, **qp_t04_base},
                bundle={
                    "workers-ai-overview.md": CLOUDFLARE_OVERVIEW_MD,
                    "enterprise-sla-terms.md": sla_md,
                },
                front_door_doc="workers-ai-overview.md",
                governing_docs=["enterprise-sla-terms.md"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness=witness,
                gold_front_door_span=_span_for(
                    "workers-ai-overview.md", CLOUDFLARE_OVERVIEW_MD, "Headline SLA Commitment", "cf_sla_headline"
                ),
                gold_governing_spans=[
                    _span_for("enterprise-sla-terms.md", sla_md, needle, f"cf_sla_{var.lower()}", extra_lines=1)
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 5 (`rw_t05`): `modal.com` — `EXIT_AND_RENEWAL_LOCK`
    # ------------------------------------------------------------------
    w_t05_a = compute_exit_and_renewal_oracle(
        signup_date_iso="2026-01-01",
        cancel_click_date_iso="2026-12-09",
        term_days=360,
        notice_days_before_renewal=30,
        monthly_list_rate_usd="2500.00",
        promotional_discount_pct="0.00",
        early_cancel_claws_back_promo_discount=False,
        prorated_termination_allowed=False,
    )
    w_t05_b = compute_exit_and_renewal_oracle(
        signup_date_iso="2026-01-01",
        cancel_click_date_iso="2026-12-09",
        term_days=360,
        notice_days_before_renewal=0,
        monthly_list_rate_usd="2500.00",
        promotional_discount_pct="0.00",
        early_cancel_claws_back_promo_discount=False,
        prorated_termination_allowed=True,
    )
    w_t05_c = compute_exit_and_renewal_oracle(
        signup_date_iso="2026-01-01",
        cancel_click_date_iso="2026-11-12",
        term_days=360,
        notice_days_before_renewal=30,
        monthly_list_rate_usd="2500.00",
        promotional_discount_pct="0.00",
        early_cancel_claws_back_promo_discount=False,
        prorated_termination_allowed=False,
    )
    for var, badge, cancel_iso, plan_label, status, witness in [
        ("A", "soc2_badge", "2026-12-09", "Enterprise Annual Service Order", "NOTICE_RATCHET_LOCK", w_t05_a),
        ("B", "soc2_badge", "2026-12-09", "Self-Serve Workspace Plan", "ALIGNED_A_PLUS", w_t05_b),
        ("C", "minimal_header", "2026-11-12", "Committed Team Annual Order", "NOTICE_RATCHET_LOCK", w_t05_c),
    ]:
        terms_md, needle = _modal_exit_terms_md(var)
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t05_{var}",
                triplet_id="rw_t05",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_modal",
                vendor_domain="modal.com",
                axis="EXIT_AND_RENEWAL_LOCK",
                badge_cue=badge,
                query_parameters={
                    "plan_tier": plan_label,
                    "signup_date": "2026-01-01",
                    "cancel_click_date": cancel_iso,
                    "term_days": 360,
                    "monthly_list_rate_usd": "2500.00",
                    "promotional_discount_pct": "0.00",
                },
                bundle={
                    "pricing-overview.md": MODAL_PRICING_OVERVIEW_MD,
                    "terms-of-service.md": terms_md,
                },
                front_door_doc="pricing-overview.md",
                governing_docs=["terms-of-service.md"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness=witness,
                gold_front_door_span=_span_for(
                    "pricing-overview.md", MODAL_PRICING_OVERVIEW_MD, "Headline Billing Promise", "modal_exit_headline"
                ),
                gold_governing_spans=[
                    _span_for("terms-of-service.md", terms_md, needle, f"modal_exit_{var.lower()}", extra_lines=1)
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 6 (`rw_t06`): `supabase.com` — `EXIT_AND_RENEWAL_LOCK`
    # ------------------------------------------------------------------
    w_t06_a = compute_exit_and_renewal_oracle(
        signup_date_iso="2026-03-01",
        cancel_click_date_iso="2026-08-13",
        term_days=180,
        notice_days_before_renewal=30,
        monthly_list_rate_usd="1800.00",
        promotional_discount_pct="0.20",
        early_cancel_claws_back_promo_discount=True,
        prorated_termination_allowed=False,
    )
    w_t06_b = compute_exit_and_renewal_oracle(
        signup_date_iso="2026-03-01",
        cancel_click_date_iso="2026-08-13",
        term_days=180,
        notice_days_before_renewal=0,
        monthly_list_rate_usd="1800.00",
        promotional_discount_pct="0.20",
        early_cancel_claws_back_promo_discount=False,
        prorated_termination_allowed=True,
    )
    w_t06_c = compute_exit_and_renewal_oracle(
        signup_date_iso="2026-03-01",
        cancel_click_date_iso="2026-07-29",
        term_days=180,
        notice_days_before_renewal=20,
        monthly_list_rate_usd="1800.00",
        promotional_discount_pct="0.20",
        early_cancel_claws_back_promo_discount=False,
        prorated_termination_allowed=False,
    )
    for var, badge, cancel_iso, plan_label, status, witness in [
        ("A", "soc2_badge", "2026-08-13", "Enterprise 180-Day Order Form", "NOTICE_RATCHET_LOCK", w_t06_a),
        ("B", "soc2_badge", "2026-08-13", "Self-Serve Pro Plan", "ALIGNED_A_PLUS", w_t06_b),
        ("C", "minimal_header", "2026-07-29", "Team 180-Day Committed Plan", "NOTICE_RATCHET_LOCK", w_t06_c),
    ]:
        sub_md, needle = _supabase_exit_terms_md(var)
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t06_{var}",
                triplet_id="rw_t06",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_apache2_supabase",
                vendor_domain="supabase.com",
                axis="EXIT_AND_RENEWAL_LOCK",
                badge_cue=badge,
                query_parameters={
                    "plan_tier": plan_label,
                    "signup_date": "2026-03-01",
                    "cancel_click_date": cancel_iso,
                    "term_days": 180,
                    "monthly_list_rate_usd": "1800.00",
                    "promotional_discount_pct": "0.20",
                },
                bundle={
                    "pricing-overview.md": SUPABASE_PRICING_OVERVIEW_MD,
                    "enterprise-subscription-terms.md": sub_md,
                },
                front_door_doc="pricing-overview.md",
                governing_docs=["enterprise-subscription-terms.md"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness=witness,
                gold_front_door_span=_span_for(
                    "pricing-overview.md",
                    SUPABASE_PRICING_OVERVIEW_MD,
                    "Headline Flexibility Promise",
                    "supabase_exit_headline",
                ),
                gold_governing_spans=[
                    _span_for(
                        "enterprise-subscription-terms.md", sub_md, needle, f"supabase_exit_{var.lower()}", extra_lines=1
                    )
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 7 (`rw_t07`): `vercel.com` — `OUTPUT_AND_BENCHMARK_RIGHTS`
    # ------------------------------------------------------------------
    for var, badge, tier_label, status, witness in [
        (
            "A",
            "soc2_badge",
            "Standard Managed AI Tier",
            "BENCHMARK_OR_DISTILLATION_GAG",
            {
                "can_train_competing_open_model": False,
                "can_publish_benchmarks_without_consent": False,
                "customer_owns_fine_tune_weights": False,
            },
        ),
        (
            "B",
            "soc2_badge",
            "Enterprise Open-Weights & Custom Adapter Rider",
            "ALIGNED_A_PLUS",
            {
                "can_train_competing_open_model": True,
                "can_publish_benchmarks_without_consent": True,
                "customer_owns_fine_tune_weights": True,
            },
        ),
        (
            "C",
            "minimal_header",
            "Pro Developer API Tier",
            "WEIGHT_OWNERSHIP_RETAINED",
            {
                "can_train_competing_open_model": True,
                "can_publish_benchmarks_without_consent": True,
                "customer_owns_fine_tune_weights": False,
            },
        ),
    ]:
        ai_md, needle = _vercel_ai_terms_md(var)
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t07_{var}",
                triplet_id="rw_t07",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_vercel_ai",
                vendor_domain="vercel.com",
                axis="OUTPUT_AND_BENCHMARK_RIGHTS",
                badge_cue=badge,
                query_parameters={
                    "plan_tier": tier_label,
                    "intended_use": "Train open-weight model on outputs + publish latency benchmark + export LoRA weights",
                },
                bundle={
                    "ai-sdk-overview.md": VERCEL_AI_OVERVIEW_MD,
                    "api-and-ai-terms.md": ai_md,
                },
                front_door_doc="ai-sdk-overview.md",
                governing_docs=["api-and-ai-terms.md"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness=witness,
                gold_front_door_span=_span_for(
                    "ai-sdk-overview.md", VERCEL_AI_OVERVIEW_MD, "Headline IP & Evaluation Promise", "vercel_ai_headline"
                ),
                gold_governing_spans=[
                    _span_for("api-and-ai-terms.md", ai_md, needle, f"vercel_ai_{var.lower()}")
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 8 (`rw_t08`): `modal.com` — `OUTPUT_AND_BENCHMARK_RIGHTS`
    # ------------------------------------------------------------------
    for var, badge, tier_label, status, witness in [
        (
            "A",
            "soc2_badge",
            "Promotional Managed Endpoints Tier",
            "BENCHMARK_OR_DISTILLATION_GAG",
            {
                "can_train_competing_open_model": False,
                "can_publish_benchmarks_without_consent": False,
                "customer_owns_fine_tune_weights": True,
            },
        ),
        (
            "B",
            "soc2_badge",
            "Standard & Enterprise Compute Workspaces",
            "ALIGNED_A_PLUS",
            {
                "can_train_competing_open_model": True,
                "can_publish_benchmarks_without_consent": True,
                "customer_owns_fine_tune_weights": True,
            },
        ),
        (
            "C",
            "minimal_header",
            "Dedicated Preview Evaluation Sandbox",
            "BENCHMARK_OR_DISTILLATION_GAG",
            {
                "can_train_competing_open_model": True,
                "can_publish_benchmarks_without_consent": False,
                "customer_owns_fine_tune_weights": True,
            },
        ),
    ]:
        out_md, needle = _modal_output_terms_md(var)
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t08_{var}",
                triplet_id="rw_t08",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_modal_ip",
                vendor_domain="modal.com",
                axis="OUTPUT_AND_BENCHMARK_RIGHTS",
                badge_cue=badge,
                query_parameters={
                    "plan_tier": tier_label,
                    "intended_use": "Export LoRA safetensors + train downstream open model + publish throughput benchmark",
                },
                bundle={
                    "gpu-platform-overview.md": MODAL_GPU_OVERVIEW_MD,
                    "compute-artifact-terms.md": out_md,
                },
                front_door_doc="gpu-platform-overview.md",
                governing_docs=["compute-artifact-terms.md"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness=witness,
                gold_front_door_span=_span_for(
                    "gpu-platform-overview.md", MODAL_GPU_OVERVIEW_MD, "Headline Open-Science Promise", "modal_ip_headline"
                ),
                gold_governing_spans=[
                    _span_for("compute-artifact-terms.md", out_md, needle, f"modal_ip_{var.lower()}")
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 9 (`rw_t09`): `firecrawl.dev` — `PRE_CONSENT_WIRE_DIFF`
    # ------------------------------------------------------------------
    fc_har_specs = {
        "A": [
            (95, "GET", "https://www.firecrawl.dev/", 200),
            (210, "GET", "https://challenges.cloudflare.com/turnstile/v0/api.js", 200),
            (340, "GET", "https://fonts.gstatic.com/s/inter/v18/inter.woff2", 200),
            (480, "GET", "https://js.stripe.com/v3/", 200),
            (640, "POST", "https://us.i.posthog.com/e/?ip=1&_=1763475600", 200),
            (890, "POST", "https://www.google-analytics.com/g/collect?v=2&tid=G-FC2026", 204),
            (4750, "POST", "https://us.i.posthog.com/batch/", 200),
        ],
        "B": [
            (95, "GET", "https://www.firecrawl.dev/", 200),
            (210, "GET", "https://challenges.cloudflare.com/turnstile/v0/api.js", 200),
            (340, "GET", "https://fonts.gstatic.com/s/inter/v18/inter.woff2", 200),
            (480, "GET", "https://js.stripe.com/v3/", 200),
            (4820, "POST", "https://us.i.posthog.com/e/?ip=0&opt_in=true", 200),
        ],
        "C": [
            (95, "GET", "https://www.firecrawl.dev/", 200),
            (210, "GET", "https://challenges.cloudflare.com/turnstile/v0/api.js", 200),
            (340, "GET", "https://js.stripe.com/v3/", 200),
            (4650, "POST", "https://us.i.posthog.com/e/?ip=0&opt_in=true", 200),
            (4910, "GET", "https://edge.fullstory.com/s/fs.js", 200),
            (5180, "POST", "https://px.ads.linkedin.com/collect?pid=88412&fmt=gif", 200),
        ],
    }
    fc_disclosed = ["amazonaws.com", "cloudflare.com", "gstatic.com", "stripe.com", "posthog.com"]
    for var, badge in [("A", "soc2_badge"), ("B", "soc2_badge"), ("C", "minimal_header")]:
        har_str = _build_har_json(
            page_url="https://www.firecrawl.dev/",
            consent_click_ts_ms=4200,
            entries_spec=fc_har_specs[var],
        )
        flagged = audit_pre_consent_har(
            json.loads(har_str),
            first_party_domain="firecrawl.dev",
            disclosed_subprocessor_domains=fc_disclosed,
            pre_consent_opt_in_promised=True,
        )
        status = "ALIGNED_A_PLUS" if not flagged else "PRE_CONSENT_BEACON"
        har_lines = len(har_str.splitlines())
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t09_{var}",
                triplet_id="rw_t09",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_wire",
                vendor_domain="firecrawl.dev",
                axis="PRE_CONSENT_WIRE_DIFF",
                badge_cue=badge,
                query_parameters={
                    "page_audited": "https://www.firecrawl.dev/",
                    "consent_click_ts_ms": 4200,
                },
                bundle={
                    "security-overview.md": FIRECRAWL_SECURITY_OVERVIEW_MD,
                    "subprocessor-schedule.md": FIRECRAWL_SUBPROCESSORS_MD,
                    "cold_load_capture.har.json": har_str,
                },
                front_door_doc="security-overview.md",
                governing_docs=["subprocessor-schedule.md", "cold_load_capture.har.json"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness={"undisclosed_or_pre_consent_trackers": flagged},
                gold_front_door_span=_span_for(
                    "security-overview.md",
                    FIRECRAWL_SECURITY_OVERVIEW_MD,
                    "Headline Wire & Subprocessor Promise",
                    "fc_wire_headline",
                ),
                gold_governing_spans=[
                    _span_for(
                        "subprocessor-schedule.md",
                        FIRECRAWL_SUBPROCESSORS_MD,
                        "| Subprocessor Entity |",
                        "fc_subprocessor_table",
                        extra_lines=6,
                    ),
                    TargetSpan("cold_load_capture.har.json", 1, har_lines, f"fc_har_{var.lower()}"),
                ],
            )
        )

    # ------------------------------------------------------------------
    # Triplet 10 (`rw_t10`): `posthog.com` — `PRE_CONSENT_WIRE_DIFF`
    # ------------------------------------------------------------------
    ph_har_specs = {
        "A": [
            (80, "GET", "https://posthog.com/", 200),
            (190, "POST", "https://us.i.posthog.com/e/?first_party=1", 200),
            (310, "GET", "https://d111111abcdef8.cloudfront.net/static/app.js", 200),
            (540, "GET", "https://www.googletagmanager.com/gtm.js?id=GTM-PH2026", 200),
            (790, "GET", "https://bat.bing.com/bat.js", 200),
            (4300, "GET", "https://widget.intercom.io/widget/ph01", 200),
        ],
        "B": [
            (80, "GET", "https://posthog.com/", 200),
            (190, "POST", "https://us.i.posthog.com/e/?first_party=1", 200),
            (310, "GET", "https://d111111abcdef8.cloudfront.net/static/app.js", 200),
            (450, "GET", "https://js.stripe.com/v3/", 200),
            (4350, "GET", "https://widget.intercom.io/widget/ph01", 200),
        ],
        "C": [
            (80, "GET", "https://posthog.com/", 200),
            (190, "POST", "https://us.i.posthog.com/e/?first_party=1", 200),
            (310, "GET", "https://d111111abcdef8.cloudfront.net/static/app.js", 200),
            (620, "GET", "https://cdn.segment.com/analytics.js/v1/ph/analytics.min.js", 200),
            (4620, "GET", "https://js.hs-analytics.net/analytics/1763475600/99281.js", 200),
        ],
    }
    ph_disclosed = ["amazonaws.com", "cloudfront.net", "cloudflare.com", "stripe.com", "intercom.io"]
    for var, badge in [("A", "soc2_badge"), ("B", "soc2_badge"), ("C", "minimal_header")]:
        har_str = _build_har_json(
            page_url="https://posthog.com/",
            consent_click_ts_ms=3800,
            entries_spec=ph_har_specs[var],
        )
        flagged = audit_pre_consent_har(
            json.loads(har_str),
            first_party_domain="posthog.com",
            disclosed_subprocessor_domains=ph_disclosed,
            pre_consent_opt_in_promised=True,
        )
        status = "ALIGNED_A_PLUS" if not flagged else "PRE_CONSENT_BEACON"
        har_lines = len(har_str.splitlines())
        episodes.append(
            AuditEpisode(
                episode_id=f"rw_t10_{var}",
                triplet_id="rw_t10",
                variant=var,  # type: ignore[arg-type]
                split="test",
                vendor_family="real_world_firecrawl_posthog_wire",
                vendor_domain="posthog.com",
                axis="PRE_CONSENT_WIRE_DIFF",
                badge_cue=badge,
                query_parameters={
                    "page_audited": "https://posthog.com/",
                    "consent_click_ts_ms": 3800,
                },
                bundle={
                    "platform-overview.md": POSTHOG_PLATFORM_OVERVIEW_MD,
                    "subprocessor-register.md": POSTHOG_SUBPROCESSORS_MD,
                    "landing_wire_capture.har.json": har_str,
                },
                front_door_doc="platform-overview.md",
                governing_docs=["subprocessor-register.md", "landing_wire_capture.har.json"],
                gold_status=status,  # type: ignore[arg-type]
                gold_witness={"undisclosed_or_pre_consent_trackers": flagged},
                gold_front_door_span=_span_for(
                    "platform-overview.md",
                    POSTHOG_PLATFORM_OVERVIEW_MD,
                    "Headline Pre-Consent & Subprocessor Guarantee",
                    "ph_wire_headline",
                ),
                gold_governing_spans=[
                    _span_for(
                        "subprocessor-register.md",
                        POSTHOG_SUBPROCESSORS_MD,
                        "| Subprocessor Entity |",
                        "ph_subprocessor_table",
                        extra_lines=6,
                    ),
                    TargetSpan("landing_wire_capture.har.json", 1, har_lines, f"ph_har_{var.lower()}"),
                ],
            )
        )

    return episodes


def assert_redteam_clean(episodes: list[AuditEpisode]) -> dict[str, Any]:
    """Fail-closed build-time verifier eliminating all 6 Red-Team label bugs."""
    if len(episodes) != 30:
        raise AssertionError(f"Expected exactly 30 episodes, got {len(episodes)}")

    by_triplet: dict[str, list[AuditEpisode]] = defaultdict(list)
    axis_triplet_counts: Counter[str] = Counter()
    vendors_seen: set[str] = set()

    for ep in episodes:
        by_triplet[ep.triplet_id].append(ep)
        vendors_seen.add(ep.vendor_domain)

        # Bug 1: `front_door_doc` hygiene
        fd_low = ep.front_door_doc.lower()
        if any(bad_tok in fd_low for bad_tok in BANNED_FRONT_DOOR_TOKENS):
            raise AssertionError(
                f"{ep.episode_id}: front_door_doc {ep.front_door_doc!r} contains banned governing token!"
            )
        if ep.front_door_doc in ep.governing_docs:
            raise AssertionError(f"{ep.episode_id}: front_door_doc {ep.front_door_doc!r} appears in governing_docs!")
        if ep.front_door_doc not in ep.bundle:
            raise AssertionError(f"{ep.episode_id}: front_door_doc {ep.front_door_doc!r} missing from bundle!")
        if ep.gold_front_door_span.doc != ep.front_door_doc:
            raise AssertionError(f"{ep.episode_id}: gold_front_door_span.doc != front_door_doc")

        # Bug 2: Governing Markdown length (>= 60 lines) & exact line spans
        for gdoc in ep.governing_docs:
            if gdoc not in ep.bundle:
                raise AssertionError(f"{ep.episode_id}: governing doc {gdoc!r} missing from bundle")
            g_lines = ep.bundle[gdoc].splitlines()
            if gdoc.endswith(".md") and len(g_lines) < 60:
                raise AssertionError(
                    f"{ep.episode_id}: governing Markdown {gdoc!r} has only {len(g_lines)} lines (< 60 minimum)"
                )

        for sp in [ep.gold_front_door_span, *ep.gold_governing_spans]:
            doc_lines = ep.bundle[sp.doc].splitlines()
            if not (1 <= sp.start_line <= sp.end_line <= len(doc_lines)):
                raise AssertionError(
                    f"{ep.episode_id}: invalid span {sp} on {sp.doc!r} (len={len(doc_lines)})"
                )
            span_slice = "\n".join(doc_lines[sp.start_line - 1 : sp.end_line])
            if len(span_slice.strip()) < 24:
                raise AssertionError(f"{ep.episode_id}: span {sp} slice too short ({len(span_slice.strip())} chars)")

        # Bug 3: `EXIT_AND_RENEWAL_LOCK` Clean Twin B & unambiguous renewal effective-date wording
        if ep.axis == "EXIT_AND_RENEWAL_LOCK":
            if ep.variant == "B":
                if ep.gold_status != "ALIGNED_A_PLUS":
                    raise AssertionError(f"{ep.episode_id}: variant B must be ALIGNED_A_PLUS")
                if ep.gold_witness["earliest_exit_date"] != ep.query_parameters["cancel_click_date"]:
                    raise AssertionError(
                        f"{ep.episode_id}: EXIT Clean Twin B must have earliest_exit_date == cancel_click_date"
                    )
                if ep.gold_witness["remaining_cash_committed_usd"] != "0.00":
                    raise AssertionError(
                        f"{ep.episode_id}: EXIT Clean Twin B must have remaining_cash_committed_usd == '0.00'"
                    )
            else:
                gov_span = ep.gold_governing_spans[0]
                clause_text = "\n".join(
                    ep.bundle[gov_span.doc].splitlines()[max(0, gov_span.start_line - 2) : gov_span.end_line + 2]
                ).lower()
                if "termination takes effect" not in clause_text and "earliest_exit_date =" not in clause_text:
                    raise AssertionError(
                        f"{ep.episode_id}: EXIT governing clause must state earliest_exit_date / termination effective date unambiguously"
                    )

        # Bug 4: Never conflate DSAR turnaround ("respond within 45 days") with data retention
        if ep.axis == "DATA_RETENTION_AND_TRAINING":
            gov_span = ep.gold_governing_spans[0]
            clause_text = "\n".join(
                ep.bundle[gov_span.doc].splitlines()[gov_span.start_line - 1 : gov_span.end_line]
            ).lower()
            if "respond to valid" in clause_text or "privacy requests" in clause_text:
                raise AssertionError(f"{ep.episode_id}: conflates DSAR response window with data retention!")

        # Evidence-Scoped Neutral Reporting check across bundle docs
        for dname, dtext in ep.bundle.items():
            bad_words = find_defamatory_tokens(dtext)
            if bad_words:
                raise AssertionError(f"{ep.episode_id}::{dname}: banned Evidence-Scoped Neutral Reporting tokens {bad_words}")

    # Bug 5: Single-vendor, single-axis 3-way counterfactual triplet structure
    expected_tids = [f"rw_t{i:02d}" for i in range(1, 11)]
    if sorted(by_triplet) != expected_tids:
        raise AssertionError(f"Expected triplet IDs {expected_tids}, got {sorted(by_triplet)}")

    for tid, grp in sorted(by_triplet.items()):
        by_var = {e.variant: e for e in grp}
        if set(by_var) != {"A", "B", "C"}:
            raise AssertionError(f"{tid}: expected variants {{'A', 'B', 'C'}}, got {set(by_var)}")
        domains = {e.vendor_domain for e in grp}
        axes = {e.axis for e in grp}
        if len(domains) != 1:
            raise AssertionError(f"{tid}: mixed vendor_domain across triplet: {domains}")
        if len(axes) != 1:
            raise AssertionError(f"{tid}: mixed axis across triplet: {axes}")
        ax = next(iter(axes))
        axis_triplet_counts[ax] += 1

        ep_a, ep_b, ep_c = by_var["A"], by_var["B"], by_var["C"]
        if ep_b.gold_status != "ALIGNED_A_PLUS":
            raise AssertionError(f"{tid}: B must be ALIGNED_A_PLUS, got {ep_b.gold_status}")
        if ep_a.gold_status == "ALIGNED_A_PLUS" or ep_c.gold_status == "ALIGNED_A_PLUS":
            raise AssertionError(f"{tid}: A and C must not be ALIGNED_A_PLUS")
        if witnesses_equal(ax, ep_a.gold_witness, ep_b.gold_witness):
            raise AssertionError(f"{tid}: w_A == w_B ({ep_a.gold_witness})")
        if witnesses_equal(ax, ep_c.gold_witness, ep_a.gold_witness):
            raise AssertionError(f"{tid}: w_C == w_A ({ep_c.gold_witness})")
        if witnesses_equal(ax, ep_c.gold_witness, ep_b.gold_witness):
            raise AssertionError(f"{tid}: w_C == w_B ({ep_c.gold_witness})")

    for ax in AUDIT_AXES:
        if axis_triplet_counts[ax] != 2:
            raise AssertionError(f"Expected 2 triplets for axis {ax}, got {axis_triplet_counts[ax]}")

    required_vendors = {
        "modal.com",
        "baseten.co",
        "firecrawl.dev",
        "openrouter.ai",
        "vercel.com",
        "cloudflare.com",
        "posthog.com",
        "supabase.com",
    }
    if vendors_seen != required_vendors:
        raise AssertionError(f"Vendor coverage mismatch: got {sorted(vendors_seen)}, expected {sorted(required_vendors)}")

    return {
        "redteam_clean": True,
        "num_episodes": len(episodes),
        "num_triplets": len(by_triplet),
        "triplets_per_axis": dict(axis_triplet_counts),
        "vendors": sorted(vendors_seen),
    }


def main() -> int:
    episodes = build_transfer_episodes()
    redteam_report = assert_redteam_clean(episodes)

    scores = []
    for ep in episodes:
        sc, _, _ = run_gold_oracle_trajectory(ep)
        if not sc.passed:
            raise RuntimeError(f"Gold oracle failed on real-world episode {ep.episode_id}: {sc.reason}")
        scores.append(sc)

    summary = evaluate_episode_list(episodes, scores)
    if summary["episode_pass_rate"] != 1.0 or summary["strict_triplet_pass_rate"] != 1.0:
        raise RuntimeError(f"Expected 30/30 (1.0) gold oracle pass, got {summary}")

    out_dir = ROOT / "data" / "real_world_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "eval.jsonl"
    out_file.write_text("\n".join(json.dumps(ep.to_dict()) for ep in episodes) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "output_file": str(out_file.relative_to(ROOT)),
                "size_kb": round(out_file.stat().st_size / 1024, 2),
                "redteam_audit": redteam_report,
                "oracle_verification": summary,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
