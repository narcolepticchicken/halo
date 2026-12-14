"""Canonical corporate profiles for CarveoutBench with strict zero-vendor-overlap splits.

Every vendor has a single consistent corporate identity (entity name, formation
jurisdiction, street headquarters, governing venue, DPO/legal notice addresses,
and product vertical) used identically across every document in its bundle,
satisfying the strict zero-Mad-Libs authenticity standard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


SplitName = Literal["train", "val", "test"]


@dataclass(frozen=True)
class VendorProfile:
    family_id: str
    legal_name: str
    domain: str
    vertical: str
    formation_state: str
    hq_address: str
    governing_law_state: str
    governing_venue: str
    dpo_email: str
    legal_email: str
    product_name: str
    split: SplitName
    is_canary: bool = False


def _make_vendor(
    family_id: str,
    legal_name: str,
    domain: str,
    vertical: str,
    jurisdiction_kind: int,
    hq_address: str,
    product_name: str,
    split: SplitName,
    *,
    is_canary: bool = False,
) -> VendorProfile:
    if jurisdiction_kind == 0:
        f_state = "Delaware"
        gov_state = "State of Delaware"
        venue = "state and federal courts located in New Castle County, Delaware"
    elif jurisdiction_kind == 1:
        f_state = "Delaware"
        gov_state = "State of California"
        venue = "state and federal courts located in San Francisco County, California"
    else:
        f_state = "Delaware"
        gov_state = "State of New York"
        venue = "state and federal courts located in New York County, New York"

    return VendorProfile(
        family_id=family_id,
        legal_name=legal_name,
        domain=domain,
        vertical=vertical,
        formation_state=f_state,
        hq_address=hq_address,
        governing_law_state=gov_state,
        governing_venue=venue,
        dpo_email=f"dpo@{domain}",
        legal_email=f"legal@{domain}",
        product_name=product_name,
        split=split,
        is_canary=is_canary,
    )


# ---------------------------------------------------------------------------
# Held-Out TEST Split (10 Vendor Families — includes 3 self-owned canary domains)
# ---------------------------------------------------------------------------
TEST_VENDORS: tuple[VendorProfile, ...] = (
    _make_vendor(
        "vaultcode",
        "VaultCode, Inc.",
        "vaultcode.dev",
        "Agentic Coding IDE & Cloud Repo Indexer",
        1,
        "548 Market Street, Suite 41200, San Francisco, CA 94104",
        "VaultCode Studio",
        "test",
        is_canary=True,
    ),
    _make_vendor(
        "pulsecloud",
        "PulseCloud Systems, Inc.",
        "pulsecloud.dev",
        "Serverless GPU & Token Inference Gateway",
        0,
        "1209 Orange Street, Wilmington, DE 19801",
        "PulseCloud Inference Mesh",
        "test",
        is_canary=True,
    ),
    _make_vendor(
        "agentgrid",
        "AgentGrid Labs, Inc.",
        "agentgrid.dev",
        "Multi-Agent Workflow & Browser Sandbox Cloud",
        2,
        "228 Park Avenue South, Suite 79410, New York, NY 10003",
        "AgentGrid Runtime",
        "test",
        is_canary=True,
    ),
    _make_vendor(
        "veritasvec",
        "VeritasVector Technologies, Inc.",
        "veritasvector.io",
        "Managed Hybrid Vector & Graph Retrieval Engine",
        1,
        "300 Mission Street, 16th Floor, San Francisco, CA 94105",
        "VeritasDB Cloud",
        "test",
    ),
    _make_vendor(
        "chronotrace",
        "ChronoTrace Observability, Inc.",
        "chronotrace.ai",
        "LLM Trace Telemetry & Prompt Evaluation Platform",
        2,
        "450 Lexington Avenue, 14th Floor, New York, NY 10017",
        "ChronoTrace Core",
        "test",
    ),
    _make_vendor(
        "kestrelvoice",
        "Kestrel Speech & Audio, Inc.",
        "kestrelvoice.ai",
        "Low-Latency Neural Voice Synthesis & ASR API",
        1,
        "650 California Street, Suite 1900, San Francisco, CA 94108",
        "Kestrel Realtime Voice",
        "test",
    ),
    _make_vendor(
        "meridianfin",
        "Meridian Ledger Automation, Inc.",
        "meridianledger.io",
        "Autonomous AP/AR Reconciliation & Spend Control SaaS",
        2,
        "100 Crosby Street, Suite 402, New York, NY 10012",
        "Meridian Close",
        "test",
    ),
    _make_vendor(
        "cobaltci",
        "Cobalt Build Systems, Inc.",
        "cobaltci.dev",
        "Ephemeral MicroVM CI Runners & Artifact Cache",
        0,
        "800 North King Street, Suite 304, Wilmington, DE 19801",
        "Cobalt Fleet",
        "test",
    ),
    _make_vendor(
        "prismcanvas",
        "PrismCanvas Design Systems, Inc.",
        "prismcanvas.app",
        "Generative UI Wireframe & React Component Compiler",
        1,
        "185 Berry Street, Suite 5000, San Francisco, CA 94107",
        "PrismCanvas Pro",
        "test",
    ),
    _make_vendor(
        "helioquery",
        "HelioQuery Data Systems, Inc.",
        "helioquery.cloud",
        "Serverless Columnar SQL & Warehouse Copilot",
        0,
        "251 Little Falls Drive, Wilmington, DE 19808",
        "HelioQuery Serverless",
        "test",
    ),
)


# ---------------------------------------------------------------------------
# Disjoint VALIDATION Split (8 Vendor Families)
# ---------------------------------------------------------------------------
VAL_VENDORS: tuple[VendorProfile, ...] = (
    _make_vendor(
        "strataflow",
        "StrataFlow AI, Inc.",
        "strataflow.ai",
        "Enterprise Document Extraction & OCR API",
        1,
        "201 Spear Street, Suite 1100, San Francisco, CA 94105",
        "StrataParse API",
        "val",
    ),
    _make_vendor(
        "nimbuspg",
        "Nimbus Postgres Cloud, Inc.",
        "nimbuspg.io",
        "Branching Serverless PostgreSQL & Read Replicas",
        0,
        "1013 Centre Road, Suite 403-B, Wilmington, DE 19805",
        "NimbusDB",
        "val",
    ),
    _make_vendor(
        "relaydesk",
        "RelayDesk Support Intelligence, Inc.",
        "relaydesk.ai",
        "Autonomous Tier-1 Ticket Triage & Helpdesk Copilot",
        2,
        "315 Hudson Street, 9th Floor, New York, NY 10013",
        "RelayDesk Agent",
        "val",
    ),
    _make_vendor(
        "tensorforge",
        "TensorForge Compute, Inc.",
        "tensorforge.dev",
        "Managed LoRA Fine-Tuning & Batch Checkpoint Hosting",
        1,
        "44 Tehama Street, Suite 300, San Francisco, CA 94105",
        "TensorForge Train",
        "val",
    ),
    _make_vendor(
        "harborauth",
        "Harbor Identity Systems, Inc.",
        "harborauth.dev",
        "Passkey, SAML SSO & Session Management API",
        2,
        "55 Broadway, Suite 802, New York, NY 10006",
        "HarborAuth",
        "val",
    ),
    _make_vendor(
        "scribehealth",
        "ScribeNote Clinical Systems, Inc.",
        "scribenote.io",
        "Ambient Meeting & Structured Summary API",
        0,
        "160 Greentree Drive, Suite 101, Dover, DE 19904",
        "ScribeNote Stream",
        "val",
    ),
    _make_vendor(
        "fluxmeter",
        "FluxMeter Billing Infrastructure, Inc.",
        "fluxmeter.io",
        "Real-Time Token & Seat Usage Metering Engine",
        1,
        "535 Mission Street, 14th Floor, San Francisco, CA 94105",
        "FluxMeter Core",
        "val",
    ),
    _make_vendor(
        "signalmesh",
        "SignalMesh Feature Flags, Inc.",
        "signalmesh.dev",
        "Edge Feature Experimentation & Rollout SDK",
        2,
        "175 Varick Street, 6th Floor, New York, NY 10014",
        "SignalMesh Edge",
        "val",
    ),
)


# ---------------------------------------------------------------------------
# Disjoint TRAIN Split (30 Vendor Families across 10 AI/SaaS Verticals)
# ---------------------------------------------------------------------------
_TRAIN_SPECS: tuple[tuple[str, str, str, str, int, str, str], ...] = (
    ("arclight", "Arclight Inference, Inc.", "arclight.ai", "Distributed LLM Inference API", 1, "101 Second Street, Suite 900, San Francisco, CA 94105", "Arclight Serve"),
    ("syntaxloop", "SyntaxLoop Tools, Inc.", "syntaxloop.dev", "AI Pull-Request Reviewer & Static Analyzer", 2, "41 East 11th Street, 10th Floor, New York, NY 10003", "SyntaxLoop PR"),
    ("latticekv", "LatticeKV Storage, Inc.", "latticekv.io", "Global Low-Latency Key-Value & Vector Cache", 0, "1201 North Market Street, Suite 111, Wilmington, DE 19801", "LatticeKV Edge"),
    ("beaconops", "BeaconOps Telemetry, Inc.", "beaconops.io", "Kubernetes & GPU Cluster APM Suite", 1, "71 Stevenson Street, Suite 400, San Francisco, CA 94105", "BeaconOps Monitor"),
    ("quorumdoc", "QuorumDocs Workspace, Inc.", "quorumdocs.app", "Collaborative Engineering Wiki & Knowledge Graph", 2, "250 Greenwich Street, 32nd Floor, New York, NY 10007", "QuorumDocs Enterprise"),
    ("vortexcrawl", "Vortex Web Extraction, Inc.", "vortexcrawl.dev", "Headless Browser Rendering & Markdown API", 1, "388 Market Street, Suite 1300, San Francisco, CA 94111", "VortexCrawl API"),
    ("cadencevoice", "Cadence Dialog Systems, Inc.", "cadencedialog.ai", "SIP Trunking & Conversational Voice Agent SDK", 0, "3411 Silverside Road, Suite 104, Wilmington, DE 19810", "Cadence CallEngine"),
    ("anvildeploy", "Anvil Cloud Platforms, Inc.", "anvildeploy.com", "Zero-Config Container & Worker Hosting", 1, "600 Harrison Street, Suite 210, San Francisco, CA 94107", "Anvil Runtime"),
    ("clearledger", "ClearLedger Treasury, Inc.", "clearledger.co", "Automated SaaS Vendor Spend & Invoice Audit", 2, "114 West 41st Street, 12th Floor, New York, NY 10036", "ClearLedger Ops"),
    ("novaprompt", "NovaPrompt Registry, Inc.", "novaprompt.ai", "Prompt Versioning, Guardrail & Eval Gateway", 1, "221 Main Street, Suite 740, San Francisco, CA 94105", "NovaPrompt Hub"),
    ("ironqueue", "IronQueue Messaging, Inc.", "ironqueue.dev", "Durable Event Bus & Webhook Delivery Cloud", 0, "919 North Market Street, Suite 950, Wilmington, DE 19801", "IronQueue Relay"),
    ("glideform", "GlideForm Workflows, Inc.", "glideform.app", "Embedded Onboarding & Intake Automation", 2, "90 Broad Street, Suite 1502, New York, NY 10004", "GlideForm Studio"),
    ("embersearch", "EmberSearch Systems, Inc.", "embersearch.io", "Neural Reranking & Enterprise Semantic Search", 1, "45 Fremont Street, Suite 2000, San Francisco, CA 94105", "EmberRerank API"),
    ("titanvault", "TitanVault Secrets, Inc.", "titanvault.dev", "Runtime KMS, Dynamic Secrets & Enclave Broker", 0, "2711 Centerville Road, Suite 400, Wilmington, DE 19808", "TitanVault KMS"),
    ("orbitmail", "OrbitMail Transactional, Inc.", "orbitmail.io", "Developer Email API & Inbound Parse Router", 2, "500 Seventh Avenue, 8th Floor, New York, NY 10018", "OrbitMail Send"),
    ("polarisml", "Polaris Model Hosting, Inc.", "polarisml.ai", "Dedicated LoRA Endpoint & Batch Embedding Cloud", 1, "50 Beale Street, Suite 600, San Francisco, CA 94105", "Polaris Endpoints"),
    ("crestlinebi", "Crestline Analytics, Inc.", "crestlinebi.io", "Conversational BI & Embedded Metric Tiles", 2, "135 Madison Avenue, 7th Floor, New York, NY 10016", "Crestline Charts"),
    ("zenithcron", "Zenith Scheduler, Inc.", "zenithcron.dev", "Distributed Cron, DAGs & Retry Orchestrator", 0, "108 West 13th Street, Suite 100, Wilmington, DE 19801", "Zenith Workflows"),
    ("mosaicvision", "Mosaic Multimodal, Inc.", "mosaicvision.ai", "Chart, Layout & Video Frame Grounding API", 1, "116 New Montgomery Street, Suite 500, San Francisco, CA 94105", "Mosaic Parse"),
    ("anchorcrm", "Anchor Revenue Intelligence, Inc.", "anchorcrm.io", "Deal Call Enrichment & Pipeline Copilot", 2, "36 East 20th Street, 5th Floor, New York, NY 10003", "Anchor Signal"),
    ("driftguard", "DriftGuard Infrastructure, Inc.", "driftguard.dev", "Terraform State Policy & Cloud Drift Scanner", 0, "501 Silverside Road, Suite 105, Wilmington, DE 19809", "DriftGuard Cloud"),
    ("lumenchat", "Lumen Customer Widgets, Inc.", "lumenchat.app", "In-App AI Product Concierge & SDK", 1, "250 Montgomery Street, Suite 800, San Francisco, CA 94104", "Lumen Concierge"),
    ("scalepipe", "ScalePipe CDC, Inc.", "scalepipe.io", "Zero-ETL Replication & Streaming Connectors", 2, "19 West 24th Street, 9th Floor, New York, NY 10010", "ScalePipe Sync"),
    ("fathomcode", "Fathom Codebase Graph, Inc.", "fathomcode.dev", "Cross-Repo Semantic Dependency & Migration Agent", 1, "575 Market Street, Suite 2100, San Francisco, CA 94105", "Fathom Navigator"),
    ("verveaudio", "Verve Dubbing Labs, Inc.", "verveaudio.ai", "Multilingual Studio Audio & Lip-Sync API", 2, "60 Madison Avenue, Suite 1001, New York, NY 10010", "Verve Studio API"),
    ("bastiandns", "Bastian Edge Routing, Inc.", "bastiandns.net", "Anycast API Gateway & Bot Rate-Limiting SaaS", 0, "200 Bellevue Parkway, Suite 210, Wilmington, DE 19809", "Bastian Shield"),
    ("sparktable", "SparkTable Spreadsheet AI, Inc.", "sparktable.app", "AI Enrichment Grid & Automated Research Ops", 1, "140 New Montgomery Street, 11th Floor, San Francisco, CA 94105", "SparkTable Grid"),
    ("kinetixsim", "Kinetix Agent Eval, Inc.", "kinetixsim.ai", "Synthetic User Trajectory & Sandbox Grader Cloud", 0, "4001 Kennett Pike, Suite 134, Wilmington, DE 19807", "Kinetix Arena"),
    ("citadelcomply", "Citadel Vendor Trust, Inc.", "citadelcomply.io", "Automated Questionnaire & Evidence Room Portal", 2, "295 Madison Avenue, 12th Floor, New York, NY 10017", "Citadel TrustRoom"),
    ("aetherbatch", "Aether Batch Compute, Inc.", "aetherbatch.ai", "Spot GPU Array & Async Offline Inference API", 1, "345 Spear Street, Suite 700, San Francisco, CA 94105", "Aether Queue"),
)

TRAIN_VENDORS: tuple[VendorProfile, ...] = tuple(
    _make_vendor(*spec, "train") for spec in _TRAIN_SPECS
)

ALL_VENDORS: tuple[VendorProfile, ...] = (*TRAIN_VENDORS, *VAL_VENDORS, *TEST_VENDORS)
VENDOR_BY_ID: dict[str, VendorProfile] = {v.family_id: v for v in ALL_VENDORS}
