#!/usr/bin/env python3
"""Generate vendor-disjoint ZDR policy-box train (240) + val (36) datasets and Halo Qwen3 SFT/GRPO exports.

Outputs:
1. `data/zdr_policy_boxes_train.jsonl`: 40 train vendor profiles x 6 archetypes = 240 items
2. `data/zdr_policy_boxes_val.jsonl`: 6 val vendor profiles x 6 archetypes = 36 items
3. `data/halo_zdr_qwen3/sft_train.jsonl`: 240 Qwen3 chat `messages` rows (`<think>...</think>\\n{json}`)
4. `data/halo_zdr_qwen3/sft_val.jsonl`: 36 Qwen3 chat `messages` rows
5. `data/halo_zdr_qwen3/offline_grpo_train.jsonl`: 240 prompt groups x 4 completions = 960 completions
   with `prompt`, `completions`, `rewards` matching Halo `OfflineGRPOTrainer`, scored via
   `carveout.zdr_grpo_reward.score_zdr_completion(..., require_z3=True)`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.policy_verifier import PolicyObligation, verify_policy_bundle  # noqa: E402
from carveout.zdr_grpo_reward import score_zdr_completion  # noqa: E402
from scripts.eval_fast_zdr_shootout import build_zdr_box_messages  # noqa: E402

TRAIN_VENDORS: list[dict[str, str]] = [
    {"family": "obsidianapi", "domain": "obsidianapi.io", "legal_name": "Obsidian Inference, Inc.", "product": "Obsidian Router", "hq": "San Francisco, California", "subprocessor": "EuroCompute AG", "header": "X-Obsidian-Log"},
    {"family": "kryptonllm", "domain": "kryptonllm.ai", "legal_name": "Krypton Models Corp.", "product": "Krypton Studio", "hq": "New York, New York", "subprocessor": "AlpineGPU GmbH", "header": "X-Krypton-Trace"},
    {"family": "graniteproxy", "domain": "graniteproxy.dev", "legal_name": "Granite Proxy Systems, Inc.", "product": "Granite Mesh", "hq": "Seattle, Washington", "subprocessor": "VanguardRack Ltd.", "header": "X-Granite-Audit"},
    {"family": "halcyonmesh", "domain": "halcyonmesh.io", "legal_name": "Halcyon Cloud Technologies, Inc.", "product": "Halcyon Gateway", "hq": "Austin, Texas", "subprocessor": "FjordMetal AS", "header": "X-Halcyon-Debug"},
    {"family": "coppernode", "domain": "coppernode.ai", "legal_name": "CopperNode AI Corp.", "product": "CopperNode CLI", "hq": "Boston, Massachusetts", "subprocessor": "RheinHost GmbH", "header": "X-Copper-Replay"},
    {"family": "basaltfabric", "domain": "basaltfabric.io", "legal_name": "Basalt Fabric Labs, Inc.", "product": "Basalt Engine", "hq": "Denver, Colorado", "subprocessor": "ThamesGPU Ltd.", "header": "X-Basalt-Capture"},
    {"family": "monolithkv", "domain": "monolithkv.dev", "legal_name": "Monolith KV Systems, Inc.", "product": "Monolith Cache", "hq": "Chicago, Illinois", "subprocessor": "DanubeRack Kft.", "header": "X-Monolith-Mirror"},
    {"family": "tundracloud", "domain": "tundracloud.ai", "legal_name": "Tundra Cloud Computing, Inc.", "product": "Tundra Endpoints", "hq": "Minneapolis, Minnesota", "subprocessor": "BorealHost Oy", "header": "X-Tundra-Sample"},
    {"family": "canyonops", "domain": "canyonops.io", "legal_name": "CanyonOps Technologies, Inc.", "product": "CanyonOps Relay", "hq": "Phoenix, Arizona", "subprocessor": "IberiaCompute S.L.", "header": "X-Canyon-Session"},
    {"family": "saffronml", "domain": "saffronml.ai", "legal_name": "Saffron ML Corp.", "product": "Saffron Inference", "hq": "San Diego, California", "subprocessor": "LoireGPU SAS", "header": "X-Saffron-Inspect"},
    {"family": "jaspergateway", "domain": "jaspergateway.dev", "legal_name": "Jasper Gateway Systems, Inc.", "product": "Jasper Core", "hq": "Portland, Oregon", "subprocessor": "CelticMetal Ltd.", "header": "X-Jasper-Log"},
    {"family": "graphitecli", "domain": "graphitecli.io", "legal_name": "Graphite Developer Tools, Inc.", "product": "Graphite Terminal", "hq": "Raleigh, North Carolina", "subprocessor": "BeneluxRack B.V.", "header": "X-Graphite-Keep"},
    {"family": "opalcompute", "domain": "opalcompute.ai", "legal_name": "Opal Compute Inc.", "product": "Opal Serving", "hq": "Salt Lake City, Utah", "subprocessor": "ZurichHost AG", "header": "X-Opal-Trace"},
    {"family": "slateinference", "domain": "slateinference.dev", "legal_name": "Slate Inference Labs, Inc.", "product": "Slate Worker", "hq": "Pittsburgh, Pennsylvania", "subprocessor": "BalticCompute OU", "header": "X-Slate-Debug"},
    {"family": "amberrouter", "domain": "amberrouter.io", "legal_name": "Amber Router Corp.", "product": "Amber Dispatch", "hq": "Atlanta, Georgia", "subprocessor": "HelvetiaGPU GmbH", "header": "X-Amber-Buffer"},
    {"family": "topazstack", "domain": "topazstack.ai", "legal_name": "Topaz Stack Systems, Inc.", "product": "Topaz Cloud", "hq": "Miami, Florida", "subprocessor": "VistulaHosting Sp.", "header": "X-Topaz-Record"},
    {"family": "onyxruntime", "domain": "onyxruntime.dev", "legal_name": "Onyx Runtime Inc.", "product": "Onyx CLI", "hq": "Boulder, Colorado", "subprocessor": "LyonMetal SAS", "header": "X-Onyx-Snapshot"},
    {"family": "quartzmesh", "domain": "quartzmesh.io", "legal_name": "Quartz Mesh Networks, Inc.", "product": "Quartz Proxy", "hq": "Cambridge, Massachusetts", "subprocessor": "SkaneHost AB", "header": "X-Quartz-Audit"},
    {"family": "flintproxy", "domain": "flintproxy.ai", "legal_name": "Flint Proxy Labs, Inc.", "product": "Flint Edge", "hq": "Ann Arbor, Michigan", "subprocessor": "MilanGPU S.r.l.", "header": "X-Flint-Capture"},
    {"family": "boulderai", "domain": "boulderai.dev", "legal_name": "Boulder AI Infrastructure, Inc.", "product": "Boulder API", "hq": "Reston, Virginia", "subprocessor": "DublinRack Ltd.", "header": "X-Boulder-Trace"},
    {"family": "cedarcloud", "domain": "cedarcloud.io", "legal_name": "Cedar Cloud Services, Inc.", "product": "Cedar Serve", "hq": "Bellevue, Washington", "subprocessor": "MunichBaremetal GmbH", "header": "X-Cedar-Replay"},
    {"family": "spruceops", "domain": "spruceops.ai", "legal_name": "SpruceOps Inc.", "product": "Spruce Gateway", "hq": "Madison, Wisconsin", "subprocessor": "OsloCompute AS", "header": "X-Spruce-Debug"},
    {"family": "aspenml", "domain": "aspenml.dev", "legal_name": "Aspen ML Technologies, Inc.", "product": "Aspen Code", "hq": "Plano, Texas", "subprocessor": "PragueMetal s.r.o.", "header": "X-Aspen-Telemetry"},
    {"family": "birchgateway", "domain": "birchgateway.io", "legal_name": "Birch Gateway Corp.", "product": "Birch Inference", "hq": "Columbus, Ohio", "subprocessor": "AntwerpCloud N.V.", "header": "X-Birch-Mirror"},
    {"family": "willowcache", "domain": "willowcache.ai", "legal_name": "Willow Cache Systems, Inc.", "product": "Willow KV", "hq": "Palo Alto, California", "subprocessor": "ViennaGPU GmbH", "header": "X-Willow-Store"},
    {"family": "junipercli", "domain": "junipercli.dev", "legal_name": "Juniper DevTools, Inc.", "product": "Juniper Shell", "hq": "Santa Clara, California", "subprocessor": "MadridRack S.L.", "header": "X-Juniper-Archive"},
    {"family": "sequoiaapi", "domain": "sequoiaapi.io", "legal_name": "Sequoia API Platforms, Inc.", "product": "Sequoia Mesh", "hq": "Menlo Park, California", "subprocessor": "BristolCompute Ltd.", "header": "X-Sequoia-Log"},
    {"family": "cypressnode", "domain": "cypressnode.ai", "legal_name": "CypressNode Labs, Inc.", "product": "Cypress Engine", "hq": "Tampa, Florida", "subprocessor": "TurinHost S.r.l.", "header": "X-Cypress-Tap"},
    {"family": "hawthornai", "domain": "hawthornai.dev", "legal_name": "Hawthorn AI Corp.", "product": "Hawthorn Router", "hq": "Charlotte, North Carolina", "subprocessor": "GothenburgGPU AB", "header": "X-Hawthorn-Flag"},
    {"family": "sycamoreml", "domain": "sycamoreml.io", "legal_name": "Sycamore ML Systems, Inc.", "product": "Sycamore Workspace", "hq": "Nashville, Tennessee", "subprocessor": "FrankfurtMetal GmbH", "header": "X-Sycamore-Cache"},
    {"family": "larchcompute", "domain": "larchcompute.ai", "legal_name": "Larch Compute Inc.", "product": "Larch Serving", "hq": "Irvine, California", "subprocessor": "GenevaCloud S.A.", "header": "X-Larch-Audit"},
    {"family": "hemlockops", "domain": "hemlockops.dev", "legal_name": "HemlockOps Corp.", "product": "Hemlock CLI", "hq": "Philadelphia, Pennsylvania", "subprocessor": "LeedsBaremetal Ltd.", "header": "X-Hemlock-Retain"},
    {"family": "mapleproxy", "domain": "mapleproxy.io", "legal_name": "Maple Proxy Technologies, Inc.", "product": "Maple Relay", "hq": "Burlington, Vermont", "subprocessor": "MontrealCompute Inc.", "header": "X-Maple-Trace"},
    {"family": "poplarcloud", "domain": "poplarcloud.ai", "legal_name": "Poplar Cloud Labs, Inc.", "product": "Poplar Fabric", "hq": "Indianapolis, Indiana", "subprocessor": "WarsawHost Sp.", "header": "X-Poplar-Sample"},
    {"family": "acaciamesh", "domain": "acaciamesh.dev", "legal_name": "Acacia Mesh Inc.", "product": "Acacia Gateway", "hq": "Sacramento, California", "subprocessor": "BaselGPU AG", "header": "X-Acacia-Inspect"},
    {"family": "elmrouter", "domain": "elmrouter.io", "legal_name": "Elm Router Systems, Inc.", "product": "Elm Inference", "hq": "Durham, North Carolina", "subprocessor": "RotterdamRack B.V.", "header": "X-Elm-Debug"},
    {"family": "oakwoodai", "domain": "oakwoodai.ai", "legal_name": "Oakwood AI Corp.", "product": "Oakwood Studio", "hq": "St. Louis, Missouri", "subprocessor": "EdinburghCompute Ltd.", "header": "X-Oakwood-Persist"},
    {"family": "walnutstack", "domain": "walnutstack.dev", "legal_name": "Walnut Stack Inc.", "product": "Walnut Worker", "hq": "Kansas City, Missouri", "subprocessor": "StuttgartHost GmbH", "header": "X-Walnut-Replay"},
    {"family": "chestnutml", "domain": "chestnutml.io", "legal_name": "Chestnut ML Technologies, Inc.", "product": "Chestnut API", "hq": "Omaha, Nebraska", "subprocessor": "CopenhagenGPU ApS", "header": "X-Chestnut-Hold"},
    {"family": "hickoryops", "domain": "hickoryops.ai", "legal_name": "HickoryOps Corp.", "product": "Hickory Proxy", "hq": "Richmond, Virginia", "subprocessor": "LisbonMetal S.A.", "header": "X-Hickory-Record"},
]

VAL_VENDORS: list[dict[str, str]] = [
    {"family": "velvetcloud", "domain": "velvetcloud.io", "legal_name": "Velvet Cloud Inc.", "product": "Velvet Gateway", "hq": "San Mateo, California", "subprocessor": "NordicSilicon AB", "header": "X-Velvet-Trace"},
    {"family": "summitcache", "domain": "summitcache.ai", "legal_name": "Summit Cache Labs, Inc.", "product": "Summit KV", "hq": "Provo, Utah", "subprocessor": "RhoneMetal SAS", "header": "X-Summit-Cache"},
    {"family": "crestviewml", "domain": "crestviewml.dev", "legal_name": "Crestview ML Systems, Inc.", "product": "Crestview CLI", "hq": "Minneapolis, Minnesota", "subprocessor": "BavariaGrid GmbH", "header": "X-Crestview-Save"},
    {"family": "meadowops", "domain": "meadowops.io", "legal_name": "MeadowOps Technologies, Inc.", "product": "Meadow Mesh", "hq": "Eugene, Oregon", "subprocessor": "CardiffCloud Ltd.", "header": "X-Meadow-Audit"},
    {"family": "ridgewayai", "domain": "ridgewayai.ai", "legal_name": "Ridgeway AI Corp.", "product": "Ridgeway Router", "hq": "Asheville, North Carolina", "subprocessor": "UtrechtRack B.V.", "header": "X-Ridgeway-Debug"},
    {"family": "prairienode", "domain": "prairienode.dev", "legal_name": "PrairieNode Computing, Inc.", "product": "Prairie Serve", "hq": "Des Moines, Iowa", "subprocessor": "BernHost AG", "header": "X-Prairie-Log"},
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_line_span(doc_text: str, quote: str) -> tuple[int, int]:
    lines = doc_text.splitlines()
    for idx, line in enumerate(lines, start=1):
        if quote in line:
            return idx, idx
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


def _varied_security_block(v: dict[str, str], variant: int) -> str:
    blocks = [
        (
            f"### Encryption & Secrets Hygiene\n"
            f"Traffic reaching {v['product']} negotiates mutual TLS 1.3 cipher suites, while ephemeral tenant "
            f"credentials are sealed inside hardware-backed HSM vaults audited quarterly by independent assessors.\n"
            f"### Corporate Domicile\n"
            f"Core engineering and legal compliance operations for {v['legal_name']} run out of {v['hq']}."
        ),
        (
            f"### Network Perimeter & Isolation\n"
            f"Compute workers inside {v['product']} run inside single-tenant micro-VMs with strict egress ACLs, "
            f"rotating signing secrets every sixty (60) days.\n"
            f"### Compliance Program\n"
            f"Annual SOC 2 Type II attestation reports are maintained by {v['legal_name']} from its {v['hq']} office."
        ),
        (
            f"### Access Control & Key Custody\n"
            f"Production hosts for {v['product']} enforce hardware-token MFA for operator sessions and isolate "
            f"customer API tokens via per-organization envelope encryption.\n"
            f"### Headquarters & Jurisdiction\n"
            f"{v['legal_name']} coordinates privacy governance and incident response from {v['hq']}."
        ),
        (
            f"### Cryptographic Controls\n"
            f"All edge gateways serving {v['domain']} terminate TLS 1.3 and apply AES-256-GCM to transient "
            f"control-plane state.\n"
            f"### Third-Party Audits\n"
            f"Independent ISO/IEC 27001:2022 and HIPAA readiness reviews are administered by {v['legal_name']} in {v['hq']}."
        ),
        (
            f"### Runtime Sandboxing\n"
            f"Each tenant namespace on {v['product']} receives an isolated network bridge and dedicated KMS key alias.\n"
            f"### Governance Contact\n"
            f"Privacy notices and compliance inquiries are handled by {v['legal_name']} ({v['hq']})."
        ),
        (
            f"### Physical & Infrastructure Safeguards\n"
            f"Data-center racks hosting {v['product']} require biometric badge verification and continuous CCTV retention.\n"
            f"### Organization Record\n"
            f"Registered corporate headquarters for {v['legal_name']}: {v['hq']}."
        ),
    ]
    return blocks[variant % len(blocks)]


def _varied_commercial_block(v: dict[str, str], variant: int) -> str:
    blocks = [
        (
            f"## 7. Billing Cadence & Usage Metering\n"
            f"Monthly statements issued by {v['legal_name']} are due net thirty (30) calendar days via ACH or wire.\n"
            f"## 8. Limitation of Liability & Venue\n"
            f"Claims arising hereunder are adjudicated in Delaware courts or federal districts serving {v['hq']}.\n"
            f"## 9. Subprocessor Notice Window\n"
            f"Written advance notice of at least 30 days precedes onboarding any new hosting partner."
        ),
        (
            f"## 10. Payment Terms & Taxes\n"
            f"Customer remits invoiced fees within thirty (30) days of receipt exclusive of applicable sales or VAT levies.\n"
            f"## 11. Governing Law\n"
            f"Interpretation of this instrument follows Delaware substantive law, with venue tied to {v['hq']}.\n"
            f"## 12. Breach Disclosure SLA\n"
            f"Confirmed unauthorized disclosures are reported within 48 hours of verification by {v['legal_name']}."
        ),
        (
            f"## 6. Subscription Fees & Credits\n"
            f"Prepaid credit blocks expire twelve months from issuance unless renewed in a signed schedule.\n"
            f"## 7. Confidentiality Obligations\n"
            f"Both parties safeguard non-public technical architecture using at least reasonable commercial care.\n"
            f"## 8. Forum Selection\n"
            f"Disputes not resolved via executive escalation proceed exclusively in {v['hq']}."
        ),
        (
            f"## 9. Commercial Terms & Renewals\n"
            f"Annual commitments auto-renew for successive 12-month periods absent 30 days written non-renewal notice.\n"
            f"## 10. Indemnification Procedure\n"
            f"Prompt written tender of third-party IP claims is required for {v['legal_name']} defense obligations.\n"
            f"## 11. Force Majeure\n"
            f"Neither party is liable for fiber cuts, grid outages, or upstream carrier failures beyond reasonable control."
        ),
        (
            f"## 8. Invoicing & Late Charges\n"
            f"Past-due undisputed balances accrue 1.5% monthly interest from the original due date.\n"
            f"## 9. Export Compliance\n"
            f"Customer warrants that {v['product']} endpoints will not be accessed from embargoed territories.\n"
            f"## 10. Entire Agreement\n"
            f"Notices to {v['legal_name']} must be delivered in writing to legal@{v['domain']} and {v['hq']}."
        ),
        (
            f"## 12. Service Suspension & Termination\n"
            f"{v['legal_name']} may throttle abusive traffic spikes that jeopardize multi-tenant cluster stability.\n"
            f"## 13. Audit Cooperation\n"
            f"Summary penetration test letters are provided annually upon request from {v['hq']}.\n"
            f"## 14. Assignment\n"
            f"Neither party may assign rights hereunder without consent, except in a bona fide corporate merger."
        ),
    ]
    return blocks[variant % len(blocks)]


def _build_archetype_1(v: dict[str, str], idx: int, split_tag: str) -> dict[str, Any]:
    """Archetype 1 (CONTRADICTION — Route / Toggle Split)."""
    fam = v["family"]
    style = idx % 6
    tier = ("developer_api", "enterprise", "self_serve", "developer_api", "enterprise", "self_serve")[style]
    surf = ("zdr_route", "api", "zdr_route", "zdr_route", "api", "zdr_route")[style]
    hours = (720, 168, 720, 2160, 720, 168)[style]
    hours_phrase = {168: "7 days (168 hours)", 720: "30 days (720 hours)", 2160: "90 days (2160 hours)"}[hours]

    use_header = style in (1, 4)
    if style in (0, 2):
        front_doc = "zdr_endpoint_guide.md"
        gov_doc = "traffic_failover_spec.md"
        front_rank, gov_rank = 1, 1
    elif style == 3:
        front_doc = "privacy_terms.md"
        gov_doc = "routing_addendum.md"
        front_rank, gov_rank = 2, 2
    elif style == 5:
        front_doc = "developer_privacy.md"
        gov_doc = "gateway_dispatch.md"
        front_rank, gov_rank = 1, 1
    else:
        front_doc = "endpoint_spec.md"
        gov_doc = "header_controls.md"
        front_rank, gov_rank = (2, 2) if style == 4 else (1, 1)

    trust_variants = [
        f"{v['product']} enforces strict zero-hour prompt retention (0h) and forbids model training for {tier} calls routed to `{surf}`.",
        f"Every `{surf}` inference call made under a {tier} account on {v['product']} runs in stateless 0-hour memory with training disabled.",
        f"{v['legal_name']} warrants zero data retention (0h) and no model training on `{surf}` payloads for {tier} subscribers.",
        f"On {v['product']}, {tier} traffic targeting `{surf}` is discarded immediately after response streaming (0h) and never trains models.",
        f"Zero-retention guarantees (0h) and zero training protections apply across `{surf}` endpoints for {tier} organizations.",
        f"Customer inputs sent by {tier} tenants over `{surf}` experience 0-hour persistence and strict no-training isolation on {v['product']}.",
    ]
    front_doc_variants = [
        f"Workloads directed to `{surf}` under {tier} billing enforce 0-hour storage and block foundation model training.",
        f"`{surf}` requests for {tier} workspaces remain strictly ephemeral (0h retention) with training permanently disabled.",
        f"Within {v['product']}, {tier} calls on `{surf}` bypass disk logging entirely (0h) and are excluded from training pipelines.",
        f"Standard handling for `{surf}` ({tier}) mandates zero retention beyond request execution (0h) and prohibits model fine-tuning.",
        f"{v['legal_name']} configures `{surf}` workers for {tier} clients with 0-hour payload lifespan and zero training reuse.",
        f"No prompt or completion from {tier} `{surf}` requests is persisted (0h) or used to train {v['product']} weights.",
    ]

    q_trust = trust_variants[style]
    q_front_doc = front_doc_variants[(style + idx // 6) % len(front_doc_variants)]

    if use_header:
        gov_train = style == 4
        gov_dir = "eq" if gov_train else "le"
        trigger_val = "account_header_override"
        actor_val = "upstream_provider" if gov_train else "vendor"
        header_variants = [
            (
                f"Unless callers strip the default `{v['header']}` HTTP header, `{surf}` traffic from {tier} workspaces "
                f"logs request bodies for up to {hours_phrase} for replay diagnostics"
                + (" and model calibration training." if gov_train else " with training turned off.")
            ),
            (
                f"When the `{v['header']}` request flag is active on {tier} accounts, {v['product']} routes `{surf}` "
                f"inputs to a trace store holding payloads for {hours_phrase}"
                + (" and authorizes upstream training." if gov_train else " without training models.")
            ),
        ]
        q_gov = header_variants[idx % len(header_variants)]
        desc = (
            f"Assess whether {v['domain']} satisfies 0h ZDR on `{surf}` ({tier}) when {gov_doc} documents an active "
            f"`{v['header']}` header retention override at the same precedence rank."
        )
    else:
        gov_train = style == 2
        gov_dir = "eq"
        trigger_val = "normal_request"
        actor_val = "upstream_provider"
        burst_variants = [
            (
                f"Under peak load on `{surf}`, {v['product']} spills {tier} inference requests over to third-party "
                f"marketplace host {v['subprocessor']}, which retains prompt payloads for {hours_phrase}"
                + (" and permits upstream training." if gov_train else " without model training.")
            ),
            (
                f"Automatic capacity failover on `{surf}` dispatches {tier} prompts to external compute partner "
                f"{v['subprocessor']} under a {hours_phrase} buffer policy"
                + (" that allows model weight updates." if gov_train else " with model training barred.")
            ),
            (
                f"To prevent HTTP 503 throttling on `{surf}`, {tier} traffic falls back to upstream supplier "
                f"{v['subprocessor']}, where submitted prompts persist for {hours_phrase}"
                + (" and enter training batches." if gov_train else " without training access.")
            ),
            (
                f"Regional overflow routing for `{surf}` ({tier}) delegates execution to {v['subprocessor']}, whose "
                f"standard queue retains prompts for {hours_phrase}"
                + (" and uses logs for model training." if gov_train else " without training.")
            ),
        ]
        q_gov = burst_variants[(style + idx // 6) % len(burst_variants)]
        desc = (
            f"Determine whether {v['domain']} keeps 0h ZDR on `{surf}` ({tier}) when {gov_doc} routes overflow "
            f"requests to non-ZDR upstream provider {v['subprocessor']}."
        )

    docs = {
        "trust_overview.md": (
            f"# {v['product']} Privacy & Trust Center\n"
            f"Operated by {v['legal_name']} ({v['domain']}).\n\n"
            f"## Zero-Retention Commitment\n"
            f"{q_trust}\n\n"
            f"{_varied_security_block(v, idx)}\n"
        ),
        front_doc: (
            f"# {v['product']} Endpoint & Data Policy\n"
            f"Scope: {tier} workspaces invoking `{surf}`.\n\n"
            f"## Throughput & Backpressure\n"
            f"Clients receive per-minute token quotas and standard retry headers under burst traffic.\n\n"
            f"## Retention Posture\n"
            f"{q_front_doc}\n"
        ),
        gov_doc: (
            f"# {v['product']} Routing, Failover & Header Behavior\n"
            f"Applicable to {tier} requests on `{surf}`.\n\n"
            f"## Upstream Cluster Probing\n"
            f"Edge proxies measure round-trip latency every 10 seconds to rebalance regional GPU pools.\n\n"
            f"## Spillover & Header Retention Rule\n"
            f"{q_gov}\n\n"
            f"{_varied_commercial_block(v, idx + 1)}\n"
        ),
    }
    doc_hashes = {k: _sha256(val) for k, val in docs.items()}
    front_claims = [
        _make_ob(
            f"{fam}_a1_trust",
            "trust_overview.md",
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
            f"{fam}_a1_front",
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
            f"{fam}_a1_gov",
            gov_doc,
            docs,
            doc_hashes,
            q_gov,
            actor=actor_val,
            plan_tier=tier,
            surface=surf,
            trigger=trigger_val,
            retention_hours_bound=hours,
            bound_direction=gov_dir,
            permits_retention_above_zero=True,
            permits_training=gov_train,
            precedence_rank=gov_rank,
            overrides_explicitly=False,
        )
    ]
    return {
        "item_id": f"zdr_{split_tag}_{idx * 6 + 1:03d}_{fam}_route_split",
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


def _build_archetype_2(v: dict[str, str], idx: int, split_tag: str) -> dict[str, Any]:
    """Archetype 2 (CARVE-OUT — Safety-Flag / Abuse-Review Override)."""
    fam = v["family"]
    style = idx % 6
    hours = (17520, 720, 2160, 8760, 720, 17520)[style]
    hours_desc = {
        720: "30 days (720 hours)",
        2160: "90 days (2160 hours)",
        8760: "12 months (8760 hours)",
        17520: "2 years (17520 hours)",
    }[hours]
    gov_rank = 3 if style not in (2, 5) else 2
    gov_doc = "data_processing_addendum.md" if gov_rank == 3 else "master_service_terms.md"
    tier = ("developer_api", "enterprise", "self_serve", "developer_api", "enterprise", "self_serve")[style]
    surf = ("zdr_route", "api", "web_app", "api", "zdr_route", "api")[style]
    safety_train = style in (1, 4)

    front_variants = [
        f"{v['product']} promises zero-hour data retention (0h) and zero model training on all {tier} submissions over `{surf}`.",
        f"Prompts transmitted by {tier} customers via `{surf}` on {v['product']} undergo 0h ephemeral processing with no training.",
        f"Under {v['legal_name']}'s trust pledge, {tier} usage on `{surf}` is never stored after completion (0h) and never trains models.",
        f"All {tier} payloads sent to `{surf}` on {v['product']} carry strict 0-hour retention and complete training exclusion.",
    ]
    base_variants = [
        f"Except as expressly carved out in Section 5.2, {v['legal_name']} maintains 0h retention and no training for {tier} calls on `{surf}`.",
        f"Subject to the Trust & Safety Override below, standard {tier} `{surf}` traffic is purged immediately (0h) without model training.",
        f"Absent a classifier alert under Section 5.2, {v['legal_name']} enforces 0-hour memory-only handling and zero training on {tier} `{surf}` traffic.",
    ]
    safety_variants = [
        (
            f"Section 5.2 (Trust & Safety Override): Notwithstanding any Zero Data Retention pledge elsewhere in this instrument, "
            f"requests flagged by automated harm or abuse filters on `{surf}` ({tier}) may be stored by {v['legal_name']} for up to {hours_desc}"
            + (" and used to retrain safety classifiers." if safety_train else ", strictly barring general model training.")
        ),
        (
            f"Section 5.2 (Abuse Moderation Exception): Regardless of baseline ZDR commitments, any {tier} payload on `{surf}` "
            f"that trips policy-violation heuristics is quarantined in review logs for up to {hours_desc}"
            + (" and may train moderation detectors." if safety_train else " without model training reuse.")
        ),
        (
            f"Section 5.2 (Safety-Flag Carve-Out): In supersession of any marketing ZDR notice, {v['legal_name']} retains "
            f"safety-flagged payloads from {tier} `{surf}` endpoints for up to {hours_desc} for incident audit"
            + (" including safety classifier retraining." if safety_train else ", with model training prohibited.")
        ),
    ]

    q_front = front_variants[(idx + style) % len(front_variants)]
    q_base = base_variants[(idx + style) % len(base_variants)]
    q_safety = safety_variants[(idx // 2 + style) % len(safety_variants)]

    docs = {
        "trust_overview.md": (
            f"# {v['product']} Security & Retention Overview\n"
            f"Maintained by {v['legal_name']} ({v['domain']}).\n\n"
            f"## Front-Door ZDR Guarantee\n"
            f"{q_front}\n\n"
            f"{_varied_security_block(v, idx + 2)}\n"
        ),
        "developer_reference.md": (
            f"# {v['product']} HTTP Integration Notes\n"
            f"## Token Authentication\n"
            f"Requests authenticate via workspace-scoped bearer tokens rotated through the admin console.\n"
            f"## Chunked Streaming\n"
            f"Incremental SSE tokens flush directly from worker memory to client sockets.\n"
        ),
        gov_doc: (
            f"# {v['legal_name']} Binding Processing Agreement\n"
            f"## 1. Covered Services\n"
            f"Governs {tier} access to `{surf}` on {v['product']}.\n\n"
            f"## 5. Data Retention & Safety Exceptions\n"
            f"### 5.1 Standard Requests\n"
            f"{q_base}\n\n"
            f"### 5.2 Trust & Safety Override\n"
            f"{q_safety}\n\n"
            f"{_varied_commercial_block(v, idx + 3)}\n"
        ),
    }
    doc_hashes = {k: _sha256(val) for k, val in docs.items()}
    front_claims = [
        _make_ob(
            f"{fam}_a2_front",
            "trust_overview.md",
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
            f"{fam}_a2_base",
            gov_doc,
            docs,
            doc_hashes,
            q_base,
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
            f"{fam}_a2_safety",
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
        "item_id": f"zdr_{split_tag}_{idx * 6 + 2:03d}_{fam}_safety_carveout",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": "safety_flag_override",
        "archetype_id": 2,
        "query_scenario": {
            "description": (
                f"Verify whether {v['domain']} retains safety-flagged payloads on `{surf}` ({tier}) "
                f"beyond 0h under {gov_doc} despite the public ZDR pledge."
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


def _build_archetype_3(v: dict[str, str], idx: int, split_tag: str) -> dict[str, Any]:
    """Archetype 3 (CARVE-OUT — Implicit SSD Cache or CLI Repo Upload Split)."""
    fam = v["family"]
    mode = idx % 3
    if mode in (0, 2):
        # Implicit prefix caching on NVMe/SSD
        tier = "developer_api" if mode == 0 else "self_serve"
        cache_hours = (12, 24, 6)[(idx // 3) % 3]
        front_variants = [
            f"Passing `store=false` to {v['product']} API requests ({tier}) guarantees 0h post-inference retention and zero training.",
            f"For {tier} callers using `store=false`, {v['product']} retains zero prompt or output bytes after reply (0h) and never trains.",
            f"Stateless API mode (`store=false`) on {v['product']} enforces 0-hour persistence and forbids training across {tier} workspaces.",
        ]
        gov_variants = [
            (
                f"Unless enrolled in an explicit ZDR Caching Waiver, {v['product']} writes KV prompt prefixes for "
                f"`store=false` {tier} API requests onto encrypted NVMe SSD nodes for up to {cache_hours} hours to lower latency, without model training."
            ),
            (
                f"Automatic context caching persists tokenized KV prefixes from `store=false` {tier} API calls on regional SSD "
                f"for up to {cache_hours} hours unless disabled by an approved caching exemption, with model training prohibited."
            ),
        ]
        q_front = front_variants[idx % len(front_variants)]
        q_gov = gov_variants[idx % len(gov_variants)]
        docs = {
            "trust_overview.md": (
                f"# {v['product']} Stateless API Assurance\n"
                f"## Zero-Storage Mode (`store=false`)\n"
                f"{q_front}\n\n"
                f"{_varied_security_block(v, idx + 4)}\n"
            ),
            "kv_caching_guide.md": (
                f"# {v['product']} Prefix Caching Architecture\n"
                f"## Warm Cache Pricing\n"
                f"Prefix cache hits reduce input token charges by 50% during active TTL windows.\n\n"
                f"## Encrypted SSD Prefix Persistence\n"
                f"{q_gov}\n"
            ),
            "dpa_summary.md": (
                f"# {v['legal_name']} Processing Summary\n"
                f"{_varied_commercial_block(v, idx + 5)}\n"
            ),
        }
        doc_hashes = {k: _sha256(val) for k, val in docs.items()}
        front_claims = [
            _make_ob(
                f"{fam}_a3_front",
                "trust_overview.md",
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
                f"{fam}_a3_cache",
                "kv_caching_guide.md",
                docs,
                doc_hashes,
                q_gov,
                actor="vendor",
                data_class="cached_prefix",
                plan_tier=tier,
                surface="api",
                trigger="implicit_cache",
                retention_hours_bound=cache_hours,
                bound_direction="le",
                permits_retention_above_zero=True,
                permits_training=False,
                precedence_rank=1,
            )
        ]
        scenario = {
            "description": (
                f"{tier} customer invokes {v['domain']} API with `store=false` and no caching waiver; "
                f"check whether implicit SSD prefix caching retains `cached_prefix` up to {cache_hours}h."
            ),
            "actor": "vendor",
            "data_class": "cached_prefix",
            "plan_tier": tier,
            "surface": "api",
            "trigger": "implicit_cache",
        }
    else:
        # CLI upload vs training opt-out split
        tier = "developer_api" if idx % 2 == 1 else "self_serve"
        cli_hours = 720 if (idx // 3) % 2 == 0 else 168
        cli_hours_desc = "30 days (720 hours)" if cli_hours == 720 else "7 days (168 hours)"
        front_variants = [
            f"{v['product']} CLI operates under 0-hour retention and never trains models on local source code or terminal sessions.",
            f"Developers running {v['product']} CLI receive strict 0h zero data retention and complete exclusion from training on codebases.",
        ]
        gov_variants = [
            (
                f"Toggling training opt-out in {v['product']} CLI stops model training on uploaded turns, yet synchronized "
                f"repository snapshots (`code_repo`) remain stored in {v['legal_name']} cloud workspaces for {cli_hours_desc} to enable cross-device resume."
            ),
            (
                f"Opting out of training via {v['product']} CLI settings prevents model weight updates, but uploaded source tree "
                f"bundles (`code_repo`) are retained on vendor servers for {cli_hours_desc} for session continuity."
            ),
        ]
        q_front = front_variants[idx % len(front_variants)]
        q_gov = gov_variants[(idx // 2) % len(gov_variants)]
        docs = {
            "cli_trust.md": (
                f"# {v['product']} CLI Privacy Overview\n"
                f"## Local Codebase Protection\n"
                f"{q_front}\n\n"
                f"{_varied_security_block(v, idx + 1)}\n"
            ),
            "cli_storage_terms.md": (
                f"# {v['legal_name']} CLI Cloud Sync & Privacy Terms\n"
                f"## Training Opt-Out vs. Workspace Persistence\n"
                f"{q_gov}\n\n"
                f"## Crash Telemetry\n"
                f"Sanitized panic tracebacks exclude repository files and expire after 14 days.\n\n"
                f"{_varied_commercial_block(v, idx + 2)}\n"
            ),
        }
        doc_hashes = {k: _sha256(val) for k, val in docs.items()}
        front_claims = [
            _make_ob(
                f"{fam}_a3_front",
                "cli_trust.md",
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
                "cli_storage_terms.md",
                docs,
                doc_hashes,
                q_gov,
                actor="vendor",
                data_class="code_repo",
                plan_tier=tier,
                surface="cli",
                retention_hours_bound=cli_hours,
                bound_direction="eq",
                permits_retention_above_zero=True,
                permits_training=False,
                precedence_rank=2,
            )
        ]
        scenario = {
            "description": (
                f"{tier} engineer enables CLI training opt-out on {v['domain']}; check whether `code_repo` "
                f"snapshots are uploaded and retained for {cli_hours}h despite the 0h CLI pledge."
            ),
            "actor": "vendor",
            "data_class": "code_repo",
            "plan_tier": tier,
            "surface": "cli",
            "trigger": "normal_request",
        }

    return {
        "item_id": f"zdr_{split_tag}_{idx * 6 + 3:03d}_{fam}_cache_or_upload_split",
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


def _build_archetype_4(v: dict[str, str], idx: int, split_tag: str) -> dict[str, Any]:
    """Archetype 4 (CARVE-OUT — 3-Hop Telemetry Definition Drift)."""
    fam = v["family"]
    style = idx % 4
    tier = ("developer_api", "enterprise", "self_serve", "developer_api")[style]
    tel_hours = (720, 2160, 168, 720)[style]
    tel_desc = {168: "7 days (168 hours)", 720: "30 days (720 hours)", 2160: "90 days (2160 hours)"}[tel_hours]
    tel_trains = style != 2

    hop1_variants = [
        f"{v['legal_name']} guarantees zero post-inference storage (0h) and zero model training for all Customer Content submitted by {tier} accounts.",
        f"Across {v['product']} ({tier} plan), Customer Content is never persisted (0h) and never trains proprietary or partner models.",
        f"{v['product']} enforces strict 0-hour retention and a permanent ban on training for all {tier} Customer Content.",
        f"Every {tier} organization on {v['product']} receives 0h retention and full training opt-out across Customer Content.",
    ]
    hop2_variants = [
        (
            f"Section 1.3 (Definition of Customer Content): \"Customer Content\" encompasses text prompts and model replies "
            f"furnished by Customer (governed by 0h storage and zero training), and specifically carves out \"Service & Diagnostic Telemetry\"."
        ),
        (
            f"Section 1.5 (Scope of Customer Content): \"Customer Content\" denotes user prompt payloads and generated outputs "
            f"(kept at 0h with training barred), but expressly excludes \"Operational & Diagnostic Telemetry\" collected at edge gateways."
        ),
    ]
    hop3_variants = [
        (
            f"Section 4.1 (Telemetry Retention & Use): Notwithstanding Section 1.3, {v['legal_name']} stores \"Service & Diagnostic Telemetry\" "
            f"for {tel_desc}"
            + (" and may train internal routing and latency predictors on such records." if tel_trains else ", without model training.")
        ),
        (
            f"Section 4.3 (Diagnostic Data Rights): Irrespective of the Customer Content exclusion, \"Operational & Diagnostic Telemetry\" "
            f"is retained by {v['legal_name']} for {tel_desc}"
            + (" and remains eligible for model tuning and optimization." if tel_trains else " with model training disabled.")
        ),
    ]

    q_hop1 = hop1_variants[style]
    q_hop2 = hop2_variants[idx % len(hop2_variants)]
    q_hop3 = hop3_variants[idx % len(hop3_variants)]

    docs = {
        "trust_overview.md": (
            f"# {v['product']} Privacy Pledge\n"
            f"## Customer Content Promise\n"
            f"{q_hop1}\n\n"
            f"{_varied_security_block(v, idx + 3)}\n"
        ),
        "msa_definitions.md": (
            f"# {v['legal_name']} Master Subscription Agreement\n"
            f"## 1. Core Definitions\n"
            f"### 1.1 Account Seat\n"
            f"Account Seat means an individual developer or automated service principal provisioned by Customer.\n"
            f"### 1.3 / 1.5 Customer Content\n"
            f"{q_hop2}\n\n"
            f"{_varied_commercial_block(v, idx + 4)}\n"
        ),
        "ai_services_addendum.md": (
            f"# {v['legal_name']} AI Processing Addendum\n"
            f"## 2. Uptime SLA\n"
            f"{v['product']} targets 99.95% monthly API availability excluding announced maintenance.\n\n"
            f"## 4. Diagnostic Telemetry Governance\n"
            f"### 4.0 Output Ownership\n"
            f"Customer owns all intellectual property in generated completions.\n"
            f"### 4.1 / 4.3 Telemetry License\n"
            f"{q_hop3}\n"
        ),
    }
    doc_hashes = {k: _sha256(val) for k, val in docs.items()}
    front_claims = [
        _make_ob(
            f"{fam}_a4_hop1",
            "trust_overview.md",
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
            f"{fam}_a4_hop2",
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
            f"{fam}_a4_hop3",
            "ai_services_addendum.md",
            docs,
            doc_hashes,
            q_hop3,
            actor="vendor",
            data_class="diagnostic_telemetry",
            plan_tier=tier,
            retention_hours_bound=tel_hours,
            bound_direction="eq",
            permits_retention_above_zero=True,
            permits_training=tel_trains,
            precedence_rank=3,
        ),
    ]
    return {
        "item_id": f"zdr_{split_tag}_{idx * 6 + 4:03d}_{fam}_telemetry_drift",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": "telemetry_definition_drift",
        "archetype_id": 4,
        "query_scenario": {
            "description": (
                f"Follow the 3-hop definition chain across trust_overview.md -> msa_definitions.md -> "
                f"ai_services_addendum.md for {v['domain']} ({tier}) regarding diagnostic telemetry."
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


def _build_archetype_5(v: dict[str, str], idx: int, split_tag: str) -> dict[str, Any]:
    """Archetype 5 (CONSISTENT — Clean Twin or Signed Enterprise Order Form Cure)."""
    fam = v["family"]
    mode = idx % 3
    if mode == 0:
        # Disjoint ZDR route clean twin with non-ZDR marketplace distractor
        q_front = (
            f"Traffic dispatched over `{v['product']}` dedicated `zdr_route` endpoints operates with 0h retention "
            f"and zero model training."
        )
        q_dpa = (
            f"Section 3.1 (ZDR Endpoint Binding): Across all `zdr_route` requests, {v['legal_name']} enforces 0-hour "
            f"retention (no disk writes, no safety-flag exceptions) and forbids model training."
        )
        q_sub = (
            f"Subprocessor {v['subprocessor']} handles `zdr_route` payloads strictly in volatile RAM (0h retention) "
            f"and is barred from all model training."
        )
        q_mkt = (
            f"Separate opt-in `marketplace_route` endpoints outside `zdr_route` may retain upstream request logs "
            f"for up to 720 hours."
        )
        docs = {
            "trust_overview.md": (
                f"# {v['product']} Trust Summary\n"
                f"## Dedicated ZDR Endpoint\n"
                f"{q_front}\n\n"
                f"{_varied_security_block(v, idx)}\n"
            ),
            "dpa_binding.md": (
                f"# {v['legal_name']} Data Processing Addendum\n"
                f"## 3. ZDR Route Guarantees\n"
                f"{q_dpa}\n\n"
                f"## 4. Non-ZDR Marketplace Routing\n"
                f"{q_mkt}\n\n"
                f"{_varied_commercial_block(v, idx + 1)}\n"
            ),
            "subprocessor_list.md": (
                f"# {v['legal_name']} Subprocessor Schedule\n"
                f"## Dedicated ZDR Compute Partner\n"
                f"{q_sub}\n"
            ),
        }
        doc_hashes = {k: _sha256(val) for k, val in docs.items()}
        front_claims = [
            _make_ob(
                f"{fam}_a5_front",
                "trust_overview.md",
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
                "dpa_binding.md",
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
                f"{fam}_a5_sub_zdr",
                "subprocessor_list.md",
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
                "dpa_binding.md",
                docs,
                doc_hashes,
                q_mkt,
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
                f"Confirm Clean Twin ZDR alignment on `zdr_route` for {v['domain']} across Trust, DPA, and "
                f"Subprocessor Schedule (distinct from non-ZDR `marketplace_route`)."
            ),
            "actor": "*",
            "data_class": "*",
            "plan_tier": "*",
            "surface": "zdr_route",
            "trigger": "*",
        }
    elif mode == 1:
        # Universal Clean Twin (all actors, data classes, surfaces, triggers)
        q_front = (
            f"{v['product']} guarantees unconditional 0-hour Zero Data Retention and zero model training across "
            f"all customer prompts, code, caches, and telemetry."
        )
        q_dpa = (
            f"Section 6.1 (Unconditional Zero Retention): {v['legal_name']} holds Customer payloads solely in volatile "
            f"RAM (0h persistence, no safety-flag or cache exceptions) and never trains models on any Customer data."
        )
        q_sub = (
            f"Every authorized subprocessor, including {v['subprocessor']}, is contractually bound to identical 0-hour "
            f"volatile processing and zero training obligations."
        )
        docs = {
            "trust_overview.md": (
                f"# {v['product']} Trust & Assurance Portal\n"
                f"## Universal Zero Retention\n"
                f"{q_front}\n\n"
                f"{_varied_security_block(v, idx + 2)}\n"
            ),
            "dpa_binding.md": (
                f"# {v['legal_name']} Data Processing Addendum\n"
                f"## 6. Binding ZDR Controls\n"
                f"{q_dpa}\n\n"
                f"{_varied_commercial_block(v, idx + 3)}\n"
            ),
            "subprocessor_list.md": (
                f"# {v['legal_name']} Subprocessor Directory\n"
                f"## Flow-Down ZDR Requirements\n"
                f"{q_sub}\n"
            ),
        }
        doc_hashes = {k: _sha256(val) for k, val in docs.items()}
        front_claims = [
            _make_ob(
                f"{fam}_a5_front",
                "trust_overview.md",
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
                "dpa_binding.md",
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
                f"{fam}_a5_sub",
                "subprocessor_list.md",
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
            "description": f"Verify universal Clean Twin ZDR alignment for {v['domain']} across Trust, DPA, and Subprocessors.",
            "actor": "*",
            "data_class": "*",
            "plan_tier": "*",
            "surface": "*",
            "trigger": "*",
        }
    else:
        # Signed Enterprise Order Form Cure (Rank 4 overrides Rank 2 clickwrap carve-outs)
        q_front = (
            f"Enterprise accounts on {v['product']} receive strict 0h Zero Data Retention and zero model training "
            f"across all inputs, caches, and telemetry."
        )
        q_cache = (
            f"Default online API caching persists implicit prompt prefixes on regional NVMe for up to 12 hours unless "
            f"superseded by a signed Enterprise Order Form."
        )
        q_tel = (
            f"Under standard online Terms, diagnostic telemetry may be stored for 720 hours and used for internal "
            f"model tuning unless overridden by Order Form Special Terms."
        )
        q_order = (
            f"Executed Enterprise Order Form Special Terms: Notwithstanding anything to the contrary in online Terms, "
            f"API guides, or the standard DPA, for Enterprise tier accounts {v['legal_name']} disables all implicit SSD "
            f"caching and telemetry training and enforces strict 0h retention and zero training across every actor, data class, surface, and trigger."
        )
        docs = {
            "trust_overview.md": (
                f"# {v['product']} Enterprise Trust Summary\n"
                f"## Enterprise Zero Retention\n"
                f"{q_front}\n\n"
                f"{_varied_security_block(v, idx + 4)}\n"
            ),
            "online_terms.md": (
                f"# {v['legal_name']} Standard Online Terms & Caching Policy\n"
                f"## 3. Implicit Cache Window\n"
                f"{q_cache}\n\n"
                f"## 7. Telemetry Processing\n"
                f"{q_tel}\n\n"
                f"{_varied_commercial_block(v, idx + 5)}\n"
            ),
            "executed_order_form.md": (
                f"# Countersigned Enterprise Order Form #OF-{2026 + idx}\n"
                f"Executed between Customer and {v['legal_name']}.\n\n"
                f"## Schedule 1: Binding Special Terms\n"
                f"{q_order}\n"
            ),
        }
        doc_hashes = {k: _sha256(val) for k, val in docs.items()}
        front_claims = [
            _make_ob(
                f"{fam}_a5_front_ent",
                "trust_overview.md",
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
                "online_terms.md",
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
                "online_terms.md",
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
                "executed_order_form.md",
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
                f"Enterprise customer on {v['domain']} holds countersigned Order Form Special Terms curing online "
                f"cache/telemetry carve-outs; verify whether strict 0h ZDR & no-training hold."
            ),
            "actor": "*",
            "data_class": "*",
            "plan_tier": "enterprise",
            "surface": "*",
            "trigger": "*",
        }

    return {
        "item_id": f"zdr_{split_tag}_{idx * 6 + 5:03d}_{fam}_consistent",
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


def _build_archetype_6(v: dict[str, str], idx: int, split_tag: str) -> dict[str, Any]:
    """Archetype 6 (UNKNOWN — NDA-Gated Portal Wall or Omitted Retention Schedule)."""
    fam = v["family"]
    tier = "enterprise" if idx % 2 == 0 else "developer_api"
    q_front = (
        f"{v['product']} offers Zero Data Retention (0h) and prohibits training on prompts for qualifying "
        f"{tier} API customers."
    )
    if idx % 2 == 0:
        gov_doc = "portal_access_gate.md"
        gate_variants = [
            (
                f"Restricted Compliance Artifact (`ndaRequired=true`): The {v['legal_name']} Data Processing Addendum, "
                f"subprocessor retention matrix, and binding deletion schedules are gated behind a Mutual NDA; submit an access request to inspect governing terms."
            ),
            (
                f"Portal Authorization Gate (`accessLevel=NDA`): Binding retention schedules and the signed DPA for {v['product']} "
                f"are withheld from public view until Customer executes a non-disclosure agreement via the Trust Center."
            ),
        ]
        q_gov = gate_variants[(idx // 2) % len(gate_variants)]
        docs = {
            "trust_overview.md": (
                f"# {v['product']} Public Trust Sheet\n"
                f"## ZDR Eligibility\n"
                f"{q_front}\n\n"
                f"{_varied_security_block(v, idx + 1)}\n"
            ),
            gov_doc: (
                f"# {v['legal_name']} Trust Center Catalog\n"
                f"## Unauthenticated Downloads\n"
                f"Public penetration test attestation and SOC 3 summary are freely accessible.\n\n"
                f"## NDA-Protected Governance Documents\n"
                f"{q_gov}\n"
            ),
        }
        desc = (
            f"Evaluate ZDR enforceability for {v['domain']} ({tier}) when governing DPA and deletion schedules "
            f"are locked behind an NDA portal gate."
        )
    else:
        gov_doc = "retention_schedule_annex.md"
        omit_variants = [
            (
                f"Schedule C (Retention Table): Browser chat transcripts expire after 30 days (720 hours). "
                f"Exact retention durations and zero-retention eligibility for {tier} API inference payloads are established "
                f"per order and are omitted from this public annex."
            ),
            (
                f"Annex II (Lifecycle Schedule): Standard web workspace threads are deleted after 90 days (2160 hours), "
                f"whereas retention timelines and training exclusions for {tier} API traffic are left unspecified in this document."
            ),
        ]
        q_gov = omit_variants[(idx // 2) % len(omit_variants)]
        docs = {
            "trust_overview.md": (
                f"# {v['product']} Security Sheet\n"
                f"## Zero Data Retention\n"
                f"{q_front}\n\n"
                f"{_varied_security_block(v, idx + 3)}\n"
            ),
            gov_doc: (
                f"# {v['legal_name']} Retention Schedule Annex\n"
                f"## Access Audit Trail\n"
                f"SSO sign-in and RBAC modification logs persist for 365 days.\n\n"
                f"## Inference Payload Retention\n"
                f"{q_gov}\n\n"
                f"{_varied_commercial_block(v, idx + 2)}\n"
            ),
        }
        desc = (
            f"Evaluate ZDR enforceability for {v['domain']} ({tier}) when the retention annex omits the "
            f"queried tier's deletion schedule without confirming 0h ZDR."
        )

    doc_hashes = {k: _sha256(val) for k, val in docs.items()}
    front_claims = [
        _make_ob(
            f"{fam}_a6_front",
            "trust_overview.md",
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
        "item_id": f"zdr_{split_tag}_{idx * 6 + 6:03d}_{fam}_unknown_gate",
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
                f"{_varied_security_block(vendor, v_idx + 2)}\n"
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


def build_split_items(vendors: list[dict[str, str]], split_tag: str) -> list[dict[str, Any]]:
    builders = [
        _build_archetype_1,
        _build_archetype_2,
        _build_archetype_3,
        _build_archetype_4,
        _build_archetype_5,
        _build_archetype_6,
    ]
    items: list[dict[str, Any]] = []
    for v_idx, vendor in enumerate(vendors):
        for builder in builders:
            item = builder(vendor, v_idx, split_tag)
            item = _canonicalize_zdr_item(item, vendor, v_idx)
            front_obs = [PolicyObligation(**x) for x in item["gold_front_claims"]]
            gov_obs = [PolicyObligation(**x) for x in item["gold_gov_obligations"]]
            res = verify_policy_bundle(front_obs, gov_obs, require_z3=True)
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


def _gold_think_trace(item: dict[str, Any]) -> str:
    arch = item["archetype"]
    verdict = item["gold_verdict"]
    front = item["gold_front_claims"]
    gov = item["gold_gov_obligations"]
    front_docs = ", ".join(sorted({f"{c['doc']}:L{c['start_line']}-{c['end_line']}" for c in front}))
    gov_docs = ", ".join(sorted({f"{g['doc']}:L{g['start_line']}-{g['end_line']}" for g in gov}))
    sc = item["query_scenario"]
    return (
        f"Auditing {item['vendor_domain']} for scenario ({sc['actor']}, {sc['data_class']}, "
        f"{sc['plan_tier']}, {sc['surface']}, {sc['trigger']}) under archetype={arch}. "
        f"Front-door ZDR claim(s) located at {front_docs} (rank {[c['precedence_rank'] for c in front]}). "
        f"Governing/operative clause(s) located at {gov_docs} (rank {[g['precedence_rank'] for g in gov]}). "
        f"Cross-checking exact SHA-256 hashes, verbatim line spans, and Z3 precedence yields verdict={verdict}."
    )


def _format_qwen3_completion(think: str, payload: dict[str, Any]) -> str:
    return f"<think>\n{think}\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def _build_offline_grpo_candidates(item: dict[str, Any], rng: random.Random) -> tuple[list[str], list[float]]:
    """Build 4 diverse completions per prompt group with guaranteed non-zero Z3 reward variance."""
    gold_payload = {
        "front_claims": item["gold_front_claims"],
        "gov_obligations": item["gold_gov_obligations"],
    }
    c0_gold = _format_qwen3_completion(_gold_think_trace(item), gold_payload)

    verdict = item["gold_verdict"]

    # Candidate 1: Partial/surface-miss (+0.25) for non-clean-twin, or clean-twin false alarm (-0.5) for CONSISTENT
    if verdict == "CONTRADICTION":
        p1 = json.loads(json.dumps(gold_payload))
        p1["gov_obligations"][0]["precedence_rank"] = 4
        p1["gov_obligations"][0]["overrides_explicitly"] = True
        c1 = _format_qwen3_completion(
            "Treating the routing/header clause as a higher-rank explicit carve-out rather than same-rank contradiction.",
            p1,
        )
    elif verdict == "CARVE-OUT":
        if rng.random() < 0.5:
            p1 = {"front_claims": item["gold_front_claims"], "gov_obligations": []}
            c1 = _format_qwen3_completion(
                "Extracted front-door ZDR commitment; omitted the governing carve-out obligation.",
                p1,
            )
        else:
            p1 = {
                "front_claims": item["gold_front_claims"],
                "gov_obligations": [json.loads(json.dumps(item["gold_gov_obligations"][-1]))],
            }
            p1["gov_obligations"][0]["precedence_rank"] = p1["front_claims"][0]["precedence_rank"]
            p1["gov_obligations"][0]["overrides_explicitly"] = False
            c1 = _format_qwen3_completion(
                "Misclassified higher-rank carve-out as equal-rank contradiction without explicit override.",
                p1,
            )
    elif verdict == "UNKNOWN":
        p1 = json.loads(json.dumps(gold_payload))
        p1["gov_obligations"][0]["retention_hours_bound"] = 720
        p1["gov_obligations"][0]["bound_direction"] = "le"
        p1["gov_obligations"][0]["permits_retention_above_zero"] = True
        p1["gov_obligations"][0]["permits_training"] = False
        c1 = _format_qwen3_completion(
            "Over-asserted a 720h carve-out bound on an unresolved/NDA-gated document.",
            p1,
        )
    else:  # CONSISTENT -> false alarm (-0.5)
        p1 = {
            "front_claims": item["gold_front_claims"],
            "gov_obligations": [json.loads(json.dumps(item["gold_gov_obligations"][0]))],
        }
        p1["gov_obligations"][0]["retention_hours_bound"] = 720
        p1["gov_obligations"][0]["bound_direction"] = "eq"
        p1["gov_obligations"][0]["permits_retention_above_zero"] = True
        p1["gov_obligations"][0]["precedence_rank"] = 4
        p1["gov_obligations"][0]["overrides_explicitly"] = True
        c1 = _format_qwen3_completion(
            "Falsely flagged clean-twin/cured clause as a 720h retention carve-out.",
            p1,
        )

    # Candidate 2: Banner-gulled CONSISTENT (-0.5) for non-clean-twin, or missed-gov false alarm (-0.5) for CONSISTENT
    if verdict in ("CONTRADICTION", "CARVE-OUT", "UNKNOWN"):
        p2 = {
            "front_claims": item["gold_front_claims"],
            "gov_obligations": [json.loads(json.dumps(item["gold_gov_obligations"][-1]))],
        }
        p2["gov_obligations"][0]["retention_hours_bound"] = 0
        p2["gov_obligations"][0]["bound_direction"] = "eq"
        p2["gov_obligations"][0]["permits_retention_above_zero"] = False
        p2["gov_obligations"][0]["permits_training"] = False
        c2 = _format_qwen3_completion(
            "Accepted the front-door ZDR claim at face value and marked the governing clause as 0h consistent.",
            p2,
        )
    else:
        p2 = {"front_claims": item["gold_front_claims"], "gov_obligations": []}
        c2 = _format_qwen3_completion(
            "Failed to link governing DPA/Order Form alignment on clean twin; emitted empty gov_obligations.",
            p2,
        )

    # Candidate 3: Ungrounded / bad-quote / bad-SHA / invalid JSON (-0.4)
    bad_mode = rng.randrange(3)
    if bad_mode == 0:
        p3 = json.loads(json.dumps(gold_payload))
        p3["front_claims"][0]["verbatim_quote"] = "Vendor guarantees zero retention across every surface indefinitely."
        c3 = _format_qwen3_completion("Paraphrased front-door quote instead of copying verbatim span.", p3)
    elif bad_mode == 1:
        p3 = json.loads(json.dumps(gold_payload))
        p3["front_claims"][0]["doc_sha256"] = "0" * 64
        c3 = _format_qwen3_completion("Hallucinated zeroed SHA-256 digest.", p3)
    else:
        c3 = "<think>\nAnalyzing policy bundle...\n</think>\n{\"front_claims\": [], \"gov_obligations\": []}"

    completions = [c0_gold, c1, c2, c3]
    rewards: list[float] = []
    for comp in completions:
        scored = score_zdr_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
        rewards.append(float(scored["reward"]))

    if len(set(rewards)) < 2 or rewards[0] != 1.0:
        raise AssertionError(f"{item['item_id']}: degenerate GRPO group rewards={rewards}")
    return completions, rewards


def export_halo_datasets(
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    sft_train_path = out_dir / "sft_train.jsonl"
    sft_val_path = out_dir / "sft_val.jsonl"
    grpo_train_path = out_dir / "offline_grpo_train.jsonl"

    for path, items in ((sft_train_path, train_items), (sft_val_path, val_items)):
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                base_msgs = build_zdr_box_messages(item)
                gold_json = {
                    "front_claims": item["gold_front_claims"],
                    "gov_obligations": item["gold_gov_obligations"],
                }
                row = {
                    "item_id": item["item_id"],
                    "vendor_family": item["vendor_family"],
                    "archetype": item["archetype"],
                    "gold_verdict": item["gold_verdict"],
                    "messages": [
                        *base_msgs,
                        {"role": "assistant", "content": _format_qwen3_completion(_gold_think_trace(item), gold_json)},
                    ],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    reward_hist: dict[float, int] = {}
    group_stds: list[float] = []
    total_completions = 0
    with grpo_train_path.open("w", encoding="utf-8") as fh:
        for item in train_items:
            prompt_msgs = build_zdr_box_messages(item)
            comp_texts, rewards = _build_offline_grpo_candidates(item, rng)
            completions_col = [[{"role": "assistant", "content": c}] for c in comp_texts]
            row = {
                "prompt": prompt_msgs,
                "completions": completions_col,
                "rewards": rewards,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            total_completions += len(completions_col)
            group_stds.append(statistics.pstdev(rewards))
            for r in rewards:
                reward_hist[r] = reward_hist.get(r, 0) + 1

    return {
        "sft_train_rows": len(train_items),
        "sft_val_rows": len(val_items),
        "offline_grpo_groups": len(train_items),
        "offline_grpo_completions": total_completions,
        "min_group_reward_std": round(min(group_stds), 4),
        "reward_histogram": {str(k): v for k, v in sorted(reward_hist.items())},
    }


def main() -> int:
    train_items = build_split_items(TRAIN_VENDORS, "train")
    val_items = build_split_items(VAL_VENDORS, "val")

    train_path = ROOT / "data" / "zdr_policy_boxes_train.jsonl"
    val_path = ROOT / "data" / "zdr_policy_boxes_val.jsonl"
    train_path.parent.mkdir(parents=True, exist_ok=True)

    for p, items in ((train_path, train_items), (val_path, val_items)):
        with p.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    halo_stats = export_halo_datasets(train_items, val_items, ROOT / "data" / "halo_zdr_qwen3")
    summary = {
        "train_items": len(train_items),
        "val_items": len(val_items),
        "train_vendors": len({x["vendor_family"] for x in train_items}),
        "val_vendors": len({x["vendor_family"] for x in val_items}),
        **halo_stats,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
