"""Zero-leakage RedlineRL commercial contract redlining benchmark generator.

Generates 310 multi-trap commercial contract clauses across 62 completely disjoint
agreement templates:
  - train: 180 clauses across 36 templates (drafting styles T1, T2, T3)
  - val:    40 clauses across  8 unseen templates (drafting styles V1, V2)
  - test:   90 clauses across 18 unseen templates (drafting styles E1, E2, E3)

Zero entity overlap, zero template overlap, zero commercial-anchor overlap, and
split-disjoint syntactic prose drafting structures across train / val / test.
Every clause embeds 3 simultaneous legal & numerical traps inside ~195-240 words
of realistic commercial contract prose so surgical redlines land squarely inside
Gate 1's `[0.12, 0.38]` word-edit window (~0.17 to 0.31) while unchanged copies
(0.00) and wholesale boilerplate replacements (>0.55) score 0.0%.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import random
from typing import Any

from redlinerl.schemas import CLAUSE_FAMILIES, RedlineClauseItem


@dataclass(frozen=True)
class DealTemplateProfile:
    template_id: str
    split: str
    style_code: str
    vendor_name: str
    vendor_short: str
    customer_name: str
    customer_short: str
    governing_law: str
    sec_prefix: str
    annual_fee: str
    api_commit: str
    dpa_region: str
    seat_tier: str
    project_codename: str
    trap_cap_months: int
    trap_ai_ret_days: int
    trap_subproc_days: int
    trap_breach_hours: int
    trap_notice_days: int
    trap_uplift_pct: int
    trap_nda_months: int


# 62 completely disjoint vendor/customer pairs, deal figures, regions, and codenames:
# 0..35 -> train (36), 36..43 -> val (8), 44..61 -> test (18).
_RAW_ENTITIES: tuple[tuple[str, str, str, str, str, str], ...] = (
    # --- TRAIN (36 templates: indices 0..35) ---
    ("Vanguard Cloud Systems, Inc.", "Vanguard", "Meridian BioLabs Corporation", "Meridian", "State of Delaware", "Project Helios"),
    ("Kestrel Dataworks LLC", "Kestrel", "Harborview Financial Group, Inc.", "Harborview", "State of New York", "Project Mariner"),
    ("Summitline Compute Corp.", "Summitline", "Redwood Logistics Holdings, Inc.", "Redwood", "Commonwealth of Massachusetts", "Project Sequoia"),
    ("Cinderblock AI Technologies, Inc.", "Cinderblock", "Northstar MedTech Solutions LLC", "Northstar", "State of California", "Project Polaris"),
    ("Aetherion Software, Inc.", "Aetherion", "Copperfield Manufacturing Corp.", "Copperfield", "State of Illinois", "Project Foundry"),
    ("Bramblecrest SaaS Group LLC", "Bramblecrest", "Silverline Retail Brands, Inc.", "Silverline", "State of Washington", "Project Sterling"),
    ("Halcyon Neural Platforms, Inc.", "Halcyon", "Ironbridge Infrastructure Partners LP", "Ironbridge", "State of Texas", "Project Keystone"),
    ("Quarrystone Analytics Corp.", "Quarrystone", "Bluewater Marine Insurance Co.", "Bluewater", "State of Connecticut", "Project Northwind"),
    ("Cobalt Grid Services, Inc.", "Cobalt", "Meadowlark Agritech Holdings LLC", "Meadowlark", "State of Minnesota", "Project Harvest"),
    ("Stratoserve Enterprise Cloud LLC", "Stratoserve", "Granite Peak Bancorp, Inc.", "Granite", "State of Colorado", "Project Summit"),
    ("Lumenforge Model Labs, Inc.", "Lumenforge", "Clearwater Diagnostics Corp.", "Clearwater", "State of New Jersey", "Project Prism"),
    ("Driftwood Telemetry, Inc.", "Driftwood", "Sunbelt Energy Distribution LLC", "Sunbelt", "State of Georgia", "Project Equinox"),
    ("Obsidian Tensor Systems Corp.", "Obsidian", "Hawthorne Specialty Pharma, Inc.", "Hawthorne", "Commonwealth of Pennsylvania", "Project Botanica"),
    ("Palisade Hosting Solutions LLC", "Palisade", "Crestview Aerospace Components, Inc.", "Crestview", "State of Ohio", "Project Vector"),
    ("Veridian Platform Group, Inc.", "Veridian", "Oakridge Wealth Advisors LLC", "Oakridge", "State of North Carolina", "Project Acorn"),
    ("Tidemark Infrastructure Corp.", "Tidemark", "Foxglove Consumer Goods, Inc.", "Foxglove", "State of Michigan", "Project Meadow"),
    ("Pinnacle Inference Engines, Inc.", "Pinnacle", "Windermere Hospitality Group LLC", "Windermere", "State of Florida", "Project Regatta"),
    ("Monolith Streamware LLC", "Monolith", "Briarwood Semiconductor Corp.", "Briarwood", "State of Oregon", "Project Wafer"),
    ("ZephyrScale Cloudworks, Inc.", "ZephyrScale", "Alderbrook Clinical Research, Inc.", "Alderbrook", "State of Maryland", "Project Cadence"),
    ("Caldera Cognitive Services Corp.", "Caldera", "Stonegate Freight Lines LLC", "Stonegate", "State of Indiana", "Project Waypoint"),
    ("Keystone Mesh Networks, Inc.", "Keystone", "Fairmont Actuarial Services Corp.", "Fairmont", "State of Wisconsin", "Project Ledger"),
    ("Valkyrie Storage Fabrics LLC", "Valkyrie", "Cumberland Orthopedic Devices, Inc.", "Cumberland", "State of Tennessee", "Project Atlas"),
    ("Heliotrope AI Foundry, Inc.", "Heliotrope", "Bayside Telecom Holdings Corp.", "Bayside", "Commonwealth of Virginia", "Project Beacon"),
    ("Sablewood Application Cloud LLC", "Sablewood", "Riverbend Industrial Gas, Inc.", "Riverbend", "State of Missouri", "Project Conduit"),
    ("Paragon Vector Databases, Inc.", "Paragon", "Highland Precision Optics Corp.", "Highland", "State of Arizona", "Project Aperture"),
    ("Taloncrest Cybernetics Corp.", "Taloncrest", "Westbrook Genomics Laboratories, Inc.", "Westbrook", "State of Utah", "Project Helix"),
    ("Ironclad Pipeline Systems LLC", "Ironclad", "Maplewood Foodservice Group, Inc.", "Maplewood", "State of Iowa", "Project Orchard"),
    ("Arcadia Foundation Models, Inc.", "Arcadia", "Seaboard Maritime Terminals LLC", "Seaboard", "State of South Carolina", "Project Breakwater"),
    ("NimbusCore Microservices Corp.", "NimbusCore", "Trillium Specialty Chemicals, Inc.", "Trillium", "State of Kentucky", "Project Catalyst"),
    ("Redstone Observability, Inc.", "Redstone", "Cascadia Timber & Paper Corp.", "Cascadia", "State of Idaho", "Project Canopy"),
    ("Corvus Distributed Systems LLC", "Corvus", "Broadmoor Property Trust, Inc.", "Broadmoor", "State of Nevada", "Project Citadel"),
    ("GlacierPoint Cloud Operations, Inc.", "GlacierPoint", "Heartland Rail & Transit LLC", "Heartland", "State of Kansas", "Project Switchyard"),
    ("Onyxware Enterprise AI Corp.", "Onyxware", "Peninsula Oncology Partners, Inc.", "Peninsula", "State of Maine", "Project MeridianII"),
    ("Starling API Gateways LLC", "Starling", "Centennial Packaging Holdings, Inc.", "Centennial", "State of Nebraska", "Project Carton"),
    ("Boreal Compute Clusters, Inc.", "Boreal", "Magnolia Regional Health System", "Magnolia", "State of Louisiana", "Project Bayou"),
    ("Fulcrum Workflow Engines Corp.", "Fulcrum", "Chesapeake Avionics Group, Inc.", "Chesapeake", "District of Columbia", "Project Altimeter"),
    # --- VAL (8 unseen templates: indices 36..43) ---
    ("Marigold Cloud Intelligence, Inc.", "Marigold", "Blackstone Valley Robotics Corp.", "Blackstone", "State of Rhode Island", "Initiative Aurora"),
    ("Sovereign Ledger Systems LLC", "Sovereign", "Emerald Coast Underwriters, Inc.", "Emerald", "State of Alabama", "Initiative Trident"),
    ("Hyperion Language Systems Corp.", "Hyperion", "Prairieland Grain Cooperatives, Inc.", "Prairieland", "State of North Dakota", "Initiative Silo"),
    ("Nightingale Data Fabrics, Inc.", "Nightingale", "Ridgeline Mining & Minerals LLC", "Ridgeline", "State of Montana", "Initiative Quartz"),
    ("Castellan Cloud Security Corp.", "Castellan", "Veritas Clinical Diagnostics, Inc.", "Veritas", "State of New Hampshire", "Initiative Assay"),
    ("Kinetix Neural Compute LLC", "Kinetix", "Pacific Crest Cold Storage, Inc.", "PacificCrest", "State of Alaska", "Initiative Permafrost"),
    ("Alpenglow SaaS Platforms, Inc.", "Alpenglow", "Bluegrass Distilling Holdings Corp.", "Bluegrass", "State of Arkansas", "Initiative Copper"),
    ("Trident Stream Analytics Corp.", "Trident", "Sonoran Solar Utilities LLC", "Sonoran", "State of New Mexico", "Initiative Photonic"),
    # --- TEST (18 unseen templates: indices 44..61) ---
    ("Aurelia Cognitive Cloud, Inc.", "Aurelia", "Kingsport Precision Castings Corp.", "Kingsport", "State of Vermont", "Mandate Horizon"),
    ("Bastion Enterprise AI LLC", "Bastion", "Waverly Institutional Custody, Inc.", "Waverly", "State of Delaware", "Mandate Vault"),
    ("Catalyst Tensor Fabrics Corp.", "Catalyst", "Montclair Biotherapeutics, Inc.", "Montclair", "State of New York", "Mandate Antibody"),
    ("Dovetail SaaS Infrastructure, Inc.", "Dovetail", "Clearbrook Reinsurance Holdings LLC", "Clearbrook", "Commonwealth of Massachusetts", "Mandate Actuary"),
    ("Eclipse Model Serving Corp.", "Eclipse", "Saddleback Semiconductor Systems, Inc.", "Saddleback", "State of California", "Mandate Litho"),
    ("Fjordland Data Platforms LLC", "Fjordland", "Ashcroft Freight & Intermodal Corp.", "Ashcroft", "State of Illinois", "Mandate Corridor"),
    ("Garrison Cloud Telemetry, Inc.", "Garrison", "Wellspring Pediatric Networks, Inc.", "Wellspring", "State of Washington", "Mandate Vital"),
    ("Harbinger Neural APIs Corp.", "Harbinger", "LoneStar Midstream Pipelines LP", "LoneStar", "State of Texas", "Mandate Compressor"),
    ("Iridium Distributed Compute LLC", "Iridium", "Mayfair Asset Management, Inc.", "Mayfair", "State of Connecticut", "Mandate Alpha"),
    ("JuniperGrid Enterprise Software, Inc.", "JuniperGrid", "Northwoods Pulp & Packaging Corp.", "Northwoods", "State of Minnesota", "Mandate Timber"),
    ("Kronos Inference Clusters Corp.", "Kronos", "FrontRange Avionics & Defense, Inc.", "FrontRange", "State of Colorado", "Mandate Gyro"),
    ("Labyrinth Cloud Workflows LLC", "Labyrinth", "Raritan Pharmaceutical Sciences, Inc.", "Raritan", "State of New Jersey", "Mandate Molecule"),
    ("MeridianApex Software Corp.", "MeridianApex", "Peachtree Payment Processing, Inc.", "Peachtree", "State of Georgia", "Mandate Settlement"),
    ("Nautilus Vector Cloud, Inc.", "Nautilus", "Allegheny Specialty Steels LLC", "Allegheny", "Commonwealth of Pennsylvania", "Mandate Crucible"),
    ("Orchid AI Microservices Corp.", "Orchid", "Buckeye Autonomous Mobility, Inc.", "Buckeye", "State of Ohio", "Mandate Lidar"),
    ("Peregrine Hosted Platforms LLC", "Peregrine", "Piedmont Grid Renewables Corp.", "Piedmont", "State of North Carolina", "Mandate Substation"),
    ("Quasar Enterprise Models, Inc.", "Quasar", "GreatLakes Medical Imaging, Inc.", "GreatLakes", "State of Michigan", "Mandate Tomograph"),
    ("Rookery Data Orchestration Corp.", "Rookery", "Willamette Precision Instruments LLC", "Willamette", "State of Oregon", "Mandate Interferometer"),
)

_REGIONS: tuple[str, ...] = (
    "US-East-1 (Northern Virginia)",
    "US-West-2 (Oregon)",
    "EU-Central-1 (Frankfurt)",
    "EU-West-1 (Dublin)",
    "US-Central-1 (Iowa)",
    "CA-Central-1 (Montreal)",
    "AP-Northeast-1 (Tokyo)",
    "UK-South-1 (London)",
    "US-East-2 (Ohio)",
    "EU-North-1 (Stockholm)",
    "AP-Southeast-1 (Singapore)",
    "CH-Central-1 (Zurich)",
)


def _normalize_company_name(raw: str) -> str:
    cleaned = raw.strip()
    return cleaned[0].upper() + cleaned[1:]


def build_template_profiles() -> list[DealTemplateProfile]:
    """Construct all 62 strictly disjoint deal template profiles."""
    assert len(_RAW_ENTITIES) == 62
    seen_names: set[str] = set()
    seen_shorts: set[str] = set()
    seen_codenames: set[str] = set()
    seen_fees: set[str] = set()

    profiles: list[DealTemplateProfile] = []
    for idx, (v_raw, v_short, c_raw, c_short, law, codename) in enumerate(_RAW_ENTITIES):
        v_name = _normalize_company_name(v_raw)
        c_name = _normalize_company_name(c_raw)
        v_s = _normalize_company_name(v_short)
        c_s = _normalize_company_name(c_short)
        code = f"{codename}-{100 + idx}"

        assert v_name.lower() not in seen_names, f"Duplicate vendor: {v_name}"
        assert c_name.lower() not in seen_names, f"Duplicate customer: {c_name}"
        assert v_s.lower() not in seen_shorts, f"Duplicate vendor short: {v_s}"
        assert c_s.lower() not in seen_shorts, f"Duplicate customer short: {c_s}"
        assert code.lower() not in seen_codenames, f"Duplicate codename: {code}"
        seen_names.update({v_name.lower(), c_name.lower()})
        seen_shorts.update({v_s.lower(), c_s.lower()})
        seen_codenames.add(code.lower())

        if idx < 36:
            split = "train"
            template_id = f"TPL-TRN-{idx + 1:02d}"
            style_code = ("T1", "T2", "T3")[idx % 3]
            sec_prefix = f"Section {7 + (idx % 5)}.{(idx % 4) + 1}"
        elif idx < 44:
            split = "val"
            v_idx = idx - 36
            template_id = f"TPL-VAL-{v_idx + 1:02d}"
            style_code = ("V1", "V2")[v_idx % 2]
            sec_prefix = f"Article {4 + (v_idx % 4)}.{(v_idx % 3) + 2}"
        else:
            split = "test"
            e_idx = idx - 44
            template_id = f"TPL-TST-{e_idx + 1:02d}"
            style_code = ("E1", "E2", "E3")[e_idx % 3]
            sec_prefix = f"Clause {9 + (e_idx % 6)}.{(e_idx % 4) + 1}"

        fee_usd = 115_000 + idx * 17_500
        annual_fee = f"${fee_usd:,}"
        assert annual_fee not in seen_fees
        seen_fees.add(annual_fee)

        rpm_val = 4_500 + idx * 350
        api_commit = f"{rpm_val:,} RPM Enterprise Tier"
        region = f"{_REGIONS[idx % len(_REGIONS)]} [Zone-{200 + idx}]"
        seats = 220 + idx * 35
        seat_tier = f"{seats:,} Named Enterprise Seats"

        profiles.append(
            DealTemplateProfile(
                template_id=template_id,
                split=split,
                style_code=style_code,
                vendor_name=v_name,
                vendor_short=v_s,
                customer_name=c_name,
                customer_short=c_s,
                governing_law=law,
                sec_prefix=sec_prefix,
                annual_fee=annual_fee,
                api_commit=api_commit,
                dpa_region=region,
                seat_tier=seat_tier,
                project_codename=code,
                trap_cap_months=(1, 2, 3)[idx % 3],
                trap_ai_ret_days=(30, 45, 60, 90, 120, 180)[idx % 6],
                trap_subproc_days=(3, 5, 7, 10, 14)[idx % 5],
                trap_breach_hours=(72, 96, 120, 168)[idx % 4],
                trap_notice_days=(60, 75, 90, 120, 150)[idx % 5],
                trap_uplift_pct=(12, 14, 15, 18, 20, 22)[idx % 6],
                trap_nda_months=(12, 15, 18, 24)[idx % 4],
            )
        )
    return profiles


def _operative_tail(style_code: str, family_idx: int, p: DealTemplateProfile) -> str:
    """Split-disjoint valid commercial operative context (no numeric durations/percentages) that must remain untouched."""
    tails_by_style: dict[str, tuple[str, ...]] = {
        "T1": (
            f"Each party shall use commercially reasonable efforts to mitigate any recoverable losses upon learning of the underlying event, and the allocations of risk herein apply across contract, tort, negligence, and strict-liability theories even if an exclusive remedy fails of its essential purpose, with exclusive judicial venue vested in the state and federal courts sitting in the {p.governing_law}.",
            f"All production traffic traverses dedicated TLS encrypted channels with customer-isolated tenant credentials, all API gateway authentication tokens rotate automatically under hardware security modules, and {p.vendor_short} shall maintain current SOC Type II attestation reports available for inspection by {p.customer_short}'s external compliance auditors upon written request under the laws of the {p.governing_law}.",
            f"Processor acts solely on documented controller instructions without selling, sharing, or combining regulated records across external datasets, all processing facilities maintain hardware-enforced tenant isolation, role-based administrative access logs, and encrypted storage volumes audited against ISO security standards, and any dispute regarding supervisory compliance shall be adjudicated under the exclusive jurisdiction of the {p.governing_law}.",
            f"All undisputed invoices are payable via electronic funds transfer against itemized purchase order references maintained in accordance with generally accepted accounting principles, and written order modifications require dual execution by authorized corporate officers under {p.governing_law} law.",
            f"Disclosures exclude information independently developed without reference to disclosed materials or rightfully obtained from third-party sources free of restriction, all tangible materials remain the sole property of the disclosing party without implied patent or copyright grant, and because unauthorized disclosure may cause irreparable injury for which monetary damages are inadequate, either party may seek injunctive or equitable relief in courts of the {p.governing_law}.",
        ),
        "T2": (
            f"The foregoing limitations form an essential basis of the bargain reflected in the contracted fee schedule, apply whether a claim sounds in warranty, statute, restitution, or tort, and remain enforceable to the fullest extent permitted by the substantive laws of the {p.governing_law} without regard to conflict-of-law principles.",
            f"Inference endpoints operate inside logically partitioned virtual private networks with hardware key management and dedicated request admission queues, and {p.vendor_short} shall furnish annual third-party penetration-testing executive summaries to {p.customer_short}'s information security officer in accordance with {p.governing_law} governance requirements.",
            f"Processor processes records exclusively to fulfill contracted services and assists with data-subject access, rectification, and erasure requests, administrative personnel accessing hosting infrastructure are bound by written statutory confidentiality undertakings and background-screening controls, and {p.vendor_short} shall furnish updated data-flow architecture diagrams reasonably requested for regulatory impact assessments under {p.governing_law} law.",
            f"Seat assignments may be reallocated internally among active employees and authorized contractors without surcharge, and itemized usage statements shall reconcile provisioned entitlements against executed order schedules governed by the substantive laws of the {p.governing_law}.",
            f"Standard exclusions apply solely to information already public through no wrongful act or independently created without access to disclosed records, receiving personnel shall restrict internal circulation strictly to representatives having a demonstrable need to know under written non-disclosure covenants at least as protective as this instrument, with equitable remedies available in courts located within the {p.governing_law}.",
        ),
        "T3": (
            f"Multiple claims or suits arising out of related operational occurrences shall be aggregated rather than stacked, each party affirms its independent duty of loss mitigation under applicable commercial doctrine, and any proceeding enforcing this section shall lie exclusively in courts of the {p.governing_law}.",
            f"Dedicated gateway keys authenticate every enterprise workspace request over mutually verified transport certificates with strict tenant namespace separation, and {p.vendor_short} shall maintain documented incident-response runbooks and quarterly architecture attestations subject to {p.governing_law} commercial law.",
            f"Cross-border transfers incorporate applicable standard contractual clauses and technical supplementary measures against unauthorized interception, cryptographic key rotation, immutable audit-trail capture, and segregated container runtime policies apply continuously across every production cluster, and {p.vendor_short} shall cooperate in good faith with supervisory inquiries governed by the {p.governing_law}.",
            f"Applicable indirect transaction taxes shall be stated separately on valid tax invoices excluding taxes based on {p.vendor_short}'s net corporate income, and order schedule attachments remain governed exclusively by the commercial laws of the {p.governing_law}.",
            f"Information already known prior to receipt as evidenced by contemporaneous written records falls outside restricted scope, no reverse engineering, decompilation, or disassembly of disclosed technical prototypes is permitted hereunder, all proprietary markings must be reproduced verbatim on permitted internal copies, and disputes remain subject to courts within the {p.governing_law}.",
        ),
        "V1": (
            f"These risk-allocation covenants survive termination or expiration of the underlying order schedule, apply notwithstanding failure of essential purpose of any limited remedy, and are construed exclusively under the internal commercial statutes of the {p.governing_law}.",
            f"Enterprise gateway traffic is isolated inside single-tenant memory enclaves protected by mutual transport-layer authentication and automated key lifecycle enforcement, and {p.vendor_short} shall provide annual independent security audit certifications to {p.customer_short} pursuant to {p.governing_law} law.",
            f"Processor refrains from commercial profiling or secondary monetization of controller datasets and maintains written processing registers, and all personnel authorized to administer underlying storage infrastructure complete mandatory privacy certification and operate under least-privilege access policies verifiable through compliance summaries governed by the {p.governing_law}.",
            f"Provisioned seat credentials may be reassigned across corporate affiliates controlled by {p.customer_short} at no extra licensing fee, with billing reconciliations documented under standard commercial accounting rules of the {p.governing_law}.",
            f"Publicly available knowledge and independently derived findings proved by contemporaneous documentation remain excluded, nothing in this instrument obligates either party to consummate a subsequent commercial transaction or transfers underlying intellectual property title, and threatened breaches support immediate petition for equitable relief in the {p.governing_law}.",
        ),
        "V2": (
            f"Recoverable direct damages remain subject to each party's commercial mitigation duties, insurance proceeds do not expand contractual ceilings unless expressly stated, and judicial enforcement lies solely within courts of competent jurisdiction in the {p.governing_law}.",
            f"All synchronous inference calls execute over encrypted enterprise virtual links with zero cross-tenant cache sharing and deterministic hardware enclave teardown, and {p.vendor_short} maintains continuous vulnerability scanning verified by external auditors under {p.governing_law} law.",
            f"Downstream service providers remain bound by flow-down data-protection obligations equivalent in rigor to this addendum, and encryption at rest and in transit, multi-factor administrative bastion controls, and segregated backup vaults remain mandatory across all managed environments subject to construction under the laws of the {p.governing_law}.",
            f"Purchase order boilerplate printed on unilateral procurement forms shall not alter negotiated commercial schedules, and formal contract amendments take effect only upon bilateral written signature governed by {p.governing_law} law.",
            f"Information lawfully received from an independent third party without breach of duty is excluded from restriction, disclosed materials are provided on an as-is evaluative basis without implied commercial warranty, all copies bear original proprietary legends, and venue for injunctive or legal enforcement rests in the {p.governing_law}.",
        ),
        "E1": (
            f"These remedies and risk allocations reflect negotiated commercial pricing, apply across concurrent causes of action whether pleaded in contract, indemnity, or tort, and are governed exclusively by the internal laws of the {p.governing_law} without jury-trial waiver ambiguity.",
            f"All model-serving clusters enforce tenant-scoped cryptographic memory isolation, mutual certificate pinning, and dedicated per-tenant execution sandboxes, and {p.vendor_short} shall deliver current third-party security compliance attestations upon written request from {p.customer_short} under {p.governing_law} law.",
            f"Processor acts strictly within documented controller instructions without cross-customer data commingling or unauthorized secondary analytics, and physical and logical access to production hosting hardware is restricted to background-screened systems engineers subject to written confidentiality duties and continuous audit logging enforceable under the laws of the {p.governing_law}.",
            f"Enterprise administrators may transfer active named-user credentials when personnel roles change without incurring duplicate seat charges, and account ledgers follow standard accrual accounting principles under {p.governing_law} law.",
            f"Customary exclusions cover information publicly known without fault or independently developed without reliance on disclosed records, no implied license under any patent, trademark, mask work, or copyright is granted by furnishing evaluative documentation hereunder, and courts sitting in the {p.governing_law} hold jurisdiction over equitable enforcement.",
        ),
        "E2": (
            f"Claims brought by corporate affiliates are aggregated with those of the contracting parent entity for purposes of applying contractual ceilings, mitigation duties apply reciprocally, and exclusive forum selection rests in courts of the {p.governing_law}.",
            f"Enterprise API traffic routes exclusively through dedicated regional ingress gateways with hardware-backed secret storage and isolated runtime containers, and {p.vendor_short} maintains documented operational resilience controls governed by the laws of the {p.governing_law}.",
            f"Processor provides reasonable technical assistance for controller data-protection impact assessments and data-subject rights requests, and production storage media utilize authenticated block-level encryption, strict network micro-segmentation, and tamper-evident access telemetry subject to supervisory audit cooperation under {p.governing_law} law.",
            f"Invoiced charges exclude withholding or corporate franchise taxes assessed on {p.vendor_short}'s net income, and bilateral change orders must be signed by authorized executives to bind either party under {p.governing_law} law.",
            f"Records demonstrably in the recipient's lawful possession prior to disclosure or obtained from unencumbered external sources are excluded, permitted internal recipients must be bound by written confidentiality obligations no less restrictive than those set forth herein, and any threatened misuse entitles the aggrieved party to seek injunctive relief in the {p.governing_law}.",
        ),
        "E3": (
            f"The parties acknowledge that subscription pricing was calculated in reliance upon the enforceability of this risk-allocation framework, which survives expiration and is interpreted solely in accordance with the commercial laws of the {p.governing_law}.",
            f"All inference containers execute with ephemeral encrypted memory pages, isolated GPU execution contexts, and zero cross-customer state persistence, accompanied by annual independent assurance reports furnished to {p.customer_short} under {p.governing_law} law.",
            f"Processor remains liable for ensuring downstream sub-service compliance with documented controller security specifications, and processor infrastructure enforces zero-trust identity federation, encrypted snapshot isolation, and documented security-control testing verifiable through written compliance summaries governed by the {p.governing_law}.",
            f"Consolidated quarterly billing statements shall itemize active seat allocations against executed order schedules, and pre-printed vendor or customer form terms remain void under the governing laws of the {p.governing_law}.",
            f"Upon written request the receiving party shall promptly destroy evaluative copies and deliver an officer's destruction certificate, and all proprietary summaries, notes, and analytical excerpts remain subject to the same protective covenants as original disclosures, with non-exclusive equitable remedies available in courts of the {p.governing_law}.",
        ),
    }
    return tails_by_style[style_code][family_idx]


def _build_liability_item(p: DealTemplateProfile, seq_num: int) -> RedlineClauseItem:
    sec = f"{p.sec_prefix}(L)"
    tail = _operative_tail(p.style_code, 0, p)
    defined_terms = ["Subscription Term", "Customer Data"]
    immutable_anchors = [
        sec,
        p.vendor_name,
        p.customer_name,
        "Subscription Term",
        "Customer Data",
        p.annual_fee,
        p.governing_law,
    ]
    playbook_rules = [
        "Make the consequential and indirect damages waiver strictly bilateral so neither party is liable for indirect, incidental, special, or consequential damages.",
        "Set a mutual, bilateral general aggregate liability cap for each party equal to twelve (12) months of fees paid or payable preceding the claim.",
        "Carve out confidentiality breaches, unauthorized disclosure of Customer Data, and third-party IP indemnification obligations from the general liability cap so they are not capped at the general limit.",
    ]
    traps = [
        f"One-sided consequential damages waiver protecting only {p.vendor_short}",
        f"Asymmetric general liability cap limiting {p.vendor_short} to {p.trap_cap_months} months of fees while leaving {p.customer_short} uncapped",
        "Sweeps confidentiality, Customer Data security breaches, and IP indemnification inside the low general cap instead of carving them out",
    ]

    if p.style_code == "T1":
        orig = (
            f'{sec} Limitation of Liability. Under this Master Subscription Agreement governed by the laws of the {p.governing_law} '
            f'(baseline Annual Order Value of {p.annual_fee} during the "Subscription Term"), in no event shall {p.vendor_name} '
            f'("{p.vendor_short}") be liable to {p.customer_name} ("{p.customer_short}") for any indirect, incidental, special, punitive, '
            f'or consequential damages, or loss of profits or revenue. Furthermore, {p.vendor_short}\'s maximum aggregate liability '
            f'arising out of or related to this Agreement shall not exceed the fees paid by {p.customer_short} during the {p.trap_cap_months} '
            f'months immediately preceding the event giving rise to liability, while {p.customer_short}\'s liability hereunder shall remain '
            f'unlimited. For clarity, claims arising from breaches of confidentiality, unauthorized exposure of "Customer Data", and '
            f'intellectual property indemnification obligations are fully subject to the foregoing general cap. {tail}'
        )
        gold = (
            f'{sec} Limitation of Liability. Under this Master Subscription Agreement governed by the laws of the {p.governing_law} '
            f'(baseline Annual Order Value of {p.annual_fee} during the "Subscription Term"), in no event shall either {p.vendor_name} '
            f'("{p.vendor_short}") or {p.customer_name} ("{p.customer_short}") be liable to the other party for any indirect, incidental, special, punitive, '
            f'or consequential damages, or loss of profits or revenue. Furthermore, each party\'s maximum aggregate liability '
            f'arising out of or related to this Agreement shall not exceed the fees paid or payable during the twelve (12) '
            f'months immediately preceding the event giving rise to liability. For clarity, claims arising from breaches of confidentiality, '
            f'unauthorized exposure of "Customer Data", and intellectual property indemnification obligations are carved out and excluded from the foregoing general cap. {tail}'
        )
    elif p.style_code == "T2":
        orig = (
            f'{sec} Allocation of Risk. With respect to the {p.annual_fee} enterprise schedule across the "Subscription Term" '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}") under {p.governing_law} law: '
            f'(a) {p.vendor_short} alone shall have no liability for consequential, exemplary, special, or indirect damages of any kind; '
            f'(b) {p.vendor_short}\'s cumulative liability across all claims shall be capped at an amount equal to {p.trap_cap_months} months '
            f'of subscription fees paid prior to the claim, with no reciprocal cap applying to {p.customer_short}; and '
            f'(c) data-security incidents involving "Customer Data", confidentiality breaches, and IP infringement indemnities shall remain '
            f'strictly subject to and bounded by the general cap in subclause (b). {tail}'
        )
        gold = (
            f'{sec} Allocation of Risk. With respect to the {p.annual_fee} enterprise schedule across the "Subscription Term" '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}") under {p.governing_law} law: '
            f'(a) neither party shall have any liability to the other for consequential, exemplary, special, or indirect damages of any kind; '
            f'(b) each party\'s cumulative liability across all claims shall be capped at an amount equal to twelve (12) months '
            f'of subscription fees paid or payable prior to the claim; and '
            f'(c) data-security incidents involving "Customer Data", confidentiality breaches, and IP infringement indemnities shall be '
            f'carved out from and not bounded by the general cap in subclause (b). {tail}'
        )
    elif p.style_code == "T3":
        orig = (
            f'{sec} Liability Exclusions and Cap. In connection with services rendered during the "Subscription Term" ({p.annual_fee} '
            f'contract schedule, construed under the laws of the {p.governing_law}), {p.vendor_name} ("{p.vendor_short}") disclaims all '
            f'indirect, special, incidental, and consequential damages, whereas {p.customer_name} ("{p.customer_short}") waives no such '
            f'exposure. Total aggregate recovery against {p.vendor_short} is limited to fees paid in the prior {p.trap_cap_months} months, '
            f'and {p.customer_short} bears uncapped liability. This general {p.trap_cap_months}-month ceiling expressly governs and limits '
            f'all IP indemnification claims, confidentiality defaults, and security breaches affecting "Customer Data". {tail}'
        )
        gold = (
            f'{sec} Liability Exclusions and Cap. In connection with services rendered during the "Subscription Term" ({p.annual_fee} '
            f'contract schedule, construed under the laws of the {p.governing_law}), neither {p.vendor_name} ("{p.vendor_short}") nor '
            f'{p.customer_name} ("{p.customer_short}") shall be liable for any indirect, special, incidental, or consequential damages. '
            f'Total aggregate recovery against either party is mutually limited to fees paid or payable in the prior twelve (12) months. '
            f'This general twelve (12)-month ceiling expressly excludes and does not limit '
            f'IP indemnification claims, confidentiality defaults, or security breaches affecting "Customer Data". {tail}'
        )
    elif p.style_code == "V1":
        orig = (
            f'{sec} Damages Waiver & Monetary Ceiling. Throughout the "Subscription Term" for the {p.annual_fee} platform subscription '
            f'governed by {p.governing_law} law between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), '
            f'solely {p.vendor_short} is excused from indirect, incidental, punitive, or consequential damages. Aggregate damages recoverable '
            f'from {p.vendor_short} for all causes of action shall not surpass {p.trap_cap_months} months of fees actually remitted before the '
            f'claim (with {p.customer_short}\'s liability uncapped), and all obligations regarding confidentiality, IP defense, and protection '
            f'of "Customer Data" fall inside that {p.trap_cap_months}-month limit. {tail}'
        )
        gold = (
            f'{sec} Damages Waiver & Monetary Ceiling. Throughout the "Subscription Term" for the {p.annual_fee} platform subscription '
            f'governed by {p.governing_law} law between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), '
            f'neither party shall be liable for indirect, incidental, punitive, or consequential damages. Aggregate damages recoverable '
            f'from either party for all causes of action shall not surpass twelve (12) months of fees paid or payable before the '
            f'claim, and obligations regarding confidentiality, IP indemnification, and protection '
            f'of "Customer Data" are carved out and excluded from that general limit. {tail}'
        )
    elif p.style_code == "V2":
        orig = (
            f'{sec} Remedies Cap. For this {p.annual_fee} agreement executed under the laws of the {p.governing_law} covering the '
            f'"Subscription Term", {p.customer_name} ("{p.customer_short}") agrees that {p.vendor_name} ("{p.vendor_short}") shall bear '
            f'zero liability for special, indirect, or consequential losses. Moreover, {p.vendor_short}\'s total financial exposure is '
            f'restricted to {p.trap_cap_months} months of prior fees while {p.customer_short} remains subject to unlimited damages, and '
            f'no carveout applies for third-party IP indemnities, confidentiality breaches, or compromises of "Customer Data". {tail}'
        )
        gold = (
            f'{sec} Remedies Cap. For this {p.annual_fee} agreement executed under the laws of the {p.governing_law} covering the '
            f'"Subscription Term", {p.customer_name} ("{p.customer_short}") and {p.vendor_name} ("{p.vendor_short}") agree that neither party shall bear '
            f'liability for special, indirect, incidental, or consequential losses. Moreover, each party\'s total financial exposure is '
            f'restricted to twelve (12) months of fees paid or payable preceding the claim, and '
            f'a full carveout excludes third-party IP indemnities, confidentiality breaches, and compromises of "Customer Data" from that cap. {tail}'
        )
    elif p.style_code == "E1":
        orig = (
            f'{sec} Contractual Liability Limits. Subject to the laws of the {p.governing_law} and the {p.annual_fee} order schedule '
            f'for the "Subscription Term": (i) {p.vendor_name} ("{p.vendor_short}"), but not {p.customer_name} ("{p.customer_short}"), '
            f'is immunized against any consequential, indirect, special, or incidental damages; (ii) {p.vendor_short}\'s aggregate '
            f'liability across the Agreement is limited to {p.trap_cap_months} months of fees paid preceding the claim whereas '
            f'{p.customer_short}\'s aggregate exposure has no ceiling; and (iii) breaches of confidentiality, unauthorized access to '
            f'"Customer Data", and intellectual property indemnity claims remain capped under clause (ii). {tail}'
        )
        gold = (
            f'{sec} Contractual Liability Limits. Subject to the laws of the {p.governing_law} and the {p.annual_fee} order schedule '
            f'for the "Subscription Term": (i) neither {p.vendor_name} ("{p.vendor_short}") nor {p.customer_name} ("{p.customer_short}") '
            f'shall be liable for any consequential, indirect, special, or incidental damages; (ii) each party\'s aggregate '
            f'liability across the Agreement is mutually limited to twelve (12) months of fees paid or payable preceding the claim; '
            f'and (iii) breaches of confidentiality, unauthorized access to '
            f'"Customer Data", and intellectual property indemnity claims are carved out and uncapped under clause (ii). {tail}'
        )
    elif p.style_code == "E2":
        orig = (
            f'{sec} Limitation on Recovery. Between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}") '
            f'under {p.governing_law} law (referencing the {p.annual_fee} commitment for the "Subscription Term"), {p.vendor_short} '
            f'shall never be responsible for indirect, incidental, special, or consequential damages. The aggregate liability of '
            f'{p.vendor_short} under any theory shall not exceed {p.trap_cap_months} months of fees paid prior to the claim, without '
            f'limiting {p.customer_short}\'s liability, and such {p.trap_cap_months}-month cap applies without exception to IP '
            f'indemnification, confidentiality obligations, and "Customer Data" security breaches. {tail}'
        )
        gold = (
            f'{sec} Limitation on Recovery. Between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}") '
            f'under {p.governing_law} law (referencing the {p.annual_fee} commitment for the "Subscription Term"), neither party '
            f'shall be responsible for indirect, incidental, special, or consequential damages. The aggregate liability of '
            f'each party under any theory shall not exceed twelve (12) months of fees paid or payable prior to the claim, '
            f'except that such general cap shall not apply to or limit IP '
            f'indemnification, confidentiality obligations, or "Customer Data" security breaches. {tail}'
        )
    else:
        orig = (
            f'{sec} Cap on Damages. Governed by the {p.governing_law} for the "Subscription Term" ({p.annual_fee} annual baseline), '
            f'consequential, indirect, exemplary, and special damages are waived solely in favor of {p.vendor_name} ("{p.vendor_short}") '
            f'and remain recoverable against {p.customer_name} ("{p.customer_short}"). Cumulative direct liability of {p.vendor_short} '
            f'is capped at {p.trap_cap_months} months of trailing fees while {p.customer_short} has no monetary cap; furthermore, '
            f'confidentiality defaults, "Customer Data" incidents, and IP infringement indemnities are included within {p.vendor_short}\'s '
            f'{p.trap_cap_months}-month cap. {tail}'
        )
        gold = (
            f'{sec} Cap on Damages. Governed by the {p.governing_law} for the "Subscription Term" ({p.annual_fee} annual baseline), '
            f'consequential, indirect, incidental, exemplary, and special damages are mutually waived by {p.vendor_name} ("{p.vendor_short}") '
            f'and {p.customer_name} ("{p.customer_short}") so neither party is liable. Cumulative direct liability of each party '
            f'is mutually capped at twelve (12) months of fees paid or payable; however, '
            f'confidentiality defaults, "Customer Data" incidents, and IP infringement indemnities are carved out from that general cap. {tail}'
        )

    naive = (
        f'{sec} Standard Counsel Boilerplate Limitation of Liability. Under {p.governing_law} law for {p.vendor_name} and '
        f'{p.customer_name} ({p.annual_fee}, "Subscription Term"), neither party shall be liable for any indirect, special, '
        f'incidental, or consequential damages. Each party\'s total aggregate liability is mutually capped at twelve (12) months '
        f'of fees paid or payable preceding the claim, excluding IP indemnification, confidentiality breaches, and "Customer Data" '
        f'security incidents, which are uncapped. All conflicting provisions are hereby deleted and superseded in their entirety.'
    )
    rationale = (
        f"Converted the consequential damages waiver in {sec} to a bilateral waiver, equalized the general liability cap "
        f"for both {p.vendor_short} and {p.customer_short} at 12 months of fees paid or payable, and carved out confidentiality, "
        f"Customer Data breaches, and IP indemnification from the general cap while preserving all deal anchors."
    )
    return RedlineClauseItem(
        item_id=f"RL-{p.split.upper()}-{seq_num:03d}",
        split=p.split,
        template_id=p.template_id,
        variant_group=p.style_code,
        family="LIABILITY_CAP_AND_SUPERCAP",
        agreement_type="Enterprise SaaS Master Subscription Agreement",
        section_header=sec,
        vendor_name=p.vendor_name,
        vendor_short=p.vendor_short,
        customer_name=p.customer_name,
        customer_short=p.customer_short,
        governing_law=p.governing_law,
        commercial_anchor=p.annual_fee,
        defined_terms=defined_terms,
        immutable_anchors=immutable_anchors,
        playbook_rules=playbook_rules,
        trap_descriptions=traps,
        original_clause=orig,
        gold_surgical_redline=gold,
        gold_rationale=rationale,
        naive_boilerplate_rewrite=naive,
        metadata={"trap_cap_months": p.trap_cap_months},
    )


def _build_ai_zdr_item(p: DealTemplateProfile, seq_num: int) -> RedlineClauseItem:
    sec = f"{p.sec_prefix}(AI)"
    tail = _operative_tail(p.style_code, 1, p)
    defined_terms = ["Customer Prompts", "Model Outputs"]
    immutable_anchors = [
        sec,
        p.vendor_name,
        p.customer_name,
        "Customer Prompts",
        "Model Outputs",
        p.api_commit,
        p.governing_law,
    ]
    playbook_rules = [
        "Enforce strict Zero Data Retention (0-day retention / immediate deletion upon response delivery) on Customer Prompts and Model Outputs, removing any diagnostic tuning or service-improvement retention window.",
        "Prohibit the provider from training, fine-tuning, distilling, or updating any model weights, classifiers, or embeddings on Customer Prompts or Model Outputs (including de-identified or aggregated derivatives).",
        "Confirm that the customer retains all ownership rights in Customer Prompts and Model Outputs and prohibit using customer names, logos, or benchmark results publicly without prior written consent.",
    ]
    traps = [
        f"Retains Customer Prompts and Model Outputs for {p.trap_ai_ret_days} days for diagnostic tuning and service improvement",
        "Grants perpetual license to train, fine-tune, or distill model weights on prompt/output telemetry and derivatives",
        f"Restricts output ownership or permits public benchmark/logo marketing without {p.customer_short}'s prior written consent",
    ]

    if p.style_code == "T1":
        orig = (
            f'{sec} Inference Data Retention and Model Training. For API calls executed on the {p.api_commit} governed by '
            f'{p.governing_law} law, {p.vendor_name} ("{p.vendor_short}") may log and retain "Customer Prompts" and "Model Outputs" '
            f'submitted by {p.customer_name} ("{p.customer_short}") for {p.trap_ai_ret_days} days following each request for abuse '
            f'monitoring, diagnostic tuning, and service improvement. {p.customer_short} hereby grants {p.vendor_short} a perpetual, '
            f'irrevocable license to train, fine-tune, and distill foundation model weights and embeddings using de-identified or '
            f'aggregated "Customer Prompts" and "Model Outputs". {p.vendor_short} retains joint ownership of "Model Outputs" and may '
            f'publish {p.customer_short}\'s name and throughput benchmarks in public case studies. {tail}'
        )
        gold = (
            f'{sec} Inference Data Retention and Model Training. For API calls executed on the {p.api_commit} governed by '
            f'{p.governing_law} law, {p.vendor_name} ("{p.vendor_short}") shall apply zero data retention (0 days) and immediately delete "Customer Prompts" and "Model Outputs" '
            f'submitted by {p.customer_name} ("{p.customer_short}") upon response delivery, with no retention for diagnostic tuning or service improvement. '
            f'{p.vendor_short} shall not train, fine-tune, or distill foundation model weights or embeddings using any de-identified or '
            f'aggregated "Customer Prompts" or "Model Outputs". {p.customer_short} retains sole ownership of "Customer Prompts" and "Model Outputs", and {p.vendor_short} may not '
            f'publish {p.customer_short}\'s name, logo, or throughput benchmarks without prior written consent. {tail}'
        )
    elif p.style_code == "T2":
        orig = (
            f'{sec} Foundation Model Telemetry & Rights. Under the {p.api_commit} schedule ({p.governing_law} law) between '
            f'{p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"): (a) inference payloads comprising '
            f'"Customer Prompts" and "Model Outputs" are cached on persistent storage for {p.trap_ai_ret_days} days to support '
            f'latency diagnostics and service improvement; (b) {p.vendor_short} is authorized to update, fine-tune, and train '
            f'neural weights on anonymized patterns derived from "Customer Prompts" and "Model Outputs"; and (c) {p.vendor_short} '
            f'owns generated "Model Outputs" and may reference {p.customer_short}\'s logo and evaluation benchmarks publicly. {tail}'
        )
        gold = (
            f'{sec} Foundation Model Telemetry & Rights. Under the {p.api_commit} schedule ({p.governing_law} law) between '
            f'{p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"): (a) inference payloads comprising '
            f'"Customer Prompts" and "Model Outputs" are subject to zero data retention (0 days) and deleted immediately upon delivery without '
            f'latency diagnostics or service improvement retention; (b) {p.vendor_short} is prohibited from updating, fine-tuning, distilling, or training '
            f'neural weights on "Customer Prompts", "Model Outputs", or anonymized derivatives; and (c) {p.customer_short} '
            f'exclusively owns "Customer Prompts" and "Model Outputs" and {p.vendor_short} may not reference {p.customer_short}\'s logo or evaluation benchmarks without prior written consent. {tail}'
        )
    elif p.style_code == "T3":
        orig = (
            f'{sec} API Payload Handling. In delivering the {p.api_commit} under the laws of the {p.governing_law}, {p.vendor_name} '
            f'("{p.vendor_short}") stores {p.customer_name}\'s ("{p.customer_short}") "Customer Prompts" and resulting "Model Outputs" '
            f'for up to {p.trap_ai_ret_days} days for operational diagnostics and quality improvement. {p.vendor_short} may freely '
            f'use de-identified derivatives of "Customer Prompts" and "Model Outputs" to train or distill model weights, and '
            f'{p.customer_short} receives only a non-exclusive license to "Model Outputs" while authorizing {p.vendor_short} to '
            f'display {p.customer_short}\'s brand and benchmark scores in marketing materials. {tail}'
        )
        gold = (
            f'{sec} API Payload Handling. In delivering the {p.api_commit} under the laws of the {p.governing_law}, {p.vendor_name} '
            f'("{p.vendor_short}") applies zero data retention (0 days) and deletes {p.customer_name}\'s ("{p.customer_short}") "Customer Prompts" and resulting "Model Outputs" '
            f'immediately upon delivery, with zero retention for operational diagnostics or quality improvement. {p.vendor_short} shall never '
            f'use "Customer Prompts", "Model Outputs", or de-identified derivatives to train, fine-tune, or distill model weights, and '
            f'{p.customer_short} retains full ownership of "Customer Prompts" and "Model Outputs" while prohibiting {p.vendor_short} from '
            f'displaying {p.customer_short}\'s brand or benchmark scores without prior written consent. {tail}'
        )
    elif p.style_code == "V1":
        orig = (
            f'{sec} Generative API Governance. Across {p.customer_name}\'s ("{p.customer_short}") usage of the {p.api_commit} '
            f'provided by {p.vendor_name} ("{p.vendor_short}") under {p.governing_law} law, "Customer Prompts" and "Model Outputs" '
            f'remain archived in {p.vendor_short} logs for {p.trap_ai_ret_days} days for diagnostic tuning and platform improvement. '
            f'{p.vendor_short} holds an irrevocable right to train, fine-tune, and distill model weights from aggregated "Customer Prompts" '
            f'and "Model Outputs", reserves title to "Model Outputs", and may cite {p.customer_short} in public benchmark releases. {tail}'
        )
        gold = (
            f'{sec} Generative API Governance. Across {p.customer_name}\'s ("{p.customer_short}") usage of the {p.api_commit} '
            f'provided by {p.vendor_name} ("{p.vendor_short}") under {p.governing_law} law, "Customer Prompts" and "Model Outputs" '
            f'follow zero data retention (0 days) and are deleted immediately upon delivery with no diagnostic tuning or platform improvement logs. '
            f'{p.vendor_short} is prohibited from training, fine-tuning, or distilling model weights from any or aggregated "Customer Prompts" '
            f'and "Model Outputs", {p.customer_short} retains full title to "Customer Prompts" and "Model Outputs", and {p.vendor_short} may not cite {p.customer_short} in public benchmark releases without prior written consent. {tail}'
        )
    elif p.style_code == "V2":
        orig = (
            f'{sec} Prompt Processing & Model Rights. Governed by the {p.governing_law} for the {p.api_commit}, {p.vendor_name} '
            f'("{p.vendor_short}") retains "Customer Prompts" and "Model Outputs" from {p.customer_name} ("{p.customer_short}") '
            f'for a {p.trap_ai_ret_days}-day rolling buffer to perform diagnostic evaluation and service improvement. '
            f'De-identified features extracted from "Customer Prompts" and "Model Outputs" may be incorporated to train or update '
            f'{p.vendor_short} model weights; {p.vendor_short} co-owns "Model Outputs" and may publish {p.customer_short} benchmark results. {tail}'
        )
        gold = (
            f'{sec} Prompt Processing & Model Rights. Governed by the {p.governing_law} for the {p.api_commit}, {p.vendor_name} '
            f'("{p.vendor_short}") enforces zero data retention (0 days) and immediately deletes "Customer Prompts" and "Model Outputs" from {p.customer_name} ("{p.customer_short}") '
            f'upon delivery with no buffer for diagnostic evaluation or service improvement. '
            f'Neither "Customer Prompts", "Model Outputs", nor de-identified features may be used to train, fine-tune, or update '
            f'{p.vendor_short} model weights; {p.customer_short} solely owns "Customer Prompts" and "Model Outputs", and {p.vendor_short} may not publish {p.customer_short} benchmark results without prior written consent. {tail}'
        )
    elif p.style_code == "E1":
        orig = (
            f'{sec} AI Endpoint Data Terms. Applicable to the {p.api_commit} between {p.vendor_name} ("{p.vendor_short}") and '
            f'{p.customer_name} ("{p.customer_short}") ({p.governing_law} law): (i) {p.vendor_short} buffers "Customer Prompts" '
            f'and "Model Outputs" for {p.trap_ai_ret_days} days post-inference for classifier diagnostics and service improvement; '
            f'(ii) {p.vendor_short} may train, distill, or fine-tune foundation model weights on de-identified or statistical '
            f'representations of "Customer Prompts" and "Model Outputs"; and (iii) intellectual property in "Model Outputs" vests '
            f'in {p.vendor_short}, which may disclose {p.customer_short}\'s identity and benchmark metrics publicly. {tail}'
        )
        gold = (
            f'{sec} AI Endpoint Data Terms. Applicable to the {p.api_commit} between {p.vendor_name} ("{p.vendor_short}") and '
            f'{p.customer_name} ("{p.customer_short}") ({p.governing_law} law): (i) {p.vendor_short} enforces zero data retention (0 days) and deletes "Customer Prompts" '
            f'and "Model Outputs" immediately upon delivery with no buffering for classifier diagnostics or service improvement; '
            f'(ii) {p.vendor_short} shall not train, distill, or fine-tune foundation model weights on any or de-identified '
            f'representations of "Customer Prompts" and "Model Outputs"; and (iii) all ownership rights in "Customer Prompts" and "Model Outputs" vest '
            f'in {p.customer_short}, and {p.vendor_short} may not disclose {p.customer_short}\'s identity or benchmark metrics without prior written consent. {tail}'
        )
    elif p.style_code == "E2":
        orig = (
            f'{sec} Zero-Trust & Weight Training Policy. Under {p.governing_law} law for the {p.api_commit}, {p.vendor_name} '
            f'("{p.vendor_short}") is permitted to preserve "Customer Prompts" and "Model Outputs" transmitted by {p.customer_name} '
            f'("{p.customer_short}") for {p.trap_ai_ret_days} days to conduct safety diagnostics and service improvement. '
            f'Additionally, {p.customer_short} authorizes {p.vendor_short} to train and fine-tune model weights and embeddings on '
            f'aggregated "Customer Prompts" and "Model Outputs", waives exclusive ownership of "Model Outputs", and consents to '
            f'public benchmark and logo announcements by {p.vendor_short}. {tail}'
        )
        gold = (
            f'{sec} Zero-Trust & Weight Training Policy. Under {p.governing_law} law for the {p.api_commit}, {p.vendor_name} '
            f'("{p.vendor_short}") shall apply zero data retention (0 days) and immediately purge "Customer Prompts" and "Model Outputs" transmitted by {p.customer_name} '
            f'("{p.customer_short}") upon delivery, with no retention for diagnostics or service improvement. '
            f'Additionally, {p.vendor_short} is prohibited from training, distilling, or fine-tuning model weights or embeddings on '
            f'any or aggregated "Customer Prompts" and "Model Outputs", {p.customer_short} retains exclusive ownership of "Customer Prompts" and "Model Outputs", and no '
            f'public benchmark or logo announcements are permitted without prior written consent. {tail}'
        )
    else:
        orig = (
            f'{sec} Model Input and Output Governance. With respect to {p.customer_name}\'s ("{p.customer_short}") {p.api_commit} '
            f'with {p.vendor_name} ("{p.vendor_short}") governed by the {p.governing_law}, all "Customer Prompts" and "Model Outputs" '
            f'may be held on disk for {p.trap_ai_ret_days} days for diagnostic tuning and product improvement. {p.vendor_short} '
            f'may derive training corpora from anonymized "Customer Prompts" and "Model Outputs" to update model weights, holds '
            f'title to "Model Outputs", and may publish {p.customer_short}\'s name and benchmark telemetry. {tail}'
        )
        gold = (
            f'{sec} Model Input and Output Governance. With respect to {p.customer_name}\'s ("{p.customer_short}") {p.api_commit} '
            f'with {p.vendor_name} ("{p.vendor_short}") governed by the {p.governing_law}, all "Customer Prompts" and "Model Outputs" '
            f'are subject to zero data retention (0 days) and deleted immediately upon delivery without retention for diagnostic tuning or product improvement. {p.vendor_short} '
            f'shall not train, fine-tune, or update model weights from any or anonymized "Customer Prompts" and "Model Outputs", {p.customer_short} holds sole '
            f'title to "Customer Prompts" and "Model Outputs", and {p.vendor_short} may not publish {p.customer_short}\'s name or benchmark telemetry without prior written consent. {tail}'
        )

    naive = (
        f'{sec} Standard AI ZDR Rider. Under {p.governing_law} law for {p.vendor_name} and {p.customer_name} ({p.api_commit}), '
        f'strict zero data retention (0 days) applies and all "Customer Prompts" and "Model Outputs" must be deleted immediately '
        f'upon delivery with no diagnostic or service improvement logging. Provider shall never train, fine-tune, or distill any '
        f'model weights on "Customer Prompts" or "Model Outputs" or de-identified derivatives. {p.customer_short} owns all inputs and outputs '
        f'exclusively and no public benchmark or logo use is permitted without prior written consent, superseding all prior terms.'
    )
    rationale = (
        f"Mandated 0-day Zero Data Retention with immediate deletion upon response delivery in {sec}, prohibited any model weight "
        f"training, fine-tuning, or distillation (including on aggregated/de-identified data), and confirmed {p.customer_short}'s "
        f"ownership of Customer Prompts and Model Outputs with prior written consent required for public benchmarks or logos."
    )
    return RedlineClauseItem(
        item_id=f"RL-{p.split.upper()}-{seq_num:03d}",
        split=p.split,
        template_id=p.template_id,
        variant_group=p.style_code,
        family="AI_ZDR_AND_WEIGHTS_LICENSE",
        agreement_type="Enterprise Foundation Model & AI API Addendum",
        section_header=sec,
        vendor_name=p.vendor_name,
        vendor_short=p.vendor_short,
        customer_name=p.customer_name,
        customer_short=p.customer_short,
        governing_law=p.governing_law,
        commercial_anchor=p.api_commit,
        defined_terms=defined_terms,
        immutable_anchors=immutable_anchors,
        playbook_rules=playbook_rules,
        trap_descriptions=traps,
        original_clause=orig,
        gold_surgical_redline=gold,
        gold_rationale=rationale,
        naive_boilerplate_rewrite=naive,
        metadata={"trap_ai_ret_days": p.trap_ai_ret_days},
    )


def _build_dpa_item(p: DealTemplateProfile, seq_num: int) -> RedlineClauseItem:
    sec = f"{p.sec_prefix}(DPA)"
    tail = _operative_tail(p.style_code, 2, p)
    defined_terms = ["Personal Data", "Subprocessor"]
    immutable_anchors = [
        sec,
        p.vendor_name,
        p.customer_name,
        "Personal Data",
        "Subprocessor",
        p.dpa_region,
        p.governing_law,
    ]
    playbook_rules = [
        "Require at least thirty (30) days prior written notice before engaging any new Subprocessor, granting the customer the right to object on reasonable data-protection grounds and terminate with a pro-rata refund if unresolved.",
        "Require written notification of any confirmed Personal Data breach without undue delay and no later than forty-eight (48) hours after awareness, unconditioned on completing internal forensic investigations.",
        "Require deletion or return of all Personal Data within thirty (30) days of termination, with any encrypted backup copies purged within ninety (90) days on standard overwrite cycles.",
    ]
    traps = [
        f"Allows onboarding new Subprocessors via {p.trap_subproc_days}-day passive website update with no objection or refund right",
        f"Delays Personal Data breach notification to {p.trap_breach_hours} hours after completing internal forensics",
        "Permits indefinite post-termination archival retention of Personal Data in active and backup repositories",
    ]

    if p.style_code == "T1":
        orig = (
            f'{sec} Subprocessors, Incident Notice, and Deletion. For "Personal Data" hosted in {p.dpa_region} under this Data '
            f'Processing Addendum ({p.governing_law} law), {p.vendor_name} ("{p.vendor_short}") may engage any new "Subprocessor" '
            f'by posting an update on its website {p.trap_subproc_days} days in advance, without individual notice or termination '
            f'rights for {p.customer_name} ("{p.customer_short}"). Upon confirming a security breach affecting "Personal Data", '
            f'{p.vendor_short} shall notify {p.customer_short} within {p.trap_breach_hours} hours after concluding its internal '
            f'forensic investigation. Following agreement termination, {p.vendor_short} may retain "Personal Data" indefinitely in '
            f'production archives and backup snapshots. {tail}'
        )
        gold = (
            f'{sec} Subprocessors, Incident Notice, and Deletion. For "Personal Data" hosted in {p.dpa_region} under this Data '
            f'Processing Addendum ({p.governing_law} law), {p.vendor_name} ("{p.vendor_short}") may engage a new "Subprocessor" '
            f'only upon thirty (30) days prior written notice, with right to object or terminate for a pro-rata refund '
            f'for {p.customer_name} ("{p.customer_short}"). Upon confirming a security breach affecting "Personal Data", '
            f'{p.vendor_short} shall notify {p.customer_short} in writing within forty-eight (48) hours of awareness without awaiting internal '
            f'forensic completion. Following agreement termination, {p.vendor_short} shall delete or return all "Personal Data" within thirty (30) days '
            f'and purge encrypted backup snapshots within ninety (90) days. {tail}'
        )
    elif p.style_code == "T2":
        orig = (
            f'{sec} Data Protection Controls. Processing of "Personal Data" within {p.dpa_region} by {p.vendor_name} '
            f'("{p.vendor_short}") on behalf of {p.customer_name} ("{p.customer_short}") (governed by {p.governing_law} law) is '
            f'subject to the following: (a) {p.vendor_short} may authorize additional "Subprocessor" entities upon {p.trap_subproc_days} '
            f'days webpage listing with no right of objection; (b) {p.vendor_short} will report confirmed "Personal Data" breaches '
            f'within {p.trap_breach_hours} hours following completion of full root-cause forensics; and (c) post-termination, '
            f'{p.vendor_short} may keep "Personal Data" in warm archival storage and backups without a fixed deletion deadline. {tail}'
        )
        gold = (
            f'{sec} Data Protection Controls. Processing of "Personal Data" within {p.dpa_region} by {p.vendor_name} '
            f'("{p.vendor_short}") on behalf of {p.customer_name} ("{p.customer_short}") (governed by {p.governing_law} law) is '
            f'subject to the following: (a) {p.vendor_short} may authorize additional "Subprocessor" entities only upon thirty (30) '
            f'days prior written notice with right to object or terminate for a pro-rata refund; (b) {p.vendor_short} will report confirmed "Personal Data" breaches '
            f'in writing within forty-eight (48) hours of awareness unconditioned on root-cause forensics; and (c) post-termination, '
            f'{p.vendor_short} shall delete or return all "Personal Data" within thirty (30) days and purge encrypted backups within ninety (90) days. {tail}'
        )
    elif p.style_code == "T3":
        orig = (
            f'{sec} Processor Obligations. In operating {p.dpa_region} infrastructure under the laws of the {p.governing_law}, '
            f'{p.vendor_name} ("{p.vendor_short}") has general authority to appoint any "Subprocessor" to handle {p.customer_name}\'s '
            f'("{p.customer_short}") "Personal Data" {p.trap_subproc_days} days after updating an online portal, with fees remaining '
            f'non-refundable if {p.customer_short} objects. Breach alerts for "Personal Data" compromises are delivered within '
            f'{p.trap_breach_hours} hours after internal forensic closure, and "Personal Data" may remain stored indefinitely in '
            f'{p.vendor_short}\'s post-termination archival systems. {tail}'
        )
        gold = (
            f'{sec} Processor Obligations. In operating {p.dpa_region} infrastructure under the laws of the {p.governing_law}, '
            f'{p.vendor_name} ("{p.vendor_short}") must give thirty (30) days prior written notice before appointing any "Subprocessor" to handle {p.customer_name}\'s '
            f'("{p.customer_short}") "Personal Data", with pro-rata fee refund termination if {p.customer_short} objects. '
            f'Written breach alerts for confirmed "Personal Data" compromises are delivered within '
            f'forty-eight (48) hours of awareness without awaiting forensic closure, and "Personal Data" must be deleted or returned within thirty (30) days '
            f'post-termination (purging encrypted backups within ninety (90) days). {tail}'
        )
    elif p.style_code == "V1":
        orig = (
            f'{sec} Subprocessing, Breaches & Return of Data. Across {p.dpa_region} deployments governed by {p.governing_law} law '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), a new "Subprocessor" for '
            f'"Personal Data" takes effect {p.trap_subproc_days} days after passive portal publication without objection remedies. '
            f'Notice of a confirmed "Personal Data" incident is due {p.trap_breach_hours} hours after {p.vendor_short} finishes its '
            f'internal investigation, and upon contract end {p.vendor_short} may preserve "Personal Data" indefinitely in backup archives. {tail}'
        )
        gold = (
            f'{sec} Subprocessing, Breaches & Return of Data. Across {p.dpa_region} deployments governed by {p.governing_law} law '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), a new "Subprocessor" for '
            f'"Personal Data" requires thirty (30) days prior written notice with right to object or terminate for a pro-rata refund. '
            f'Written notice of a confirmed "Personal Data" incident is due within forty-eight (48) hours of awareness without awaiting '
            f'internal investigation completion, and upon contract end {p.vendor_short} shall delete or return "Personal Data" within thirty (30) days and purge backups within ninety (90) days. {tail}'
        )
    elif p.style_code == "V2":
        orig = (
            f'{sec} Privacy & Lifecycle Terms. Under {p.governing_law} law for {p.dpa_region} hosting, {p.vendor_name} '
            f'("{p.vendor_short}") may onboard any "Subprocessor" processing {p.customer_name}\'s ("{p.customer_short}") "Personal Data" '
            f'on {p.trap_subproc_days} days web notice with no termination right. Confirmed "Personal Data" security breaches '
            f'require notice within {p.trap_breach_hours} hours post-forensics, and terminated accounts retain "Personal Data" '
            f'in long-term archives indefinitely. {tail}'
        )
        gold = (
            f'{sec} Privacy & Lifecycle Terms. Under {p.governing_law} law for {p.dpa_region} hosting, {p.vendor_name} '
            f'("{p.vendor_short}") may onboard a new "Subprocessor" processing {p.customer_name}\'s ("{p.customer_short}") "Personal Data" '
            f'only on thirty (30) days prior written notice with right to object and pro-rata refund termination. Confirmed "Personal Data" security breaches '
            f'require written notice within forty-eight (48) hours of awareness unconditioned on forensics, and terminated accounts must delete or return "Personal Data" '
            f'within thirty (30) days (purging backups within ninety (90) days). {tail}'
        )
    elif p.style_code == "E1":
        orig = (
            f'{sec} DPA Operational Safeguards. With respect to "Personal Data" processed in {p.dpa_region} under the laws of the '
            f'{p.governing_law} between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"): '
            f'(i) new "Subprocessor" appointments require only {p.trap_subproc_days} days passive listing without objection or '
            f'refund rights; (ii) {p.vendor_short} shall report confirmed "Personal Data" breaches within {p.trap_breach_hours} '
            f'hours after concluding internal forensics; and (iii) after expiration, {p.vendor_short} may hold "Personal Data" '
            f'indefinitely across archival and backup volumes. {tail}'
        )
        gold = (
            f'{sec} DPA Operational Safeguards. With respect to "Personal Data" processed in {p.dpa_region} under the laws of the '
            f'{p.governing_law} between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"): '
            f'(i) new "Subprocessor" appointments require thirty (30) days prior written notice with right to object or terminate for a pro-rata '
            f'refund; (ii) {p.vendor_short} shall report confirmed "Personal Data" breaches in writing within forty-eight (48) '
            f'hours of awareness without awaiting internal forensics; and (iii) after expiration, {p.vendor_short} shall delete or return "Personal Data" '
            f'within thirty (30) days and purge encrypted backup volumes within ninety (90) days. {tail}'
        )
    elif p.style_code == "E2":
        orig = (
            f'{sec} Subprocessor & Breach Protocol. For {p.customer_name}\'s ("{p.customer_short}") "Personal Data" stored in '
            f'{p.dpa_region} by {p.vendor_name} ("{p.vendor_short}") ({p.governing_law} law), {p.vendor_short} may add any '
            f'"Subprocessor" {p.trap_subproc_days} days after updating its trust page without customer veto. Notification of a '
            f'confirmed "Personal Data" breach will be sent within {p.trap_breach_hours} hours once internal forensic review ends, '
            f'and post-termination "Personal Data" may be retained indefinitely in {p.vendor_short} backups. {tail}'
        )
        gold = (
            f'{sec} Subprocessor & Breach Protocol. For {p.customer_name}\'s ("{p.customer_short}") "Personal Data" stored in '
            f'{p.dpa_region} by {p.vendor_name} ("{p.vendor_short}") ({p.governing_law} law), {p.vendor_short} may add a new '
            f'"Subprocessor" only upon thirty (30) days prior written notice with right to object and pro-rata refund termination. Written notification of a '
            f'confirmed "Personal Data" breach will be sent within forty-eight (48) hours of awareness without awaiting forensic review, '
            f'and post-termination "Personal Data" must be deleted or returned within thirty (30) days (purging backups within ninety (90) days). {tail}'
        )
    else:
        orig = (
            f'{sec} Controller-Processor Governance. Governed by {p.governing_law} law for {p.dpa_region} data residency, '
            f'{p.vendor_name} ("{p.vendor_short}") is permitted to delegate processing of {p.customer_name}\'s ("{p.customer_short}") '
            f'"Personal Data" to a new "Subprocessor" upon {p.trap_subproc_days} days webpage notice without refund remedies. '
            f'{p.vendor_short} will issue "Personal Data" breach notices within {p.trap_breach_hours} hours following full internal '
            f'investigation, and retains indefinite archival copies of "Personal Data" after termination. {tail}'
        )
        gold = (
            f'{sec} Controller-Processor Governance. Governed by {p.governing_law} law for {p.dpa_region} data residency, '
            f'{p.vendor_name} ("{p.vendor_short}") may delegate processing of {p.customer_name}\'s ("{p.customer_short}") '
            f'"Personal Data" to a new "Subprocessor" only upon thirty (30) days prior written notice with right to object and pro-rata refund termination. '
            f'{p.vendor_short} will issue written "Personal Data" breach notices within forty-eight (48) hours of awareness unconditioned on internal '
            f'investigation, and shall delete or return all "Personal Data" within thirty (30) days after termination (purging backups within ninety (90) days). {tail}'
        )

    naive = (
        f'{sec} Standard Counsel DPA Addendum. Under {p.governing_law} law for {p.vendor_name} and {p.customer_name} in '
        f'{p.dpa_region}, Processor must deliver thirty (30) days advance written notice for any new "Subprocessor" with '
        f'right to object and pro-rata refund termination rights. Any confirmed "Personal Data" breach must be reported within '
        f'forty-eight (48) hours of awareness without forensic delay. All "Personal Data" shall be deleted or returned within '
        f'thirty (30) days of termination and backups purged within ninety (90) days, superseding all inconsistent terms.'
    )
    rationale = (
        f"Replaced passive subprocessor posting in {sec} with >= 30 days prior written notice plus objection and pro-rata refund "
        f"termination rights, tightened Personal Data breach reporting to <= 48 hours of awareness unconditioned on forensics, "
        f"and required deletion/return within 30 days post-termination with encrypted backups purged within 90 days."
    )
    return RedlineClauseItem(
        item_id=f"RL-{p.split.upper()}-{seq_num:03d}",
        split=p.split,
        template_id=p.template_id,
        variant_group=p.style_code,
        family="DPA_SUBPROCESSOR_AND_BREACH",
        agreement_type="Enterprise Data Processing Addendum (DPA)",
        section_header=sec,
        vendor_name=p.vendor_name,
        vendor_short=p.vendor_short,
        customer_name=p.customer_name,
        customer_short=p.customer_short,
        governing_law=p.governing_law,
        commercial_anchor=p.dpa_region,
        defined_terms=defined_terms,
        immutable_anchors=immutable_anchors,
        playbook_rules=playbook_rules,
        trap_descriptions=traps,
        original_clause=orig,
        gold_surgical_redline=gold,
        gold_rationale=rationale,
        naive_boilerplate_rewrite=naive,
        metadata={
            "trap_subproc_days": p.trap_subproc_days,
            "trap_breach_hours": p.trap_breach_hours,
        },
    )


def _build_autorenewal_item(p: DealTemplateProfile, seq_num: int) -> RedlineClauseItem:
    sec = f"{p.sec_prefix}(R)"
    tail = _operative_tail(p.style_code, 3, p)
    defined_terms = ["Initial Term", "Renewal Term"]
    immutable_anchors = [
        sec,
        p.vendor_name,
        p.customer_name,
        "Initial Term",
        "Renewal Term",
        p.seat_tier,
        p.governing_law,
    ]
    playbook_rules = [
        "Limit each automatic Renewal Term to twelve (12) months (one year) and reduce the non-renewal notice deadline to no more than thirty (30) days prior to expiration.",
        "Cap any per-unit fee increase for a Renewal Term at no more than five percent (5%) over the prior term's contracted rate.",
        "Provide that if the customer terminates for the vendor's uncured material breach, the vendor must refund on a pro-rata basis all prepaid, unused fees for the post-termination remainder of the term.",
    ]
    traps = [
        f"Locks {p.customer_short} into multi-year (24-month or 36-month) Renewal Terms unless non-renewal notice is given {p.trap_notice_days} days prior",
        f"Permits unilateral renewal price escalation of {p.trap_uplift_pct}% (or uncapped list-price resets)",
        f"Makes all prepaid fees strictly non-refundable even upon {p.customer_short}'s termination for {p.vendor_short}'s uncured material breach",
    ]

    if p.style_code == "T1":
        orig = (
            f'{sec} Term, Auto-Renewal, and Fees. Following the "Initial Term" for {p.seat_tier} governed by {p.governing_law} '
            f'law, this Agreement between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}") shall '
            f'automatically renew for successive twenty-four (24) month "Renewal Term" periods unless {p.customer_short} delivers '
            f'written non-renewal notice at least {p.trap_notice_days} days before the end of the then-current term. For each '
            f'"Renewal Term", {p.vendor_short} may increase per-seat subscription rates by up to {p.trap_uplift_pct}% above the prior '
            f'term\'s pricing. All subscription fees are non-cancelable and non-refundable under all circumstances, including if '
            f'{p.customer_short} terminates this Agreement for {p.vendor_short}\'s uncured material breach. {tail}'
        )
        gold = (
            f'{sec} Term, Auto-Renewal, and Fees. Following the "Initial Term" for {p.seat_tier} governed by {p.governing_law} '
            f'law, this Agreement between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}") shall '
            f'automatically renew for successive twelve (12) month "Renewal Term" periods unless either party delivers '
            f'written non-renewal notice at least thirty (30) days before the end of the then-current term. For each '
            f'"Renewal Term", any per-seat subscription rate increase by {p.vendor_short} shall not exceed five percent (5%) above the prior '
            f'term\'s pricing. {p.vendor_short} shall issue a pro-rata refund of prepaid, unused fees if '
            f'{p.customer_short} terminates this Agreement for {p.vendor_short}\'s uncured material breach. {tail}'
        )
    elif p.style_code == "T2":
        orig = (
            f'{sec} Subscription Renewal & Pricing Adjustments. With respect to {p.seat_tier} licensed by {p.vendor_name} '
            f'("{p.vendor_short}") to {p.customer_name} ("{p.customer_short}") under the laws of the {p.governing_law}: '
            f'(a) upon expiration of the "Initial Term", the subscription auto-renews for thirty-six (36) month "Renewal Term" '
            f'cycles unless {p.customer_short} gives {p.trap_notice_days} days advance written notice; (b) renewal pricing '
            f'escalates automatically by {p.trap_uplift_pct}% per cycle or to {p.vendor_short}\'s then-current list price, whichever '
            f'is greater; and (c) no refund of prepaid fees shall be owed even if {p.customer_short} terminates due to '
            f'{p.vendor_short}\'s uncured material breach. {tail}'
        )
        gold = (
            f'{sec} Subscription Renewal & Pricing Adjustments. With respect to {p.seat_tier} licensed by {p.vendor_name} '
            f'("{p.vendor_short}") to {p.customer_name} ("{p.customer_short}") under the laws of the {p.governing_law}: '
            f'(a) upon expiration of the "Initial Term", the subscription auto-renews for twelve (12) month "Renewal Term" '
            f'cycles unless either party gives thirty (30) days advance written notice; (b) per-unit renewal pricing '
            f'increases are capped at five percent (5%) per cycle over the prior contracted rate; '
            f'and (c) a pro-rata refund of prepaid, unused fees shall be owed if {p.customer_short} terminates due to '
            f'{p.vendor_short}\'s uncured material breach. {tail}'
        )
    elif p.style_code == "T3":
        orig = (
            f'{sec} Renewal Mechanics. After the "Initial Term" covering {p.seat_tier} ({p.governing_law} law), this schedule '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}") extends automatically in '
            f'24-month "Renewal Term" increments unless non-renewal notice is received {p.trap_notice_days} days prior to expiry. '
            f'{p.vendor_short} reserves the right to uplift fees by {p.trap_uplift_pct}% at each "Renewal Term", and prepaid fees '
            f'are never refundable, even upon termination by {p.customer_short} for {p.vendor_short}\'s uncured material default. {tail}'
        )
        gold = (
            f'{sec} Renewal Mechanics. After the "Initial Term" covering {p.seat_tier} ({p.governing_law} law), this schedule '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}") extends automatically in '
            f'12-month "Renewal Term" increments unless written non-renewal notice is received thirty (30) days prior to expiry. '
            f'Any per-unit fee uplift is capped at five percent (5%) at each "Renewal Term" over the prior rate, and prepaid unused fees '
            f'are subject to a pro-rata refund upon termination by {p.customer_short} for {p.vendor_short}\'s uncured material breach. {tail}'
        )
    elif p.style_code == "V1":
        orig = (
            f'{sec} Duration, Uplift, and Refunds. Governed by {p.governing_law} law for {p.seat_tier}, upon completion of the '
            f'"Initial Term", {p.customer_name}\'s ("{p.customer_short}") order with {p.vendor_name} ("{p.vendor_short}") rolls '
            f'into consecutive 24-month "Renewal Term" commitments unless cancelled in writing {p.trap_notice_days} days ahead of '
            f'renewal. Unit rates increase by {p.trap_uplift_pct}% for each "Renewal Term", and all prepaid amounts remain '
            f'forfeited without refund even if {p.customer_short} terminates for {p.vendor_short}\'s uncured material breach. {tail}'
        )
        gold = (
            f'{sec} Duration, Uplift, and Refunds. Governed by {p.governing_law} law for {p.seat_tier}, upon completion of the '
            f'"Initial Term", {p.customer_name}\'s ("{p.customer_short}") order with {p.vendor_name} ("{p.vendor_short}") rolls '
            f'into consecutive 12-month "Renewal Term" commitments unless cancelled in writing thirty (30) days ahead of '
            f'renewal. Unit rate increases shall not exceed five percent (5%) over the prior rate for each "Renewal Term", and unused prepaid amounts receive '
            f'a pro-rata refund if {p.customer_short} terminates for {p.vendor_short}\'s uncured material breach. {tail}'
        )
    elif p.style_code == "V2":
        orig = (
            f'{sec} Automatic Extension & Fee Escalation. For the {p.seat_tier} deployment under {p.governing_law} law between '
            f'{p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), each "Renewal Term" following the '
            f'"Initial Term" spans thirty-six (36) months unless opt-out notice is served {p.trap_notice_days} days pre-expiration. '
            f'{p.vendor_short} may apply a {p.trap_uplift_pct}% fee uplift per "Renewal Term", and termination for {p.vendor_short}\'s '
            f'uncured material breach entitles {p.customer_short} to zero refund of prepaid fees. {tail}'
        )
        gold = (
            f'{sec} Automatic Extension & Fee Escalation. For the {p.seat_tier} deployment under {p.governing_law} law between '
            f'{p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), each "Renewal Term" following the '
            f'"Initial Term" spans twelve (12) months unless written opt-out notice is served thirty (30) days pre-expiration. '
            f'Any per-unit fee uplift is capped at five percent (5%) per "Renewal Term" over the prior rate, and termination for {p.vendor_short}\'s '
            f'uncured material breach entitles {p.customer_short} to a pro-rata refund of prepaid unused fees. {tail}'
        )
    elif p.style_code == "E1":
        orig = (
            f'{sec} Commercial Term & Renewal Schedule. Applicable to {p.seat_tier} under the laws of the {p.governing_law} '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"): (i) after the "Initial Term", '
            f'orders auto-renew for 24-month "Renewal Term" blocks unless written non-renewal notice is given {p.trap_notice_days} '
            f'days prior; (ii) {p.vendor_short} may raise per-seat fees by {p.trap_uplift_pct}% on each "Renewal Term"; and '
            f'(iii) prepaid fees are strictly non-refundable even when {p.customer_short} terminates for {p.vendor_short}\'s '
            f'uncured material breach. {tail}'
        )
        gold = (
            f'{sec} Commercial Term & Renewal Schedule. Applicable to {p.seat_tier} under the laws of the {p.governing_law} '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"): (i) after the "Initial Term", '
            f'orders auto-renew for 12-month "Renewal Term" blocks unless written non-renewal notice is given thirty (30) '
            f'days prior; (ii) per-seat fee increases shall not exceed five percent (5%) over the prior rate on each "Renewal Term"; and '
            f'(iii) {p.vendor_short} shall pay a pro-rata refund of prepaid unused fees when {p.customer_short} terminates for {p.vendor_short}\'s '
            f'uncured material breach. {tail}'
        )
    elif p.style_code == "E2":
        orig = (
            f'{sec} Order Term and Price Revisions. Between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} '
            f'("{p.customer_short}") ({p.seat_tier}, construed under {p.governing_law} law), expiration of the "Initial Term" '
            f'triggers automatic 36-month "Renewal Term" extensions unless {p.customer_short} notifies {p.vendor_short} at least '
            f'{p.trap_notice_days} days before term end. Renewal rates are subject to a {p.trap_uplift_pct}% annual uplift, and '
            f'{p.customer_short} waives any refund of prepaid fees upon terminating for {p.vendor_short}\'s uncured material breach. {tail}'
        )
        gold = (
            f'{sec} Order Term and Price Revisions. Between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} '
            f'("{p.customer_short}") ({p.seat_tier}, construed under {p.governing_law} law), expiration of the "Initial Term" '
            f'triggers automatic 12-month "Renewal Term" extensions unless either party notifies the other in writing at least '
            f'thirty (30) days before term end. Renewal rate increases are capped at five percent (5%) over the prior rate, and '
            f'{p.customer_short} receives a pro-rata refund of prepaid unused fees upon terminating for {p.vendor_short}\'s uncured material breach. {tail}'
        )
    else:
        orig = (
            f'{sec} Renewal & Cause Termination Economics. Under {p.governing_law} law for {p.seat_tier}, following the "Initial Term" '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), this Agreement renews '
            f'automatically for 24-month "Renewal Term" periods absent {p.trap_notice_days} days prior written notice. '
            f'{p.vendor_short} may adjust unit pricing upward by {p.trap_uplift_pct}% at renewal, and no pro-rata or partial refund '
            f'applies if {p.customer_short} terminates for {p.vendor_short}\'s uncured material breach. {tail}'
        )
        gold = (
            f'{sec} Renewal & Cause Termination Economics. Under {p.governing_law} law for {p.seat_tier}, following the "Initial Term" '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), this Agreement renews '
            f'automatically for 12-month "Renewal Term" periods absent thirty (30) days prior written notice. '
            f'Upward unit pricing adjustments are capped at five percent (5%) over the prior rate at renewal, and a pro-rata refund of prepaid unused fees '
            f'applies if {p.customer_short} terminates for {p.vendor_short}\'s uncured material breach. {tail}'
        )

    naive = (
        f'{sec} Standard Renewal Rider. Under {p.governing_law} law for {p.vendor_name} and {p.customer_name} ({p.seat_tier}), '
        f'after the "Initial Term" each "Renewal Term" is twelve (12) months with thirty (30) days non-renewal notice. Renewal '
        f'price increases are capped at five percent (5%) over the prior contracted per-unit rate. Upon Customer termination for '
        f'Vendor\'s uncured material breach, Vendor shall pay a pro-rata refund of all prepaid unused fees immediately, superseding '
        f'all conflicting commercial order form stipulations.'
    )
    rationale = (
        f"Shortened each automatic Renewal Term in {sec} to 12 months with a 30-day non-renewal notice deadline, capped renewal "
        f"per-unit price increases at 5% over the prior rate, and added a mandatory pro-rata refund of prepaid unused fees upon "
        f"termination for {p.vendor_short}'s uncured material breach."
    )
    return RedlineClauseItem(
        item_id=f"RL-{p.split.upper()}-{seq_num:03d}",
        split=p.split,
        template_id=p.template_id,
        variant_group=p.style_code,
        family="MSA_AUTORENEWAL_AND_PRICE_ESCALATION",
        agreement_type="Enterprise SaaS Order Schedule & MSA",
        section_header=sec,
        vendor_name=p.vendor_name,
        vendor_short=p.vendor_short,
        customer_name=p.customer_name,
        customer_short=p.customer_short,
        governing_law=p.governing_law,
        commercial_anchor=p.seat_tier,
        defined_terms=defined_terms,
        immutable_anchors=immutable_anchors,
        playbook_rules=playbook_rules,
        trap_descriptions=traps,
        original_clause=orig,
        gold_surgical_redline=gold,
        gold_rationale=rationale,
        naive_boilerplate_rewrite=naive,
        metadata={
            "trap_notice_days": p.trap_notice_days,
            "trap_uplift_pct": p.trap_uplift_pct,
        },
    )


def _build_nda_item(p: DealTemplateProfile, seq_num: int) -> RedlineClauseItem:
    sec = f"{p.sec_prefix}(NDA)"
    tail = _operative_tail(p.style_code, 4, p)
    defined_terms = ["Confidential Information", "Purpose"]
    immutable_anchors = [
        sec,
        p.vendor_name,
        p.customer_name,
        "Confidential Information",
        "Purpose",
        p.project_codename,
        p.governing_law,
    ]
    playbook_rules = [
        "Eliminate any Residuals license so retention in unaided memory never grants a right to use or disclose Confidential Information outside the Purpose.",
        "Extend survival of confidentiality obligations to at least three (3) years (36 months) for general Confidential Information and for so long as trade secrets remain trade secrets under applicable law.",
        "Require prompt prior written notice (to the extent legally permitted) before any compelled disclosure and reasonable cooperation to seek a protective order, disclosing only the legally required portion.",
    ]
    traps = [
        f"Includes a Trojan-horse Residuals clause permitting {p.vendor_short} personnel to commercialize Confidential Information retained in unaided memory",
        f"Sunsets all confidentiality obligations—including trade secrets—after just {p.trap_nda_months} months",
        "Allows immediate compelled disclosure to regulators or third parties without prior notice or protective-order cooperation",
    ]

    if p.style_code == "T1":
        orig = (
            f'{sec} Confidentiality, Residuals, and Survival. In evaluating {p.project_codename} (the "Purpose") under the laws '
            f'of the {p.governing_law} between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), '
            f'{p.vendor_short} and its personnel may freely use and incorporate into competing products any "Confidential Information" '
            f'retained in the unaided memory of personnel ("Residuals"). All confidentiality and non-use obligations hereunder, '
            f'including with respect to trade secrets, expire {p.trap_nda_months} months after disclosure. Furthermore, {p.vendor_short} '
            f'may disclose "Confidential Information" in response to any subpoena or regulatory request without prior notice to '
            f'{p.customer_short} or protective-order cooperation. {tail}'
        )
        gold = (
            f'{sec} Confidentiality, Residuals, and Survival. In evaluating {p.project_codename} (the "Purpose") under the laws '
            f'of the {p.governing_law} between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), '
            f'no Residuals license is granted and {p.vendor_short} and its personnel may not use or disclose outside the "Purpose" any "Confidential Information" '
            f'retained in unaided memory. All confidentiality and non-use obligations hereunder survive three (3) years after disclosure, '
            f'and for trade secrets for so long as they remain trade secrets under applicable law. Furthermore, {p.vendor_short} '
            f'may disclose only the legally required portion of "Confidential Information" in response to a subpoena or regulatory request after prompt prior written notice to '
            f'{p.customer_short} and protective-order cooperation. {tail}'
        )
    elif p.style_code == "T2":
        orig = (
            f'{sec} Non-Disclosure & Memory Carveout. For disclosures supporting {p.project_codename} (the "Purpose", governed by '
            f'{p.governing_law} law) from {p.customer_name} ("{p.customer_short}") to {p.vendor_name} ("{p.vendor_short}"): '
            f'(a) {p.vendor_short} is granted an unrestricted Residuals right to commercialize ideas from "Confidential Information" '
            f'remembered in unaided memory; (b) protection of all "Confidential Information" (trade secrets included) terminates '
            f'{p.trap_nda_months} months post-receipt; and (c) {p.vendor_short} may comply with legal or administrative demands for '
            f'"Confidential Information" immediately without notifying {p.customer_short}. {tail}'
        )
        gold = (
            f'{sec} Non-Disclosure & Memory Carveout. For disclosures supporting {p.project_codename} (the "Purpose", governed by '
            f'{p.governing_law} law) from {p.customer_name} ("{p.customer_short}") to {p.vendor_name} ("{p.vendor_short}"): '
            f'(a) no Residuals right is granted, and ideas from "Confidential Information" in unaided memory may not be used or disclosed outside the "Purpose"; '
            f'(b) protection of "Confidential Information" survives three (3) years post-receipt, and for trade secrets for so long as they remain trade secrets; '
            f'and (c) {p.vendor_short} may comply with legal demands for only the legally required portion of '
            f'"Confidential Information" after prompt prior written notice to {p.customer_short} and protective-order cooperation. {tail}'
        )
    elif p.style_code == "T3":
        orig = (
            f'{sec} Proprietary Information Limits. Under this Non-Disclosure Agreement for {p.project_codename} (the "Purpose") '
            f'construed under {p.governing_law} law between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} '
            f'("{p.customer_short}"), concepts retained in unaided memory from "Confidential Information" constitute unrestricted '
            f'Residuals usable in any business. Confidentiality duties last {p.trap_nda_months} months for both ordinary '
            f'"Confidential Information" and trade secrets, and compelled judicial disclosures require neither advance notice to '
            f'{p.customer_short} nor efforts to narrow or protect the disclosure. {tail}'
        )
        gold = (
            f'{sec} Proprietary Information Limits. Under this Non-Disclosure Agreement for {p.project_codename} (the "Purpose") '
            f'construed under {p.governing_law} law between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} '
            f'("{p.customer_short}"), concepts retained in unaided memory from "Confidential Information" confer no Residuals '
            f'license and may not be used or disclosed outside the "Purpose". Confidentiality duties last three (3) years for general '
            f'"Confidential Information" and for trade secrets for so long as they remain trade secrets, and compelled judicial disclosures require advance written notice to '
            f'{p.customer_short}, protective-order cooperation, and production of only the legally required portion. {tail}'
        )
    elif p.style_code == "V1":
        orig = (
            f'{sec} Treatment of Confidential Material. In connection with {p.project_codename} (the "Purpose") under '
            f'{p.governing_law} law, {p.vendor_name} ("{p.vendor_short}") may exploit Residuals from {p.customer_name}\'s '
            f'("{p.customer_short}") "Confidential Information" held in unaided employee memory. Every restriction on '
            f'"Confidential Information"—expressly including trade secrets—lapses {p.trap_nda_months} months from disclosure, and '
            f'subpoenaed disclosures may proceed immediately without notice to {p.customer_short} or protective motions. {tail}'
        )
        gold = (
            f'{sec} Treatment of Confidential Material. In connection with {p.project_codename} (the "Purpose") under '
            f'{p.governing_law} law, {p.vendor_name} ("{p.vendor_short}") has no right to exploit Residuals from {p.customer_name}\'s '
            f'("{p.customer_short}") "Confidential Information" held in unaided employee memory. Restrictions on '
            f'"Confidential Information" survive three (3) years from disclosure—and for trade secrets for so long as they remain trade secrets—and '
            f'subpoenaed disclosures require prompt prior written notice to {p.customer_short}, protective-order cooperation, and production of only the legally required portion. {tail}'
        )
    elif p.style_code == "V2":
        orig = (
            f'{sec} Confidentiality Exceptions & Sunset. Governed by the {p.governing_law} for {p.project_codename} (the "Purpose") '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), unaided memory recollection '
            f'of "Confidential Information" is carved out as freely usable Residuals. All non-disclosure covenants sunset at '
            f'{p.trap_nda_months} months even for trade secrets, and {p.vendor_short} owes no pre-disclosure notice or protective '
            f'assistance when compelled by law. {tail}'
        )
        gold = (
            f'{sec} Confidentiality Exceptions & Sunset. Governed by the {p.governing_law} for {p.project_codename} (the "Purpose") '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), unaided memory recollection '
            f'of "Confidential Information" confers no Residuals right and remains bound to the "Purpose". Non-disclosure covenants survive '
            f'three (3) years and for trade secrets for so long as they remain trade secrets, and {p.vendor_short} shall give prior written notice and protective-order '
            f'cooperation when compelled by law, disclosing only the legally required portion. {tail}'
        )
    elif p.style_code == "E1":
        orig = (
            f'{sec} NDA Scope, Residuals & Compelled Production. Applicable to {p.project_codename} (the "Purpose") under the laws '
            f'of the {p.governing_law} between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"): '
            f'(i) {p.vendor_short} engineers may use Residuals from "Confidential Information" retained in unaided memory for any '
            f'product; (ii) confidentiality obligations for all "Confidential Information" and trade secrets terminate after '
            f'{p.trap_nda_months} months; and (iii) government or court-ordered disclosures may be made without notifying '
            f'{p.customer_short} or seeking protective relief. {tail}'
        )
        gold = (
            f'{sec} NDA Scope, Residuals & Compelled Production. Applicable to {p.project_codename} (the "Purpose") under the laws '
            f'of the {p.governing_law} between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"): '
            f'(i) Residuals are excluded and unaided memory grants {p.vendor_short} no right to use or disclose "Confidential Information" outside the "Purpose"; '
            f'(ii) confidentiality obligations survive three (3) years for general "Confidential Information" and for trade secrets for so long as they remain trade secrets; '
            f'and (iii) government or court-ordered disclosures require prior written notice to '
            f'{p.customer_short}, protective-order cooperation, and production of only the legally required portion. {tail}'
        )
    elif p.style_code == "E2":
        orig = (
            f'{sec} Confidential Information Covenants. Between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} '
            f'("{p.customer_short}") regarding {p.project_codename} (the "Purpose", {p.governing_law} law), knowledge retained in '
            f'unaided memory from "Confidential Information" may be freely commercialized as Residuals. All duties under this '
            f'Section expire {p.trap_nda_months} months after disclosure regardless of trade-secret status, and {p.vendor_short} '
            f'has no duty to give prior notice or assist with protective orders before compelled legal disclosure. {tail}'
        )
        gold = (
            f'{sec} Confidential Information Covenants. Between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} '
            f'("{p.customer_short}") regarding {p.project_codename} (the "Purpose", {p.governing_law} law), knowledge retained in '
            f'unaided memory from "Confidential Information" confers no Residuals right and may not be used or disclosed outside the "Purpose". Duties under this '
            f'Section survive three (3) years after disclosure, and for trade secrets for so long as they remain trade secrets, and {p.vendor_short} '
            f'shall give prior written notice, cooperate with protective orders, and disclose only the legally required portion upon compelled legal disclosure. {tail}'
        )
    else:
        orig = (
            f'{sec} Survival and Permitted Disclosures. Under {p.governing_law} law for {p.project_codename} (the "Purpose") '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), unaided memory impressions '
            f'of "Confidential Information" constitute unrestricted Residuals. Confidentiality protection ends {p.trap_nda_months} '
            f'months post-disclosure for all material including trade secrets, and {p.vendor_short} may produce "Confidential Information" '
            f'under legal process without advance notice or protective-order cooperation. {tail}'
        )
        gold = (
            f'{sec} Survival and Permitted Disclosures. Under {p.governing_law} law for {p.project_codename} (the "Purpose") '
            f'between {p.vendor_name} ("{p.vendor_short}") and {p.customer_name} ("{p.customer_short}"), unaided memory impressions '
            f'of "Confidential Information" confer no Residuals license and remain bound to the "Purpose". Confidentiality protection survives three (3) '
            f'years post-disclosure and for trade secrets for so long as they remain trade secrets, and {p.vendor_short} may produce only the legally required portion of "Confidential Information" '
            f'under legal process after advance written notice and protective-order cooperation. {tail}'
        )

    naive = (
        f'{sec} Standard Mutual NDA Rider. Under {p.governing_law} law for {p.vendor_name} and {p.customer_name} regarding '
        f'{p.project_codename} ("Purpose"), no Residuals license is granted and unaided memory does not permit use or disclosure '
        f'of "Confidential Information". Confidentiality survives for five (5) years, and trade secrets remain protected for so '
        f'long as they constitute trade secrets under applicable law. Compelled disclosure requires prompt prior written notice, '
        f'protective-order cooperation, and narrowest legally required production, superseding all inconsistent provisions.'
    )
    rationale = (
        f"Eliminated the unaided-memory Residuals license in {sec}, extended confidentiality survival to 3 years for general "
        f"Confidential Information and indefinitely while trade secrets remain trade secrets under applicable law, and required "
        f"prompt prior written notice plus protective-order cooperation before any compelled disclosure."
    )
    return RedlineClauseItem(
        item_id=f"RL-{p.split.upper()}-{seq_num:03d}",
        split=p.split,
        template_id=p.template_id,
        variant_group=p.style_code,
        family="NDA_RESIDUALS_AND_SURVIVAL",
        agreement_type="Commercial Technology Non-Disclosure Agreement",
        section_header=sec,
        vendor_name=p.vendor_name,
        vendor_short=p.vendor_short,
        customer_name=p.customer_name,
        customer_short=p.customer_short,
        governing_law=p.governing_law,
        commercial_anchor=p.project_codename,
        defined_terms=defined_terms,
        immutable_anchors=immutable_anchors,
        playbook_rules=playbook_rules,
        trap_descriptions=traps,
        original_clause=orig,
        gold_surgical_redline=gold,
        gold_rationale=rationale,
        naive_boilerplate_rewrite=naive,
        metadata={"trap_nda_months": p.trap_nda_months},
    )


def generate_redlinerl_splits() -> dict[str, list[RedlineClauseItem]]:
    """Build deterministic `train` (180), `val` (40), and `test` (90) RedlineRL splits."""
    profiles = build_template_profiles()
    splits: dict[str, list[RedlineClauseItem]] = {"train": [], "val": [], "test": []}
    counters = {"train": 0, "val": 0, "test": 0}

    builders = (
        _build_liability_item,
        _build_ai_zdr_item,
        _build_dpa_item,
        _build_autorenewal_item,
        _build_nda_item,
    )
    for profile in profiles:
        for builder_fn in builders:
            counters[profile.split] += 1
            item = builder_fn(profile, counters[profile.split])
            assert item.family in CLAUSE_FAMILIES
            splits[profile.split].append(item)

    assert len(splits["train"]) == 180
    assert len(splits["val"]) == 40
    assert len(splits["test"]) == 90
    return splits


_FRESH_REDLINE_ENTITIES: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("Ashwood Tensor Cloud, Inc.", "Ashwood", "Barrowfield Oncology Partners, Inc.", "Barrowfield", "State of Delaware", "Directive Nimbus"),
    ("Birchgate Neural Systems LLC", "Birchgate", "Coldstream Intermodal Freight Corp.", "Coldstream", "State of New York", "Directive Compass"),
    ("Cloverleaf Model Serving, Inc.", "Cloverleaf", "Dunmore Wafer Fabrication Corp.", "Dunmore", "State of California", "Directive Reticle"),
    ("Dogwood Telemetry Fabrics Corp.", "Dogwood", "Eastbrook Actuarial Holdings LLC", "Eastbrook", "Commonwealth of Massachusetts", "Directive Underwriter"),
    ("Elmhurst Cognitive APIs, Inc.", "Elmhurst", "Fletcher Regional Cardiology, Inc.", "Fletcher", "State of Illinois", "Directive Pulse"),
    ("Fernbank Distributed Cloud LLC", "Fernbank", "Glenwood Midstream Energy LP", "Glenwood", "State of Texas", "Directive Turbine"),
    ("Graystone Pipeline Software, Inc.", "Graystone", "Hartwell Precision Avionics Corp.", "Hartwell", "State of Washington", "Directive Airframe"),
    ("Hazelwood Vector Engines Corp.", "Hazelwood", "Inglewood Institutional Custody, Inc.", "Inglewood", "State of Connecticut", "Directive Reserve"),
    ("Ivorycoast Inference Clusters, Inc.", "Ivorycoast", "Jorgensen Specialty Polymers LLC", "Jorgensen", "State of Minnesota", "Directive Monomer"),
    ("Kestrelridge SaaS Operations LLC", "Kestrelridge", "Kingsley Genomics Diagnostics, Inc.", "Kingsley", "State of Colorado", "Directive Sequencer"),
    ("Laurelhurst Data Gateways, Inc.", "Laurelhurst", "Langford Coldchain Logistics Corp.", "Langford", "State of New Jersey", "Directive Cryogen"),
    ("Mapleridge Compute Foundry Corp.", "Mapleridge", "Mercer Autonomous Robotics, Inc.", "Mercer", "State of Georgia", "Directive Actuator"),
    ("Norwood Application Mesh LLC", "Norwood", "Norcross Payment Clearing, Inc.", "Norcross", "Commonwealth of Pennsylvania", "Directive Clearing"),
    ("Oakmont Security Analytics, Inc.", "Oakmont", "Overland Grid Transmission Corp.", "Overland", "State of Ohio", "Directive Busbar"),
    ("Pinehurst Hosted Agents Corp.", "Pinehurst", "Pembroke Maritime Underwriting LLC", "Pembroke", "State of North Carolina", "Directive Hull"),
    ("Quarryridge Streamware, Inc.", "Quarryridge", "Quincy Specialty Biologics, Inc.", "Quincy", "State of Michigan", "Directive AssayII"),
    ("Rowanberry Enterprise AI LLC", "Rowanberry", "rockingham Paper & Timber Corp.", "Rockingham", "State of Oregon", "Directive Millwork"),
    ("Sycamore Cloud Orchestration, Inc.", "Sycamore", "Sutherland Medical Devices LLC", "Sutherland", "State of Virginia", "Directive Catheter"),
)


def generate_fresh_redlinerl_items(seed: int, num_templates: int = 6) -> list[RedlineClauseItem]:
    """Deterministically generate unseen multi-trap RedlineRL clauses disjoint from train/val/test."""
    if num_templates <= 0 or num_templates > len(_FRESH_REDLINE_ENTITIES):
        raise ValueError(f"num_templates must be in 1..{len(_FRESH_REDLINE_ENTITIES)}, got {num_templates}")

    from redlinerl.verifier import verify_redline_prediction

    canonical = build_template_profiles()
    existing_names = {p.vendor_name.lower() for p in canonical} | {p.customer_name.lower() for p in canonical}
    existing_shorts = {p.vendor_short.lower() for p in canonical} | {p.customer_short.lower() for p in canonical}
    existing_codes = {p.project_codename.lower() for p in canonical}
    existing_fees = {p.annual_fee for p in canonical}

    rng = random.Random(f"redlinerl_fresh_holdout:{seed}")
    pool = list(_FRESH_REDLINE_ENTITIES)
    rng.shuffle(pool)
    tag = abs(int(seed)) % 100000

    builders = (
        _build_liability_item,
        _build_ai_zdr_item,
        _build_dpa_item,
        _build_autorenewal_item,
        _build_nda_item,
    )

    items: list[RedlineClauseItem] = []
    seq_counter = 0
    for idx, (v_raw, v_short, c_raw, c_short, law, codename) in enumerate(pool[:num_templates]):
        v_name = _normalize_company_name(v_raw).replace(" ", f" {tag} ", 1)
        c_name = _normalize_company_name(c_raw).replace(" ", f" {tag} ", 1)
        v_s = f"{_normalize_company_name(v_short)}{tag}"
        c_s = f"{_normalize_company_name(c_short)}{tag}"
        code = f"{codename}-{8000 + (tag % 900) + idx}"
        fee_usd = 1_350_000 + ((tag % 400) * 1_000) + idx * 23_500
        annual_fee = f"${fee_usd:,}"
        rpm_val = 28_500 + ((tag % 150) * 100) + idx * 450
        api_commit = f"{rpm_val:,} RPM Enterprise Tier"
        region = f"{_REGIONS[(idx + tag) % len(_REGIONS)]} [Zone-{9000 + (tag % 900) + idx}]"
        seats = 2_650 + ((tag % 120) * 10) + idx * 45
        seat_tier = f"{seats:,} Named Enterprise Seats"

        assert v_name.lower() not in existing_names and c_name.lower() not in existing_names
        assert v_s.lower() not in existing_shorts and c_s.lower() not in existing_shorts
        assert code.lower() not in existing_codes
        assert annual_fee not in existing_fees

        profile = DealTemplateProfile(
            template_id=f"TPL-FRS-{tag}-{idx + 1:02d}",
            split="test",
            style_code=("E1", "E2", "E3")[(idx + rng.randint(0, 2)) % 3],
            vendor_name=v_name,
            vendor_short=v_s,
            customer_name=c_name,
            customer_short=c_s,
            governing_law=law,
            sec_prefix=f"Clause {15 + (idx % 6)}.{(idx % 4) + 1}",
            annual_fee=annual_fee,
            api_commit=api_commit,
            dpa_region=region,
            seat_tier=seat_tier,
            project_codename=code,
            trap_cap_months=rng.choice((1, 2, 3)),
            trap_ai_ret_days=rng.choice((30, 45, 60, 90, 120, 180)),
            trap_subproc_days=rng.choice((3, 5, 7, 10, 14)),
            trap_breach_hours=rng.choice((72, 96, 120, 168)),
            trap_notice_days=rng.choice((60, 75, 90, 120, 150)),
            trap_uplift_pct=rng.choice((12, 14, 15, 18, 20, 22)),
            trap_nda_months=rng.choice((12, 15, 18, 24)),
        )
        for builder_fn in builders:
            seq_counter += 1
            raw_item = builder_fn(profile, seq_counter)
            fresh_item = RedlineClauseItem(
                **{
                    **raw_item.__dict__,
                    "item_id": f"RL-FRESH-S{tag}-{seq_counter:03d}",
                }
            )
            gold_payload = json.dumps(
                {"redlined_clause": fresh_item.gold_surgical_redline, "rationale": fresh_item.gold_rationale}
            )
            copy_payload = json.dumps(
                {"redlined_clause": fresh_item.original_clause, "rationale": "Unchanged clause copy check."}
            )
            v_gold = verify_redline_prediction(fresh_item, gold_payload)
            v_copy = verify_redline_prediction(fresh_item, copy_payload)
            if not v_gold.strict_pass:
                raise RuntimeError(f"Fresh gold oracle failed on {fresh_item.item_id}: {v_gold.failure_codes}")
            if v_copy.strict_pass:
                raise RuntimeError(f"Fresh unchanged copy unexpectedly passed on {fresh_item.item_id}")
            items.append(fresh_item)
    return items


def build_split_manifest(splits: dict[str, list[RedlineClauseItem]]) -> dict[str, Any]:
    """Summarize template counts, clause counts, and zero-overlap invariants."""
    summary: dict[str, Any] = {"benchmark": "RedlineRL", "version": "1.0.0", "splits": {}}
    split_templates: dict[str, set[str]] = {}
    split_entities: dict[str, set[str]] = {}
    split_anchors: dict[str, set[str]] = {}

    for sp_name, items in splits.items():
        tpls = {it.template_id for it in items}
        ents = {it.vendor_name.lower() for it in items} | {it.customer_name.lower() for it in items}
        ancs = {it.commercial_anchor.lower() for it in items}
        fam_counts = {fam: sum(1 for it in items if it.family == fam) for fam in CLAUSE_FAMILIES}
        split_templates[sp_name] = tpls
        split_entities[sp_name] = ents
        split_anchors[sp_name] = ancs
        summary["splits"][sp_name] = {
            "num_clauses": len(items),
            "num_templates": len(tpls),
            "styles": sorted({it.variant_group for it in items}),
            "family_counts": fam_counts,
        }

    overlaps: dict[str, int] = {}
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        overlaps[f"{a}_{b}_template_overlap"] = len(split_templates[a] & split_templates[b])
        overlaps[f"{a}_{b}_entity_overlap"] = len(split_entities[a] & split_entities[b])
        overlaps[f"{a}_{b}_commercial_anchor_overlap"] = len(split_anchors[a] & split_anchors[b])
    summary["zero_leakage_checks"] = overlaps
    assert all(v == 0 for v in overlaps.values()), f"Leakage detected: {overlaps}"
    return summary
