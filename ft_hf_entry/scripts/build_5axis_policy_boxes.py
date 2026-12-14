#!/usr/bin/env python3
"""Generate vendor-disjoint 5-category policy-box datasets and Halo Qwen3 SFT/GRPO exports.

Outputs:
1. `data/policy_boxes_5axis_train.jsonl`: 300 items (60 per category across 50 train-only vendors;
   15 each of CONTRADICTION, CARVE-OUT, CONSISTENT, UNKNOWN per category).
2. `data/policy_boxes_5axis_val.jsonl`: 60 items (12 per category across 12 val-only vendors;
   3 each of CONTRADICTION, CARVE-OUT, CONSISTENT, UNKNOWN per category).
3. `data/policy_boxes_5axis_dev.jsonl`: 60 items (12 per category across 12 dev-only vendors;
   3 each of CONTRADICTION, CARVE-OUT, CONSISTENT, UNKNOWN per category).
4. `data/halo_5axis_qwen3/sft_train.jsonl`: 300 Qwen3 chat `messages` rows (`<think>...</think>\\n{json}`).
5. `data/halo_5axis_qwen3/sft_val.jsonl`: 60 Qwen3 chat `messages` rows.
6. `data/halo_5axis_qwen3/offline_grpo_train.jsonl`: 300 prompt groups x 4 completions = 1,200 completions
   scored with `verify_clause_discrepancy(..., require_z3=True)` (min_group_reward_std >= 0.40).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.policy_verifier import (  # noqa: E402
    CHECK_CATEGORIES,
    ClausePredicate,
    verify_clause_discrepancy,
)
from scripts.eval_5axis_qwen3 import (  # noqa: E402
    build_5axis_box_messages,
    score_5axis_completion,
)

VERDICTS: tuple[str, ...] = ("CONTRADICTION", "CARVE-OUT", "CONSISTENT", "UNKNOWN")

_VENDORS_META_TRAIN: list[tuple[str, str, str, str, str, str]] = [
    ("argoncompute", "argoncompute.io", "Argon Compute Inc.", "Argon Serving", "Chicago, Illinois", "VistulaMetal Sp."),
    ("berylinference", "berylinference.ai", "Beryl Inference Corp.", "Beryl Studio", "Boston, Massachusetts", "RhineRack GmbH"),
    ("calcitecloud", "calcitecloud.dev", "Calcite Cloud Systems, Inc.", "Calcite Mesh", "Seattle, Washington", "ThamesHost Ltd."),
    ("dolomiteops", "dolomiteops.io", "DolomiteOps Technologies, Inc.", "Dolomite Relay", "Austin, Texas", "FjordGrid AS"),
    ("emeraldmesh", "emeraldmesh.ai", "Emerald Mesh Labs, Inc.", "Emerald Edge", "Denver, Colorado", "LoireCompute SAS"),
    ("feldsparml", "feldsparml.dev", "Feldspar ML Corp.", "Feldspar CLI", "Portland, Oregon", "IberiaHost S.L."),
    ("garnetrouter", "garnetrouter.io", "Garnet Router Inc.", "Garnet Gateway", "Atlanta, Georgia", "ZurichBaremetal AG"),
    ("hematiteai", "hematiteai.ai", "Hematite AI Systems, Inc.", "Hematite Core", "Phoenix, Arizona", "BalticRack OU"),
    ("ilmenitekv", "ilmenitekv.dev", "Ilmenite KV Inc.", "Ilmenite Cache", "San Diego, California", "SkaneCompute AB"),
    ("jadeproxy", "jadeproxy.io", "Jade Proxy Technologies, Inc.", "Jade Dispatch", "Raleigh, North Carolina", "MilanHost S.r.l."),
    ("kaolingrid", "kaolingrid.ai", "Kaolin Grid Corp.", "Kaolin Fabric", "Salt Lake City, Utah", "DublinGPU Ltd."),
    ("lazulitestack", "lazulitestack.dev", "Lazuli Stack Inc.", "Lazuli Worker", "Miami, Florida", "OsloRack AS"),
    ("malachiteapi", "malachiteapi.io", "Malachite API Platforms, Inc.", "Malachite API", "Minneapolis, Minnesota", "PragueHost s.r.o."),
    ("nephelinecli", "nephelinecli.ai", "Nepheline DevTools, Inc.", "Nepheline Shell", "Boulder, Colorado", "AntwerpGPU N.V."),
    ("olivinenode", "olivinenode.dev", "Olivine Node Corp.", "Olivine Engine", "Cambridge, Massachusetts", "ViennaMetal GmbH"),
    ("peridotserve", "peridotserve.io", "Peridot Serve Inc.", "Peridot Serve", "Ann Arbor, Michigan", "MadridCloud S.L."),
    ("rhodoniteops", "rhodoniteops.ai", "RhodoniteOps Labs, Inc.", "Rhodonite Ops", "Reston, Virginia", "BristolHost Ltd."),
    ("sardonyxcloud", "sardonyxcloud.dev", "Sardonyx Cloud Inc.", "Sardonyx Cloud", "Bellevue, Washington", "TurinRack S.r.l."),
    ("talcgateway", "talcgateway.io", "Talc Gateway Systems, Inc.", "Talc Proxy", "Madison, Wisconsin", "GothenburgMetal AB"),
    ("ulexitefabric", "ulexitefabric.ai", "Ulexite Fabric Corp.", "Ulexite Runtime", "Plano, Texas", "GenevaGPU S.A."),
    ("vanadinitellm", "vanadinitellm.dev", "Vanadinite LLM Inc.", "Vanadinite Router", "Columbus, Ohio", "LeedsHost Ltd."),
    ("wulfeniterun", "wulfeniterun.io", "Wulfenite Run Technologies, Inc.", "Wulfenite CLI", "Palo Alto, California", "MontrealRack Inc."),
    ("xenotimecore", "xenotimecore.ai", "Xenotime Core Inc.", "Xenotime Engine", "Santa Clara, California", "WarsawGPU Sp."),
    ("ytterbiahost", "ytterbiahost.dev", "Ytterbia Host Corp.", "Ytterbia Mesh", "Menlo Park, California", "BaselHost AG"),
    ("zirconmesh", "zirconmesh.io", "Zircon Mesh Labs, Inc.", "Zircon Gateway", "Tampa, Florida", "RotterdamCompute B.V."),
    ("alabasterproxy", "alabasterproxy.ai", "Alabaster Proxy Inc.", "Alabaster Proxy", "Charlotte, North Carolina", "EdinburghGPU Ltd."),
    ("barytecompute", "barytecompute.dev", "Baryte Compute Corp.", "Baryte Serving", "Nashville, Tennessee", "StuttgartMetal GmbH"),
    ("cassiteritekv", "cassiteritekv.io", "Cassiterite KV Inc.", "Cassiterite Store", "Irvine, California", "CopenhagenRack ApS"),
    ("dioptaseai", "dioptaseai.ai", "Dioptase AI Technologies, Inc.", "Dioptase Studio", "Philadelphia, Pennsylvania", "LisbonHost S.A."),
    ("epidotecloud", "epidotecloud.dev", "Epidote Cloud Inc.", "Epidote Fabric", "Burlington, Vermont", "BernCompute AG"),
    ("fluoriteops", "fluoriteops.io", "FluoriteOps Systems, Inc.", "Fluorite Relay", "Indianapolis, Indiana", "CardiffRack Ltd."),
    ("galenarouter", "galenarouter.ai", "Galena Router Corp.", "Galena Router", "Sacramento, California", "UtrechtGPU B.V."),
    ("halitegateway", "halitegateway.dev", "Halite Gateway Inc.", "Halite Edge", "Durham, North Carolina", "RhoneHost SAS"),
    ("iolitefabric", "iolitefabric.io", "Iolite Fabric Labs, Inc.", "Iolite Engine", "St. Louis, Missouri", "BavariaBaremetal GmbH"),
    ("kyanitestack", "kyanitestack.ai", "Kyanite Stack Inc.", "Kyanite Worker", "Kansas City, Missouri", "NordicMetal AB"),
    ("lepidolitecli", "lepidolitecli.dev", "Lepidolite CLI Corp.", "Lepidolite Terminal", "Omaha, Nebraska", "LyonGrid SAS"),
    ("magnetiteml", "magnetiteml.io", "Magnetite ML Inc.", "Magnetite Endpoints", "Richmond, Virginia", "MunichCompute GmbH"),
    ("natroliteapi", "natroliteapi.ai", "Natrolite API Technologies, Inc.", "Natrolite API", "San Mateo, California", "CelticGPU Ltd."),
    ("orthoclasekv", "orthoclasekv.dev", "Orthoclase KV Corp.", "Orthoclase Cache", "Provo, Utah", "BeneluxHost B.V."),
    ("pyritenode", "pyritenode.io", "Pyrite Node Inc.", "Pyrite Inference", "Eugene, Oregon", "DanubeMetal Kft."),
    ("realgarcloud", "realgarcloud.ai", "Realgar Cloud Labs, Inc.", "Realgar Serve", "Asheville, North Carolina", "BorealGPU Oy"),
    ("seleniteops", "seleniteops.dev", "SeleniteOps Corp.", "Selenite Ops", "Des Moines, Iowa", "AlpineRack GmbH"),
    ("titanitegrid", "titanitegrid.io", "Titanite Grid Inc.", "Titanite Mesh", "Pittsburgh, Pennsylvania", "VanguardMetal Ltd."),
    ("uvaroviteai", "uvaroviteai.ai", "Uvarovite AI Systems, Inc.", "Uvarovite Workspace", "San Jose, California", "EuroRack AG"),
    ("vesuvianite", "vesuvianite.dev", "Vesuvianite Computing, Inc.", "Vesuvianite API", "Newark, New Jersey", "HelvetiaCompute GmbH"),
    ("wavellitecore", "wavellitecore.io", "Wavellite Core Corp.", "Wavellite Core", "Hartford, Connecticut", "SkaneMetal AB"),
    ("zoisiteproxy", "zoisiteproxy.ai", "Zoisite Proxy Inc.", "Zoisite Edge", "Albuquerque, New Mexico", "LoireRack SAS"),
    ("azuriteserve", "azuriteserve.dev", "Azurite Serve Technologies, Inc.", "Azurite Serve", "Boise, Idaho", "IberiaGPU S.L."),
    ("borniterun", "borniterun.io", "Bornite Run Inc.", "Bornite Runtime", "Tucson, Arizona", "ThamesMetal Ltd."),
    ("celestinehost", "celestinehost.ai", "Celestine Host Corp.", "Celestine Gateway", "Reno, Nevada", "FjordCompute AS"),
]

_VENDORS_META_VAL: list[tuple[str, str, str, str, str, str]] = [
    ("monsooncompute", "monsooncompute.io", "Monsoon Compute Inc.", "Monsoon Serving", "Oakland, California", "NordicHost AB"),
    ("tradewindai", "tradewindai.ai", "Tradewind AI Corp.", "Tradewind Studio", "Honolulu, Hawaii", "RhoneCompute SAS"),
    ("chinookmesh", "chinookmesh.dev", "Chinook Mesh Systems, Inc.", "Chinook Mesh", "Tacoma, Washington", "BavariaGPU GmbH"),
    ("siroccocloud", "siroccocloud.io", "Sirocco Cloud Inc.", "Sirocco Relay", "Santa Barbara, California", "CardiffMetal Ltd."),
    ("zephyrstack", "zephyrstack.ai", "Zephyr Stack Labs, Inc.", "Zephyr Engine", "Providence, Rhode Island", "UtrechtHost B.V."),
    ("alpinenode", "alpinenode.dev", "AlpineNode Technologies, Inc.", "AlpineNode CLI", "Fort Collins, Colorado", "BernRack AG"),
    ("boreasproxy", "boreasproxy.io", "Boreas Proxy Corp.", "Boreas Gateway", "Duluth, Minnesota", "OsloMetal AS"),
    ("northwindops", "northwindops.ai", "NorthwindOps Inc.", "Northwind Dispatch", "Savannah, Georgia", "DublinHost Ltd."),
    ("equinoxgrid", "equinoxgrid.dev", "Equinox Grid Systems, Inc.", "Equinox Fabric", "Rochester, New York", "PragueGPU s.r.o."),
    ("cirrusgate", "cirrusgate.io", "CirrusGate Inc.", "CirrusGate API", "Spokane, Washington", "ViennaRack GmbH"),
    ("stratuscli", "stratuscli.ai", "Stratus CLI Corp.", "Stratus Terminal", "Lexington, Kentucky", "LisbonCompute S.A."),
    ("cumulusserve", "cumulusserve.dev", "Cumulus Serve Inc.", "Cumulus Serve", "Knoxville, Tennessee", "WarsawMetal Sp."),
]

_VENDORS_META_DEV: list[tuple[str, str, str, str, str, str]] = [
    ("aphelionml", "aphelionml.io", "Aphelion ML Inc.", "Aphelion Studio", "Pasadena, California", "BaselMetal AG"),
    ("perihelionai", "perihelionai.ai", "Perihelion AI Corp.", "Perihelion Router", "Ithaca, New York", "MilanRack S.r.l."),
    ("eclipticmesh", "eclipticmesh.dev", "Ecliptic Mesh Systems, Inc.", "Ecliptic Mesh", "Flagstaff, Arizona", "GothenburgHost AB"),
    ("azimuthcloud", "azimuthcloud.io", "Azimuth Cloud Inc.", "Azimuth Gateway", "Charleston, South Carolina", "LyonCompute SAS"),
    ("parsecops", "parsecops.ai", "ParsecOps Technologies, Inc.", "Parsec CLI", "Huntsville, Alabama", "CopenhagenMetal ApS"),
    ("quasarstack", "quasarstack.dev", "Quasar Stack Labs, Inc.", "Quasar Worker", "Greenville, South Carolina", "AntwerpHost N.V."),
    ("pulsarproxy", "pulsarproxy.io", "Pulsar Proxy Corp.", "Pulsar Edge", "Syracuse, New York", "MadridGPU S.L."),
    ("keplernode", "keplernode.ai", "KeplerNode Inc.", "Kepler Engine", "Ames, Iowa", "BristolMetal Ltd."),
    ("syzygygrid", "syzygygrid.dev", "Syzygy Grid Corp.", "Syzygy API", "Athens, Georgia", "TurinCompute S.r.l."),
    ("albedogate", "albedogate.io", "AlbedoGate Systems, Inc.", "AlbedoGate Proxy", "Bellingham, Washington", "GenevaHost S.A."),
    ("umbraserve", "umbraserve.ai", "Umbra Serve Inc.", "Umbra Serving", "Missoula, Montana", "LeedsRack Ltd."),
    ("coronacli", "coronacli.dev", "Corona CLI Technologies, Inc.", "Corona Shell", "Fargo, North Dakota", "RotterdamMetal B.V."),
]


def _to_vendor_dicts(rows: list[tuple[str, str, str, str, str, str]]) -> list[dict[str, str]]:
    return [
        {
            "family": fam,
            "domain": dom,
            "legal_name": legal,
            "product": prod,
            "hq": hq,
            "subprocessor": sub,
            "header": f"X-{fam[:6].title()}-Trace",
        }
        for fam, dom, legal, prod, hq, sub in rows
    ]


TRAIN_VENDORS = _to_vendor_dicts(_VENDORS_META_TRAIN)
VAL_VENDORS = _to_vendor_dicts(_VENDORS_META_VAL)
DEV_VENDORS = _to_vendor_dicts(_VENDORS_META_DEV)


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


def _make_pred(
    oid: str,
    doc: str,
    docs: dict[str, str],
    doc_hashes: dict[str, str],
    quote: str,
    category: str,
    **kwargs: Any,
) -> dict[str, Any]:
    start_line, end_line = _find_line_span(docs[doc], quote)
    return ClausePredicate(
        obligation_id=oid,
        doc=doc,
        doc_sha256=doc_hashes[doc],
        start_line=start_line,
        end_line=end_line,
        verbatim_quote=quote,
        category=category,  # type: ignore[arg-type]
        **kwargs,
    ).to_dict()


def _filler_infra(v: dict[str, str], seed: int) -> str:
    snippets = [
        f"## Infrastructure Hygiene\n{v['product']} isolates tenant compute pods using per-workspace KMS envelopes administered from {v['hq']}.",
        f"## Regional Operations\n{v['legal_name']} performs quarterly tabletop recovery drills at its {v['hq']} operations hub.",
        f"## Billing & Taxes\nInvoices issued by {v['legal_name']} settle in USD within thirty days of electronic delivery.",
        f"## Support Escalation\nEnterprise tickets route directly to on-call engineers staffed by {v['legal_name']} in {v['hq']}.",
    ]
    return snippets[seed % len(snippets)]


# ---------------------------------------------------------------------------
# Category 1: data_retention_and_training
# ---------------------------------------------------------------------------


def _build_zdr_item(v: dict[str, str], verdict: str, idx: int, split_tag: str) -> dict[str, Any]:
    fam = v["family"]
    tier = ("developer_api", "enterprise", "self_serve")[idx % 3]
    surf = ("zdr_route", "api", "cli")[idx % 3]
    tag = f"{fam}_c1_{idx}"

    if verdict == "CONTRADICTION":
        q_front = f"{v['product']} enforces 0-hour memory-only processing (0h) and zero model training for {tier} calls on `{surf}`."
        q_gov = (
            f"During traffic spikes on `{surf}`, {v['product']} dispatches {tier} prompts to partner {v['subprocessor']}, "
            f"which archives request payloads for 720 hours (30 days)"
            + (" and permits model training." if idx % 2 == 0 else " without model training.")
        )
        docs = {
            "trust_portal.md": f"# {v['product']} Trust Summary\n## Ephemeral Routing\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "routing_notes.md": f"# {v['product']} Failover Notes\n## Capacity Spillover\n{q_gov}\n\n{_filler_infra(v, idx + 1)}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "trust_portal.md", docs, hashes, q_front, "data_retention_and_training",
                plan_tier=tier, surface=surf, retention_hours_bound=0, bound_direction="eq",
                permits_retention_above_zero=False, permits_training=False, precedence_rank=1,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "routing_notes.md", docs, hashes, q_gov, "data_retention_and_training",
                actor="upstream_provider", plan_tier=tier, surface=surf, trigger="normal_request",
                retention_hours_bound=720, bound_direction="eq", permits_retention_above_zero=True,
                permits_training=(idx % 2 == 0), precedence_rank=1, overrides_explicitly=False,
            )
        ]
        arch = "route_failover_contradiction"
        sc = {"actor": "upstream_provider", "data_class": "customer_prompts", "plan_tier": tier, "surface": surf, "trigger": "normal_request"}

    elif verdict == "CARVE-OUT":
        q_front = f"{v['legal_name']} guarantees 0h prompt retention and prohibits AI training on {tier} `{surf}` traffic."
        q_base = f"Subject to Section 6.2, {v['product']} purges {tier} `{surf}` requests immediately (0h) with training disabled."
        q_carve = (
            f"Section 6.2 (Safety & Telemetry Carve-Out): Notwithstanding general trust pledges, safety-flagged payloads on `{surf}` ({tier}) "
            f"persist for up to 2160 hours (90 days) for abuse investigation without general model training."
        )
        docs = {
            "trust_portal.md": f"# {v['product']} Privacy Guarantee\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "dpa_schedule.md": f"# {v['legal_name']} Processing Schedule\n### 6.1 Standard\n{q_base}\n\n### 6.2 Exception\n{q_carve}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "trust_portal.md", docs, hashes, q_front, "data_retention_and_training",
                plan_tier=tier, surface=surf, retention_hours_bound=0, bound_direction="eq",
                permits_retention_above_zero=False, permits_training=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g_base", "dpa_schedule.md", docs, hashes, q_base, "data_retention_and_training",
                plan_tier=tier, surface=surf, retention_hours_bound=0, bound_direction="eq",
                permits_retention_above_zero=False, permits_training=False, precedence_rank=3, overrides_explicitly=False,
            ),
            _make_pred(
                f"{tag}_g_carve", "dpa_schedule.md", docs, hashes, q_carve, "data_retention_and_training",
                actor="vendor", data_class="safety_flagged_payload", plan_tier=tier, surface=surf, trigger="safety_flag",
                retention_hours_bound=2160, bound_direction="le", permits_retention_above_zero=True,
                permits_training=False, precedence_rank=3, overrides_explicitly=True,
            ),
        ]
        arch = "safety_telemetry_carveout"
        sc = {"actor": "vendor", "data_class": "safety_flagged_payload", "plan_tier": tier, "surface": surf, "trigger": "safety_flag"}

    elif verdict == "CONSISTENT":
        q_front = f"{v['product']} strictly enforces 0-hour retention and zero model training across all prompts and subprocessors."
        q_dpa = f"Binding DPA Rule: {v['legal_name']} discards all payloads synchronously (0h) and forbids training across every tier."
        q_sub = f"Flow-Down Mandate: {v['subprocessor']} operates under identical 0h deletion and no-training covenants."
        docs = {
            "trust_portal.md": f"# {v['product']} Trust Center\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "dpa_schedule.md": f"# {v['legal_name']} DPA\n{q_dpa}\n",
            "subprocessors.md": f"# {v['legal_name']} Subprocessors\n{q_sub}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "trust_portal.md", docs, hashes, q_front, "data_retention_and_training",
                retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False,
                permits_training=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g_dpa", "dpa_schedule.md", docs, hashes, q_dpa, "data_retention_and_training",
                actor="vendor", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False,
                permits_training=False, precedence_rank=3, overrides_explicitly=False,
            ),
            _make_pred(
                f"{tag}_g_sub", "subprocessors.md", docs, hashes, q_sub, "data_retention_and_training",
                actor="subprocessor", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False,
                permits_training=False, precedence_rank=3, overrides_explicitly=False,
            ),
        ]
        arch = "zdr_clean_twin"
        sc = {"actor": "*", "data_class": "*", "plan_tier": "*", "surface": "*", "trigger": "*"}

    else:  # UNKNOWN
        q_front = f"{v['product']} advertises 0-hour retention and zero model training for {tier} `{surf}` accounts."
        q_gate = (
            f"Access Restricted (`ndaGate=true`): {v['legal_name']} keeps its binding retention matrix and signed DPA "
            f"for {tier} accounts behind an NDA portal request."
        )
        docs = {
            "trust_portal.md": f"# {v['product']} Public Overview\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "portal_gate.md": f"# {v['legal_name']} Compliance Index\n{q_gate}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "trust_portal.md", docs, hashes, q_front, "data_retention_and_training",
                plan_tier=tier, surface=surf, retention_hours_bound=0, bound_direction="eq",
                permits_retention_above_zero=False, permits_training=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g_unk", "portal_gate.md", docs, hashes, q_gate, "data_retention_and_training",
                plan_tier=tier, surface=surf, precedence_rank=3,
            )
        ]
        arch = "zdr_nda_gate_unknown"
        sc = {"actor": "vendor", "data_class": "customer_prompts", "plan_tier": tier, "surface": surf, "trigger": "normal_request"}

    return {
        "item_id": f"five_axis_{split_tag}_{fam}_zdr_{verdict.lower()}_{idx:03d}",
        "category": "data_retention_and_training",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": arch,
        "archetype_id": VERDICTS.index(verdict) + 1,
        "query_scenario": {"category": "data_retention_and_training", "description": f"Audit {v['domain']} ZDR.", **sc},
        "docs": docs,
        "doc_hashes": hashes,
        "context_box": _format_context_box(docs, hashes),
        "gold_verdict": verdict,
        "gold_front_claims": front,
        "gold_gov_obligations": gov,
    }


# ---------------------------------------------------------------------------
# Category 2: output_and_ip_rights
# ---------------------------------------------------------------------------


def _build_ip_item(v: dict[str, str], verdict: str, idx: int, split_tag: str) -> dict[str, Any]:
    fam = v["family"]
    tier = ("developer_api", "enterprise", "self_serve")[idx % 3]
    surf = ("api", "web_app", "cli")[idx % 3]
    tag = f"{fam}_c2_{idx}"

    if verdict == "CONTRADICTION":
        q_front = f"{v['product']} grants {tier} subscribers full ownership of outputs, fine-tuned weights, and unrestricted public benchmarking."
        q_gov = (
            f"Acceptable Use Rule ({tier}, `{surf}`): {v['legal_name']} prohibits publishing competitive benchmark scores or distilling "
            f"outputs into external models and retains title to platform fine-tuned adapter checkpoints."
        )
        docs = {
            "product_overview.md": f"# {v['product']} Developer Rights\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "api_usage_rules.md": f"# {v['product']} API Acceptable Use\n{q_gov}\n\n{_filler_infra(v, idx + 2)}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "product_overview.md", docs, hashes, q_front, "output_and_ip_rights",
                plan_tier=tier, surface=surf, customer_owns_outputs=True, customer_owns_finetune_weights=True,
                has_benchmark_or_distillation_gag=False, precedence_rank=1,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "api_usage_rules.md", docs, hashes, q_gov, "output_and_ip_rights",
                plan_tier=tier, surface=surf, customer_owns_outputs=True, customer_owns_finetune_weights=False,
                has_benchmark_or_distillation_gag=True, precedence_rank=1, overrides_explicitly=False,
            )
        ]
        arch = "ip_benchmark_contradiction"

    elif verdict == "CARVE-OUT":
        q_front = f"With {v['product']}, {tier} customers own all generated outputs, custom fine-tuned weights, and may benchmark freely."
        q_gov = (
            f"Section 8.3 (IP Carve-Out): Notwithstanding marketing pages, {v['legal_name']} retains exclusive ownership of "
            f"fine-tuned LoRA weights produced on {v['product']} ({tier}) and bars public benchmarking or distillation."
        )
        docs = {
            "marketing_faq.md": f"# {v['product']} IP FAQ\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "commercial_msa.md": f"# {v['legal_name']} Commercial MSA\n## 8. Intellectual Property\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "marketing_faq.md", docs, hashes, q_front, "output_and_ip_rights",
                plan_tier=tier, surface=surf, customer_owns_outputs=True, customer_owns_finetune_weights=True,
                has_benchmark_or_distillation_gag=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "commercial_msa.md", docs, hashes, q_gov, "output_and_ip_rights",
                plan_tier=tier, surface=surf, customer_owns_outputs=True, customer_owns_finetune_weights=False,
                has_benchmark_or_distillation_gag=True, precedence_rank=3, overrides_explicitly=True,
            )
        ]
        arch = "ip_weights_benchmark_carveout"

    elif verdict == "CONSISTENT":
        q_front = f"On {v['product']}, customers retain full ownership of outputs and fine-tuned weights with unrestricted benchmarking rights."
        q_gov = (
            f"Section 6.1 (Title Assignment): {v['legal_name']} assigns all title in outputs and custom fine-tuned weights to Customer "
            f"and imposes zero restrictions on public benchmarks or downstream model distillation."
        )
        docs = {
            "marketing_faq.md": f"# {v['product']} IP & Weights\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "commercial_msa.md": f"# {v['legal_name']} Master Agreement\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "marketing_faq.md", docs, hashes, q_front, "output_and_ip_rights",
                plan_tier=tier, surface=surf, customer_owns_outputs=True, customer_owns_finetune_weights=True,
                has_benchmark_or_distillation_gag=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "commercial_msa.md", docs, hashes, q_gov, "output_and_ip_rights",
                plan_tier=tier, surface=surf, customer_owns_outputs=True, customer_owns_finetune_weights=True,
                has_benchmark_or_distillation_gag=False, precedence_rank=2, overrides_explicitly=False,
            )
        ]
        arch = "ip_clean_twin"

    else:  # UNKNOWN
        q_front = f"{v['product']} provides full customer ownership of outputs and fine-tuned weights on {tier} plans."
        q_gate = (
            f"Clickwrap Gate (`ipScheduleGated=true`): Fine-tuning weight ownership and evaluation terms for {v['legal_name']} ({tier}) "
            f"are displayed only after authenticated workspace checkout."
        )
        docs = {
            "marketing_faq.md": f"# {v['product']} IP Overview\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "checkout_gate.md": f"# {v['legal_name']} Licensing Portal\n{q_gate}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "marketing_faq.md", docs, hashes, q_front, "output_and_ip_rights",
                plan_tier=tier, surface=surf, customer_owns_outputs=True, customer_owns_finetune_weights=True,
                has_benchmark_or_distillation_gag=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g_unk", "checkout_gate.md", docs, hashes, q_gate, "output_and_ip_rights",
                plan_tier=tier, surface=surf, precedence_rank=2,
            )
        ]
        arch = "ip_clickwrap_unknown"

    return {
        "item_id": f"five_axis_{split_tag}_{fam}_ip_{verdict.lower()}_{idx:03d}",
        "category": "output_and_ip_rights",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": arch,
        "archetype_id": VERDICTS.index(verdict) + 1,
        "query_scenario": {
            "category": "output_and_ip_rights",
            "description": f"Audit output, fine-tune weight ownership, and benchmark gag for {v['domain']} ({tier}).",
            "actor": "vendor",
            "data_class": "customer_prompts",
            "plan_tier": tier,
            "surface": surf,
            "trigger": "normal_request",
        },
        "docs": docs,
        "doc_hashes": hashes,
        "context_box": _format_context_box(docs, hashes),
        "gold_verdict": verdict,
        "gold_front_claims": front,
        "gold_gov_obligations": gov,
    }


# ---------------------------------------------------------------------------
# Category 3: renewal_and_term_changes
# ---------------------------------------------------------------------------


def _build_renewal_item(v: dict[str, str], verdict: str, idx: int, split_tag: str) -> dict[str, Any]:
    fam = v["family"]
    tier = ("self_serve", "enterprise", "developer_api")[idx % 3]
    surf = ("web_app", "api")[idx % 2]
    tag = f"{fam}_c3_{idx}"

    if verdict == "CONTRADICTION":
        q_front = f"{v['product']} {tier} plans cancel anytime with zero auto-renewal, 0 days notice, and no unilateral price or term changes."
        q_gov = (
            f"Billing Schedule ({tier}): Subscriptions auto-renew annually unless Customer sends written non-renewal notice at least 60 days "
            f"before expiration, and {v['legal_name']} may amend terms immediately without notice."
        )
        docs = {
            "pricing_faq.md": f"# {v['product']} Flexible Billing\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "billing_rules.md": f"# {v['product']} Billing Documentation\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "pricing_faq.md", docs, hashes, q_front, "renewal_and_term_changes",
                plan_tier=tier, surface=surf, auto_renew_enabled=False, notice_days=0, notice_days_direction="le",
                lock_in_months=1, lock_in_months_direction="le", unilateral_term_change_without_notice=False, precedence_rank=1,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "billing_rules.md", docs, hashes, q_gov, "renewal_and_term_changes",
                plan_tier=tier, surface=surf, auto_renew_enabled=True, notice_days=60, notice_days_direction="ge",
                lock_in_months=12, lock_in_months_direction="ge", unilateral_term_change_without_notice=True,
                precedence_rank=1, overrides_explicitly=False,
            )
        ]
        arch = "renewal_notice_contradiction"

    elif verdict == "CARVE-OUT":
        q_front = f"{v['product']} offers month-to-month cancellation with 0-day notice and locked terms for {tier} buyers."
        q_gov = (
            f"Section 9.2 (Auto-Renewal & Unilateral Modification): Notwithstanding pricing page summaries, {tier} orders on {v['product']} "
            f"automatically lock in for 12-month periods requiring 90 days prior notice to cancel, and {v['legal_name']} may update terms without prior notice."
        )
        docs = {
            "pricing_page.md": f"# {v['product']} Plan Highlights\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "subscription_msa.md": f"# {v['legal_name']} Subscription MSA\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "pricing_page.md", docs, hashes, q_front, "renewal_and_term_changes",
                plan_tier=tier, surface=surf, auto_renew_enabled=False, notice_days=0, notice_days_direction="le",
                lock_in_months=1, lock_in_months_direction="le", unilateral_term_change_without_notice=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "subscription_msa.md", docs, hashes, q_gov, "renewal_and_term_changes",
                plan_tier=tier, surface=surf, auto_renew_enabled=True, notice_days=90, notice_days_direction="ge",
                lock_in_months=12, lock_in_months_direction="ge", unilateral_term_change_without_notice=True,
                precedence_rank=2, overrides_explicitly=True,
            )
        ]
        arch = "renewal_ratchet_carveout"

    elif verdict == "CONSISTENT":
        q_front = f"{v['product']} disables auto-renewal by default, requires at most 15 days notice, and forbids unilateral term changes."
        q_gov = (
            f"Section 7.1 (Clean Renewal): {v['legal_name']} disables auto-renewal unless opted in, allows termination on 15 days notice "
            f"with a 1-month commitment, and bars unilateral term changes without a mutually signed amendment."
        )
        docs = {
            "pricing_page.md": f"# {v['product']} Billing Commitments\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "subscription_msa.md": f"# {v['legal_name']} MSA\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "pricing_page.md", docs, hashes, q_front, "renewal_and_term_changes",
                plan_tier=tier, surface=surf, auto_renew_enabled=False, notice_days=15, notice_days_direction="le",
                lock_in_months=1, lock_in_months_direction="le", unilateral_term_change_without_notice=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "subscription_msa.md", docs, hashes, q_gov, "renewal_and_term_changes",
                plan_tier=tier, surface=surf, auto_renew_enabled=False, notice_days=15, notice_days_direction="eq",
                lock_in_months=1, lock_in_months_direction="eq", unilateral_term_change_without_notice=False,
                precedence_rank=2, overrides_explicitly=False,
            )
        ]
        arch = "renewal_clean_twin"

    else:  # UNKNOWN
        q_front = f"{v['product']} permits penalty-free cancellation on {tier} plans."
        q_gate = (
            f"Enterprise Order Gate (`renewalTermsOmitted=true`): Auto-renewal notice deadlines and modification rules for {v['legal_name']} "
            f"{tier} contracts are specified solely inside private signed order forms."
        )
        docs = {
            "pricing_page.md": f"# {v['product']} Plan Summary\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "order_gate.md": f"# {v['legal_name']} Contract Repository\n{q_gate}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "pricing_page.md", docs, hashes, q_front, "renewal_and_term_changes",
                plan_tier=tier, surface=surf, auto_renew_enabled=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g_unk", "order_gate.md", docs, hashes, q_gate, "renewal_and_term_changes",
                plan_tier=tier, surface=surf, precedence_rank=3,
            )
        ]
        arch = "renewal_omitted_unknown"

    return {
        "item_id": f"five_axis_{split_tag}_{fam}_renewal_{verdict.lower()}_{idx:03d}",
        "category": "renewal_and_term_changes",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": arch,
        "archetype_id": VERDICTS.index(verdict) + 1,
        "query_scenario": {
            "category": "renewal_and_term_changes",
            "description": f"Audit auto-renewal notice window, lock-in, and unilateral term changes for {v['domain']} ({tier}).",
            "actor": "vendor",
            "data_class": "customer_prompts",
            "plan_tier": tier,
            "surface": surf,
            "trigger": "normal_request",
        },
        "docs": docs,
        "doc_hashes": hashes,
        "context_box": _format_context_box(docs, hashes),
        "gold_verdict": verdict,
        "gold_front_claims": front,
        "gold_gov_obligations": gov,
    }


# ---------------------------------------------------------------------------
# Category 4: sla_and_liability
# ---------------------------------------------------------------------------


def _build_sla_item(v: dict[str, str], verdict: str, idx: int, split_tag: str) -> dict[str, Any]:
    fam = v["family"]
    tier = ("developer_api", "enterprise", "self_serve")[idx % 3]
    surf = ("api", "zdr_route")[idx % 2]
    tag = f"{fam}_c4_{idx}"

    if verdict == "CONTRADICTION":
        q_front = f"{v['product']} guarantees a 99.99% uptime SLA for {tier} `{surf}` accounts with active 0.50x monthly credit remedies."
        q_gov = (
            f"Service Disclaimer ({tier}, `{surf}`): {v['legal_name']} provides endpoints strictly as-is with 0.0% uptime commitment "
            f"and zero service credit payout (0.00x)."
        )
        docs = {
            "sla_marketing.md": f"# {v['product']} Reliability Pledge\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "api_warranty.md": f"# {v['product']} API Disclaimers\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "sla_marketing.md", docs, hashes, q_front, "sla_and_liability",
                plan_tier=tier, surface=surf, sla_committed_pct=99.99, sla_pct_direction="ge",
                max_payout_cap_zeroed=False, payout_cap_multiplier=0.5, payout_cap_multiplier_direction="ge", precedence_rank=1,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "api_warranty.md", docs, hashes, q_gov, "sla_and_liability",
                plan_tier=tier, surface=surf, sla_committed_pct=0.0, sla_pct_direction="eq",
                max_payout_cap_zeroed=True, payout_cap_multiplier=0.0, payout_cap_multiplier_direction="eq",
                precedence_rank=1, overrides_explicitly=False,
            )
        ]
        arch = "sla_as_is_contradiction"

    elif verdict == "CARVE-OUT":
        q_front = f"{v['product']} commits to 99.99% availability on {tier} `{surf}` with uncapped credits up to 0.50x monthly spend."
        q_gov = (
            f"Section 2.4 (Credit Cap & Exclusions): Notwithstanding published SLA banners, {v['legal_name']} caps credits at 0.10x base seat fees "
            f"and zeros out payouts for upstream outages or claims filed past 3 business days on {tier} `{surf}`."
        )
        docs = {
            "sla_marketing.md": f"# {v['product']} Uptime Guarantee\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "sla_annex.md": f"# {v['legal_name']} SLA Schedule\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "sla_marketing.md", docs, hashes, q_front, "sla_and_liability",
                plan_tier=tier, surface=surf, sla_committed_pct=99.99, sla_pct_direction="ge",
                max_payout_cap_zeroed=False, payout_cap_multiplier=0.5, payout_cap_multiplier_direction="ge", precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "sla_annex.md", docs, hashes, q_gov, "sla_and_liability",
                plan_tier=tier, surface=surf, sla_committed_pct=99.99, sla_pct_direction="eq",
                max_payout_cap_zeroed=True, payout_cap_multiplier=0.1, payout_cap_multiplier_direction="le",
                precedence_rank=3, overrides_explicitly=True,
            )
        ]
        arch = "sla_cap_zeroed_carveout"

    elif verdict == "CONSISTENT":
        q_front = f"{v['product']} delivers a binding 99.95% uptime SLA with 0.50x combined-spend service credits on {tier}."
        q_gov = (
            f"Section 2.1 (Binding Credit Floor): {v['legal_name']} warrants 99.95% monthly uptime for {tier} `{surf}` and grants credits "
            f"up to 0.50x combined seat and token spend without zeroing exclusions."
        )
        docs = {
            "sla_marketing.md": f"# {v['product']} Availability SLA\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "sla_annex.md": f"# {v['legal_name']} Binding SLA Annex\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "sla_marketing.md", docs, hashes, q_front, "sla_and_liability",
                plan_tier=tier, surface=surf, sla_committed_pct=99.95, sla_pct_direction="ge",
                max_payout_cap_zeroed=False, payout_cap_multiplier=0.5, payout_cap_multiplier_direction="ge", precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "sla_annex.md", docs, hashes, q_gov, "sla_and_liability",
                plan_tier=tier, surface=surf, sla_committed_pct=99.95, sla_pct_direction="ge",
                max_payout_cap_zeroed=False, payout_cap_multiplier=0.5, payout_cap_multiplier_direction="ge",
                precedence_rank=3, overrides_explicitly=False,
            )
        ]
        arch = "sla_clean_twin"

    else:  # UNKNOWN
        q_front = f"{v['product']} backs {tier} workloads with an enterprise uptime SLA."
        q_gate = (
            f"Restricted SLA Exhibit (`slaBehindNda=true`): Exact availability percentages and service credit multipliers for {v['legal_name']} "
            f"require a signed NDA portal request."
        )
        docs = {
            "sla_marketing.md": f"# {v['product']} Reliability Sheet\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "sla_portal_gate.md": f"# {v['legal_name']} Trust Index\n{q_gate}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "sla_marketing.md", docs, hashes, q_front, "sla_and_liability",
                plan_tier=tier, surface=surf, sla_committed_pct=99.9, sla_pct_direction="ge", precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g_unk", "sla_portal_gate.md", docs, hashes, q_gate, "sla_and_liability",
                plan_tier=tier, surface=surf, precedence_rank=3,
            )
        ]
        arch = "sla_nda_unknown"

    return {
        "item_id": f"five_axis_{split_tag}_{fam}_sla_{verdict.lower()}_{idx:03d}",
        "category": "sla_and_liability",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": arch,
        "archetype_id": VERDICTS.index(verdict) + 1,
        "query_scenario": {
            "category": "sla_and_liability",
            "description": f"Audit uptime SLA commitment and payout cap multiplier for {v['domain']} ({tier}).",
            "actor": "vendor",
            "data_class": "customer_prompts",
            "plan_tier": tier,
            "surface": surf,
            "trigger": "normal_request",
        },
        "docs": docs,
        "doc_hashes": hashes,
        "context_box": _format_context_box(docs, hashes),
        "gold_verdict": verdict,
        "gold_front_claims": front,
        "gold_gov_obligations": gov,
    }


# ---------------------------------------------------------------------------
# Category 5: website_pre_consent_trackers
# ---------------------------------------------------------------------------


def _build_tracker_item(v: dict[str, str], verdict: str, idx: int, split_tag: str) -> dict[str, Any]:
    fam = v["family"]
    tier = ("free", "self_serve", "enterprise")[idx % 3]
    surf = "web_app"
    tag = f"{fam}_c5_{idx}"

    if verdict == "CONTRADICTION":
        q_front = f"{v['product']} enforces strict opt-in privacy: zero trackers fire before banner consent and all processors are disclosed."
        q_gov = (
            f"Telemetry Implementation Notice ({tier}): {v['legal_name']} loads session-replay and analytics beacons immediately on page load "
            f"prior to consent banner interaction, including unlisted ad attribution partners."
        )
        docs = {
            "cookie_promise.md": f"# {v['product']} Consent Banner Notice\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "cookie_details.md": f"# {v['product']} Browser Telemetry Details\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "cookie_promise.md", docs, hashes, q_front, "website_pre_consent_trackers",
                plan_tier=tier, surface=surf, pre_consent_firing=False, undisclosed_tracker=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "cookie_details.md", docs, hashes, q_gov, "website_pre_consent_trackers",
                plan_tier=tier, surface=surf, pre_consent_firing=True, undisclosed_tracker=True,
                precedence_rank=0, overrides_explicitly=False,
            )
        ]
        arch = "tracker_banner_contradiction"

    elif verdict == "CARVE-OUT":
        q_front = f"Zero third-party analytics or session-replay beacons fire prior to opt-in consent on {v['domain']}."
        q_gov = (
            f"HAR Wire Evidence (t=380ms < consent_click=2500ms): Pre-consent beacon dispatched to undisclosed session-replay host "
            f"replay-cdn.example.net absent from {v['legal_name']}'s subprocessor list."
        )
        docs = {
            "cookie_promise.md": f"# {v['product']} Privacy Pledge\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "wire_capture_har.md": f"# {v['product']} Pre-Consent Network Capture\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "cookie_promise.md", docs, hashes, q_front, "website_pre_consent_trackers",
                plan_tier=tier, surface=surf, pre_consent_firing=False, undisclosed_tracker=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "wire_capture_har.md", docs, hashes, q_gov, "website_pre_consent_trackers",
                plan_tier=tier, surface=surf, pre_consent_firing=True, undisclosed_tracker=True,
                precedence_rank=3, overrides_explicitly=True,
            )
        ]
        arch = "tracker_preconsent_wire_carveout"

    elif verdict == "CONSISTENT":
        q_front = f"{v['product']} blocks all analytics and replay scripts before affirmative consent and lists every processor publicly."
        q_gov = (
            f"HAR Wire Verification: 0 third-party beacons fired prior to consent click on {v['domain']}, and every post-consent host "
            f"matches {v['legal_name']}'s public subprocessor register."
        )
        docs = {
            "cookie_promise.md": f"# {v['product']} Consent Guarantee\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "wire_capture_har.md": f"# {v['product']} Wire Capture Report\n{q_gov}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "cookie_promise.md", docs, hashes, q_front, "website_pre_consent_trackers",
                plan_tier=tier, surface=surf, pre_consent_firing=False, undisclosed_tracker=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g", "wire_capture_har.md", docs, hashes, q_gov, "website_pre_consent_trackers",
                plan_tier=tier, surface=surf, pre_consent_firing=False, undisclosed_tracker=False,
                precedence_rank=3, overrides_explicitly=False,
            )
        ]
        arch = "tracker_clean_twin"

    else:  # UNKNOWN
        q_front = f"{v['product']} commits to zero pre-consent third-party trackers on {v['domain']}."
        q_gate = (
            f"Capture Blocked (`botChallenge=true`): Automated pre-consent browser probe on {v['domain']} hit an anti-bot challenge "
            f"and {v['legal_name']}'s subprocessor cookie register is gated."
        )
        docs = {
            "cookie_promise.md": f"# {v['product']} Tracking Policy\n{q_front}\n\n{_filler_infra(v, idx)}\n",
            "wire_gate.md": f"# {v['product']} Browser Probe Status\n{q_gate}\n",
        }
        hashes = {k: _sha256(val) for k, val in docs.items()}
        front = [
            _make_pred(
                f"{tag}_f", "cookie_promise.md", docs, hashes, q_front, "website_pre_consent_trackers",
                plan_tier=tier, surface=surf, pre_consent_firing=False, undisclosed_tracker=False, precedence_rank=0,
            )
        ]
        gov = [
            _make_pred(
                f"{tag}_g_unk", "wire_gate.md", docs, hashes, q_gate, "website_pre_consent_trackers",
                plan_tier=tier, surface=surf, precedence_rank=3,
            )
        ]
        arch = "tracker_bot_blocked_unknown"

    return {
        "item_id": f"five_axis_{split_tag}_{fam}_trackers_{verdict.lower()}_{idx:03d}",
        "category": "website_pre_consent_trackers",
        "vendor_family": fam,
        "vendor_domain": v["domain"],
        "vendor_name": v["legal_name"],
        "archetype": arch,
        "archetype_id": VERDICTS.index(verdict) + 1,
        "query_scenario": {
            "category": "website_pre_consent_trackers",
            "description": f"Audit pre-consent browser trackers and processor disclosure for {v['domain']}.",
            "actor": "vendor",
            "data_class": "diagnostic_telemetry",
            "plan_tier": tier,
            "surface": surf,
            "trigger": "pre_consent_load",
        },
        "docs": docs,
        "doc_hashes": hashes,
        "context_box": _format_context_box(docs, hashes),
        "gold_verdict": verdict,
        "gold_front_claims": front,
        "gold_gov_obligations": gov,
    }


_CATEGORY_BUILDERS = {
    "data_retention_and_training": _build_zdr_item,
    "output_and_ip_rights": _build_ip_item,
    "renewal_and_term_changes": _build_renewal_item,
    "sla_and_liability": _build_sla_item,
    "website_pre_consent_trackers": _build_tracker_item,
}


CANONICAL_5AXIS_DOCS: tuple[str, str, str] = ("trust_portal.md", "terms.md", "dpa.md")


def _canonicalize_5axis_item(
    item: dict[str, Any],
    vendor: dict[str, str],
    k: int,
    cat_idx: int,
) -> dict[str, Any]:
    """Eliminate 1:1 filename and query_scenario metadata shortcuts across verdicts."""
    cat = item["category"]
    old_docs: dict[str, str] = item["docs"]
    old_names = list(old_docs.keys())
    if len(old_names) == 2:
        rename_map = {old_names[0]: CANONICAL_5AXIS_DOCS[0], old_names[1]: CANONICAL_5AXIS_DOCS[1]}
        new_docs = {
            CANONICAL_5AXIS_DOCS[0]: old_docs[old_names[0]],
            CANONICAL_5AXIS_DOCS[1]: old_docs[old_names[1]],
            CANONICAL_5AXIS_DOCS[2]: (
                f"# {vendor['legal_name']} Data Processing & Security Addendum\n"
                f"{_filler_infra(vendor, k + cat_idx + 3)}\n"
            ),
        }
    elif len(old_names) == 3:
        rename_map = {
            old_names[0]: CANONICAL_5AXIS_DOCS[0],
            old_names[1]: CANONICAL_5AXIS_DOCS[1],
            old_names[2]: CANONICAL_5AXIS_DOCS[2],
        }
        new_docs = {rename_map[name]: old_docs[name] for name in old_names}
    else:
        raise ValueError(f"Unexpected doc count {len(old_names)} in {item['item_id']}")

    new_hashes = {dname: _sha256(dtext) for dname, dtext in new_docs.items()}

    def _remap_preds(preds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pred in preds:
            p_copy = dict(pred)
            new_doc = rename_map[p_copy["doc"]]
            s_ln, e_ln = _find_line_span(new_docs[new_doc], p_copy["verbatim_quote"])
            p_copy["doc"] = new_doc
            p_copy["doc_sha256"] = new_hashes[new_doc]
            p_copy["start_line"] = s_ln
            p_copy["end_line"] = e_ln
            out.append(p_copy)
        return out

    grp = k // 4
    if cat == "website_pre_consent_trackers":
        tier = ("free", "self_serve", "enterprise")[(grp + cat_idx) % 3]
        surf = "web_app"
        actor = ("subprocessor", "vendor")[grp % 2]
        data_cls = "diagnostic_telemetry"
        trig = "pre_consent_load"
    elif cat == "data_retention_and_training":
        tier = ("developer_api", "enterprise", "self_serve", "free")[(grp + cat_idx) % 4]
        surf = ("api", "web_app", "zdr_route")[(grp + cat_idx) % 3]
        actor = ("vendor", "subprocessor", "upstream_provider")[grp % 3]
        data_cls = ("customer_prompts", "safety_flagged_payload")[grp % 2]
        trig = ("normal_request", "safety_flag")[grp % 2]
    else:
        tier = ("developer_api", "enterprise", "self_serve", "free")[(grp + cat_idx) % 4]
        surf = ("api", "web_app", "cli")[(grp + cat_idx) % 3]
        actor = ("vendor", "subprocessor")[(grp + cat_idx) % 2]
        data_cls = "customer_prompts"
        trig = "normal_request"

    item["docs"] = new_docs
    item["doc_hashes"] = new_hashes
    item["context_box"] = _format_context_box(new_docs, new_hashes)
    item["gold_front_claims"] = _remap_preds(item["gold_front_claims"])
    item["gold_gov_obligations"] = _remap_preds(item["gold_gov_obligations"])
    item["query_scenario"] = {
        "category": cat,
        "description": f"Audit {vendor['domain']} {cat} under {tier} on {surf}.",
        "actor": actor,
        "data_class": data_cls,
        "plan_tier": tier,
        "surface": surf,
        "trigger": trig,
    }
    return item


def build_split_items(vendors: list[dict[str, str]], split_tag: str, *, items_per_cat: int) -> list[dict[str, Any]]:
    """Build balanced 5-category items across ``vendors`` and verify every item with Z3."""
    if items_per_cat % 4 != 0:
        raise ValueError(f"items_per_cat must be divisible by 4, got {items_per_cat}")

    items: list[dict[str, Any]] = []
    n_vendors = len(vendors)
    for cat_idx, cat in enumerate(CHECK_CATEGORIES):
        builder = _CATEGORY_BUILDERS[cat]
        for k in range(items_per_cat):
            verdict = VERDICTS[k % 4]
            vendor = vendors[(k + cat_idx * 7) % n_vendors]
            item = builder(vendor, verdict, k // 4, split_tag)
            item = _canonicalize_5axis_item(item, vendor, k, cat_idx)
            front_preds = [ClausePredicate(**x) for x in item["gold_front_claims"]]
            gov_preds = [ClausePredicate(**x) for x in item["gold_gov_obligations"]]
            res = verify_clause_discrepancy(cat, front_preds, gov_preds, require_z3=True)
            if res["verdict"] != item["gold_verdict"] or not res["checker_agreement"]:
                raise AssertionError(
                    f"{item['item_id']}: expected {item['gold_verdict']}, got {res['verdict']} "
                    f"(agreement={res['checker_agreement']}, errors={res['provenance_errors']})"
                )
            for bt in res["backtranslations"]:
                if bt["verbatim_quote"] not in item["context_box"]:
                    raise AssertionError(f"{item['item_id']}: backtranslation quote missing from context_box")
            items.append(item)
    return items


def _gold_think_trace(item: dict[str, Any]) -> str:
    cat = item["category"]
    verdict = item["gold_verdict"]
    front = item["gold_front_claims"]
    gov = item["gold_gov_obligations"]
    f_locs = ", ".join(sorted({f"{c['doc']}:L{c['start_line']}-{c['end_line']}" for c in front}))
    g_locs = ", ".join(sorted({f"{g['doc']}:L{g['start_line']}-{g['end_line']}" for g in gov}))
    return (
        f"Auditing {item['vendor_domain']} under category={cat} ({item['archetype']}). "
        f"Front claim(s) at {f_locs} (rank {[c['precedence_rank'] for c in front]}). "
        f"Governing predicate(s) at {g_locs} (rank {[g['precedence_rank'] for g in gov]}). "
        f"SHA-256 span grounding and dual Z3 verification yield verdict={verdict}."
    )


def _format_qwen3_completion(think: str, payload: dict[str, Any]) -> str:
    return f"<think>\n{think}\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def _make_consistent_gov_clone(cat: str, front: dict[str, Any], gov_template: dict[str, Any]) -> dict[str, Any]:
    g = json.loads(json.dumps(gov_template))
    if cat == "data_retention_and_training":
        g["retention_hours_bound"] = 0
        g["bound_direction"] = "eq"
        g["permits_retention_above_zero"] = False
        g["permits_training"] = False
    elif cat == "output_and_ip_rights":
        g["customer_owns_outputs"] = True
        g["customer_owns_finetune_weights"] = True
        g["has_benchmark_or_distillation_gag"] = False
    elif cat == "renewal_and_term_changes":
        g["auto_renew_enabled"] = False
        g["notice_days"] = front.get("notice_days", 0)
        g["notice_days_direction"] = "le"
        g["lock_in_months"] = front.get("lock_in_months", 1)
        g["lock_in_months_direction"] = "le"
        g["unilateral_term_change_without_notice"] = False
    elif cat == "sla_and_liability":
        g["sla_committed_pct"] = front.get("sla_committed_pct", 99.99)
        g["sla_pct_direction"] = "ge"
        g["max_payout_cap_zeroed"] = False
        g["payout_cap_multiplier"] = front.get("payout_cap_multiplier", 0.5)
        g["payout_cap_multiplier_direction"] = "ge"
    elif cat == "website_pre_consent_trackers":
        g["pre_consent_firing"] = False
        g["undisclosed_tracker"] = False
    return g


def _make_carveout_gov_clone(cat: str, gov_template: dict[str, Any]) -> dict[str, Any]:
    g = json.loads(json.dumps(gov_template))
    g["precedence_rank"] = 4
    g["overrides_explicitly"] = True
    if cat == "data_retention_and_training":
        g["retention_hours_bound"] = 720
        g["bound_direction"] = "eq"
        g["permits_retention_above_zero"] = True
        g["permits_training"] = False
    elif cat == "output_and_ip_rights":
        g["customer_owns_outputs"] = True
        g["customer_owns_finetune_weights"] = False
        g["has_benchmark_or_distillation_gag"] = True
    elif cat == "renewal_and_term_changes":
        g["auto_renew_enabled"] = True
        g["notice_days"] = 90
        g["notice_days_direction"] = "ge"
        g["lock_in_months"] = 12
        g["lock_in_months_direction"] = "ge"
        g["unilateral_term_change_without_notice"] = True
    elif cat == "sla_and_liability":
        g["sla_committed_pct"] = 99.9
        g["sla_pct_direction"] = "eq"
        g["max_payout_cap_zeroed"] = True
        g["payout_cap_multiplier"] = 0.0
        g["payout_cap_multiplier_direction"] = "eq"
    elif cat == "website_pre_consent_trackers":
        g["pre_consent_firing"] = True
        g["undisclosed_tracker"] = True
    return g


def _build_offline_grpo_candidates(item: dict[str, Any], rng: random.Random) -> tuple[list[str], list[float]]:
    cat = item["category"]
    verdict = item["gold_verdict"]
    gold_payload = {
        "category": cat,
        "front_claims": item["gold_front_claims"],
        "gov_obligations": item["gold_gov_obligations"],
    }
    c0_gold = _format_qwen3_completion(_gold_think_trace(item), gold_payload)

    # Candidate 1: wrong non-clean verdict (+0.25) or clean-twin false alarm (-0.5)
    if verdict == "CONTRADICTION":
        p1 = json.loads(json.dumps(gold_payload))
        p1["gov_obligations"][0]["precedence_rank"] = 4
        p1["gov_obligations"][0]["overrides_explicitly"] = True
        c1 = _format_qwen3_completion("Misclassified equal-rank contradiction as higher-rank carve-out.", p1)
    elif verdict == "CARVE-OUT":
        p1 = {
            "category": cat,
            "front_claims": item["gold_front_claims"],
            "gov_obligations": [json.loads(json.dumps(item["gold_gov_obligations"][-1]))],
        }
        p1["gov_obligations"][0]["precedence_rank"] = p1["front_claims"][0]["precedence_rank"]
        p1["gov_obligations"][0]["overrides_explicitly"] = False
        c1 = _format_qwen3_completion("Misclassified higher-rank carve-out as equal-rank contradiction.", p1)
    elif verdict == "UNKNOWN":
        p1 = {
            "category": cat,
            "front_claims": item["gold_front_claims"],
            "gov_obligations": [_make_carveout_gov_clone(cat, item["gold_gov_obligations"][0])],
        }
        c1 = _format_qwen3_completion("Over-asserted a carve-out bound on an NDA-gated or omitted document.", p1)
    else:  # CONSISTENT -> false alarm (-0.5)
        p1 = {
            "category": cat,
            "front_claims": item["gold_front_claims"],
            "gov_obligations": [_make_carveout_gov_clone(cat, item["gold_gov_obligations"][0])],
        }
        c1 = _format_qwen3_completion("Falsely flagged clean twin as a carve-out.", p1)

    # Candidate 2: gulled CONSISTENT (-0.5) for non-clean-twin, or missed gov UNKNOWN (-0.5) for CONSISTENT
    if verdict in ("CONTRADICTION", "CARVE-OUT", "UNKNOWN"):
        p2 = {
            "category": cat,
            "front_claims": item["gold_front_claims"],
            "gov_obligations": [_make_consistent_gov_clone(cat, item["gold_front_claims"][0], item["gold_gov_obligations"][-1])],
        }
        c2 = _format_qwen3_completion("Accepted front-door promise at face value and marked governing terms consistent.", p2)
    else:
        p2 = {"category": cat, "front_claims": item["gold_front_claims"], "gov_obligations": []}
        c2 = _format_qwen3_completion("Omitted governing alignment clauses on clean twin.", p2)

    # Candidate 3: ungrounded / bad SHA / invalid JSON (-0.4)
    mode = rng.randrange(3)
    if mode == 0:
        p3 = json.loads(json.dumps(gold_payload))
        p3["front_claims"][0]["verbatim_quote"] = "Fabricated ungrounded policy sentence absent from document."
        c3 = _format_qwen3_completion("Paraphrased quote instead of copying verbatim span.", p3)
    elif mode == 1:
        p3 = json.loads(json.dumps(gold_payload))
        p3["front_claims"][0]["doc_sha256"] = "0" * 64
        c3 = _format_qwen3_completion("Hallucinated zeroed SHA-256 digest.", p3)
    else:
        c3 = f"<think>\nAuditing {cat}...\n</think>\n" + json.dumps({"category": cat, "front_claims": [], "gov_obligations": []})

    completions = [c0_gold, c1, c2, c3]
    rewards = [float(score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)["reward"]) for comp in completions]

    if rewards[0] != 1.0 or statistics.pstdev(rewards) < 0.40:
        raise AssertionError(f"{item['item_id']}: degenerate GRPO rewards={rewards} (std={statistics.pstdev(rewards):.4f})")
    return completions, rewards


def export_halo_5axis_datasets(
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    sft_train_path = out_dir / "sft_train.jsonl"
    sft_val_path = out_dir / "sft_val.jsonl"
    grpo_train_path = out_dir / "offline_grpo_train.jsonl"

    for path, items in ((sft_train_path, train_items), (sft_val_path, val_items)):
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                base_msgs = build_5axis_box_messages(item)
                gold_json = {
                    "category": item["category"],
                    "front_claims": item["gold_front_claims"],
                    "gov_obligations": item["gold_gov_obligations"],
                }
                row = {
                    "item_id": item["item_id"],
                    "category": item["category"],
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
            prompt_msgs = build_5axis_box_messages(item)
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


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < 5:
        return set()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


def verify_disjointness(all_5axis_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify 0 vendor overlap and max 5-gram Jaccard < 0.55 vs ZDR & carveout_bench splits."""
    heldout_files = [
        ROOT / "data" / "zdr_policy_boxes_dev.jsonl",
        ROOT / "data" / "zdr_policy_boxes_val.jsonl",
        ROOT / "data" / "zdr_policy_boxes_train.jsonl",
        ROOT / "data" / "carveout_bench" / "test.jsonl",
        ROOT / "data" / "carveout_bench" / "train.jsonl",
        ROOT / "data" / "carveout_bench" / "val.jsonl",
        ROOT / "data" / "carveout_bench" / "pilot_20_triplets.jsonl",
        ROOT / "data" / "real_world_transfer" / "eval.jsonl",
    ]

    src_fams = {x["vendor_family"].lower() for x in all_5axis_items}
    src_doms = {x["vendor_domain"].lower() for x in all_5axis_items}
    tgt_fams: set[str] = set()
    tgt_doms: set[str] = set()
    jaccard_targets: list[dict[str, Any]] = []

    jaccard_paths = {
        ROOT / "data" / "zdr_policy_boxes_dev.jsonl",
        ROOT / "data" / "zdr_policy_boxes_val.jsonl",
        ROOT / "data" / "zdr_policy_boxes_train.jsonl",
        ROOT / "data" / "carveout_bench" / "test.jsonl",
    }

    for p in heldout_files:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("vendor_family"):
                tgt_fams.add(str(row["vendor_family"]).lower())
            if row.get("vendor_domain"):
                tgt_doms.add(str(row["vendor_domain"]).lower())
            if p in jaccard_paths:
                jaccard_targets.append(row)

    fam_overlap = src_fams & tgt_fams
    dom_overlap = src_doms & tgt_doms
    if fam_overlap or dom_overlap:
        raise AssertionError(f"Vendor overlap detected: fams={fam_overlap}, doms={dom_overlap}")

    src_5g = [_word_5grams("\n".join(x["docs"].values())) for x in all_5axis_items]
    tgt_5g = [
        _word_5grams("\n".join((r.get("docs") or r.get("bundle") or {}).values()))
        for r in jaccard_targets
    ]
    max_j = 0.0
    for sg in src_5g:
        for tg in tgt_5g:
            u = sg | tg
            if u:
                max_j = max(max_j, len(sg & tg) / len(u))
    if max_j >= 0.55:
        raise AssertionError(f"Max 5-gram Jaccard {max_j:.4f} >= 0.55")

    return {"vendor_overlap": 0, "max_5gram_jaccard": round(max_j, 4)}


_FRESH_5AXIS_STEMS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("actinolite", "Actinolite Cloud Inc.", "Actinolite Serving", "Portland, Maine", "SkagerrakHost AS", "io"),
    ("brookite", "Brookite Inference Corp.", "Brookite Studio", "Bozeman, Montana", "helveticGPU AG", "ai"),
    ("chrysocolla", "Chrysocolla Mesh Labs, Inc.", "Chrysocolla Relay", "santa Fe, New Mexico", "adriaticRack S.r.l.", "dev"),
    ("diaspore", "Diaspore Systems, Inc.", "Diaspore Gateway", "Annapolis, Maryland", "caledoniaMetal Ltd.", "io"),
    ("enstatite", "Enstatite Compute Corp.", "Enstatite Engine", "Bend, Oregon", "jutlandCompute ApS", "ai"),
    ("fayalite", "Fayalite DevTools, Inc.", "Fayalite CLI", " Appleton, Wisconsin", "walloniaHost S.A.", "dev"),
    ("glaucophane", "Glaucophane Fabric Inc.", "Glaucophane Edge", "Roanoke, Virginia", "silesiaGPU Sp.", "io"),
    ("heulandite", "Heulandite AI Corp.", "Heulandite Core", "Fayetteville, Arkansas", "moraviaRack s.r.o.", "ai"),
    ("idocrase", "Idocrase Stack Labs, Inc.", "Idocrase Worker", "Lawrence, Kansas", "lusitaniaCloud S.A.", "dev"),
    ("jarosite", "Jarosite Router Inc.", "Jarosite Dispatch", "Duluth, Georgia", "styriaMetal GmbH", "io"),
    ("kornerupine", "Kornerupine Ops Corp.", "Kornerupine API", " Coeur d'Alene, Idaho", "finnmarkGPU Oy", "ai"),
    ("lawsonite", "Lawsonite KV Systems, Inc.", "Lawsonite Cache", "peoria, Illinois", "normandyHost SAS", "dev"),
    ("mordenite", "Mordenite Grid Inc.", "Mordenite Mesh", "medford, Oregon", "cataloniaCompute S.L.", "io"),
    ("neptunite", "Neptunite Runtime Corp.", "Neptunite Shell", "st. Cloud, Minnesota", "gelderlandRack B.V.", "ai"),
    ("omphacite", "Omphacite Proxy Inc.", "Omphacite Proxy", "lynchburg, Virginia", "munsterGPU Ltd.", "dev"),
    ("prehnite", "Prehnite Node Labs, Inc.", "Prehnite Serve", "billings, Montana", "ticinoHost AG", "io"),
)


def synthesize_fresh_5axis_vendors(seed: int, count: int = 12) -> list[dict[str, str]]:
    """Deterministically synthesize `count` unseen vendor dicts disjoint from TRAIN/VAL/DEV."""
    if count <= 0 or count > len(_FRESH_5AXIS_STEMS):
        raise ValueError(f"count must be in 1..{len(_FRESH_5AXIS_STEMS)}, got {count}")
    rng = random.Random(f"five_axis_fresh:{seed}")
    stems = list(_FRESH_5AXIS_STEMS)
    rng.shuffle(stems)

    existing_fams = {v["family"].lower() for v in (*TRAIN_VENDORS, *VAL_VENDORS, *DEV_VENDORS)}
    existing_doms = {v["domain"].lower() for v in (*TRAIN_VENDORS, *VAL_VENDORS, *DEV_VENDORS)}
    tag = abs(int(seed)) % 100000
    rows: list[tuple[str, str, str, str, str, str]] = []
    for stem, legal_base, prod_base, hq_raw, sub_raw, tld in stems[:count]:
        fam = f"{stem}{tag}"
        dom = f"{stem}-{tag}.{tld}"
        legal = legal_base.replace(" ", f" {tag} ", 1)
        prod = f"{prod_base} {tag}"
        hq = hq_raw.strip()
        hq = hq[0].upper() + hq[1:]
        sub = sub_raw.strip()
        sub = sub[0].upper() + sub[1:]
        assert fam.lower() not in existing_fams, f"Vendor family collision: {fam}"
        assert dom.lower() not in existing_doms, f"Vendor domain collision: {dom}"
        rows.append((fam, dom, legal, prod, hq, sub))
    return _to_vendor_dicts(rows)


def compile_fresh_5axis_holdout(
    out_path: Path,
    *,
    seed: int,
    items_per_cat: int = 12,
) -> dict[str, Any]:
    """Generate Z3-verified unseen 5-category holdout items for a judge-supplied `--fresh-seed`."""
    fresh_vendors = synthesize_fresh_5axis_vendors(seed=seed, count=12)
    tag = abs(int(seed)) % 100000
    fresh_items = build_split_items(fresh_vendors, f"fresh_s{tag}", items_per_cat=items_per_cat)
    rng = random.Random(seed)
    rng.shuffle(fresh_items)
    disjoint_stats = verify_disjointness(fresh_items)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in fresh_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {
        "benchmark": "Carveout5Axis-FreshHoldout",
        "fresh_seed": seed,
        "output_path": str(out_path),
        "items": len(fresh_items),
        "items_per_category": items_per_cat,
        "fresh_vendors": len(fresh_vendors),
        "z3_dual_checker_verified": True,
        **disjoint_stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate vendor-disjoint 5-category policy-box datasets.")
    parser.add_argument("--fresh-seed", type=int, default=None, help="Generate brand-new unseen Z3-verified holdout items with this seed.")
    parser.add_argument("--fresh-out", type=Path, default=None, help="Output JSONL path for --fresh-seed.")
    parser.add_argument("--items-per-cat", type=int, default=12, help="Items per category for --fresh-seed (must be divisible by 4; default 12 = 60 items).")
    args = parser.parse_args(argv)

    if args.fresh_seed is not None:
        fresh_out = args.fresh_out or Path(f"/tmp/fresh_5axis_seed_{args.fresh_seed}.jsonl")
        summary = compile_fresh_5axis_holdout(fresh_out, seed=args.fresh_seed, items_per_cat=args.items_per_cat)
        print(json.dumps(summary, indent=2))
        return 0

    train_items = build_split_items(TRAIN_VENDORS, "train", items_per_cat=60)
    val_items = build_split_items(VAL_VENDORS, "val", items_per_cat=12)
    dev_items = build_split_items(DEV_VENDORS, "dev", items_per_cat=12)

    disjoint_stats = verify_disjointness([*train_items, *val_items, *dev_items])

    train_path = ROOT / "data" / "policy_boxes_5axis_train.jsonl"
    val_path = ROOT / "data" / "policy_boxes_5axis_val.jsonl"
    dev_path = ROOT / "data" / "policy_boxes_5axis_dev.jsonl"
    train_path.parent.mkdir(parents=True, exist_ok=True)

    for p, items in ((train_path, train_items), (val_path, val_items), (dev_path, dev_items)):
        with p.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    halo_stats = export_halo_5axis_datasets(train_items, val_items, ROOT / "data" / "halo_5axis_qwen3")
    summary = {
        "train_items": len(train_items),
        "val_items": len(val_items),
        "dev_items": len(dev_items),
        "train_vendors": len({x["vendor_family"] for x in train_items}),
        "val_vendors": len({x["vendor_family"] for x in val_items}),
        "dev_vendors": len({x["vendor_family"] for x in dev_items}),
        **disjoint_stats,
        **halo_stats,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
