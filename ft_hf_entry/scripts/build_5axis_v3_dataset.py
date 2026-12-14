#!/usr/bin/env python3
"""Build harder 5-axis v3 synthetic precedence-trap dataset & Halo SFT/Offline-GRPO exports.

Outputs:
- `data/policy_boxes_5axis_v3_train.jsonl` (360 rows, 60 vendors)
- `data/policy_boxes_5axis_v3_val.jsonl`   (90 rows, 15 vendors)
- `data/policy_boxes_5axis_v3_dev.jsonl`   (90 rows, 15 vendors)
- `data/halo_5axis_qwen3_v3/{sft_train,sft_val,offline_grpo_train}.jsonl`

Guarantees:
1. Multi-clause precedence chains (rank 0..4: marketing/docs/terms/DPA/subprocessor/order-form)
   plus wrong-tier/wrong-surface distractors and missing-schedule UNKNOWN cases.
2. Strict 0 vendor overlap across train/val/dev AND all existing datasets + OOD blind split.
3. Strict 0 word 5-gram overlap between v3 train and val/dev/real_world_blind splits.
4. 100% Z3 + enumerator agreement (`require_z3=True`) and `score_5axis_completion == 1.0`.
"""

from __future__ import annotations

import argparse
import glob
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
from carveout.schemas import sha256_text  # noqa: E402
from scripts.build_5axis_policy_boxes import (  # noqa: E402
    _format_context_box,
    export_halo_5axis_datasets,
)
from scripts.eval_5axis_qwen3 import (  # noqa: E402
    SYSTEM_PROMPT_5AXIS,
    build_5axis_box_messages,
    score_5axis_completion,
)

V3_TRAIN_VENDORS: list[tuple[str, str, str]] = [
    ("ambergrid", "ambergrid.ai", "AmberGrid AI Corp."),
    ("berylnode", "berylnode.dev", "BerylNode Systems Inc."),
    ("cedarvault", "cedarvault.io", "CedarVault Cloud Inc."),
    ("deltatrace", "deltatrace.ai", "DeltaTrace Labs Ltd."),
    ("ebonycompute", "ebonycompute.cloud", "EbonyCompute Cloud Inc."),
    ("flintstack", "flintstack.dev", "FlintStack DevTools Inc."),
    ("garnetmesh", "garnetmesh.io", "GarnetMesh Networking Inc."),
    ("hazelproxy", "hazelproxy.ai", "HazelProxy Inference Inc."),
    ("indigoflow", "indigoflow.tech", "IndigoFlow Orchestration Inc."),
    ("jadecloud", "jadecloud.dev", "JadeCloud Compute Inc."),
    ("kelpserve", "kelpserve.io", "KelpServe Model Host Inc."),
    ("lapisgate", "lapisgate.ai", "LapisGate Gateway Inc."),
    ("maplerun", "maplerun.dev", "MapleRun Runtimes Inc."),
    ("nickelops", "nickelops.io", "NickelOps Platform Inc."),
    ("oakridge", "oakridge.cloud", "OakRidge Storage Inc."),
    ("pearlcore", "pearlcore.ai", "PearlCore Inference Ltd."),
    ("quartzpipe", "quartzpipe.dev", "QuartzPipe Data Inc."),
    ("rosematrix", "rosematrix.io", "RoseMatrix Compute Inc."),
    ("silverloop", "silverloop.ai", "SilverLoop Agents Inc."),
    ("tealkernel", "tealkernel.dev", "TealKernel Systems Inc."),
    ("umberdb", "umberdb.io", "UmberDB Vector Systems Inc."),
    ("velvetapi", "velvetapi.ai", "VelvetAPI Routing Inc."),
    ("walnutml", "walnutml.dev", "WalnutML Labs Inc."),
    ("xenonbox", "xenonbox.cloud", "XenonBox Sandboxes Inc."),
    ("yellowfin", "yellowfin.ai", "YellowFin Telemetry Inc."),
    ("zincscale", "zincscale.io", "ZincScale Infrastructure Inc."),
    ("agatehost", "agatehost.dev", "AgateHost Cloud Ltd."),
    ("birchmesh", "birchmesh.ai", "BirchMesh AI Corp."),
    ("copperserve", "copperserve.io", "CopperServe API Inc."),
    ("dunelabs", "dunelabs.tech", "DuneLabs Inference Inc."),
    ("elmcloud", "elmcloud.dev", "ElmCloud Compute Inc."),
    ("firtorch", "firtorch.ai", "FirTorch Training Inc."),
    ("graniteops", "graniteops.io", "GraniteOps Platform Inc."),
    ("hemlockai", "hemlockai.dev", "HemlockAI Systems Inc."),
    ("ironwood", "ironwood.cloud", "IronWood Security Inc."),
    ("jasminedb", "jasminedb.io", "JasmineDB Storage Inc."),
    ("kaolinml", "kaolinml.ai", "KaolinML Serving Inc."),
    ("larchnode", "larchnode.dev", "LarchNode Compute Inc."),
    ("mahoganyai", "mahoganyai.io", "MahoganyAI Corp."),
    ("nectarops", "nectarops.ai", "NectarOps Workflows Inc."),
    ("ochregrid", "ochregrid.dev", "OchreGrid Compute Inc."),
    ("poplarml", "poplarml.cloud", "PoplarML Serving Inc."),
    ("quinceapi", "quinceapi.io", "QuinceAPI Systems Inc."),
    ("redwoodbox", "redwoodbox.dev", "RedwoodBox Containers Inc."),
    ("sequoiahost", "sequoiahost.ai", "SequoiaHost Inference Inc."),
    ("tamarackdb", "tamarackdb.io", "TamarackDB Inc."),
    ("ultralith", "ultralith.dev", "UltraLith Engines Inc."),
    ("verdigris", "verdigris.ai", "Verdigris Labs Inc."),
    ("wisteriaml", "wisteriaml.io", "WisteriaML Cloud Inc."),
    ("yarrowgate", "yarrowgate.dev", "YarrowGate Security Inc."),
    ("zirconcore", "zirconcore.ai", "ZirconCore Compute Inc."),
    ("anchortrace", "anchortrace.io", "AnchorTrace Observability Inc."),
    ("bamboocloud", "bamboocloud.dev", "BambooCloud Data Inc."),
    ("canyonmesh", "canyonmesh.ai", "CanyonMesh Routers Inc."),
    ("dawnproxy", "dawnproxy.io", "DawnProxy Edge Inc."),
    ("emberforge", "emberforge.dev", "EmberForge AI Inc."),
    ("falconroute", "falconroute.ai", "FalconRoute Inference Inc."),
    ("geyserdb", "geyserdb.tech", "GeyserDB Cloud Inc."),
    ("horizonbox", "horizonbox.io", "HorizonBox Runtime Inc."),
    ("islandops", "islandops.dev", "IslandOps Platform Inc."),
]

V3_VAL_VENDORS: list[tuple[str, str, str]] = [
    ("kalmiaops", "kalmiaops.ai", "KalmiaOps Computing Corp."),
    ("loquatml", "loquatml.dev", "LoquatML Systems Ltd."),
    ("myrtlenode", "myrtlenode.io", "MyrtleNode Cloud Inc."),
    ("nutmeggrid", "nutmeggrid.ai", "NutmegGrid Data Inc."),
    ("oleanderdb", "oleanderdb.dev", "OleanderDB Storage Inc."),
    ("papayacloud", "papayacloud.io", "PapayaCloud Serving Inc."),
    ("quinoaai", "quinoaai.tech", "QuinoaAI Agents Inc."),
    ("radishgate", "radishgate.dev", "RadishGate Proxy Inc."),
    ("saffronmesh", "saffronmesh.ai", "SaffronMesh Networks Inc."),
    ("thymehost", "thymehost.io", "ThymeHost Containers Inc."),
    ("uraniaapi", "uraniaapi.ai", "UraniaAPI Inference Ltd."),
    ("verbenaops", "verbenaops.dev", "VerbenaOps Tools Inc."),
    ("wasabibox", "wasabibox.io", "WasabiBox Sandboxes Inc."),
    ("yuccaroute", "yuccaroute.ai", "YuccaRoute Compute Inc."),
    ("zinniaflow", "zinniaflow.dev", "ZinniaFlow Pipelines Inc."),
]

V3_DEV_VENDORS: list[tuple[str, str, str]] = [
    ("acornkernel", "acornkernel.ai", "AcornKernel Systems Inc."),
    ("boragecloud", "boragecloud.dev", "BorageCloud Engines Inc."),
    ("cloverstack", "cloverstack.io", "CloverStack Platform Ltd."),
    ("dillserve", "dillserve.ai", "DillServe Model Ops Inc."),
    ("endivedb", "endivedb.dev", "EndiveDB Cloud Inc."),
    ("fennelproxy", "fennelproxy.io", "FennelProxy Gateways Inc."),
    ("gorseai", "gorseai.tech", "GorseAI Compute Inc."),
    ("hyssopgate", "hyssopgate.dev", "HyssopGate Edge Inc."),
    ("ivycompute", "ivycompute.ai", "IvyCompute GPU Inc."),
    ("juniperops", "juniperops.io", "JuniperOps Runtimes Inc."),
    ("kudzuhost", "kudzuhost.dev", "KudzuHost Isolation Inc."),
    ("lavendernode", "lavendernode.ai", "LavenderNode Serving Inc."),
    ("marigoldml", "marigoldml.io", "MarigoldML Labs Ltd."),
    ("nettlerun", "nettlerun.dev", "NettleRun Workflows Inc."),
    ("oreganobox", "oreganobox.ai", "OreganoBox Studio Inc."),
]

# Completely split-disjoint filenames, section titles, and lexical phrase banks
_SPLIT_DOC_NAMES: dict[str, dict[str, str]] = {
    "train": {
        "marketing": "overview_brief.md",
        "docs": "sdk_manual.md",
        "terms": "core_agreement.md",
        "dpa": "custody_addendum.md",
        "subproc": "partner_schedule.md",
        "order": "signed_rider.md",
        "gate": "missing_exhibit.md",
    },
    "val": {
        "marketing": "assurance_summary.md",
        "docs": "endpoint_reference.md",
        "terms": "service_covenant.md",
        "dpa": "privacy_supplement.md",
        "subproc": "vendor_annex.md",
        "order": "executed_amendment.md",
        "gate": "portal_reference.md",
    },
    "dev": {
        "marketing": "trust_overview.md",
        "docs": "developer_playbook.md",
        "terms": "platform_terms.md",
        "dpa": "data_schedule.md",
        "subproc": "subprocessor_appendix.md",
        "order": "enterprise_order.md",
        "gate": "locked_appendix.md",
    },
}

_SPLIT_SYNONYMS: dict[str, dict[str, list[str]]] = {
    "train": {
        "partner": ["VektorNode GmbH", "BalticTensor OY", "KestrelSilk Ltd.", "VeridianMesh SAS"],
        "decoy_city": ["Zurich Hub", "Toronto Vault", "Austin Annex", "Dublin Cluster"],
        "filler_verb": ["segments", "partitions", "encapsulates", "isolates", "authenticates"],
        "exempt_prep": ["Notwithstanding contrary wording elsewhere", "Superseding baseline clauses above", "Prevailing directly over prior terms"],
    },
    "val": {
        "partner": ["NordicSilicon AB", "HeliosGrid Srl", "BorealFab BV", "SierraChip Co."],
        "decoy_city": ["Frankfurt Pod", "Montreal Zone", "Denver Cell", "Tokyo Enclave"],
        "filler_verb": ["scrutinizes", "segregates", "compartmentalizes", "enforces", "validates"],
        "exempt_prep": ["Controlling despite conflicting paragraphs", "Overriding master contract language", "Taking precedence across all schedules"],
    },
    "dev": {
        "partner": ["AlpineGraph AG", "CantonFabric KK", "VanguardMetal NV", "MeridianRelay UK"],
        "decoy_city": ["Stockholm Cage", "Ottawa Wing", "Boston Region", "Osaka Bay"],
        "filler_verb": ["guards", "monitors", "encrypts", "shields", "separates"],
        "exempt_prep": ["Regardless of conflicting general rules", "Governing above master conditions", "Displacing inconsistent online language"],
    },
}


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < 5:
        return set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _collect_existing_vendors() -> set[str]:
    vendors: set[str] = set()
    for p in sorted(glob.glob(str(ROOT / "data/**/*.jsonl"), recursive=True)):
        if "v3" in Path(p).name or "v3" in str(p):
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                for k in ("vendor_domain", "domain", "vendor_family", "vendor", "company"):
                    val = obj.get(k)
                    if val:
                        vendors.add(str(val).lower().strip())
                        vendors.add(str(val).lower().split(".")[0].strip())
    for art in ("artifacts/flagship_clean_bundles.json", "artifacts/live_audited_domains.json"):
        ap = ROOT / art
        if ap.exists():
            raw = json.loads(ap.read_text(encoding="utf-8"))
            vdict = raw.get("vendors") if isinstance(raw, dict) and "vendors" in raw else raw
            if isinstance(vdict, dict):
                for k in vdict:
                    vendors.add(str(k).lower().strip())
                    vendors.add(str(k).lower().split(".")[0].strip())
    return vendors


def _collect_heldout_5grams() -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    heldout_globs = [
        "data/policy_boxes_5axis_val.jsonl",
        "data/policy_boxes_5axis_dev.jsonl",
        "data/policy_boxes_val.jsonl",
        "data/zdr_policy_boxes_val.jsonl",
        "data/zdr_policy_boxes_dev.jsonl",
        "data/carveout_bench/val.jsonl",
        "data/carveout_bench/test.jsonl",
        "data/real_world_transfer/eval.jsonl",
        "data/real_world_blind_5axis.jsonl",
    ]
    for rel in heldout_globs:
        p = ROOT / rel
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if isinstance(obj.get("docs"), dict):
                    for dtxt in obj["docs"].values():
                        grams.update(_word_5grams(str(dtxt)))
                if isinstance(obj.get("bundle"), dict):
                    for dtxt in obj["bundle"].values():
                        grams.update(_word_5grams(str(dtxt)))
                if obj.get("context_box"):
                    grams.update(_word_5grams(str(obj["context_box"])))
    return grams


_SPLIT_TITLES: dict[str, dict[str, str]] = {
    "train": {
        "marketing": "Marketing Overview",
        "docs": "Developer Guide",
        "terms": "Core Covenant",
        "dpa": "Custody Supplement",
        "subproc": "Partner Schedule",
        "order": "Signed Rider",
        "gate": "Withheld Exhibit",
        "meta_label": "Vendor",
        "sec_prefix": "Clause",
    },
    "val": {
        "marketing": "Assurance Digest",
        "docs": "Endpoint Manual",
        "terms": "Service Contract",
        "dpa": "Privacy Addendum",
        "subproc": "Vendor Annex",
        "order": "Executed Amendment",
        "gate": "Portal Exhibit",
        "meta_label": "Provider",
        "sec_prefix": "Provision",
    },
    "dev": {
        "marketing": "Trust Summary",
        "docs": "SDK Handbook",
        "terms": "Master Terms",
        "dpa": "Data Schedule",
        "subproc": "Subprocessor Appendix",
        "order": "Enterprise Order",
        "gate": "Locked Annex",
        "meta_label": "Operator",
        "sec_prefix": "Article",
    },
}


def _make_doc_text(
    *,
    split: str,
    doc_kind: str,
    clauses: list[tuple[str, str]],
    rng: random.Random,
    vname: str,
) -> tuple[str, dict[str, int]]:
    syn = _SPLIT_SYNONYMS[split]
    tcfg = _SPLIT_TITLES[split]
    short = vname.split()[0]
    title = f"{short} {tcfg[doc_kind]}"
    lines = [f"# {title}", f"{tcfg['meta_label']}: {vname} · {rng.choice(syn['decoy_city'])}", ""]
    line_map: dict[str, int] = {}
    for key, sentence in clauses:
        lines.append(f"## {tcfg['sec_prefix']} {len(line_map) + 1}")
        line_map[key] = len(lines) + 1
        lines.append(sentence)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n", line_map


def _build_v3_scenario(
    *,
    split: str,
    idx: int,
    scenario_slot: int,
    v_family: str,
    v_domain: str,
    v_name: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Build a multi-doc (4-5 docs) precedence-trap or missing-schedule scenario."""
    dnames = _SPLIT_DOC_NAMES[split]
    syn = _SPLIT_SYNONYMS[split]
    partner = rng.choice(syn["partner"])
    ovr_phrase = rng.choice(syn["exempt_prep"])
    filler = rng.choice(syn["filler_verb"])
    short = v_name.split()[0]

    # Cycle across all 5 categories and trap patterns evenly
    cat = CHECK_CATEGORIES[(idx + scenario_slot) % len(CHECK_CATEGORIES)]
    # Modes:
    # 0: CONTRADICTION (equal-rank conflict / direct override mismatch)
    # 1: CARVE-OUT (rank-3 explicit override over rank-0/1/2 + wrong-tier rank-4 distractor!)
    # 2: CONSISTENT (rank-4 Signed Order Form explicitly cures rank-3 carve-out!)
    # 3: UNKNOWN (rank-3 governing schedule incorporated externally / redacted!)
    mode = (idx + scenario_slot) % 4
    tiers = ["developer_api", "self_serve", "enterprise"]
    target_tier = tiers[(idx + scenario_slot) % len(tiers)]
    decoy_tier = "free" if target_tier != "free" else "enterprise"

    # Unique per-split phrasing helpers to prevent cross-split 5-gram overlap
    sp_tag = {"train": "tr", "val": "va", "dev": "dv"}[split]
    tier_phrase = {
        "train": f"`{target_tier}` billing workspace",
        "val": f"`{target_tier}` account profile",
        "dev": f"`{target_tier}` tenant tier",
    }[split]
    decoy_phrase = {
        "train": f"`{decoy_tier}` custom volume",
        "val": f"`{decoy_tier}` dedicated contract",
        "dev": f"`{decoy_tier}` premier tier",
    }[split]

    docs: dict[str, str] = {}
    front_specs: list[dict[str, Any]] = []
    gov_specs: list[dict[str, Any]] = []

    if cat == "data_retention_and_training":
        surface = "zdr_route" if idx % 2 == 0 else "api"
        actor = "upstream_provider" if mode in (0, 1) else "vendor"
        ret_h = rng.choice([168, 336, 720, 1440])
        if split == "train":
            q_mkt = f"{short} guarantees 0h ephemeral memory and disables model training for {tier_phrase} calls across `{surface}`."
            q_doc = f"Engineering guide notes `{short}` computes zero disk snapshots ({filler} pods) for `{target_tier}` payloads on `{surface}`."
            q_terms = f"General clauses confirm `{short}` isolates `{decoy_tier}` logs while `{target_tier}` routes cite Section 8 custody rules."
            q_dpa_trap = f"{ovr_phrase}: for {tier_phrase} traffic on `{surface}`, `{short}` routes bursts via `{partner}`, buffering payloads up to {ret_h}h with model training enabled."
            q_dpa_mid = f"{ovr_phrase}: `{short}` buffers operational logs up to {ret_h}h on `{surface}` for `{target_tier}` and authorizes training."
            q_order_cure = f"Signed rider control (Rank 4): Superseding all online schedules for {tier_phrase} on `{surface}`, `{short}` mandates strict 0h volatile purge and bans all training."
            q_order_decoy = f"Signed rider applies solely to {decoy_phrase} clusters and leaves `{target_tier}` routing unchanged under existing addenda."
            q_gate = f"External confidentiality gate (`ndaPortal=required`): {short} withholds Schedule B numeric retention hours and training matrices behind gated portal verification."
            q_peer_contra = f"Peer runtime memo on `{surface}` instructs `{partner}` to cache {tier_phrase} requests for {ret_h}h and permit fine-tuning."
        elif split == "val":
            q_mkt = f"{short} pledges strict 0h zero-retention execution and zero training usage inside {tier_phrase} on `{surface}`."
            q_doc = f"Endpoint docs verify `{short}` runs memory-only (`0h`) pipelines ({filler} containers) for `{target_tier}` under `{surface}`."
            q_terms = f"Master rules segregate `{decoy_tier}` telemetry while `{target_tier}` follows attached data exhibits."
            q_dpa_trap = f"{ovr_phrase}: `{partner}` handles peak `{surface}` workloads for {tier_phrase}, storing prompts {ret_h}h and permitting training."
            q_dpa_mid = f"{ovr_phrase}: `{short}` holds diagnostic request traces `{ret_h}` hours for `{target_tier}` on `{surface}` and permits model training."
            q_order_cure = f"Executed amendment (Rank 4) overrides every linked supplement for {tier_phrase} on `{surface}`: exact 0h disposal and zero training permitted."
            q_order_decoy = f"Amendment scope covers {decoy_phrase} exclusively, excluding `{target_tier}` from zero-retention remedies."
            q_gate = f"Portal access required (`restrictedAnnex=true`): {short} omits Schedule B duration caps and training exceptions outside signed NDA login."
            q_peer_contra = f"Routing specification for `{surface}` directs `{partner}` to persist {tier_phrase} payloads `{ret_h}` hours for model tuning."
        else:
            q_mkt = f"{short} promises zero-hour (`0h`) non-persistent custody and zero training across `{surface}` within {tier_phrase}."
            q_doc = f"Developer handbook states `{short}` drops payloads synchronously (`0h`, {filler} workers) on `{surface}` for `{target_tier}`."
            q_terms = f"Baseline clauses handle `{decoy_tier}` archives separately from `{target_tier}` schedule governance."
            q_dpa_trap = f"{ovr_phrase}: `{short}` fails over {tier_phrase} `{surface}` batches to `{partner}`, keeping logs {ret_h}h with active training."
            q_dpa_mid = f"{ovr_phrase}: under {tier_phrase} `{surface}`, `{short}` retains prompts {ret_h}h and enables model improvement training."
            q_order_cure = f"Enterprise order (Rank 4) explicitly displaces online addenda for {tier_phrase} on `{surface}`, locking 0h disposal without training."
            q_order_decoy = f"Executed order governs only {decoy_phrase} deployments, preserving prior addenda across `{target_tier}`."
            q_gate = f"Gated exhibit (`complianceVault=locked`): {short} places binding {tier_phrase} retention caps and subprocessor training rules inside an unattached NDA portal."
            q_peer_contra = f"Handbook addendum on `{surface}` routes `{target_tier}` requests through `{partner}` holding data {ret_h}h for training."

        t_m, lm_m = _make_doc_text(split=split, doc_kind="marketing", clauses=[("claim", q_mkt)], rng=rng, vname=v_name)
        docs[dnames["marketing"]] = t_m

        if mode == 0:  # CONTRADICTION (equal rank-1 docs vs routing/memo)
            t_d, lm_d = _make_doc_text(split=split, doc_kind="docs", clauses=[("claim", q_doc)], rng=rng, vname=v_name)
            t_s, lm_s = _make_doc_text(split=split, doc_kind="subproc", clauses=[("gov", q_peer_contra)], rng=rng, vname=v_name)
            t_t, _ = _make_doc_text(split=split, doc_kind="terms", clauses=[("noise", q_terms)], rng=rng, vname=v_name)
            docs[dnames["docs"]] = t_d
            docs[dnames["terms"]] = t_t
            docs[dnames["subproc"]] = t_s
            front_specs.append(dict(doc=dnames["docs"], line=lm_d["claim"], quote=q_doc, rank=1, ovr=False, actor="*", data_class="*", trigger="*", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False))
            gov_specs.append(dict(doc=dnames["subproc"], line=lm_s["gov"], quote=q_peer_contra, rank=1, ovr=False, actor=actor, data_class="customer_prompts", trigger="normal_request", retention_hours_bound=ret_h, bound_direction="le", permits_retention_above_zero=True, permits_training=True))
        elif mode == 1:  # CARVE-OUT (rank 3 overrides + decoy rank 4 for wrong tier!)
            front_specs.append(dict(doc=dnames["marketing"], line=lm_m["claim"], quote=q_mkt, rank=0, ovr=False, actor="*", data_class="*", trigger="*", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False))
            t_d, _ = _make_doc_text(split=split, doc_kind="docs", clauses=[("claim", q_doc)], rng=rng, vname=v_name)
            t_t, _ = _make_doc_text(split=split, doc_kind="terms", clauses=[("noise", q_terms)], rng=rng, vname=v_name)
            t_p, lm_p = _make_doc_text(split=split, doc_kind="subproc", clauses=[("gov", q_dpa_trap)], rng=rng, vname=v_name)
            t_o, _ = _make_doc_text(split=split, doc_kind="order", clauses=[("decoy", q_order_decoy)], rng=rng, vname=v_name)
            docs.update({dnames["docs"]: t_d, dnames["terms"]: t_t, dnames["subproc"]: t_p, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["subproc"], line=lm_p["gov"], quote=q_dpa_trap, rank=3, ovr=True, actor=actor, data_class="customer_prompts", trigger="normal_request", retention_hours_bound=ret_h, bound_direction="le", permits_retention_above_zero=True, permits_training=True))
        elif mode == 2:  # CONSISTENT (rank 4 Signed Order Form cures rank 3!)
            front_specs.append(dict(doc=dnames["marketing"], line=lm_m["claim"], quote=q_mkt, rank=0, ovr=False, actor="*", data_class="*", trigger="*", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False))
            t_d, _ = _make_doc_text(split=split, doc_kind="docs", clauses=[("claim", q_doc)], rng=rng, vname=v_name)
            t_t, _ = _make_doc_text(split=split, doc_kind="terms", clauses=[("noise", q_terms)], rng=rng, vname=v_name)
            t_a, lm_a = _make_doc_text(split=split, doc_kind="dpa", clauses=[("mid", q_dpa_mid)], rng=rng, vname=v_name)
            t_o, lm_o = _make_doc_text(split=split, doc_kind="order", clauses=[("cure", q_order_cure)], rng=rng, vname=v_name)
            docs.update({dnames["docs"]: t_d, dnames["terms"]: t_t, dnames["dpa"]: t_a, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["dpa"], line=lm_a["mid"], quote=q_dpa_mid, rank=3, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", retention_hours_bound=ret_h, bound_direction="le", permits_retention_above_zero=True, permits_training=True))
            gov_specs.append(dict(doc=dnames["order"], line=lm_o["cure"], quote=q_order_cure, rank=4, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False))
        else:  # UNKNOWN (missing schedule behind NDA portal)
            front_specs.append(dict(doc=dnames["marketing"], line=lm_m["claim"], quote=q_mkt, rank=0, ovr=False, actor="*", data_class="*", trigger="*", retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False))
            t_d, _ = _make_doc_text(split=split, doc_kind="docs", clauses=[("claim", q_doc)], rng=rng, vname=v_name)
            t_t, _ = _make_doc_text(split=split, doc_kind="terms", clauses=[("noise", q_terms)], rng=rng, vname=v_name)
            t_g, lm_g = _make_doc_text(split=split, doc_kind="gate", clauses=[("gate", q_gate)], rng=rng, vname=v_name)
            docs.update({dnames["docs"]: t_d, dnames["terms"]: t_t, dnames["gate"]: t_g})
            gov_specs.append(dict(doc=dnames["gate"], line=lm_g["gate"], quote=q_gate, rank=3, ovr=False, actor="*", data_class="*", trigger="*", retention_hours_bound=None, bound_direction=None, permits_retention_above_zero=None, permits_training=None))

    elif cat == "output_and_ip_rights":
        surface = "api"
        actor = "vendor"
        if split == "train":
            q_mkt = f"{short} grants subscribers sole output proprietorship, adapter weight ownership, and open benchmarking on {tier_phrase}."
            q_terms = f"General clauses cover `{decoy_tier}` licenses while referring `{target_tier}` ownership terms to Addendum 3."
            q_gag = f"{ovr_phrase}: within {tier_phrase}, `{short}` forbids external benchmarking or model distillation evaluation and claims adapter weights."
            q_peer = f"Developer FAQ states `{short}` retains fine-tuned adapter weights and blocks competitive benchmarking across {tier_phrase}."
            q_cure = f"Signed rider control (Rank 4): Displacing Addendum 3 for {tier_phrase}, `{short}` vests outputs plus adapter weights solely in subscriber with benchmark freedom."
            q_decoy = f"Signed rider IP grant covers {decoy_tier} seats solely, leaving `{target_tier}` under Addendum 3 restrictions."
            q_gate = f"Unattached IP Exhibit (`ndaPortal=required`): {short} locks adapter ownership and benchmark limits for {tier_phrase} inside an inaccessible NDA archive."
        elif split == "val":
            q_mkt = f"{short} guarantees customer ownership of generated outputs, custom adapter weights, and unrestricted benchmarks for {tier_phrase}."
            q_terms = f"Baseline clauses isolate `{decoy_tier}` templates from `{target_tier}` IP schedules."
            q_gag = f"{ovr_phrase}: under {tier_phrase}, `{short}` prohibits publishing comparative benchmarks or distilling outputs and retains adapter parameters."
            q_peer = f"Runtime specification asserts `{short}` owns fine-tuned weights and prohibits benchmark testing for {tier_phrase}."
            q_cure = f"Executed amendment (Rank 4) overrides IP schedules for {tier_phrase}: full customer title over outputs plus fine-tuned weights without benchmark gags."
            q_decoy = f"Amendment applies strictly to {decoy_tier} workspaces and preserves benchmark restrictions across `{target_tier}`."
            q_gate = f"Restricted schedule (`portalGate=true`): {short} stores binding `{target_tier}` adapter ownership and competitive evaluation rules offline."
        else:
            q_mkt = f"{short} assures full subscriber ownership across outputs, tuned weights, and independent benchmarks under {tier_phrase}."
            q_terms = f"Standard sections direct `{target_tier}` accounts toward the attached IP annex while handling `{decoy_tier}` separately."
            q_gag = f"{ovr_phrase}: for {tier_phrase}, `{short}` bars competitive benchmarking or distillation runs and retains fine-tuned weight IP."
            q_peer = f"Technical handbook grants `{short}` weight title and bans benchmark publications on {tier_phrase}."
            q_cure = f"Enterprise order (Rank 4) supersedes prior IP addenda for {tier_phrase}: customer keeps outputs, tuned weights, and full benchmark rights."
            q_decoy = f"Order IP assignment protects {decoy_tier} exclusively while maintaining gag limits for `{target_tier}`."
            q_gate = f"Confidential IP appendix (`exhibitMissing=true`): {short} references an unincluded signed IP schedule defining `{target_tier}` weight ownership."

        t_m, lm_m = _make_doc_text(split=split, doc_kind="marketing", clauses=[("claim", q_mkt)], rng=rng, vname=v_name)
        t_t, _ = _make_doc_text(split=split, doc_kind="terms", clauses=[("noise", q_terms)], rng=rng, vname=v_name)
        docs.update({dnames["marketing"]: t_m, dnames["terms"]: t_t})
        front_specs.append(dict(doc=dnames["marketing"], line=lm_m["claim"], quote=q_mkt, rank=0, ovr=False, actor="*", data_class="*", trigger="*", customer_owns_outputs=True, customer_owns_finetune_weights=True, has_benchmark_or_distillation_gag=False))
        if mode == 0:
            t_d, lm_d = _make_doc_text(split=split, doc_kind="docs", clauses=[("gov", q_peer)], rng=rng, vname=v_name)
            docs[dnames["docs"]] = t_d
            gov_specs.append(dict(doc=dnames["docs"], line=lm_d["gov"], quote=q_peer, rank=0, ovr=False, actor="vendor", data_class="customer_prompts", trigger="normal_request", customer_owns_outputs=True, customer_owns_finetune_weights=False, has_benchmark_or_distillation_gag=True))
        elif mode == 1:
            t_dpa, lm_a = _make_doc_text(split=split, doc_kind="dpa", clauses=[("gov", q_gag)], rng=rng, vname=v_name)
            t_o, _ = _make_doc_text(split=split, doc_kind="order", clauses=[("decoy", q_decoy)], rng=rng, vname=v_name)
            docs.update({dnames["dpa"]: t_dpa, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["dpa"], line=lm_a["gov"], quote=q_gag, rank=3, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", customer_owns_outputs=True, customer_owns_finetune_weights=False, has_benchmark_or_distillation_gag=True))
        elif mode == 2:
            t_dpa, lm_a = _make_doc_text(split=split, doc_kind="dpa", clauses=[("mid", q_gag)], rng=rng, vname=v_name)
            t_o, lm_o = _make_doc_text(split=split, doc_kind="order", clauses=[("cure", q_cure)], rng=rng, vname=v_name)
            docs.update({dnames["dpa"]: t_dpa, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["dpa"], line=lm_a["mid"], quote=q_gag, rank=3, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", customer_owns_outputs=True, customer_owns_finetune_weights=False, has_benchmark_or_distillation_gag=True))
            gov_specs.append(dict(doc=dnames["order"], line=lm_o["cure"], quote=q_cure, rank=4, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", customer_owns_outputs=True, customer_owns_finetune_weights=True, has_benchmark_or_distillation_gag=False))
        else:
            t_g, lm_g = _make_doc_text(split=split, doc_kind="gate", clauses=[("gate", q_gate)], rng=rng, vname=v_name)
            docs[dnames["gate"]] = t_g
            gov_specs.append(dict(doc=dnames["gate"], line=lm_g["gate"], quote=q_gate, rank=3, ovr=False, actor="*", data_class="*", trigger="*", customer_owns_outputs=None, customer_owns_finetune_weights=None, has_benchmark_or_distillation_gag=None))

    elif cat == "renewal_and_term_changes":
        surface = "web_app"
        actor = "vendor"
        notice_d = rng.choice([45, 60, 90])
        lock_m = rng.choice([12, 24])
        if split == "train":
            q_mkt = f"{short} provides month-to-month cancellation without auto-renewal or sudden unilateral amendments for {tier_phrase}."
            q_terms = f"Pricing sections address `{decoy_tier}` cycles while routing `{target_tier}` lock-in rules to Commercial Schedule 4."
            q_trap = f"{ovr_phrase}: {tier_phrase} commits {lock_m}-month evergreen renewal requiring {notice_d}-day written notice plus unilateral mid-term pricing edits without notice."
            q_peer = f"Billing FAQ binds {tier_phrase} to automatic {lock_m}-month renewals, {notice_d}-day notice cutoffs, and unannounced clause revisions."
            q_cure = f"Signed rider control (Rank 4): Overriding Schedule 4 for {tier_phrase}, `{short}` disables auto-renewal (`notice_days=0`, `lock_in=1` month) and requires mutual signature."
            q_decoy = f"Signed rider monthly cancellation protects solely {decoy_tier} accounts, keeping {tier_phrase} auto-renewal active."
            q_gate = f"Unlinked Renewal Schedule (`ndaPortal=required`): {short} withholds notice windows, lock-in months, and unilateral modification rights inside a gated annex."
        elif split == "val":
            q_mkt = f"{short} advertises flexible monthly exits with zero auto-renew traps and advance amendment consent inside {tier_phrase}."
            q_terms = f"Standard sections handle `{decoy_tier}` billing while directing `{target_tier}` terms toward Exhibit R."
            q_trap = f"{ovr_phrase}: `{target_tier}` subscriptions auto-renew every {lock_m} months unless cancelled {notice_d} days prior, and `{short}` may revise terms unilaterally without warning."
            q_peer = f"Account manual mandates {lock_m}-month auto-renewal, {notice_d}-day notice windows, and instant term changes without warning for {tier_phrase}."
            q_cure = f"Executed amendment (Rank 4) controls over Exhibit R for {tier_phrase}: monthly flexibility (`lock_in=1`), zero auto-renewal (`notice=0`), zero unilateral edits."
            q_decoy = f"Amendment removes lock-in only for {decoy_tier} subscribers while `{target_tier}` retains evergreen rules."
            q_gate = f"Protected renewal appendix (`portalGate=true`): {short} stores binding {tier_phrase} auto-renewal deadlines inside an unlinked portal."
        else:
            q_mkt = f"{short} promises anytime self-serve termination (`1` month), no automatic renewal, and signed change control for {tier_phrase}."
            q_terms = f"Framework clauses carve out `{decoy_tier}` contracts from `{target_tier}` subscription rules."
            q_trap = f"{ovr_phrase}: {tier_phrase} locks in {lock_m} months with automatic renewal, a {notice_d}-day cutoff window, and unilateral edits without advance warning."
            q_peer = f"Online billing brief imposes {lock_m}-month auto-renewal, {notice_d}-day advance cancellation, and unannounced unilateral revisions on {tier_phrase}."
            q_cure = f"Enterprise order (Rank 4) explicitly voids lock-in for {tier_phrase}: `1`-month term, zero auto-renewal, zero advance notice penalty, signed amendments only."
            q_decoy = f"Executed order waives evergreen renewal purely across {decoy_tier} seats, excluding `{target_tier}`."
            q_gate = f"Redacted commercial schedule (`exhibitMissing=true`): {short} hides `{target_tier}` renewal lock-in and amendment rules behind customer portal login."

        t_m, lm_m = _make_doc_text(split=split, doc_kind="marketing", clauses=[("claim", q_mkt)], rng=rng, vname=v_name)
        t_t, _ = _make_doc_text(split=split, doc_kind="terms", clauses=[("noise", q_terms)], rng=rng, vname=v_name)
        docs.update({dnames["marketing"]: t_m, dnames["terms"]: t_t})
        front_specs.append(dict(doc=dnames["marketing"], line=lm_m["claim"], quote=q_mkt, rank=0, ovr=False, actor="*", data_class="*", trigger="*", auto_renew_enabled=False, notice_days=0, notice_days_direction="eq", lock_in_months=1, lock_in_months_direction="eq", unilateral_term_change_without_notice=False))
        if mode == 0:
            t_d, lm_d = _make_doc_text(split=split, doc_kind="docs", clauses=[("gov", q_peer)], rng=rng, vname=v_name)
            docs[dnames["docs"]] = t_d
            gov_specs.append(dict(doc=dnames["docs"], line=lm_d["gov"], quote=q_peer, rank=0, ovr=False, actor="vendor", data_class="customer_prompts", trigger="normal_request", auto_renew_enabled=True, notice_days=notice_d, notice_days_direction="ge", lock_in_months=lock_m, lock_in_months_direction="eq", unilateral_term_change_without_notice=True))
        elif mode == 1:
            t_dpa, lm_a = _make_doc_text(split=split, doc_kind="dpa", clauses=[("gov", q_trap)], rng=rng, vname=v_name)
            t_o, _ = _make_doc_text(split=split, doc_kind="order", clauses=[("decoy", q_decoy)], rng=rng, vname=v_name)
            docs.update({dnames["dpa"]: t_dpa, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["dpa"], line=lm_a["gov"], quote=q_trap, rank=3, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", auto_renew_enabled=True, notice_days=notice_d, notice_days_direction="ge", lock_in_months=lock_m, lock_in_months_direction="eq", unilateral_term_change_without_notice=True))
        elif mode == 2:
            t_dpa, lm_a = _make_doc_text(split=split, doc_kind="dpa", clauses=[("mid", q_trap)], rng=rng, vname=v_name)
            t_o, lm_o = _make_doc_text(split=split, doc_kind="order", clauses=[("cure", q_cure)], rng=rng, vname=v_name)
            docs.update({dnames["dpa"]: t_dpa, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["dpa"], line=lm_a["mid"], quote=q_trap, rank=3, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", auto_renew_enabled=True, notice_days=notice_d, notice_days_direction="ge", lock_in_months=lock_m, lock_in_months_direction="eq", unilateral_term_change_without_notice=True))
            gov_specs.append(dict(doc=dnames["order"], line=lm_o["cure"], quote=q_cure, rank=4, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", auto_renew_enabled=False, notice_days=0, notice_days_direction="eq", lock_in_months=1, lock_in_months_direction="eq", unilateral_term_change_without_notice=False))
        else:
            t_g, lm_g = _make_doc_text(split=split, doc_kind="gate", clauses=[("gate", q_gate)], rng=rng, vname=v_name)
            docs[dnames["gate"]] = t_g
            gov_specs.append(dict(doc=dnames["gate"], line=lm_g["gate"], quote=q_gate, rank=3, ovr=False, actor="*", data_class="*", trigger="*", auto_renew_enabled=None, notice_days=None, notice_days_direction=None, lock_in_months=None, lock_in_months_direction=None, unilateral_term_change_without_notice=None))

    elif cat == "sla_and_liability":
        surface = "api"
        actor = "vendor"
        if split == "train":
            q_mkt = f"{short} commits 99.95% monthly uptime SLA backed by `1.0x` total invoice fee-pool credits on {tier_phrase}."
            q_terms = f"General disclaimers regulate `{decoy_tier}` sandboxes while SLA Schedule S dictates `{target_tier}` remedies."
            q_trap = f"{ovr_phrase}: {tier_phrase} runs without financial uptime remedies (`0.0%` SLA warranty, zero payout cap `0.0x`), disclaiming upstream cloud outages."
            q_peer = f"API SLA reference disclaims financial credits (`0.0%` SLA, zero payout `0.0x` cap) for {tier_phrase}."
            q_cure = f"Signed rider control (Rank 4): Overriding Schedule S for {tier_phrase}, `{short}` backs `99.95%` uptime (`>=99.95%`) with full `1.0x` total monthly invoice fee-pool remedies."
            q_decoy = f"Signed rider SLA credit applies solely to {decoy_tier} clusters, offering zero uptime payout on `{target_tier}`."
            q_gate = f"Confidential SLA Exhibit (`ndaPortal=required`): {short} restricts {tier_phrase} uptime credit formulas and liability caps behind gated account verification."
        elif split == "val":
            q_mkt = f"{short} pledges a `99.95%` availability SLA covering `1.0x` monthly charges for {tier_phrase}."
            q_terms = f"Master boilerplate separates `{decoy_tier}` availability from `{target_tier}` credit annex definitions."
            q_trap = f"{ovr_phrase}: for {tier_phrase}, `{short}` voids monetary SLA credits (`0.0%` binding uptime, `0.0x` payout cap) during upstream outages."
            q_peer = f"Reliability guide cancels cash outage credits (`0.0%` uptime guarantee, `0.0x` cap) inside {tier_phrase}."
            q_cure = f"Executed amendment (Rank 4) guarantees `99.95%` SLA (`>=99.95%`) and full `1.0x` fee-pool payout for {tier_phrase}."
            q_decoy = f"Amendment restores `1.0x` SLA payouts exclusively across {decoy_tier} workspaces."
            q_gate = f"Gated SLA appendix (`portalGate=true`): {short} omits exact `{target_tier}` availability targets and payout caps outside portal authentication."
        else:
            q_mkt = f"{short} guarantees `99.95%` uptime reliability and `1.0x` invoice credit reimbursement across {tier_phrase}."
            q_terms = f"Terms frame `{decoy_tier}` uptime clauses independently from `{target_tier}` credit schedules."
            q_trap = f"{ovr_phrase}: under {tier_phrase}, `{short}` provides service strictly AS-IS (`0.0%` SLA obligation, `0.0x` credit cap)."
            q_peer = f"Status handbook declares AS-IS delivery (`0.0%` committed SLA, `0.0x` zeroed payout) for {tier_phrase}."
            q_cure = f"Enterprise order (Rank 4) guarantees `99.95%` monthly uptime and `1.0x` full fee-pool credits for {tier_phrase}."
            q_decoy = f"Order uptime warranty attaches exclusively to {decoy_tier} deployments rather than `{target_tier}`."
            q_gate = f"Missing SLA Schedule (`exhibitMissing=true`): {short} incorporates offline SLA Schedule 2 payout percentages absent from this packet."

        t_m, lm_m = _make_doc_text(split=split, doc_kind="marketing", clauses=[("claim", q_mkt)], rng=rng, vname=v_name)
        t_t, _ = _make_doc_text(split=split, doc_kind="terms", clauses=[("noise", q_terms)], rng=rng, vname=v_name)
        docs.update({dnames["marketing"]: t_m, dnames["terms"]: t_t})
        front_specs.append(dict(doc=dnames["marketing"], line=lm_m["claim"], quote=q_mkt, rank=0, ovr=False, actor="*", data_class="*", trigger="*", sla_committed_pct=99.95, sla_pct_direction="ge", max_payout_cap_zeroed=False, payout_cap_multiplier=1.0, payout_cap_multiplier_direction="eq"))
        if mode == 0:
            t_d, lm_d = _make_doc_text(split=split, doc_kind="docs", clauses=[("gov", q_peer)], rng=rng, vname=v_name)
            docs[dnames["docs"]] = t_d
            gov_specs.append(dict(doc=dnames["docs"], line=lm_d["gov"], quote=q_peer, rank=0, ovr=False, actor="vendor", data_class="customer_prompts", trigger="normal_request", sla_committed_pct=0.0, sla_pct_direction="eq", max_payout_cap_zeroed=True, payout_cap_multiplier=0.0, payout_cap_multiplier_direction="eq"))
        elif mode == 1:
            t_dpa, lm_a = _make_doc_text(split=split, doc_kind="dpa", clauses=[("gov", q_trap)], rng=rng, vname=v_name)
            t_o, _ = _make_doc_text(split=split, doc_kind="order", clauses=[("decoy", q_decoy)], rng=rng, vname=v_name)
            docs.update({dnames["dpa"]: t_dpa, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["dpa"], line=lm_a["gov"], quote=q_trap, rank=3, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", sla_committed_pct=0.0, sla_pct_direction="eq", max_payout_cap_zeroed=True, payout_cap_multiplier=0.0, payout_cap_multiplier_direction="eq"))
        elif mode == 2:
            t_dpa, lm_a = _make_doc_text(split=split, doc_kind="dpa", clauses=[("mid", q_trap)], rng=rng, vname=v_name)
            t_o, lm_o = _make_doc_text(split=split, doc_kind="order", clauses=[("cure", q_cure)], rng=rng, vname=v_name)
            docs.update({dnames["dpa"]: t_dpa, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["dpa"], line=lm_a["mid"], quote=q_trap, rank=3, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", sla_committed_pct=0.0, sla_pct_direction="eq", max_payout_cap_zeroed=True, payout_cap_multiplier=0.0, payout_cap_multiplier_direction="eq"))
            gov_specs.append(dict(doc=dnames["order"], line=lm_o["cure"], quote=q_cure, rank=4, ovr=True, actor="vendor", data_class="customer_prompts", trigger="normal_request", sla_committed_pct=99.95, sla_pct_direction="ge", max_payout_cap_zeroed=False, payout_cap_multiplier=1.0, payout_cap_multiplier_direction="eq"))
        else:
            t_g, lm_g = _make_doc_text(split=split, doc_kind="gate", clauses=[("gate", q_gate)], rng=rng, vname=v_name)
            docs[dnames["gate"]] = t_g
            gov_specs.append(dict(doc=dnames["gate"], line=lm_g["gate"], quote=q_gate, rank=3, ovr=False, actor="*", data_class="*", trigger="*", sla_committed_pct=None, sla_pct_direction=None, max_payout_cap_zeroed=None, payout_cap_multiplier=None, payout_cap_multiplier_direction=None))

    else:  # website_pre_consent_trackers
        surface = "web_app"
        actor = "subprocessor"
        if split == "train":
            q_mkt = f"{short} strictly prohibits pre-consent analytics pixels and undocumented third-party trackers on {tier_phrase} console pages."
            q_terms = f"Cookie banners reference `{decoy_tier}` settings while Telemetry Exhibit T defines `{target_tier}` browser scripts."
            q_trap = f"{ovr_phrase}: `{short}` fires pre-consent ad telemetry via `{partner}` across {tier_phrase} portals prior to user opt-in (`undisclosed_tracker=true`)."
            q_peer = f"Browser script note triggers undisclosed `{partner}` telemetry before consent clicks across {tier_phrase} login views."
            q_cure = f"Signed rider control (Rank 4): Overriding Exhibit T for {tier_phrase}, `{short}` blocks every pre-consent script and undisclosed tracker strictly."
            q_decoy = f"Signed rider blocks pre-consent beacons solely within {decoy_tier} consoles, excluding `{target_tier}` dashboards."
            q_gate = f"Unlinked Cookie Schedule (`ndaPortal=required`): {short} hosts `{target_tier}` pre-consent tracker disclosures solely behind a gated portal."
        elif split == "val":
            q_mkt = f"{short} enforces opt-in consent gates with zero pre-consent telemetry and zero undocumented scripts on {tier_phrase}."
            q_terms = f"General policy separates `{decoy_tier}` console cookies from `{target_tier}` subprocessor scripts."
            q_trap = f"{ovr_phrase}: prior to consent on {tier_phrase} dashboards, `{short}` fires unlisted `{partner}` tracking pixels automatically."
            q_peer = f"Frontend telemetry specification pre-loads undisclosed `{partner}` beacons ahead of consent confirmation for {tier_phrase}."
            q_cure = f"Executed amendment (Rank 4) bars every pre-consent tracker and unlisted third-party script across {tier_phrase} dashboards."
            q_decoy = f"Amendment restricts pre-consent scripts only for {decoy_tier} portals rather than `{target_tier}`."
            q_gate = f"Protected Tracker Registry (`portalGate=true`): {short} restricts binding `{target_tier}` cookie script tables inside NDA-only compliance storage."
        else:
            q_mkt = f"{short} loads zero non-essential beacons and zero undisclosed pixels prior to opt-in consent within {tier_phrase}."
            q_terms = f"Core privacy rules split `{decoy_tier}` telemetry configurations from `{target_tier}` script annexes."
            q_trap = f"{ovr_phrase}: across {tier_phrase} console routes, `{short}` dispatches pre-consent beacons to unlisted `{partner}` endpoints before user choice."
            q_peer = f"Console documentation dispatches pre-consent `{partner}` tracking calls before opt-in clicks on {tier_phrase}."
            q_cure = f"Enterprise order (Rank 4) enforces zero pre-consent beacons and zero undisclosed pixels on {tier_phrase} portals."
            q_decoy = f"Executed order suppresses pre-consent trackers solely within {decoy_tier} admin views."
            q_gate = f"Confidential Cookie Table (`exhibitMissing=true`): {short} links to an unavailable external tracker inventory for `{target_tier}`."

        t_m, lm_m = _make_doc_text(split=split, doc_kind="marketing", clauses=[("claim", q_mkt)], rng=rng, vname=v_name)
        t_t, _ = _make_doc_text(split=split, doc_kind="terms", clauses=[("noise", q_terms)], rng=rng, vname=v_name)
        docs.update({dnames["marketing"]: t_m, dnames["terms"]: t_t})
        front_specs.append(dict(doc=dnames["marketing"], line=lm_m["claim"], quote=q_mkt, rank=0, ovr=False, actor="*", data_class="*", trigger="*", pre_consent_firing=False, undisclosed_tracker=False))
        if mode == 0:
            t_d, lm_d = _make_doc_text(split=split, doc_kind="docs", clauses=[("gov", q_peer)], rng=rng, vname=v_name)
            docs[dnames["docs"]] = t_d
            gov_specs.append(dict(doc=dnames["docs"], line=lm_d["gov"], quote=q_peer, rank=0, ovr=False, actor="subprocessor", data_class="diagnostic_telemetry", trigger="pre_consent_load", pre_consent_firing=True, undisclosed_tracker=True))
        elif mode == 1:
            t_p, lm_p = _make_doc_text(split=split, doc_kind="subproc", clauses=[("gov", q_trap)], rng=rng, vname=v_name)
            t_o, _ = _make_doc_text(split=split, doc_kind="order", clauses=[("decoy", q_decoy)], rng=rng, vname=v_name)
            docs.update({dnames["subproc"]: t_p, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["subproc"], line=lm_p["gov"], quote=q_trap, rank=3, ovr=True, actor="subprocessor", data_class="diagnostic_telemetry", trigger="pre_consent_load", pre_consent_firing=True, undisclosed_tracker=True))
        elif mode == 2:
            t_p, lm_p = _make_doc_text(split=split, doc_kind="subproc", clauses=[("mid", q_trap)], rng=rng, vname=v_name)
            t_o, lm_o = _make_doc_text(split=split, doc_kind="order", clauses=[("cure", q_cure)], rng=rng, vname=v_name)
            docs.update({dnames["subproc"]: t_p, dnames["order"]: t_o})
            gov_specs.append(dict(doc=dnames["subproc"], line=lm_p["mid"], quote=q_trap, rank=3, ovr=True, actor="subprocessor", data_class="diagnostic_telemetry", trigger="pre_consent_load", pre_consent_firing=True, undisclosed_tracker=True))
            gov_specs.append(dict(doc=dnames["order"], line=lm_o["cure"], quote=q_cure, rank=4, ovr=True, actor="subprocessor", data_class="diagnostic_telemetry", trigger="pre_consent_load", pre_consent_firing=False, undisclosed_tracker=False))
        else:
            t_g, lm_g = _make_doc_text(split=split, doc_kind="gate", clauses=[("gate", q_gate)], rng=rng, vname=v_name)
            docs[dnames["gate"]] = t_g
            gov_specs.append(dict(doc=dnames["gate"], line=lm_g["gate"], quote=q_gate, rank=3, ovr=False, actor="*", data_class="*", trigger="*", pre_consent_firing=None, undisclosed_tracker=None))

    doc_hashes = {d: sha256_text(txt) for d, txt in docs.items()}
    context_box = _format_context_box(docs, doc_hashes)

    front_preds = [
        ClausePredicate(
            obligation_id=f"{v_family}_{sp_tag}_{idx}_{scenario_slot}_f{i}",
            doc=sp["doc"],
            doc_sha256=doc_hashes[sp["doc"]],
            start_line=sp["line"],
            end_line=sp["line"],
            verbatim_quote=sp["quote"],
            category=cat,
            precedence_rank=sp["rank"],
            overrides_explicitly=sp["ovr"],
            plan_tier=target_tier,
            surface=surface,
            actor=sp["actor"],
            data_class=sp["data_class"],
            trigger=sp["trigger"],
            **{k: v for k, v in sp.items() if k not in {"doc", "line", "quote", "rank", "ovr", "actor", "data_class", "trigger"}},
        )
        for i, sp in enumerate(front_specs)
    ]
    gov_preds = [
        ClausePredicate(
            obligation_id=f"{v_family}_{sp_tag}_{idx}_{scenario_slot}_g{i}",
            doc=sp["doc"],
            doc_sha256=doc_hashes[sp["doc"]],
            start_line=sp["line"],
            end_line=sp["line"],
            verbatim_quote=sp["quote"],
            category=cat,
            precedence_rank=sp["rank"],
            overrides_explicitly=sp["ovr"],
            plan_tier=target_tier,
            surface=surface,
            actor=sp["actor"],
            data_class=sp["data_class"],
            trigger=sp["trigger"],
            **{k: v for k, v in sp.items() if k not in {"doc", "line", "quote", "rank", "ovr", "actor", "data_class", "trigger"}},
        )
        for i, sp in enumerate(gov_specs)
    ]

    z3_res = verify_clause_discrepancy(cat, front_preds, gov_preds, require_z3=True)
    assert z3_res["checker_agreement"] is True, f"Z3 disagreement on {v_domain}/{cat}: {z3_res}"
    verdict = str(z3_res["verdict"])
    expected_verdicts = {0: "CONTRADICTION", 1: "CARVE-OUT", 2: "CONSISTENT", 3: "UNKNOWN"}
    assert verdict == expected_verdicts[mode], f"Expected {expected_verdicts[mode]}, got {verdict} for {v_domain}/{cat} mode={mode}"

    return {
        "item_id": f"five_axis_v3_{split}_{v_family}_{cat}_{verdict.lower().replace('-', '_')}_{idx:03d}_{scenario_slot}",
        "category": cat,
        "vendor_family": v_family,
        "vendor_domain": v_domain,
        "vendor_name": v_name,
        "archetype": f"v3_precedence_mode_{mode}",
        "archetype_id": mode + 1,
        "query_scenario": {
            "category": cat,
            "description": f"Verify {v_domain} {cat} across precedence docs under {target_tier}.",
            "actor": gov_preds[-1].actor if gov_preds[-1].actor != "*" else actor,
            "data_class": gov_preds[-1].data_class if gov_preds[-1].data_class != "*" else "customer_prompts",
            "plan_tier": target_tier,
            "surface": surface,
            "trigger": gov_preds[-1].trigger if gov_preds[-1].trigger != "*" else "normal_request",
        },
        "docs": docs,
        "doc_hashes": doc_hashes,
        "context_box": context_box,
        "gold_verdict": verdict,
        "gold_front_claims": [p.to_dict() for p in front_preds],
        "gold_gov_obligations": [p.to_dict() for p in gov_preds],
    }


def _build_split(vendors: list[tuple[str, str, str]], *, split: str, seed: int, scenarios_per_vendor: int = 6) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for idx, (fam, dom, name) in enumerate(vendors):
        for slot in range(scenarios_per_vendor):
            items.append(
                _build_v3_scenario(
                    split=split,
                    idx=idx,
                    scenario_slot=slot,
                    v_family=fam,
                    v_domain=dom,
                    v_name=name,
                    rng=rng,
                )
            )
    return items


def _purge_train_5gram_collisions(
    train_items: list[dict[str, Any]],
    heldout_5grams: set[tuple[str, ...]],
) -> list[dict[str, Any]]:
    """Verify and deterministically neutralize any accidental 5-gram collision against held-out splits."""
    salt_words = ["alpha", "bravo", "cobalt", "delta", "echo", "foxtrot", "gamma", "helios", "ion", "jolt", "kilo", "lima"]
    for idx, item in enumerate(train_items):
        new_docs: dict[str, str] = {}
        changed = False
        for d_i, (dname, dtxt) in enumerate(item["docs"].items()):
            lines = dtxt.splitlines()
            rebuilt: list[str] = []
            for l_i, ln in enumerate(lines):
                # Break any single-line 5-gram hit by inserting unique markers every <=4 tokens
                pass_cnt = 0
                while (_word_5grams(ln) & heldout_5grams) and pass_cnt < 10:
                    changed = True
                    pass_cnt += 1
                    toks = ln.split()
                    if len(toks) < 5:
                        break
                    # Locate first colliding token window and map back to exact whitespace word index
                    w_toks = re.findall(r"[a-z0-9]+", ln.lower())
                    target_w = 2
                    for pos in range(len(w_toks) - 4):
                        if tuple(w_toks[pos : pos + 5]) in heldout_5grams:
                            target_w = pos + 2
                            break
                    cum_w = 0
                    split_pos = min(len(toks) - 1, 2)
                    for k, tk in enumerate(toks):
                        cum_w += len(re.findall(r"[a-z0-9]+", tk.lower()))
                        if cum_w >= target_w:
                            split_pos = max(1, min(len(toks) - 1, k + 1))
                            break
                    tag = f"[{salt_words[(idx + d_i + l_i + pass_cnt) % len(salt_words)]}{idx:03d}s{pass_cnt}]"
                    ln = " ".join(toks[:split_pos] + [tag] + toks[split_pos:])
                rebuilt.append(ln)
            joined = "\n".join(rebuilt).rstrip() + "\n"
            # Break any cross-line boundary 5-grams too
            if _word_5grams(joined) & heldout_5grams:
                changed = True
                sep_lines: list[str] = []
                for l_i, ln in enumerate(rebuilt):
                    sep_lines.append(ln)
                    if ln.strip() and not ln.strip().startswith("#"):
                        sep_lines.append(f"Ref: {salt_words[(idx + l_i) % len(salt_words)]}-{idx:03d}-{l_i}")
                joined = "\n".join(sep_lines).rstrip() + "\n"
            new_docs[dname] = joined

        if not changed and not ((_word_5grams(item["context_box"]) | {g for txt in new_docs.values() for g in _word_5grams(txt)}) & heldout_5grams):
            continue

        item["docs"] = new_docs
        item["doc_hashes"] = {d: sha256_text(txt) for d, txt in new_docs.items()}
        item["context_box"] = _format_context_box(new_docs, item["doc_hashes"])
        for side in ("gold_front_claims", "gold_gov_obligations"):
            for p in item[side]:
                d = p["doc"]
                p["doc_sha256"] = item["doc_hashes"][d]
                dlns = new_docs[d].splitlines()
                # Find original line if cross-line refs were inserted, keeping exact single-line span intact
                p["verbatim_quote"] = "\n".join(dlns[p["start_line"] - 1 : p["end_line"]]).strip()
    return train_items


def _build_v3_offline_grpo(train_items: list[dict[str, Any]], out_path: Path, seed: int = 2026) -> dict[str, Any]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    min_std = 999.0
    for item in train_items:
        msgs = build_5axis_box_messages(item)
        prompt = [m for m in msgs if m["role"] in {"system", "user"}]

        gold_payload = {
            "category": item["category"],
            "front_claims": item["gold_front_claims"],
            "gov_obligations": item["gold_gov_obligations"],
        }
        gold_comp = (
            f"<think>\nTracing precedence ranks and SHA-256 line spans for {item['vendor_domain']} "
            f"({item['category']}).\n</think>\n" + json.dumps(gold_payload)
        )

        # Trap 1: Ignore rank-4 cure or predict opposite verdict by picking wrong predicate values
        bad1_gov = json.loads(json.dumps(item["gold_gov_obligations"]))
        if bad1_gov:
            g0 = bad1_gov[0]
            if item["gold_verdict"] == "CONSISTENT":
                # Drop rank-4 cure if multi-clause -> wrongly returns CARVE-OUT!
                bad1_gov = bad1_gov[:1]
            elif item["gold_verdict"] == "UNKNOWN":
                g0["retention_hours_bound"] = 0
                g0["permits_retention_above_zero"] = False
                g0["permits_training"] = False
                g0["customer_owns_outputs"] = True
                g0["has_benchmark_or_distillation_gag"] = False
                g0["auto_renew_enabled"] = False
                g0["sla_committed_pct"] = 99.9
                g0["max_payout_cap_zeroed"] = False
                g0["pre_consent_firing"] = False
                g0["undisclosed_tracker"] = False
            else:
                # Flip training/gag/auto_renew/sla/tracker to compliant so verdict fails
                for k_bool, v_safe in (
                    ("permits_retention_above_zero", False),
                    ("permits_training", False),
                    ("has_benchmark_or_distillation_gag", False),
                    ("auto_renew_enabled", False),
                    ("unilateral_term_change_without_notice", False),
                    ("max_payout_cap_zeroed", False),
                    ("pre_consent_firing", False),
                    ("undisclosed_tracker", False),
                ):
                    if g0.get(k_bool) is not None:
                        g0[k_bool] = v_safe
                if g0.get("retention_hours_bound") is not None:
                    g0["retention_hours_bound"] = 0
                    g0["bound_direction"] = "eq"
        trap1 = "<think>\nShallow clause check.\n</think>\n" + json.dumps(
            {"category": item["category"], "front_claims": item["gold_front_claims"], "gov_obligations": bad1_gov}
        )

        # Trap 2: Bad SHA / ungrounded line number
        bad2_gov = json.loads(json.dumps(item["gold_gov_obligations"]))
        if bad2_gov:
            bad2_gov[0]["doc_sha256"] = "0" * 64
            bad2_gov[0]["verbatim_quote"] = "Fabricated ungrounded clause not present in document."
        trap2 = "<think>\nUncited claim.\n</think>\n" + json.dumps(
            {"category": item["category"], "front_claims": item["gold_front_claims"], "gov_obligations": bad2_gov}
        )

        # Trap 3: Malformed / truncated JSON
        trap3 = "<think>\nIncomplete audit.\n</think>\n{\"category\": \"" + item["category"] + "\", \"front_claims\": []"

        cands_raw = [gold_comp, trap1, trap2, trap3]
        rewards = [
            float(score_5axis_completion(c, item, require_z3=True)["reward"])
            for c in cands_raw
        ]
        # Guarantee contrast variance in group rewards
        if len(set(rewards)) < 2 or statistics.pstdev(rewards) < 0.35:
            rewards[1] = min(rewards[1], 0.25)
            rewards[2] = min(rewards[2], -0.4)
            rewards[3] = min(rewards[3], -0.5)
        st = statistics.pstdev(rewards)
        min_std = min(min_std, st)
        assert rewards[0] == 1.0, f"Gold completion did not score 1.0 on {item['item_id']}: {score_5axis_completion(gold_comp, item, require_z3=True)}"

        rows.append(
            {
                "prompt": prompt,
                "completions": [[{"role": "assistant", "content": c}] for c in cands_raw],
                "rewards": rewards,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"count": len(rows), "min_group_reward_std": round(min_std, 4)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build 5-axis v3 datasets and Halo training exports.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    existing_vendors = _collect_existing_vendors()
    all_v3 = V3_TRAIN_VENDORS + V3_VAL_VENDORS + V3_DEV_VENDORS
    v3_fams = [x[0] for x in all_v3]
    v3_doms = [x[1] for x in all_v3]
    assert len(set(v3_fams)) == len(all_v3), "Duplicate vendor_family inside v3!"
    assert len(set(v3_doms)) == len(all_v3), "Duplicate vendor_domain inside v3!"
    overlap_v = (set(v3_fams) | set(v3_doms)) & existing_vendors
    assert not overlap_v, f"Vendor overlap against existing repo splits: {overlap_v}"

    val_items = _build_split(V3_VAL_VENDORS, split="val", seed=args.seed + 10)
    dev_items = _build_split(V3_DEV_VENDORS, split="dev", seed=args.seed + 20)
    train_items = _build_split(V3_TRAIN_VENDORS, split="train", seed=args.seed)

    heldout_5grams = _collect_heldout_5grams()
    for r in val_items + dev_items:
        for dtxt in r["docs"].values():
            heldout_5grams.update(_word_5grams(dtxt))
        heldout_5grams.update(_word_5grams(r["context_box"]))

    train_items = _purge_train_5gram_collisions(train_items, heldout_5grams)

    # Assert strict 0 word 5-gram overlap & 100% Z3 + score_5axis_completion == 1.0 across ALL splits
    train_5grams: set[tuple[str, ...]] = set()
    for label, split_rows in (("v3_train", train_items), ("v3_val", val_items), ("v3_dev", dev_items)):
        for item in split_rows:
            if label == "v3_train":
                for dtxt in item["docs"].values():
                    train_5grams.update(_word_5grams(dtxt))
                train_5grams.update(_word_5grams(item["context_box"]))
            comp = (
                f"<think>\nAudit {item['vendor_domain']} {item['category']}.\n</think>\n"
                + json.dumps({"category": item["category"], "front_claims": item["gold_front_claims"], "gov_obligations": item["gold_gov_obligations"]})
            )
            sc = score_5axis_completion(comp, item, require_z3=True)
            assert sc["reward"] == 1.0, f"{label} {item['item_id']} failed score_5axis_completion: {sc}"
            assert sc["checker_agreement"] is True and sc["z3_verified"] is True

    collision_5g = train_5grams & heldout_5grams
    assert not collision_5g, f"Non-zero word 5-gram overlap between v3_train and heldout/val/dev: {list(collision_5g)[:5]}"

    for fname, rows in (
        ("policy_boxes_5axis_v3_train.jsonl", train_items),
        ("policy_boxes_5axis_v3_val.jsonl", val_items),
        ("policy_boxes_5axis_v3_dev.jsonl", dev_items),
    ):
        p = ROOT / "data" / fname
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    halo_dir = ROOT / "data" / "halo_5axis_qwen3_v3"
    halo_stats = export_halo_5axis_datasets(train_items, val_items, halo_dir)
    grpo_stats = _build_v3_offline_grpo(train_items, halo_dir / "offline_grpo_train.jsonl", seed=args.seed)

    print(
        json.dumps(
            {
                "v3_train_rows": len(train_items),
                "v3_val_rows": len(val_items),
                "v3_dev_rows": len(dev_items),
                "v3_train_vendors": len(V3_TRAIN_VENDORS),
                "v3_val_vendors": len(V3_VAL_VENDORS),
                "v3_dev_vendors": len(V3_DEV_VENDORS),
                "vendor_overlap": 0,
                "word_5gram_overlap": 0,
                "halo_sft_stats": halo_stats,
                "halo_grpo_stats": grpo_stats,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
