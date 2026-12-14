#!/usr/bin/env python3
"""Strict Leakage, Z3 Agreement, Grounding, and Verifier Audit for CARVEOUT Training Packs.

Audits both:
1. `data/halo_5axis_qwen3_realmix_v3/` (`Qwen3-8B v3` real-world + long-context SFT & Offline GRPO)
2. `data/v23_targeted/` (targeted `EXIT_AND_RENEWAL_LOCK` + `PRE_CONSENT_WIRE_DIFF`
   + vendor-disjoint Real-Web sandbox pack)

Zero GPU usage, zero network calls. Fails non-zero on ANY vendor overlap, word 5-gram document
leakage against held-out splits, Z3 disagreement, ungrounded quote, or verifier failure.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from carveout.baselines import run_gold_oracle_trajectory  # noqa: E402
    from carveout.verifier import AuditEpisode  # noqa: E402
except ImportError:
    run_gold_oracle_trajectory = None  # type: ignore[assignment]
    AuditEpisode = None  # type: ignore[assignment,misc]
from carveout.policy_verifier import ClausePredicate, verify_clause_discrepancy  # noqa: E402
from carveout.schemas import find_defamatory_tokens  # noqa: E402
from scripts.eval_5axis_qwen3 import (  # noqa: E402
    extract_5axis_json,
    extract_final_channel_text,
    score_5axis_completion,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CONTEXT_BOX_RE = re.compile(r"Context Box:\n(.*?)\n\nExtract `category`", re.DOTALL)


def word_5grams(text: str) -> set[tuple[str, ...]]:
    toks = _TOKEN_RE.findall((text or "").lower())
    if len(toks) < 5:
        return set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _norm_domain(raw: Any) -> str:
    return str(raw or "").lower().strip().removeprefix("www.")


def _extract_doc_texts_from_row(row: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    if isinstance(row.get("docs"), dict):
        texts.extend(str(v) for v in row["docs"].values())
    if isinstance(row.get("bundle"), dict):
        texts.extend(str(v) for v in row["bundle"].values())
    if isinstance(row.get("context_box"), str) and row["context_box"].strip():
        # Strip L0001: prefixes and header lines so 5-gram check matches document text identically
        stripped = re.sub(r"^L\d{4}:\s?", "", row["context_box"], flags=re.MULTILINE)
        stripped = re.sub(r"^=== DOC: .*? ===$", "", stripped, flags=re.MULTILINE)
        texts.append(stripped)
    if not texts and isinstance(row.get("messages"), list):
        for m in row["messages"]:
            if m.get("role") == "user":
                match = _CONTEXT_BOX_RE.search(str(m.get("content") or ""))
                if match:
                    stripped = re.sub(r"^L\d{4}:\s?", "", match.group(1), flags=re.MULTILINE)
                    stripped = re.sub(r"^=== DOC: .*? ===$", "", stripped, flags=re.MULTILINE)
                    texts.append(stripped)
    return texts


def collect_all_heldout_sets() -> dict[str, Any]:
    """Collect held-out vendor domains, families, and word 5-grams across every eval split."""
    transfer_paths = [ROOT / "data" / "real_world_transfer" / "eval.jsonl"]
    extra_transfer = os.environ.get("CARVEOUT_TRANSFER_EVAL_JSONL", "").strip()
    if extra_transfer:
        transfer_paths.append(Path(extra_transfer))
    split_paths: dict[str, list[Path]] = {
        "real_world_blind_5axis": [ROOT / "data" / "real_world_blind_5axis.jsonl"],
        "real_world_transfer_v2": transfer_paths,
        "carveout_bench_test": [ROOT / "data" / "carveout_bench" / "test.jsonl"],
        "carveout_bench_val": [ROOT / "data" / "carveout_bench" / "val.jsonl"],
        "policy_boxes_5axis_val_dev": [
            ROOT / "data" / "policy_boxes_5axis_val.jsonl",
            ROOT / "data" / "policy_boxes_5axis_dev.jsonl",
        ],
        "policy_boxes_5axis_v3_val_dev": [
            ROOT / "data" / "policy_boxes_5axis_v3_val.jsonl",
            ROOT / "data" / "policy_boxes_5axis_v3_dev.jsonl",
        ],
        "zdr_policy_boxes_val_dev": [
            ROOT / "data" / "zdr_policy_boxes_val.jsonl",
            ROOT / "data" / "zdr_policy_boxes_dev.jsonl",
        ],
    }

    domains_by_split: dict[str, set[str]] = {}
    families_by_split: dict[str, set[str]] = {}
    grams_by_split: dict[str, set[tuple[str, ...]]] = {}

    for name, paths in split_paths.items():
        doms: set[str] = set()
        fams: set[str] = set()
        grams: set[tuple[str, ...]] = set()
        for p in paths:
            for row in _load_jsonl(p):
                for k in ("vendor_domain", "domain"):
                    if row.get(k):
                        d = _norm_domain(row[k])
                        doms.add(d)
                        fams.add(d.split(".")[0])
                if row.get("vendor_family"):
                    fams.add(str(row["vendor_family"]).lower().strip())
                for txt in _extract_doc_texts_from_row(row):
                    grams.update(word_5grams(txt))
        domains_by_split[name] = doms
        families_by_split[name] = fams
        grams_by_split[name] = grams

    return {
        "domains_by_split": domains_by_split,
        "families_by_split": families_by_split,
        "grams_by_split": grams_by_split,
    }


def audit_realmix_v3(base_dir: Path, heldout: dict[str, Any]) -> dict[str, Any]:
    """Audit `data/halo_5axis_qwen3_realmix_v3/` for leakage, Z3 agreement, and quote grounding."""
    items_train = _load_jsonl(base_dir / "items_train.jsonl")
    items_val = _load_jsonl(base_dir / "items_val.jsonl")
    sft_train = _load_jsonl(base_dir / "sft_train.jsonl")
    sft_val = _load_jsonl(base_dir / "sft_val.jsonl")
    grpo_train = _load_jsonl(base_dir / "offline_grpo_train.jsonl")

    if not items_train or not sft_train or not sft_val or not grpo_train:
        raise FileNotFoundError(f"Incomplete realmix_v3 directory: {base_dir}")

    train_doms = {_norm_domain(r["vendor_domain"]) for r in items_train}
    val_doms = {_norm_domain(r["vendor_domain"]) for r in items_val}
    train_val_overlap = sorted(train_doms & val_doms)

    dom_overlaps: dict[str, list[str]] = {}
    for split_name, h_doms in heldout["domains_by_split"].items():
        ov = sorted((train_doms | val_doms) & h_doms)
        if ov:
            dom_overlaps[split_name] = ov

    train_5g: set[tuple[str, ...]] = set()
    for r in items_train:
        for txt in _extract_doc_texts_from_row(r):
            train_5g.update(word_5grams(txt))

    val_5g: set[tuple[str, ...]] = set()
    for r in items_val:
        for txt in _extract_doc_texts_from_row(r):
            val_5g.update(word_5grams(txt))

    gram_overlaps: dict[str, int] = {}
    for split_name in (
        "real_world_blind_5axis",
        "policy_boxes_5axis_val_dev",
        "policy_boxes_5axis_v3_val_dev",
        "zdr_policy_boxes_val_dev",
        "real_world_transfer_v2",
        "carveout_bench_test",
    ):
        coll = train_5g & heldout["grams_by_split"][split_name]
        gram_overlaps[split_name] = len(coll)
    gram_overlaps["realmix_v3_val"] = len(train_5g & val_5g)

    # Verify 100% Z3 agreement & exact verbatim line-span grounding on every SFT train & val row!
    item_by_id = {r["item_id"]: r for r in items_train + items_val}
    sft_failures: list[str] = []
    max_comp_chars = 0
    for split_label, rows in (("sft_train", sft_train), ("sft_val", sft_val)):
        for r in rows:
            item = item_by_id[r["item_id"]]
            asst_text = next(m["content"] for m in reversed(r["messages"]) if m["role"] == "assistant")
            max_comp_chars = max(max_comp_chars, len(asst_text))
            sc = score_5axis_completion(asst_text, item, model_id="Qwen/Qwen3-8B", require_z3=True)
            if (
                sc["reward"] != 1.0
                or not sc["quotes_grounded"]
                or not sc["checker_agreement"]
                or not sc["z3_verified"]
                or sc["pred_verdict"] != item["gold_verdict"]
            ):
                sft_failures.append(f"{split_label}:{r['item_id']}:{sc}")
            # Also confirm compact JSON (no unrelated-category null spam)
            parsed = extract_5axis_json(extract_final_channel_text(asst_text))
            if parsed is None:
                sft_failures.append(f"{split_label}:{r['item_id']}:unparseable_json")
            else:
                if len(parsed["front_claims"]) > 2 or len(parsed["gov_obligations"]) > 2:
                    sft_failures.append(
                        f"{split_label}:{r['item_id']}:bloated_predicates("
                        f"{len(parsed['front_claims'])},{len(parsed['gov_obligations'])})"
                    )
            # Confirm direct ClausePredicate dual Z3 check
            fp = [ClausePredicate(**c) for c in item["gold_front_claims"]]
            gp = [ClausePredicate(**g) for g in item["gold_gov_obligations"]]
            z3r = verify_clause_discrepancy(item["category"], fp, gp, require_z3=True)
            if not z3r["checker_agreement"] or z3r["verdict"] != item["gold_verdict"]:
                sft_failures.append(f"{split_label}:{r['item_id']}:z3_mismatch:{z3r}")

    # Verify GRPO groups have reward[0] == 1.0 and contrast variance
    grpo_failures: list[str] = []
    for idx, g in enumerate(grpo_train):
        rewards = g.get("rewards") or []
        comps = g.get("completions") or []
        if len(rewards) < 4 or len(rewards) != len(comps):
            grpo_failures.append(f"grpo[{idx}]:bad_lengths")
        elif rewards[0] != 1.0 or min(rewards) >= 0.5:
            grpo_failures.append(f"grpo[{idx}]:degenerate_rewards:{rewards}")

    passed = (
        not train_val_overlap
        and not dom_overlaps
        and all(v == 0 for v in gram_overlaps.values())
        and not sft_failures
        and not grpo_failures
    )
    return {
        "passed": passed,
        "sft_train_rows": len(sft_train),
        "sft_val_rows": len(sft_val),
        "offline_grpo_groups": len(grpo_train),
        "train_vendors": len(train_doms),
        "val_vendors": len(val_doms),
        "train_val_vendor_overlap": train_val_overlap,
        "heldout_vendor_overlaps": dom_overlaps,
        "word_5gram_overlaps": gram_overlaps,
        "max_gold_completion_chars": max_comp_chars,
        "sft_failures_count": len(sft_failures),
        "sft_failures_sample": sft_failures[:5],
        "grpo_failures_count": len(grpo_failures),
        "grpo_failures_sample": grpo_failures[:5],
    }


def audit_v23_targeted(base_dir: Path, heldout: dict[str, Any]) -> dict[str, Any]:
    """Audit `data/v23_targeted/` for leakage, oracle pass, and Seal-1 verifier compliance."""
    ep_rows = _load_jsonl(base_dir / "episodes_v23_targeted_train.jsonl")
    sft_rows = _load_jsonl(base_dir / "sft_v23_targeted_train.jsonl")
    grpo_rows = _load_jsonl(base_dir / "offline_grpo_v23_targeted_train.jsonl")

    if not ep_rows or not sft_rows or not grpo_rows:
        raise FileNotFoundError(f"Incomplete v23_targeted directory: {base_dir}")

    v23_doms = {_norm_domain(r["vendor_domain"]) for r in ep_rows}
    dom_overlaps: dict[str, list[str]] = {}
    for split_name in (
        "real_world_blind_5axis",
        "real_world_transfer_v2",
        "carveout_bench_test",
        "carveout_bench_val",
        "policy_boxes_5axis_val_dev",
        "policy_boxes_5axis_v3_val_dev",
    ):
        ov = sorted(v23_doms & heldout["domains_by_split"][split_name])
        if ov:
            dom_overlaps[split_name] = ov

    v23_5g: set[tuple[str, ...]] = set()
    for r in ep_rows:
        for txt in _extract_doc_texts_from_row(r):
            v23_5g.update(word_5grams(txt))

    gram_overlaps: dict[str, int] = {}
    for split_name in ("carveout_bench_test", "carveout_bench_val", "real_world_transfer_v2", "real_world_blind_5axis"):
        gram_overlaps[split_name] = len(v23_5g & heldout["grams_by_split"][split_name])

    oracle_failures: list[str] = []
    defamation_hits: list[str] = []
    for raw in ep_rows:
        ep = AuditEpisode.from_dict(raw)
        sc, _, _ = run_gold_oracle_trajectory(ep)
        if not sc.passed or sc.total_reward < 1.15 or sc.wc_policy_score != 1.0:
            oracle_failures.append(f"{ep.episode_id}:{sc.reason}:r={sc.total_reward}")

    ellipsis_hits: list[str] = []
    for r in sft_rows:
        last_msg = r["messages"][-1]["content"]
        # Check non-quoted neutral commentary has zero defamatory words
        if "neutral_scope_summary" in last_msg:
            m = re.search(r'"neutral_scope_summary"\s*:\s*"([^"]+)"', last_msg)
            if m and find_defamatory_tokens(m.group(1)):
                defamation_hits.append(r["episode_id"])
        # Check no `...` ellipses inside verbatim_quote
        for qm in re.finditer(r'"verbatim_quote"\s*:\s*"([^"]+)"', last_msg):
            if "..." in qm.group(1):
                ellipsis_hits.append(r["episode_id"])

    grpo_failures: list[str] = []
    for idx, g in enumerate(grpo_rows):
        rewards = g.get("rewards") or []
        comps = g.get("completions") or []
        if len(rewards) < 4 or len(rewards) != len(comps) or rewards[0] < 1.15 or min(rewards) > 0.3:
            grpo_failures.append(f"grpo[{idx}]:rewards={rewards}")

    passed = (
        not dom_overlaps
        and all(v == 0 for v in gram_overlaps.values())
        and not oracle_failures
        and not defamation_hits
        and not ellipsis_hits
        and not grpo_failures
    )
    return {
        "passed": passed,
        "episodes_count": len(ep_rows),
        "sft_train_rows": len(sft_rows),
        "offline_grpo_groups": len(grpo_rows),
        "unique_vendors": len(v23_doms),
        "heldout_vendor_overlaps": dom_overlaps,
        "word_5gram_overlaps": gram_overlaps,
        "oracle_failures_count": len(oracle_failures),
        "oracle_failures_sample": oracle_failures[:5],
        "defamation_hits": defamation_hits[:5],
        "ellipsis_quote_hits": ellipsis_hits[:5],
        "grpo_failures_count": len(grpo_failures),
        "grpo_failures_sample": grpo_failures[:5],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit CARVEOUT training packs for leakage, Z3, and grounding.")
    parser.add_argument("--realmix-dir", type=Path, default=ROOT / "data" / "halo_5axis_qwen3_realmix_v3")
    parser.add_argument("--v23-dir", type=Path, default=ROOT / "data" / "v23_targeted")
    parser.add_argument("--only", choices=("all", "realmix", "v23"), default="all")
    args = parser.parse_args(argv)

    heldout = collect_all_heldout_sets()
    report: dict[str, Any] = {
        "heldout_domain_counts": {k: len(v) for k, v in heldout["domains_by_split"].items()},
        "heldout_5gram_counts": {k: len(v) for k, v in heldout["grams_by_split"].items()},
    }
    ok = True
    if args.only in ("all", "realmix"):
        r_res = audit_realmix_v3(args.realmix_dir, heldout)
        report["realmix_v3"] = r_res
        ok = ok and r_res["passed"]
    if args.only in ("all", "v23"):
        v_res = audit_v23_targeted(args.v23_dir, heldout)
        report["v23_targeted"] = v_res
        ok = ok and v_res["passed"]

    report["overall_passed"] = ok
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
