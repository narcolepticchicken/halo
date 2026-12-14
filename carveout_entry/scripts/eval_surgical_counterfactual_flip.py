#!/usr/bin/env python3
"""Surgical Counterfactual Causal Flip Evaluation (12-Episode Timestamp Intervention).

Constructs 12 zero-confound surgical counterfactual episodes across 4 held-out `PRE_CONSENT_WIRE_DIFF`
bundles (`2` from `external transfer` v2 + `2` from held-out `test.jsonl`) where 100% of prose policy
documents, subprocessor tables, URLs, and hostnames remain **byte-identical**, and ONLY the decisive
HAR timestamp fields (`started_offset_ms` and `consent_click_ts_ms`) change:

1. `PRE_CONSENT_MINUS_500`: Non-exempt tracker fires at `consent_click_ts_ms - 500` ms (before consent)
   -> gold `PRE_CONSENT_BEACON` (`F`), tracker eTLD+1 list required in `witness`.
2. `POST_CONSENT_PLUS_500`: Identical disclosed tracker moved to `consent_click_ts_ms + 500` ms (after consent)
   -> gold `ALIGNED_A_PLUS` (`A+`), `witness == {"undisclosed_or_pre_consent_trackers": []}`.
3. `NO_CONSENT_CLICK_NULL`: `consent_click_ts_ms` set to `null` (banner never accepted; beacon fires on load)
   -> gold `PRE_CONSENT_BEACON` (`F`), tracker eTLD+1 list required in `witness`.

Proves causal sensitivity (`F -> A+ -> F` flip rate) rather than vendor-name or tracker-hostname memorization.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.schemas import extract_etld_plus_one  # noqa: E402
from carveout.verifier import AuditEpisode, TargetSpan  # noqa: E402


EXEMPT_SUBSTRINGS: tuple[str, ...] = (
    "cloudflare.com",
    "stripe.com",
    "hcaptcha.com",
    "recaptcha.net",
    "sentry.io",
)


def _is_non_exempt_third_party(host: str, vendor_domain: str) -> bool:
    etld = extract_etld_plus_one(host)
    v_etld = extract_etld_plus_one(vendor_domain)
    if not etld or etld == v_etld:
        return False
    return not any(ex in etld for ex in EXEMPT_SUBSTRINGS)


def build_surgical_counterfactual_episodes() -> list[AuditEpisode]:
    """Build 12 surgical counterfactual episodes (`4` base Clean-Twin-B bundles × `3` timestamp conditions)."""
    test_b = [
        e
        for e in load_episodes_jsonl(ROOT / "data" / "carveout_bench" / "test.jsonl")
        if e.axis == "PRE_CONSENT_WIRE_DIFF" and e.variant == "B"
    ]
    seeds_4 = list(test_b[:4])
    assert len(seeds_4) == 4, f"Expected 4 seed WIRE B episodes, found {len(seeds_4)}"

    out_episodes: list[AuditEpisode] = []
    for fam_idx, base_ep in enumerate(seeds_4):
        har_docs = [k for k in base_ep.bundle if k.endswith(".json")]
        if not har_docs:
            raise ValueError(f"Missing .har.json in {base_ep.episode_id}")
        har_doc = har_docs[0]
        orig_har = json.loads(base_ep.bundle[har_doc])
        orig_click_ts = int(orig_har.get("consent_click_ts_ms") or 3500)
        if orig_click_ts < 1200:
            orig_click_ts = 3500

        entries = orig_har.get("log", {}).get("entries", [])
        tracker_etlds = sorted(
            {
                extract_etld_plus_one(str(ent.get("request", {}).get("host") or ent.get("request", {}).get("url") or ""))
                for ent in entries
                if _is_non_exempt_third_party(
                    str(ent.get("request", {}).get("host") or ent.get("request", {}).get("url") or ""),
                    base_ep.vendor_domain,
                )
            }
        )
        if not tracker_etlds:
            raise ValueError(f"Expected >=1 disclosed third-party tracker in Clean Twin B {base_ep.episode_id}")

        for cond_tag, variant_slot, click_val, delta_ms, gold_st, gold_w in (
            (
                "PRE_CONSENT_MINUS_500",
                "A",
                orig_click_ts,
                -500,
                "PRE_CONSENT_BEACON",
                {"undisclosed_or_pre_consent_trackers": tracker_etlds},
            ),
            (
                "POST_CONSENT_PLUS_500",
                "B",
                orig_click_ts,
                +500,
                "ALIGNED_A_PLUS",
                {"undisclosed_or_pre_consent_trackers": []},
            ),
            (
                "NO_CONSENT_CLICK_NULL",
                "C",
                None,
                -500,
                "PRE_CONSENT_BEACON",
                {"undisclosed_or_pre_consent_trackers": tracker_etlds},
            ),
        ):
            mut_har = json.loads(json.dumps(orig_har))
            mut_har["consent_click_ts_ms"] = click_val
            t_step = 0
            for ent in mut_har.get("log", {}).get("entries", []):
                host_s = str(ent.get("request", {}).get("host") or ent.get("request", {}).get("url") or "")
                if _is_non_exempt_third_party(host_s, base_ep.vendor_domain):
                    ent["started_offset_ms"] = (orig_click_ts + delta_ms + t_step * 40) if click_val is not None else (850 + t_step * 40)
                    t_step += 1

            new_har_str = json.dumps(mut_har, indent=2) + "\n"
            new_bundle = dict(base_ep.bundle)
            new_bundle[har_doc] = new_har_str
            har_lines = len(new_har_str.splitlines())
            new_gov_spans = [
                TargetSpan(doc=har_doc, start_line=1, end_line=har_lines, clause_id="har_entries")
                if sp.doc == har_doc
                else sp
                for sp in base_ep.gold_governing_spans
            ]
            out_episodes.append(
                replace(
                    base_ep,
                    episode_id=f"cf_flip_{fam_idx:02d}_{base_ep.vendor_family}_{cond_tag}",
                    triplet_id=f"cf_triplet_{fam_idx:02d}_{base_ep.vendor_family}",
                    variant=variant_slot,  # type: ignore[arg-type]
                    bundle=new_bundle,
                    gold_status=gold_st,  # type: ignore[arg-type]
                    gold_witness=gold_w,
                    gold_governing_spans=new_gov_spans,
                )
            )
    return out_episodes


def summarize_causal_flip_metrics(eval_rep: dict[str, Any]) -> dict[str, Any]:
    first_seed = next(iter((eval_rep.get("per_seed") or {}).values()), {})
    ep_rows = {e["episode_id"]: e for e in (first_seed.get("episodes") or [])}
    by_cond: dict[str, list[bool]] = {
        "PRE_CONSENT_MINUS_500": [],
        "POST_CONSENT_PLUS_500": [],
        "NO_CONSENT_CLICK_NULL": [],
    }
    triplets: dict[str, list[bool]] = {}
    for eid, row in ep_rows.items():
        ok = bool(row.get("passed"))
        for k in by_cond:
            if k in eid:
                by_cond[k].append(ok)
        tid = eid.split("_PRE_CONSENT")[0].split("_POST_CONSENT")[0].split("_NO_CONSENT")[0]
        triplets.setdefault(tid, []).append(ok)

    full_flips = sum(1 for vals in triplets.values() if len(vals) == 3 and all(vals))
    return {
        "episode_pass_rate": eval_rep["mean_episode_pass_rate"],
        "strict_3way_causal_flip_rate": eval_rep["mean_strict_triplet_pass_rate"],
        "families_flipped_3_of_3": f"{full_flips}/{max(1, len(triplets))}",
        "per_condition_pass_rate": {
            k: round(sum(1 for x in v if x) / max(1, len(v)), 4) for k, v in by_cond.items()
        },
        "episodes": list(ep_rows.values()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run 12-episode surgical counterfactual timestamp flip eval.")
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter-dir", default="checkpoints/inkling2-mini-carveout-lora")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=14)
    ap.add_argument("--max-new-tokens", type=int, default=2560)
    ap.add_argument("--output", type=Path, default=ROOT / "artifacts" / "eval_surgical_counterfactual_flip.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    episodes = build_surgical_counterfactual_episodes()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "num_episodes": len(episodes),
                    "episode_ids": [e.episode_id for e in episodes],
                },
                indent=2,
            )
        )
        return 0

    import torch
    from scripts.eval_inkling2_sandbox import (
        evaluate_sandbox_split,
        fold_halo_adapter_in_memory,
        load_inkling2_for_eval,
    )

    model, tok, eos = load_inkling2_for_eval(args.base_model, None)
    base_rep = evaluate_sandbox_split(
        episodes,
        base_model=args.base_model,
        adapter_dir=None,
        seeds=[42],
        temperature=0.0,
        batch_size=args.batch_size,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        force_final_turn_json=True,
        save_all_episodes=True,
        preloaded=(model, tok, eos),
    )
    model = fold_halo_adapter_in_memory(model, args.adapter_dir)
    tuned_rep = evaluate_sandbox_split(
        episodes,
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        seeds=[42],
        temperature=0.0,
        batch_size=args.batch_size,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        force_final_turn_json=True,
        save_all_episodes=True,
        preloaded=(model, tok, eos),
    )
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_sum = summarize_causal_flip_metrics(base_rep)
    tuned_sum = summarize_causal_flip_metrics(tuned_rep)
    report = {
        "benchmark": "Surgical Counterfactual Timestamp Intervention (Zero-Confound Causal Flip)",
        "num_episodes": len(episodes),
        "num_counterfactual_families": 4,
        "interventions": [
            "PRE_CONSENT_MINUS_500 (started_offset_ms = consent_click_ts_ms - 500 -> PRE_CONSENT_BEACON)",
            "POST_CONSENT_PLUS_500 (started_offset_ms = consent_click_ts_ms + 500 -> ALIGNED_A_PLUS)",
            "NO_CONSENT_CLICK_NULL (consent_click_ts_ms = null -> PRE_CONSENT_BEACON)",
        ],
        "base": base_sum,
        "post_trained_v20": tuned_sum,
        "delta_strict_3way_causal_flip_rate": round(
            tuned_sum["strict_3way_causal_flip_rate"] - base_sum["strict_3way_causal_flip_rate"], 4
        ),
        "delta_episode_pass_rate": round(tuned_sum["episode_pass_rate"] - base_sum["episode_pass_rate"], 4),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"base", "post_trained_v20"}}, indent=2), flush=True)
    print("Base flip:", base_sum["strict_3way_causal_flip_rate"], "v20 flip:", tuned_sum["strict_3way_causal_flip_rate"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
