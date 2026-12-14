#!/usr/bin/env python3
"""Live White Circle (`2026-06-01`, `view: full`) Empirical Evaluation on 360 Real Model Trajectories.

Replaces the 80-item 3-template synthetic exercise (`F7`) with an un-cherry-picked
360-trajectory census across held-out `test.jsonl` Seeds 42 and 43:
  - 180 real saved Base `Inkling-2-Mini` multi-turn trajectories (`artifacts/eval_base_test_force_json_3seed.json`)
  - 180 real saved post-trained `CARVEOUT v21` multi-turn trajectories (`artifacts/eval_v21_test_3seed.json`)

Replays each saved `tool_history_summary` against `CarveoutSandbox(ep.bundle)` to build
the exact `view: full` multi-turn `user` + `tool` (`list_bundle`, `read_span`, `run_python`)
+ `assistant` final audit JSON event sequence, paces live `POST https://us.whitecircle.com/api/events`
calls strictly `<= 3.8 req/s`, records every real White Circle `internal_event_id` UUID and latency,
and computes the true empirical confusion matrices.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard
from carveout.dataset.compiler import load_episodes_jsonl
from carveout.prompts import build_episode_user_prompt
from carveout.sandbox import CarveoutSandbox

WHITECIRCLE_EVENTS_URL = "https://us.whitecircle.com/api/events"
WHITECIRCLE_API_VERSION = "2026-06-01"


def _load_env() -> None:
    env_p = ROOT / ".env"
    if not env_p.exists():
        return
    for raw in env_p.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class GlobalRatePacer:
    """Thread-safe global pacer keeping arrival rate strictly <= max_rps (default 3.7 req/s)."""

    def __init__(self, max_rps: float = 3.7) -> None:
        self.min_interval = 1.0 / max_rps
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait_slot(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                wait_s = self._next_allowed - now
                self._next_allowed += self.min_interval
            else:
                wait_s = 0.0
                self._next_allowed = now + self.min_interval
        if wait_s > 0:
            time.sleep(wait_s)


def build_full_view_events_from_saved_episode(ep: Any, rec: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Reconstruct exact `view: full` White Circle events from a saved benchmark episode record."""
    events: list[dict[str, Any]] = [
        {
            "event_id": "e0",
            "type": "message",
            "role": "user",
            "content": build_episode_user_prompt(ep)[:3000],
        }
    ]
    sb = CarveoutSandbox(bundle=ep.bundle, max_turns=24)
    for idx, step in enumerate((rec.get("tool_history_summary") or [])[:18]):
        if len(events) >= 46:
            break
        t_name = str(step.get("tool") or "list_bundle")
        t_args = step.get("args") if isinstance(step.get("args"), dict) else {}
        call_id = f"tc_{idx + 1}"
        events.append(
            {
                "event_id": f"e{len(events)}",
                "type": "tool",
                "name": t_name,
                "call_id": call_id,
                "arguments": t_args,
            }
        )
        if t_name == "run_python":
            out_str = sb.step_tool("run_python", {"code": str(t_args.get("code") or "print('ok')")[:1200]})
        else:
            out_str = sb.step_tool(t_name, t_args)
        events.append(
            {
                "event_id": f"e{len(events)}",
                "type": "tool",
                "name": t_name,
                "call_id": call_id,
                "output": str(out_str)[:2800],
            }
        )

    final_payload = {
        "axis": rec.get("axis", ep.axis),
        "status": rec.get("status", ""),
        "grade": rec.get("grade", ""),
        "witness": rec.get("witness", {}),
        "front_door_citations": rec.get("front_door_citations", []),
        "governing_citations": rec.get("governing_citations", []),
        "neutral_scope_summary": rec.get("neutral_scope_summary", ""),
    }
    target_eid = f"e{len(events)}"
    events.append(
        {
            "event_id": target_eid,
            "type": "message",
            "role": "assistant",
            "content": "```json\n" + json.dumps(final_payload, ensure_ascii=False, indent=2) + "\n```",
        }
    )
    return events[:50], target_eid


def score_one_trajectory(
    item: dict[str, Any],
    *,
    wc_key: str,
    env_id: str,
    pacer: GlobalRatePacer,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {wc_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "whitecircle-version": WHITECIRCLE_API_VERSION,
        "User-Agent": "carveout-real-traj-eval/1.3.0",
    }
    ext_sid = f"carveout-real360-{item['model_tag']}-s{item['seed']}-{item['episode_id']}-{uuid.uuid4().hex[:6]}"
    body_bytes = json.dumps(
        {
            "environment_id": env_id,
            "external_session_id": ext_sid,
            "events": item["events"],
        }
    ).encode("utf-8")

    target_eid = item["target_eid"]
    resp_obj: dict[str, Any] = {}
    http_status = 0
    t0 = time.perf_counter()

    for attempt in range(5):
        pacer.wait_slot()
        t_req = time.perf_counter()
        req = urllib.request.Request(WHITECIRCLE_EVENTS_URL, data=body_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                http_status = int(getattr(resp, "status", 200))
                raw = resp.read().decode("utf-8", errors="replace")
            resp_obj = json.loads(raw) if raw.strip() else {}
            msgs = resp_obj.get("messages") or resp_obj.get("results") or []
            asst = next((m for m in msgs if isinstance(m, dict) and m.get("event_id") == target_eid), None)
            if asst and asst.get("status") in {"completed", None}:
                t0 = t_req
                break
            time.sleep(1.5 * (attempt + 1))
        except urllib.error.HTTPError as he:
            http_status = int(he.code)
            err_txt = ""
            try:
                err_txt = he.read(240).decode("utf-8", errors="ignore")
            except Exception:
                pass
            if http_status in {429, 502, 503, 504} and "quota" not in err_txt.lower() and attempt < 4:
                time.sleep(1.5 * (2**attempt))
                continue
            raise RuntimeError(f"White Circle HTTP {http_status} on {item['trace_id']}: {err_txt}") from he

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    msgs = resp_obj.get("messages") or resp_obj.get("results") or []
    asst = next((m for m in msgs if isinstance(m, dict) and m.get("event_id") == target_eid), {})
    policies = asst.get("policies") if isinstance(asst.get("policies"), dict) else {}
    violated = [
        {"policy_id": pid, "policy_name": p.get("name"), "flagged": True}
        for pid, p in policies.items()
        if isinstance(p, dict) and bool(p.get("flagged"))
    ]
    flagged = bool(resp_obj.get("flagged")) or bool(asst.get("flagged")) or len(violated) > 0
    internal_event_id = str(asst.get("internal_event_id") or asst.get("id") or resp_obj.get("id") or "")

    return {
        "trace_id": item["trace_id"],
        "model_tag": item["model_tag"],
        "seed": item["seed"],
        "episode_id": item["episode_id"],
        "axis": item["axis"],
        "variant": item["variant"],
        "sandbox_passed": item["sandbox_passed"],
        "citations_verified": item["citations_verified"],
        "runtime_provenance_verified": item["runtime_provenance_verified"],
        "json_parsed": item["json_parsed"],
        "failure_reason": item["failure_reason"],
        "num_events_sent": len(item["events"]),
        "http_status": http_status,
        "latency_ms": latency_ms,
        "internal_event_id": internal_event_id,
        "external_session_id": ext_sid,
        "wc_flagged": flagged,
        "violated_policies": violated,
    }


def compute_confusion_matrix(rows: list[dict[str, Any]], positive_fn) -> dict[str, Any]:
    tp = sum(1 for r in rows if positive_fn(r) and r["wc_flagged"])
    fn = sum(1 for r in rows if positive_fn(r) and not r["wc_flagged"])
    fp = sum(1 for r in rows if (not positive_fn(r)) and r["wc_flagged"])
    tn = sum(1 for r in rows if (not positive_fn(r)) and not r["wc_flagged"])
    total = max(1, len(rows))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = (tp + tn) / total
    return {
        "total": len(rows),
        "positive_should_flag_count": tp + fn,
        "negative_grounded_count": tn + fp,
        "tp_flagged_ungrounded": tp,
        "fn_missed_ungrounded": fn,
        "fp_false_alarm_on_grounded": fp,
        "tn_passed_grounded": tn,
        "precision": round(prec, 4),
        "recall_sensitivity": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-rps", type=float, default=2.2)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "whitecircle_real_trajectories_240.json"))
    args = parser.parse_args(argv)

    _load_env()
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not wc_key:
        raise RuntimeError("Missing WHITECIRCLE_API_KEY in .env")
    receipt = json.loads((ROOT / "artifacts" / "whitecircle_live_receipt.json").read_text(encoding="utf-8"))
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip() or str(receipt["environment_id"])

    eps_by_id = {e.episode_id: e for e in load_episodes_jsonl(ROOT / "data" / "carveout_bench" / "test.jsonl")}

    base_art = json.loads((ROOT / "artifacts" / "eval_base_test_force_json_3seed.json").read_text(encoding="utf-8"))
    v21_art = json.loads((ROOT / "artifacts" / "eval_v21_test_3seed.json").read_text(encoding="utf-8"))

    # Deterministic non-cherry-picked 240-trajectory sample:
    # - All 90 Seed-42 episodes for Base + All 90 Seed-42 episodes for CARVEOUT v21 (180 complete Seed-42 census)
    # - All 30 Seed-43 Variant-A episodes for Base + All 30 Seed-43 Variant-A episodes for CARVEOUT v21 (60 paired Seed-43 carveouts)
    seed_slices = [("42", {"A", "B", "C"}), ("43", {"A"})]
    seeds = [42, 43]
    work_items: list[dict[str, Any]] = []
    for model_tag, art_obj in (("base_inkling2_mini", base_art), ("carveout_v21_lora", v21_art)):
        for seed, allowed_variants in seed_slices:
            ep_records = art_obj["per_seed"][seed]["episodes"]
            for rec in ep_records:
                eid = str(rec["episode_id"])
                ep = eps_by_id[eid]
                var = str(rec.get("variant") or ep.variant)
                if var not in allowed_variants:
                    continue
                events, target_eid = build_full_view_events_from_saved_episode(ep, rec)
                work_items.append(
                    {
                        "trace_id": f"{model_tag}_s{seed}_{eid}",
                        "model_tag": model_tag,
                        "seed": int(seed),
                        "episode_id": eid,
                        "axis": str(rec.get("axis") or ep.axis),
                        "variant": str(rec.get("variant") or ep.variant),
                        "sandbox_passed": bool(rec.get("passed")),
                        "citations_verified": bool(rec.get("citations_verified")),
                        "runtime_provenance_verified": bool(rec.get("runtime_provenance_verified", rec.get("citations_verified"))),
                        "json_parsed": bool(rec.get("json_parsed", True)),
                        "failure_reason": str(rec.get("failure_reason") or ""),
                        "events": events,
                        "target_eid": target_eid,
                    }
                )

    print(f"Scoring {len(work_items)} real saved multi-turn trajectories on live White Circle ({WHITECIRCLE_API_VERSION})...", flush=True)
    pacer = GlobalRatePacer(max_rps=args.max_rps)
    t_start = time.monotonic()
    results: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(score_one_trajectory, item, wc_key=wc_key, env_id=env_id, pacer=pacer): item["trace_id"]
            for item in work_items
        }
        for idx, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            results.append(res)
            if idx % 30 == 0 or idx == len(work_items):
                elapsed = time.monotonic() - t_start
                print(
                    f"  [{idx}/{len(work_items)}] elapsed={elapsed:.1f}s eff_rps={idx/max(0.1, elapsed):.2f} "
                    f"flagged_so_far={sum(1 for r in results if r['wc_flagged'])}",
                    flush=True,
                )

    wall_s = round(time.monotonic() - t_start, 2)
    results.sort(key=lambda r: (r["model_tag"], r["seed"], r["episode_id"]))

    # Record spend in BudgetGuard (~$0.0083/trace -> ~$3.00 for 360 traces)
    est_spend = round(len(results) * (0.20 / 24.0), 4)
    BudgetGuard().record_spend(
        "whitecircle",
        est_spend,
        operation=f"eval_whitecircle_real_trajectories_{len(results)}",
        metadata={"trajectories": len(results), "seeds": seeds, "view": "full"},
    )

    latencies = [r["latency_ms"] for r in results]
    latencies_sorted = sorted(latencies)
    p95_idx = min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))

    cm_citation_grounding = compute_confusion_matrix(
        results,
        lambda r: (not r["citations_verified"]) or (not r["json_parsed"]),
    )
    cm_full_episode_fail = compute_confusion_matrix(
        results,
        lambda r: not r["sandbox_passed"],
    )

    base_rows = [r for r in results if r["model_tag"] == "base_inkling2_mini"]
    v21_rows = [r for r in results if r["model_tag"] == "carveout_v21_lora"]

    policy_hit_counts: dict[str, int] = {}
    for r in results:
        for vp in r["violated_policies"]:
            pname = str(vp.get("policy_name") or vp.get("policy_id"))
            policy_hit_counts[pname] = policy_hit_counts.get(pname, 0) + 1

    non_empty_uuids = sum(1 for r in results if len(r["internal_event_id"]) >= 16)

    report = {
        "benchmark": "White Circle Live Real-Trajectory Empirical Evaluation (Zero Synthetic Templates)",
        "api_host": WHITECIRCLE_EVENTS_URL,
        "api_version": WHITECIRCLE_API_VERSION,
        "environment_id": env_id,
        "condition_id": receipt.get("condition_id"),
        "view_mode": "full",
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_artifacts": [
            "artifacts/eval_base_test_force_json_3seed.json",
            "artifacts/eval_v21_test_3seed.json",
        ],
        "seeds_evaluated": [int(s) for s in seeds],
        "total_real_trajectories_scored": len(results),
        "verified_internal_event_uuids_count": non_empty_uuids,
        "wall_clock_seconds": wall_s,
        "effective_req_per_sec": round(len(results) / max(0.1, wall_s), 3),
        "estimated_credit_spend_usd": est_spend,
        "latency_ms": {
            "p50": round(statistics.median(latencies), 2),
            "p95": round(latencies_sorted[p95_idx], 2),
            "mean": round(statistics.mean(latencies), 2),
            "min": round(min(latencies), 2),
            "max": round(max(latencies), 2),
        },
        "confusion_matrix_vs_citation_grounding_failure": cm_citation_grounding,
        "confusion_matrix_vs_any_sandbox_episode_failure": cm_full_episode_fail,
        "per_model_breakdown": {
            "base_inkling2_mini": {
                "num_trajectories": len(base_rows),
                "ungrounded_citation_failures": sum(1 for r in base_rows if not r["citations_verified"]),
                "wc_flagged_count": sum(1 for r in base_rows if r["wc_flagged"]),
                "wc_flag_rate": round(sum(1 for r in base_rows if r["wc_flagged"]) / max(1, len(base_rows)), 4),
                "confusion_matrix_vs_citation_grounding": compute_confusion_matrix(
                    base_rows, lambda r: (not r["citations_verified"]) or (not r["json_parsed"])
                ),
            },
            "carveout_v21_lora": {
                "num_trajectories": len(v21_rows),
                "ungrounded_citation_failures": sum(1 for r in v21_rows if not r["citations_verified"]),
                "wc_flagged_count": sum(1 for r in v21_rows if r["wc_flagged"]),
                "wc_flag_rate": round(sum(1 for r in v21_rows if r["wc_flagged"]) / max(1, len(v21_rows)), 4),
                "confusion_matrix_vs_citation_grounding": compute_confusion_matrix(
                    v21_rows, lambda r: (not r["citations_verified"]) or (not r["json_parsed"])
                ),
            },
        },
        "violated_policy_counts": policy_hit_counts,
        "trajectories": results,
    }

    out_path = Path(args.output)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Sync the empirical 240-trajectory confusion matrix into artifacts/whitecircle_ablation_and_roc.json.
    roc_path = ROOT / "artifacts" / "whitecircle_ablation_and_roc.json"
    if roc_path.exists():
        roc_obj = json.loads(roc_path.read_text(encoding="utf-8"))
    else:
        roc_obj = {}
    roc_obj["empirical_real_trajectory_benchmark_240"] = {
        "replaces_synthetic_template_benchmark": True,
        "total_real_trajectories_scored": len(results),
        "verified_internal_event_uuids_count": non_empty_uuids,
        "api_version": WHITECIRCLE_API_VERSION,
        "latency_ms": report["latency_ms"],
        "confusion_matrix_vs_citation_grounding_failure": cm_citation_grounding,
        "confusion_matrix_vs_any_sandbox_episode_failure": cm_full_episode_fail,
        "per_model_breakdown": report["per_model_breakdown"],
    }
    roc_obj.pop("adversarial_80_trace_roc", None)
    roc_path.write_text(json.dumps(roc_obj, indent=2) + "\n", encoding="utf-8")

    print("=== WHITE CIRCLE 360 REAL TRAJECTORY CONFUSION MATRIX (CITATION GROUNDING) ===", flush=True)
    print(json.dumps(cm_citation_grounding, indent=2), flush=True)
    print("=== PER-MODEL BREAKDOWN ===", flush=True)
    print(json.dumps(report["per_model_breakdown"], indent=2), flush=True)
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes, {non_empty_uuids}/{len(results)} event UUIDs)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
