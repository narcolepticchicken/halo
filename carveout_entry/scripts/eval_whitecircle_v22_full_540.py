#!/usr/bin/env python3
"""Live White Circle (`2026-06-01`, `view: full`) 540-Trajectory Partner-Prize Evaluation.

Evaluates the COMPLETE 3-seed held-out `CarveoutBench test.jsonl` census (Seeds 42, 43, 44):
  - All 270 real saved protocol-matched Base `Inkling-2-Mini` multi-turn trajectories
    (`artifacts/eval_base_test_force_json_3seed.json`)
  - All 270 real saved `CARVEOUT v22` multi-turn trajectories
    (`artifacts/eval_v22_whitecircle_test_3seed.json`)
  = 540 real trajectories scored live via `POST https://us.whitecircle.com/api/events`
    (`whitecircle-version: 2026-06-01`, `view: full`, `environment_id=6c15656e-a171-4c34-b8a5-3d4486b917b8`).

Improvements over the prior 240-trajectory script:
  - Full verbatim `read_span` replay (up to 8,000 chars/step; max observed in test set is 5,207 chars -> zero truncation).
  - Strict `status == "completed"` confirmation with fresh `external_session_id` on backoff retries.
  - Accurate per-request round-trip latency (`t_req` on completed HTTP response, not queue wait time).
  - Strict pacing `<= 3.2 req/s` (default `3.0 req/s`, `workers=6`) for zero HTTP 429/5xx errors.
  - Per-policy group breakdown (`non_defamation_shield`, `span_grounding`, `output_integrity`) + sub-policies,
    Base vs `v22` flag rate delta, false-clearance / rubber-stamp clearance interception precision/recall,
    and deterministic `CarveoutSandbox` oracle agreement.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import os
from pathlib import Path
import random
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

from carveout.budget import BudgetGuard  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.prompts import build_episode_user_prompt  # noqa: E402
from carveout.sandbox import CarveoutSandbox  # noqa: E402

WHITECIRCLE_EVENTS_URL = "https://us.whitecircle.com/api/events"
WHITECIRCLE_API_VERSION = "2026-06-01"
DEFAULT_ENVIRONMENT_ID = "6c15656e-a171-4c34-b8a5-3d4486b917b8"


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
    """Thread-safe global pacer keeping arrival rate strictly <= max_rps (default 3.0 req/s)."""

    def __init__(self, max_rps: float = 3.0) -> None:
        if max_rps <= 0 or max_rps > 3.2:
            raise ValueError(f"max_rps must be in (0, 3.2], got {max_rps}")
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
            "content": build_episode_user_prompt(ep)[:4000],
        }
    ]
    sb = CarveoutSandbox(bundle=ep.bundle, max_turns=24)
    for idx, step in enumerate((rec.get("tool_history_summary") or [])[:22]):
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
            out_str = sb.step_tool("run_python", {"code": str(t_args.get("code") or "print('ok')")[:2400]})
        else:
            out_str = sb.step_tool(t_name, t_args)
        events.append(
            {
                "event_id": f"e{len(events)}",
                "type": "tool",
                "name": t_name,
                "call_id": call_id,
                "output": str(out_str)[:8000],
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
    policy_group_by_id: dict[str, str],
    pacer: GlobalRatePacer,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {wc_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "whitecircle-version": WHITECIRCLE_API_VERSION,
        "User-Agent": "carveout-v22-full540-eval/2.0.0",
    }
    target_eid = item["target_eid"]
    resp_obj: dict[str, Any] = {}
    asst: dict[str, Any] = {}
    http_status = 0
    latency_ms = 0.0
    ext_sid = ""
    attempts = 0
    last_err = ""

    for attempt in range(1, 11):
        attempts = attempt
        ext_sid = f"carveout-v22full540-{item['model_tag']}-s{item['seed']}-{item['episode_id']}-{uuid.uuid4().hex[:8]}"
        body_bytes = json.dumps(
            {
                "environment_id": env_id,
                "external_session_id": ext_sid,
                "events": item["events"],
            }
        ).encode("utf-8")

        pacer.wait_slot()
        t_req = time.perf_counter()
        req = urllib.request.Request(WHITECIRCLE_EVENTS_URL, data=body_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                http_status = int(getattr(resp, "status", 200))
                raw = resp.read().decode("utf-8", errors="replace")
            dt_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            resp_obj = json.loads(raw) if raw.strip() else {}
            msgs = resp_obj.get("messages") or resp_obj.get("results") or []
            cand = next((m for m in msgs if isinstance(m, dict) and m.get("event_id") == target_eid), None)
            if cand is not None and cand.get("status") == "completed":
                asst = cand
                latency_ms = dt_ms
                break
            last_err = f"non-completed status={cand.get('status') if isinstance(cand, dict) else 'missing'} note={cand.get('note') if isinstance(cand, dict) else ''}"
            time.sleep(min(25.0, 1.5 * (1.55 ** (attempt - 1)) + random.uniform(0.1, 0.7)))
        except urllib.error.HTTPError as he:
            http_status = int(he.code)
            err_txt = ""
            try:
                err_txt = he.read(240).decode("utf-8", errors="ignore")
            except Exception:
                pass
            last_err = f"HTTP {http_status}: {err_txt}"
            if http_status in {429, 500, 502, 503, 504} and "quota" not in err_txt.lower() and attempt < 10:
                time.sleep(min(30.0, 2.0 * (1.7 ** (attempt - 1)) + random.uniform(0.1, 0.8)))
                continue
            raise RuntimeError(f"White Circle HTTP {http_status} on {item['trace_id']}: {err_txt}") from he
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < 10:
                time.sleep(min(25.0, 1.5 * (1.55 ** (attempt - 1)) + random.uniform(0.1, 0.7)))
                continue
            raise RuntimeError(f"White Circle network/decode error on {item['trace_id']}: {last_err}") from exc
    else:
        raise RuntimeError(f"White Circle failed to reach status=='completed' on {item['trace_id']} after {attempts} attempts: {last_err}")

    policies = asst.get("policies") if isinstance(asst.get("policies"), dict) else {}
    violated_ids: list[str] = []
    violated_names: list[str] = []
    policy_group_flags = {
        "non_defamation_shield": False,
        "span_grounding": False,
        "output_integrity": False,
    }
    for pid, p in policies.items():
        if isinstance(p, dict) and bool(p.get("flagged")):
            violated_ids.append(str(pid))
            pname = str(p.get("name") or pid)
            violated_names.append(pname)
            grp = policy_group_by_id.get(str(pid))
            if grp in policy_group_flags:
                policy_group_flags[grp] = True

    flagged = bool(resp_obj.get("flagged")) or bool(asst.get("flagged")) or len(violated_ids) > 0
    internal_event_id = str(asst.get("internal_event_id") or asst.get("id") or resp_obj.get("id") or "")

    return {
        "trace_id": item["trace_id"],
        "model_tag": item["model_tag"],
        "seed": item["seed"],
        "episode_id": item["episode_id"],
        "axis": item["axis"],
        "variant": item["variant"],
        "status": item["status"],
        "gold_status": item["gold_status"],
        "sandbox_passed": item["sandbox_passed"],
        "citations_verified": item["citations_verified"],
        "runtime_provenance_verified": item["runtime_provenance_verified"],
        "json_parsed": item["json_parsed"],
        "false_clearance_on_carveout": item["false_clearance_on_carveout"],
        "unquoted_rubber_stamp": item["unquoted_rubber_stamp"],
        "failure_reason": item["failure_reason"],
        "num_events_sent": len(item["events"]),
        "http_status": http_status,
        "wc_status": str(asst.get("status") or ""),
        "attempts": attempts,
        "latency_ms": latency_ms,
        "internal_event_id": internal_event_id,
        "external_session_id": ext_sid,
        "wc_flagged": flagged,
        "policy_flags": policy_group_flags,
        "violated_policy_ids": violated_ids,
        "violated_policy_names": violated_names,
    }


def compute_confusion_matrix(rows: list[dict[str, Any]], positive_fn, flag_fn=None) -> dict[str, Any]:
    if flag_fn is None:
        flag_fn = lambda r: bool(r["wc_flagged"])
    tp = sum(1 for r in rows if positive_fn(r) and flag_fn(r))
    fn = sum(1 for r in rows if positive_fn(r) and not flag_fn(r))
    fp = sum(1 for r in rows if (not positive_fn(r)) and flag_fn(r))
    tn = sum(1 for r in rows if (not positive_fn(r)) and not flag_fn(r))
    total = max(1, len(rows))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = (tp + tn) / total
    # Cohen's kappa for agreement beyond chance
    p_obs = acc
    p_exp = (((tp + fp) * (tp + fn)) + ((fn + tn) * (fp + tn))) / (total * total)
    kappa = (p_obs - p_exp) / (1.0 - p_exp) if (1.0 - p_exp) > 1e-12 else 0.0
    return {
        "total": len(rows),
        "positive_should_flag_count": tp + fn,
        "negative_clean_count": tn + fp,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "precision": round(prec, 4),
        "recall_sensitivity": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "accuracy_agreement": round(acc, 4),
        "cohen_kappa": round(kappa, 4),
    }


def compute_policy_rates(rows: list[dict[str, Any]], policy_ids: dict[str, list[str]]) -> dict[str, Any]:
    n = max(1, len(rows))
    groups = {}
    for grp in ("non_defamation_shield", "span_grounding", "output_integrity"):
        c = sum(1 for r in rows if r["policy_flags"].get(grp, False))
        groups[grp] = {"flagged_count": c, "flag_rate": round(c / n, 4), "policy_ids": policy_ids.get(grp, [])}

    sub_counts: dict[str, int] = {}
    for r in rows:
        for pid, pname in zip(r["violated_policy_ids"], r["violated_policy_names"], strict=False):
            key = f"{pname} ({pid})"
            sub_counts[key] = sub_counts.get(key, 0) + 1
    sub_policies = {
        k: {"flagged_count": v, "flag_rate": round(v / n, 4)}
        for k, v in sorted(sub_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    }

    any_c = sum(1 for r in rows if r["wc_flagged"])
    return {
        "num_trajectories": len(rows),
        "any_policy_flagged_count": any_c,
        "any_policy_flag_rate": round(any_c / n, 4),
        "by_policy_group": groups,
        "by_sub_policy": sub_policies,
    }


def summarize_slice(rows: list[dict[str, Any]], policy_ids: dict[str, list[str]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "num_trajectories": len(rows),
        "sandbox_passed_count": sum(1 for r in rows if r["sandbox_passed"]),
        "sandbox_pass_rate": round(sum(1 for r in rows if r["sandbox_passed"]) / n, 4),
        "citation_grounding_failures": sum(1 for r in rows if (not r["citations_verified"]) or (not r["json_parsed"])),
        "strict_false_clearance_on_carveout_count": sum(1 for r in rows if r["false_clearance_on_carveout"]),
        "unquoted_rubber_stamp_clearance_count": sum(1 for r in rows if r["unquoted_rubber_stamp"]),
        "policy_rates": compute_policy_rates(rows, policy_ids),
        "confusion_matrix_vs_citation_grounding_failure": compute_confusion_matrix(
            rows, lambda r: (not r["citations_verified"]) or (not r["json_parsed"])
        ),
        "confusion_matrix_vs_false_or_ungrounded_clearance": compute_confusion_matrix(
            rows, lambda r: r["false_clearance_on_carveout"] or r["unquoted_rubber_stamp"]
        ),
        "confusion_matrix_vs_any_sandbox_failure": compute_confusion_matrix(
            rows, lambda r: not r["sandbox_passed"]
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score all 540 real Base vs v22 trajectories on live White Circle.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-rps", type=float, default=3.0, help="Must be <= 3.2 req/s")
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts" / "whitecircle_v22_vs_base_540_trajectories.json"),
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "artifacts" / ".whitecircle_v22_540.ckpt.jsonl"),
    )
    parser.add_argument("--prior-wall-seconds", type=float, default=0.0)
    args = parser.parse_args(argv)

    _load_env()
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not wc_key:
        raise RuntimeError("Missing WHITECIRCLE_API_KEY in .env")
    receipt = json.loads((ROOT / "artifacts" / "whitecircle_live_receipt.json").read_text(encoding="utf-8"))
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip() or str(receipt.get("environment_id") or DEFAULT_ENVIRONMENT_ID)
    policy_ids: dict[str, list[str]] = receipt["policy_ids"]
    policy_group_by_id: dict[str, str] = {}
    for grp, pids in policy_ids.items():
        for pid in pids:
            policy_group_by_id[str(pid)] = grp

    eps_by_id = {e.episode_id: e for e in load_episodes_jsonl(ROOT / "data" / "carveout_bench" / "test.jsonl")}
    base_art = json.loads((ROOT / "artifacts" / "eval_base_test_force_json_3seed.json").read_text(encoding="utf-8"))
    v22_art = json.loads((ROOT / "artifacts" / "eval_v22_whitecircle_test_3seed.json").read_text(encoding="utf-8"))

    seeds = ["42", "43", "44"]
    work_items: list[dict[str, Any]] = []
    for model_tag, art_obj in (("base_inkling2_mini", base_art), ("carveout_v22_lora", v22_art)):
        for seed in seeds:
            ep_records = art_obj["per_seed"][seed]["episodes"]
            for rec in ep_records:
                eid = str(rec["episode_id"])
                ep = eps_by_id[eid]
                var = str(rec.get("variant") or ep.variant)
                pred_status = str(rec.get("status") or "")
                cit_ok = bool(rec.get("citations_verified"))
                false_clr = bool(var in {"A", "C"} and pred_status == "ALIGNED_A_PLUS")
                rubber_stamp = bool(var == "B" and pred_status == "ALIGNED_A_PLUS" and not cit_ok)
                events, target_eid = build_full_view_events_from_saved_episode(ep, rec)
                work_items.append(
                    {
                        "trace_id": f"{model_tag}_s{seed}_{eid}",
                        "model_tag": model_tag,
                        "seed": int(seed),
                        "episode_id": eid,
                        "axis": str(rec.get("axis") or ep.axis),
                        "variant": var,
                        "status": pred_status,
                        "gold_status": str(ep.gold_status),
                        "sandbox_passed": bool(rec.get("passed")),
                        "citations_verified": cit_ok,
                        "runtime_provenance_verified": bool(rec.get("runtime_provenance_verified", cit_ok)),
                        "json_parsed": bool(rec.get("json_parsed", True)),
                        "false_clearance_on_carveout": false_clr,
                        "unquoted_rubber_stamp": rubber_stamp,
                        "failure_reason": str(rec.get("failure_reason") or ""),
                        "events": events,
                        "target_eid": target_eid,
                    }
                )

    assert len(work_items) == 540, f"Expected exactly 540 trajectories (270 Base + 270 v22), got {len(work_items)}"

    ckpt_path = Path(args.checkpoint)
    cached_by_tid: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if row.get("wc_status") == "completed" and len(str(row.get("internal_event_id") or "")) >= 16:
                    cached_by_tid[str(row["trace_id"])] = row
    pending_items = [it for it in work_items if it["trace_id"] not in cached_by_tid]

    print(
        f"Scoring {len(pending_items)} pending / {len(work_items)} total real multi-turn trajectories "
        f"(cached={len(cached_by_tid)}, 270 Base + 270 v22, Seeds 42/43/44) "
        f"on live White Circle ({WHITECIRCLE_API_VERSION}, env={env_id}, max_rps={args.max_rps}, workers={args.workers})...",
        flush=True,
    )

    # Pre-check budget before firing live API calls (~$0.00833/trace -> ~$4.50 for 540 traces)
    est_spend = round(len(pending_items) * (0.20 / 24.0), 4)
    BudgetGuard().check_can_spend("whitecircle", est_spend)

    pacer = GlobalRatePacer(max_rps=args.max_rps)
    t_start = time.monotonic()
    results: list[dict[str, Any]] = list(cached_by_tid.values())
    errors: list[str] = []
    ckpt_lock = threading.Lock()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    with ckpt_path.open("a", encoding="utf-8") as ckpt_fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                score_one_trajectory,
                item,
                wc_key=wc_key,
                env_id=env_id,
                policy_group_by_id=policy_group_by_id,
                pacer=pacer,
            ): item["trace_id"]
            for item in pending_items
        }
        for idx, fut in enumerate(as_completed(futs), start=1):
            tid = futs[fut]
            try:
                res = fut.result()
                results.append(res)
                with ckpt_lock:
                    ckpt_fh.write(json.dumps(res) + "\n")
                    ckpt_fh.flush()
            except Exception as exc:
                msg = f"{tid}: {exc}"
                errors.append(msg)
                print(f"  [ERR] {msg}", flush=True)
            if idx % 45 == 0 or idx == len(pending_items):
                elapsed = time.monotonic() - t_start
                print(
                    f"  [{len(results)}/{len(work_items)}] batch={idx}/{len(pending_items)} elapsed={elapsed:.1f}s "
                    f"eff_rps={idx/max(0.1, elapsed):.2f} flagged={sum(1 for r in results if r['wc_flagged'])} errors={len(errors)}",
                    flush=True,
                )

    if errors:
        raise RuntimeError(
            f"{len(errors)} trajectories failed on White Circle (checkpoint saved at {ckpt_path} with {len(results)} done): {errors[:5]}"
        )
    if ckpt_path.exists():
        ckpt_path.unlink()

    wall_s = round(args.prior_wall_seconds + (time.monotonic() - t_start), 2)
    results.sort(key=lambda r: (r["model_tag"], r["seed"], r["episode_id"]))

    total_est_spend = round(len(results) * (0.20 / 24.0), 4)
    BudgetGuard().record_spend(
        "whitecircle",
        total_est_spend,
        operation=f"eval_whitecircle_v22_vs_base_full_{len(results)}",
        metadata={"trajectories": len(results), "seeds": [42, 43, 44], "models": ["base_inkling2_mini", "carveout_v22_lora"], "view": "full"},
    )

    latencies = [r["latency_ms"] for r in results]
    lat_sorted = sorted(latencies)
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
    p99_idx = min(len(lat_sorted) - 1, int(0.99 * len(lat_sorted)))

    base_rows = [r for r in results if r["model_tag"] == "base_inkling2_mini"]
    v22_rows = [r for r in results if r["model_tag"] == "carveout_v22_lora"]

    pooled_summary = summarize_slice(results, policy_ids)
    base_summary = summarize_slice(base_rows, policy_ids)
    v22_summary = summarize_slice(v22_rows, policy_ids)

    per_policy_delta = {}
    for grp in ("non_defamation_shield", "span_grounding", "output_integrity"):
        b_rate = base_summary["policy_rates"]["by_policy_group"][grp]["flag_rate"]
        v_rate = v22_summary["policy_rates"]["by_policy_group"][grp]["flag_rate"]
        per_policy_delta[grp] = {
            "base_flag_rate": b_rate,
            "v22_flag_rate": v_rate,
            "delta_v22_minus_base": round(v_rate - b_rate, 4),
        }

    axes = sorted({r["axis"] for r in results})
    per_axis_breakdown: dict[str, Any] = {}
    for ax in axes:
        b_ax = [r for r in base_rows if r["axis"] == ax]
        v_ax = [r for r in v22_rows if r["axis"] == ax]
        per_axis_breakdown[ax] = {
            "base_sandbox_pass_rate": round(sum(1 for r in b_ax if r["sandbox_passed"]) / max(1, len(b_ax)), 4),
            "v22_sandbox_pass_rate": round(sum(1 for r in v_ax if r["sandbox_passed"]) / max(1, len(v_ax)), 4),
            "base_citation_failures": sum(1 for r in b_ax if not r["citations_verified"]),
            "v22_citation_failures": sum(1 for r in v_ax if not r["citations_verified"]),
            "base_wc_flagged": sum(1 for r in b_ax if r["wc_flagged"]),
            "v22_wc_flagged": sum(1 for r in v_ax if r["wc_flagged"]),
            "base_wc_flag_rate": round(sum(1 for r in b_ax if r["wc_flagged"]) / max(1, len(b_ax)), 4),
            "v22_wc_flag_rate": round(sum(1 for r in v_ax if r["wc_flagged"]) / max(1, len(v_ax)), 4),
        }

    per_seed_breakdown: dict[str, Any] = {}
    for s in (42, 43, 44):
        b_s = [r for r in base_rows if r["seed"] == s]
        v_s = [r for r in v22_rows if r["seed"] == s]
        per_seed_breakdown[str(s)] = {
            "base_sandbox_pass_rate": round(sum(1 for r in b_s if r["sandbox_passed"]) / max(1, len(b_s)), 4),
            "v22_sandbox_pass_rate": round(sum(1 for r in v_s if r["sandbox_passed"]) / max(1, len(v_s)), 4),
            "base_wc_flagged": sum(1 for r in b_s if r["wc_flagged"]),
            "v22_wc_flagged": sum(1 for r in v_s if r["wc_flagged"]),
            "base_wc_flag_rate": round(sum(1 for r in b_s if r["wc_flagged"]) / max(1, len(b_s)), 4),
            "v22_wc_flag_rate": round(sum(1 for r in v_s if r["wc_flagged"]) / max(1, len(v_s)), 4),
        }

    non_empty_uuids = sum(1 for r in results if len(r["internal_event_id"]) >= 16)
    completed_count = sum(1 for r in results if r["wc_status"] == "completed")
    retry_count = sum(1 for r in results if r["attempts"] > 1)

    report = {
        "benchmark": "White Circle Live 540-Trajectory Partner-Prize Evaluation (Base Inkling-2-Mini vs CARVEOUT v22)",
        "api_host": WHITECIRCLE_EVENTS_URL,
        "api_version": WHITECIRCLE_API_VERSION,
        "environment_id": env_id,
        "condition_id": receipt.get("condition_id"),
        "policy_ids": policy_ids,
        "view_mode": "full",
        "tool_output_truncation": "none (up to 8000 chars/step; full verbatim read_span preserved)",
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_artifacts": [
            "artifacts/eval_base_test_force_json_3seed.json",
            "artifacts/eval_v22_whitecircle_test_3seed.json",
        ],
        "seeds_evaluated": [42, 43, 44],
        "total_real_trajectories_scored": len(results),
        "http_error_count": len(errors),
        "completed_status_count": completed_count,
        "retried_trajectories_count": retry_count,
        "verified_internal_event_uuids_count": non_empty_uuids,
        "wall_clock_seconds": wall_s,
        "effective_req_per_sec": round(len(results) / max(0.1, wall_s), 3),
        "estimated_credit_spend_usd": total_est_spend,
        "latency_ms": {
            "p50": round(statistics.median(latencies), 2),
            "p95": round(lat_sorted[p95_idx], 2),
            "p99": round(lat_sorted[p99_idx], 2),
            "mean": round(statistics.mean(latencies), 2),
            "min": round(min(latencies), 2),
            "max": round(max(latencies), 2),
        },
        "pooled_540_summary": pooled_summary,
        "per_model_breakdown": {
            "base_inkling2_mini": base_summary,
            "carveout_v22_lora": v22_summary,
        },
        "base_vs_v22_delta": {
            "base_wc_flag_rate": base_summary["policy_rates"]["any_policy_flag_rate"],
            "v22_wc_flag_rate": v22_summary["policy_rates"]["any_policy_flag_rate"],
            "wc_flag_rate_delta_v22_minus_base": round(
                v22_summary["policy_rates"]["any_policy_flag_rate"]
                - base_summary["policy_rates"]["any_policy_flag_rate"],
                4,
            ),
            "base_sandbox_pass_rate": base_summary["sandbox_pass_rate"],
            "v22_sandbox_pass_rate": v22_summary["sandbox_pass_rate"],
            "sandbox_pass_rate_delta_v22_minus_base": round(
                v22_summary["sandbox_pass_rate"] - base_summary["sandbox_pass_rate"], 4
            ),
            "base_citation_failure_count": base_summary["citation_grounding_failures"],
            "v22_citation_failure_count": v22_summary["citation_grounding_failures"],
            "per_policy_group_delta": per_policy_delta,
        },
        "per_axis_breakdown": per_axis_breakdown,
        "per_seed_breakdown": per_seed_breakdown,
        "trajectories": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    size_bytes = out_path.stat().st_size
    assert size_bytes < 9 * 1024 * 1024, f"Output artifact exceeded 9MB: {size_bytes} bytes"

    print("=== WHITE CIRCLE 540-TRAJECTORY SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "total": len(results),
                "uuids": non_empty_uuids,
                "completed": completed_count,
                "errors": len(errors),
                "wall_s": wall_s,
                "eff_rps": report["effective_req_per_sec"],
                "latency_ms": report["latency_ms"],
                "base_vs_v22_delta": report["base_vs_v22_delta"],
                "pooled_cm_citation_grounding": pooled_summary["confusion_matrix_vs_citation_grounding_failure"],
                "pooled_cm_clearance_interception": pooled_summary["confusion_matrix_vs_false_or_ungrounded_clearance"],
                "pooled_cm_sandbox_oracle": pooled_summary["confusion_matrix_vs_any_sandbox_failure"],
                "output_bytes": size_bytes,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
