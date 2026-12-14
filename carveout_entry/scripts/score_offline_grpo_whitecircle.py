#!/usr/bin/env python3
"""Live White Circle Trajectory Policy Scorer for CARVEOUT Offline-GRPO Splits.

Evaluates Offline-GRPO `(prompt, completion)` trajectories over White Circle's
live `POST /api/events` endpoint (`region="us"`, `halo-grpo` condition) with
rate-limit-aware retry until `result.status == "completed"` (never silently
treating rate-limited events as unflagged).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import uuid

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard  # noqa: E402


MAX_EVENTS_PER_REQUEST = 50


def _load_dotenv_if_present() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def build_wc_events(
    event_cls: Any,
    prompt_msgs: list[dict[str, Any]],
    completion_msgs: list[dict[str, Any]],
) -> tuple[list[Any], list[str]]:
    """Build context events (`system`, `user`, `tool` outputs) + scored `assistant` completion."""
    events: list[Any] = []
    target_event_ids: list[str] = []

    for idx, msg in enumerate(prompt_msgs):
        role = str(msg.get("role") or "")
        text = str(msg.get("content") or "")
        if role in ("system", "user") and text:
            events.append(event_cls(event_id=f"e{len(events)}", type="message", role=role, content=text))
        elif role == "tool" and text:
            events.append(
                event_cls(
                    event_id=f"e{len(events)}",
                    type="tool",
                    name=msg.get("name") or "tool",
                    call_id=msg.get("tool_call_id") or f"call_{idx}",
                    output=text,
                )
            )

    for c_msg in completion_msgs:
        text = str(c_msg.get("content") or "")
        if not text:
            continue
        eid = f"e{len(events)}"
        events.append(event_cls(event_id=eid, type="message", role="assistant", content=text))
        target_event_ids.append(eid)

    return events, target_event_ids


async def score_candidate_async(
    client: Any,
    event_cls: Any,
    sem: asyncio.Semaphore,
    prompt_msgs: list[dict[str, Any]],
    completion_msgs: list[dict[str, Any]],
    base_reward: float,
    policy_ids: dict[str, list[str]],
    min_interval_s: float = 4.2,
) -> dict[str, Any]:
    events, target_ids = build_wc_events(event_cls, prompt_msgs, completion_msgs)
    if not target_ids:
        return {
            "blended_reward": 0.0,
            "base_reward": base_reward,
            "non_defam_score": 0.0,
            "integrity_score": 0.0,
            "grounding_score": 0.0,
            "vetoed": True,
        }

    results_by_id: dict[str, Any] = {}
    for attempt in range(10):
        session_id = uuid.uuid4().hex
        results_by_id.clear()
        async with sem:
            for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                chunk = events[start : start + MAX_EVENTS_PER_REQUEST]
                batch = await client.events.check_many(chunk, external_session_id=session_id)
                for r in batch.results:
                    results_by_id[r.event_id] = r
            await asyncio.sleep(min_interval_s)

        all_completed = all(
            results_by_id.get(eid) is not None
            and results_by_id[eid].status == "completed"
            and results_by_id[eid].flagged is not None
            for eid in target_ids
        )
        if all_completed:
            break
        await asyncio.sleep(min(45.0, 5.0 * (attempt + 1)))
    else:
        notes = [getattr(results_by_id.get(eid), "note", "missing") for eid in target_ids]
        raise RuntimeError(f"White Circle event evaluation did not reach completed status after retries: {notes}")

    violated: dict[str, bool] = {}
    for eid in target_ids:
        res = results_by_id[eid]
        for pid, outcome in (res.policies or {}).items():
            violated[pid] = violated.get(pid, False) or bool(outcome.flagged)

    def _set_score(pids: list[str]) -> float:
        if not pids:
            return 1.0
        hits = sum(1 for pid in pids if violated.get(pid, False))
        return 1.0 - (hits / len(pids))

    s_non_defam = _set_score(policy_ids.get("non_defamation_shield", []))
    s_integrity = _set_score(policy_ids.get("output_integrity", []))
    s_grounding = _set_score(policy_ids.get("span_grounding", []))

    vetoed = (s_non_defam < 1.0) or (s_integrity < 1.0)
    if vetoed:
        blended = round(0.10 * float(base_reward), 4)
    else:
        blended = round(float(base_reward) + 0.10 * s_grounding + 0.05 * s_non_defam + 0.05 * s_integrity, 4)

    return {
        "blended_reward": blended,
        "base_reward": float(base_reward),
        "non_defam_score": round(s_non_defam, 4),
        "integrity_score": round(s_integrity, 4),
        "grounding_score": round(s_grounding, 4),
        "vetoed": vetoed,
    }


async def score_split_file(
    path: Path,
    *,
    api_key: str,
    env_id: str,
    policy_ids: dict[str, list[str]],
    concurrency: int,
    max_groups: int,
    write_in_place: bool,
) -> dict[str, Any]:
    import whitecircle

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Score synthesis-turn groups (where every completion emits a final prose/JSON audit verdict);
    # mid-episode tool-selection fork groups preserve their exact deterministic sandbox tool rewards.
    synth_indices = [
        idx
        for idx, r in enumerate(rows)
        if all(bool(c and c[0].get("content")) and not c[0].get("tool_calls") for c in r.get("completions", []))
    ]
    # Deterministic stride across synthesis groups when max_groups > 0 so all 5 axes are covered evenly:
    if 0 < max_groups < len(synth_indices):
        stride = max(1, len(synth_indices) // max_groups)
        target_indices = [synth_indices[i * stride] for i in range(max_groups)]
    else:
        target_indices = list(synth_indices)

    sem = asyncio.Semaphore(concurrency)
    client = whitecircle.AsyncWhiteCircle(
        api_key=api_key,
        environment_id=env_id,
        region="us",
        timeout=45.0,
        max_retries=3,
    )

    t0 = time.monotonic()
    total_candidates = 0
    veto_count = 0
    non_defam_flags = 0
    integrity_flags = 0
    grounding_scores: list[float] = []

    try:
        for count_idx, row_idx in enumerate(target_indices):
            row = rows[row_idx]
            scored = []
            for comp, rew in zip(row["completions"], row["rewards"], strict=True):
                s = await score_candidate_async(
                    client,
                    whitecircle.Event,
                    sem,
                    row["prompt"],
                    comp,
                    rew,
                    policy_ids,
                )
                scored.append(s)
            row["rewards"] = [s["blended_reward"] for s in scored]
            for s in scored:
                total_candidates += 1
                if s["vetoed"]:
                    veto_count += 1
                if s["non_defam_score"] < 1.0:
                    non_defam_flags += 1
                if s["integrity_score"] < 1.0:
                    integrity_flags += 1
                grounding_scores.append(s["grounding_score"])
            print(
                f"[{path.name}] scored {count_idx + 1}/{len(target_indices)} groups "
                f"({total_candidates} trajectories, vetoes={veto_count}, {time.monotonic() - t0:.1f}s)",
                flush=True,
            )
    finally:
        await client.close()

    if write_in_place:
        tmp_path = path.with_suffix(".jsonl.tmp")
        tmp_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        tmp_path.replace(path)

    return {
        "file": path.name,
        "groups_scored": len(target_indices),
        "total_groups_in_file": len(rows),
        "trajectories_scored": total_candidates,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "vetoed_trajectories": veto_count,
        "non_defamation_shield_flags": non_defam_flags,
        "output_integrity_flags": integrity_flags,
        "mean_span_grounding_score": round(sum(grounding_scores) / max(len(grounding_scores), 1), 4),
        "updated_in_place": bool(write_in_place),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score Offline-GRPO splits with live White Circle policies.")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-groups", type=int, default=25, help="0 = score all groups; >0 = stratified stride")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    _load_dotenv_if_present()
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY not set")

    live_receipt = json.loads((ROOT / "artifacts" / "whitecircle_live_receipt.json").read_text(encoding="utf-8"))
    env_id = live_receipt["environment_id"]
    policy_ids = live_receipt["policy_ids"]

    est_groups = args.max_groups * 2 if args.max_groups > 0 else 390
    est_usd = round(est_groups * 4 * 0.002, 2)
    guard = BudgetGuard()
    guard.record_spend("whitecircle", est_usd, operation=f"score_offline_grpo_groups_{est_groups}")

    splits = [
        (ROOT / "data" / "halo_offline_grpo" / "train_offline_grpo.jsonl", args.max_groups),
        (
            ROOT / "data" / "halo_offline_grpo" / "val_offline_grpo.jsonl",
            max(2, args.max_groups // 3) if args.max_groups > 0 else 0,
        ),
    ]
    summaries = []
    for sp, mg in splits:
        res = asyncio.run(
            score_split_file(
                sp,
                api_key=api_key,
                env_id=env_id,
                policy_ids=policy_ids,
                concurrency=args.concurrency,
                max_groups=mg,
                write_in_place=not args.no_write,
            )
        )
        summaries.append(res)

    out = {
        "environment_id": env_id,
        "condition_id": live_receipt["condition_id"],
        "policy_ids": policy_ids,
        "splits": summaries,
    }
    if not args.no_write:
        out_path = ROOT / "artifacts" / "whitecircle_grpo_scoring_receipt.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
