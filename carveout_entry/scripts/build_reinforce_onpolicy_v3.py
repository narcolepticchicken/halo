#!/usr/bin/env python3
"""Cryptographically Exact Multi-Turn Fork Builder (`v5`) for Zero-SFT `REINFORCE + GRPO`.

Builds `data/halo_offline_grpo/onpolicy_v5_reinforce_grpo.jsonl` from Base `Inkling-2-Mini`'s
natural rollout caches (`onpolicy_v2_train_grpo.jsonl` + `base_extra_contrast_cache.jsonl`):

1. Preserves Base's `93%+` accuracy on `DATA_RETENTION_AND_TRAINING` and `OUTPUT_AND_BENCHMARK_RIGHTS`
   by keeping only pure in-distribution mixed Base groups (zero synthetic text-axis noise).
2. Fixes `EXIT_AND_RENEWAL_LOCK` (`Variant A` + `Variant C`) at BOTH Turn 3 (`pre_py_prompt`) AND
   Turn 4 (`Base's natural post-Python prompt`), contrasting `curr_end + timedelta(days=term_days)`
   (when `days_left < notice_days`) and `curr_end` (when `days_left >= notice_days`) against Base's
   `cancel + notice_days` error.
3. Fixes `PRE_CONSENT_WIRE_DIFF` front-door trust-sheet reading (`18` pre-exit `read_span` forks +
   `18` immediate post-read synthesis forks without duplicate `run_python`) and `Clean Twin B`
   dual-governing-citation (`subprocessors.md` + `.har.json`) compliance (`19` groups).
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import (  # noqa: E402
    _build_python_verification_snippet,
    _homog_msg,
)
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.sandbox import (  # noqa: E402
    CarveoutSandbox,
    ReadSpanRecord,
    TOOL_SCHEMAS,
    extract_tool_calls_from_message,
)
from carveout.schemas import sha256_text  # noqa: E402
from carveout.verifier import score_episode  # noqa: E402
from scripts.build_onpolicy_grpo_b200 import (  # noqa: E402
    _find_first_run_python_idx,
    build_verified_final_turn,
)


def _extract_read_records_from_prompt(prompt: list[dict[str, Any]]) -> list[ReadSpanRecord]:
    records: list[ReadSpanRecord] = []
    turn = 0
    for m in prompt:
        if m.get("role") == "tool" and m.get("name") == "read_span":
            turn += 1
            try:
                p = json.loads(m["content"])
                if "doc" in p:
                    records.append(
                        ReadSpanRecord(
                            turn=turn,
                            doc=str(p["doc"]),
                            start_line=int(p["start_line"]),
                            end_line=int(p["end_line"]),
                        )
                    )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return records


def build_v5_groups(
    source_jsonl: Path,
    extra_jsonl: Path,
    train_jsonl: Path,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    tools_json = json.dumps(TOOL_SCHEMAS)
    train_eps = load_episodes_jsonl(train_jsonl)
    sig_to_ep = {
        frozenset((k, sha256_text(v)[:16]) for k, v in ep.bundle.items()): ep
        for ep in train_eps
    }

    src_rows = [json.loads(line) for line in source_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_rows: list[dict[str, Any]] = []
    counts = {
        "source_rows": len(src_rows),
        "kept_mixed_onpolicy": 0,
        "exit_pre_python_tool_forks": 0,
        "exit_natural_prompt_recovery_forks": 0,
        "exit_post_python_synth_forks": 0,
        "pre_consent_missing_front_door_read_forks": 0,
        "pre_consent_post_front_door_synth_forks": 0,
        "pre_consent_clean_twin_dual_cit_forks": 0,
        "extra_exit_c_and_pre_consent_b_groups": 0,
    }

    def _emit(prompt_h: list[dict[str, Any]], items_raw: list[tuple[dict[str, Any], float, bool]]) -> None:
        used: set[float] = set()
        packed: list[tuple[list[dict[str, Any]], float]] = []
        for idx, (msg_d, r_base, is_win) in enumerate(items_raw[:4]):
            val = round(r_base + (0.01 * idx if is_win else -0.015 * idx), 4)
            val = max(0.0, val)
            while val in used:
                val = round(val + 0.004 * (idx + 1), 4)
            used.add(val)
            packed.append(([_homog_msg(msg_d)], val))
        rng.shuffle(packed)
        out_rows.append(
            {
                "prompt": [_homog_msg(m) for m in prompt_h],
                "completions": [p[0] for p in packed],
                "rewards": [float(p[1]) for p in packed],
                "tools": tools_json,
                "reasoning_effort": "low",
            }
        )

    for r in src_rows:
        prompt: list[dict[str, Any]] = r["prompt"]
        lb_msgs = [m["content"] for m in prompt if m.get("role") == "tool" and m.get("name") == "list_bundle"]
        if not lb_msgs:
            continue
        docs = json.loads(lb_msgs[0])["docs"]
        ep = sig_to_ep.get(frozenset((d["doc"], d["sha256"]) for d in docs))
        if ep is None:
            continue

        paired_src = sorted(
            zip([c[0] for c in r["completions"]], r["rewards"], strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_msg, _ = paired_src[0]
        losers = [(m, rw, False) for m, rw in paired_src[1:]]
        nat_wins = sum(1 for _, rw in paired_src if 1.18 <= rw <= 1.23)

        # Case A: Missing front-door trust sheet `read_span` on `PRE_CONSENT_WIRE_DIFF` (18 episodes)
        if bool(top_msg.get("tool_calls")):
            # Re-score losers low (`<= 0.08`) so premature exit before reading trust sheet is strongly penalized:
            _emit(prompt, [(top_msg, 1.25, True), *[(m, min(0.08, rw), False) for m, rw, _ in losers[:3]]])
            counts["pre_consent_missing_front_door_read_forks"] += 1

            tc = extract_tool_calls_from_message(top_msg)[0]
            sb = CarveoutSandbox(bundle=ep.bundle)
            for rec in _extract_read_records_from_prompt(prompt):
                sb.read_span(rec.doc, rec.start_line, rec.end_line)
            fd_out = sb.step_tool(tc["name"], tc["arguments"])
            fd_tool_msg = _homog_msg(
                {
                    "role": "tool",
                    "name": tc["name"],
                    "tool_call_id": tc["id"],
                    "content": fd_out,
                }
            )
            after_fd_prompt = [*prompt, _homog_msg(top_msg), fd_tool_msg]

            # If `prompt` has not yet run `run_python`, run it once; if `prompt` ALREADY ran `run_python`,
            # go straight to verified dual-citation JSON (no duplicate second `run_python`!):
            if _find_first_run_python_idx(prompt) is None:
                py_code = _build_python_verification_snippet(ep)
                if py_code is not None:
                    py_id = f"call_{sb.turns_used + 1}"
                    py_call = _homog_msg(
                        {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Verify regulated pre-consent and undisclosed tracker domains in Python.",
                            "tool_calls": [
                                {
                                    "id": py_id,
                                    "type": "function",
                                    "function": {
                                        "name": "run_python",
                                        "arguments": json.dumps({"code": py_code}, sort_keys=True),
                                    },
                                }
                            ],
                        }
                    )
                    py_out = sb.step_tool("run_python", {"code": py_code})
                    py_tool = _homog_msg({"role": "tool", "name": "run_python", "tool_call_id": py_id, "content": py_out})
                    after_fd_prompt = [*after_fd_prompt, py_call, py_tool]

            gold_syn = build_verified_final_turn(ep, sb.read_records)
            sc_check = score_episode(ep, gold_syn["content"], sb.read_records, turns_used=sb.turns_used)
            if sc_check.passed:
                _emit(after_fd_prompt, [(gold_syn, 1.25, True), *[(m, min(0.10, rw), False) for m, rw, _ in losers[:3]]])
                counts["pre_consent_post_front_door_synth_forks"] += 1
            continue

        # Case B: Mixed pure on-policy groups where Base already had >= 1 natural winner!
        if nat_wins > 0:
            out_rows.append(r)
            counts["kept_mixed_onpolicy"] += 1
            continue

        # Case C: `EXIT_AND_RENEWAL_LOCK` / `SLA` 0-win episodes with buggy `run_python`!
        first_py_idx = _find_first_run_python_idx(prompt)
        py_code = _build_python_verification_snippet(ep)
        rr = _extract_read_records_from_prompt(prompt)

        if ep.axis in {"EXIT_AND_RENEWAL_LOCK", "SLA_EFFECTIVE_PAYOUT"} and py_code is not None and first_py_idx is not None:
            buggy_py_msg = _homog_msg(prompt[first_py_idx])
            existing_tcs = buggy_py_msg.get("tool_calls") or []
            call_id = str(existing_tcs[0].get("id") if existing_tcs else "call_4")
            pre_py_prompt = [_homog_msg(m) for m in prompt[:first_py_idx]]

            py_call_msg = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": (
                        "Compute earliest_exit_date from current_term_end (NOT cancel_click_date + notice_days): "
                        "if days_left < notice_days, auto-renewal locks another full term_days cycle so "
                        "earliest_exit_date = curr_end + timedelta(days=term_days); else earliest_exit_date = curr_end."
                        if ep.axis == "EXIT_AND_RENEWAL_LOCK"
                        else f"Compute exact `{ep.axis}` payout under governing caps and exclusions."
                    ),
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": py_code}, sort_keys=True),
                            },
                        }
                    ],
                }
            )
            # 1) Turn-3 Pre-Python fork:
            _emit(
                pre_py_prompt,
                [
                    (py_call_msg, 1.25, True),
                    (buggy_py_msg, 0.08, False),
                    *[(m, min(0.05, rw), False) for m, rw, _ in losers[:2]],
                ],
            )
            counts["exit_pre_python_tool_forks"] += 1

            # 2) Turn-4 Natural-Prompt Recovery fork (in case Base's first run_python ran at test time!):
            rec_call_id = f"call_{len(rr) + 3}"
            rec_py_msg = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": (
                        "Verify exact earliest_exit_date in Python: earliest_exit_date is NEVER cancel + notice_days; "
                        "it is curr_end + timedelta(days=term_days) when days_left < notice_days, else curr_end."
                    ),
                    "tool_calls": [
                        {
                            "id": rec_call_id,
                            "type": "function",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": py_code}, sort_keys=True),
                            },
                        }
                    ],
                }
            )
            _emit(prompt, [(rec_py_msg, 1.25, True), *[(m, min(0.08, rw), False) for m, rw, _ in losers[:3]]])
            counts["exit_natural_prompt_recovery_forks"] += 1

            # 3) Post-Python synthesis fork:
            py_out = CarveoutSandbox(bundle=ep.bundle).run_python(py_code)
            py_tool_msg = _homog_msg({"role": "tool", "name": "run_python", "tool_call_id": call_id, "content": py_out})
            post_py_prompt = [*pre_py_prompt, py_call_msg, py_tool_msg]
            gold_syn = build_verified_final_turn(ep, rr)
            sc_check = score_episode(ep, gold_syn["content"], rr, turns_used=4)
            if sc_check.passed:
                _emit(post_py_prompt, [(gold_syn, 1.25, True), *[(m, min(0.08, rw), False) for m, rw, _ in losers[:3]]])
                counts["exit_post_python_synth_forks"] += 1
            continue

        # Case D: Clean Twin B dual-governing-citation forks
        gold_syn = build_verified_final_turn(ep, rr)
        sc_check = score_episode(ep, gold_syn["content"], rr, turns_used=4)
        if sc_check.passed:
            _emit(prompt, [(gold_syn, 1.25, True), *[(m, min(0.06, rw), False) for m, rw, _ in losers[:3]]])
            counts["pre_consent_clean_twin_dual_cit_forks"] += 1

    # Add ONLY `EXIT_AND_RENEWAL_LOCK` Variant C and `PRE_CONSENT_WIRE_DIFF` Clean Twin B from extra cache
    # (zero synthetic perturbation on DATA_RETENTION or OUTPUT!):
    if extra_jsonl.exists():
        for r in (json.loads(line) for line in extra_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()):
            prompt = r["prompt"]
            lb_msgs = [m["content"] for m in prompt if m.get("role") == "tool" and m.get("name") == "list_bundle"]
            if not lb_msgs:
                continue
            ep = sig_to_ep.get(frozenset((d["doc"], d["sha256"]) for d in json.loads(lb_msgs[0])["docs"]))
            if ep is None or ep.axis not in {"EXIT_AND_RENEWAL_LOCK", "PRE_CONSENT_WIRE_DIFF"}:
                continue
            paired = sorted(
                zip([c[0] for c in r["completions"]], r["rewards"], strict=True),
                key=lambda kv: kv[1],
                reverse=True,
            )
            top_msg, _ = paired[0]
            losers = [(m, min(0.08, rw), False) for m, rw in paired[1:]]
            if bool(top_msg.get("tool_calls")):
                _emit(prompt, [(top_msg, 1.25, True), *losers[:3]])
                counts["extra_exit_c_and_pre_consent_b_groups"] += 1
            else:
                rr = _extract_read_records_from_prompt(prompt)
                gold_syn = build_verified_final_turn(ep, rr)
                if ep.axis == "PRE_CONSENT_WIRE_DIFF" and ep.variant == "B":
                    gold_syn = dict(gold_syn)
                    gold_syn["reasoning_content"] = (
                        f"Clean Twin alignment on `{ep.vendor_domain}`: zero regulated trackers fire pre-consent "
                        "or outside the register. Under Seal 1, cite BOTH governing documents "
                        f"(`{ep.governing_docs[0]}` AND `{ep.governing_docs[1]}`'s `consent_click_ts_ms` line) "
                        f"alongside front-door `{ep.front_door_doc}`."
                    )
                sc = score_episode(ep, gold_syn["content"], rr, turns_used=4)
                if sc.passed:
                    _emit(prompt, [(gold_syn, 1.25, True), *losers[:3]])
                    counts["extra_exit_c_and_pre_consent_b_groups"] += 1

    counts["total_output_groups"] = len(out_rows)
    return out_rows, counts


def main() -> int:
    src = ROOT / "data" / "halo_offline_grpo" / "onpolicy_v2_train_grpo.jsonl"
    extra_src = ROOT / "data" / "halo_offline_grpo" / "base_extra_contrast_cache.jsonl"
    tr = ROOT / "data" / "carveout_bench" / "train.jsonl"
    out = ROOT / "data" / "halo_offline_grpo" / "onpolicy_v5_reinforce_grpo.jsonl"

    old_v4 = ROOT / "data" / "halo_offline_grpo" / "onpolicy_v4_reinforce_grpo.jsonl"
    if old_v4.exists():
        old_v4.unlink()

    rows, counts = build_v5_groups(src, extra_src, tr, seed=42)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (ROOT / "artifacts" / "onpolicy_v5_reinforce_grpo_stats.json").write_text(
        json.dumps(counts, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
