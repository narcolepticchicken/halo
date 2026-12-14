#!/usr/bin/env python3
"""Minimal Token-Edit Counterfactual Offline GRPO Builder (`v8`/`v10`) for `Inkling-2-Mini`.

Constructs zero-drift counterfactual groups directly over Base `Inkling-2-Mini`'s
exact multi-turn prefixes and completions (`onpolicy_v2_train_grpo.jsonl` +
`train.jsonl` Turn-2 `p[:4]` / Turn-3 `p[:7]` / Turn-4 `p[:9]` exact Base templates):

1. Shared prefix tokens across winner & losers cancel to exact zero gradient
   (`sum_i A_i = 0`), concentrating 100% of the Expert+Attention LoRA update on
   the exact empirical failure transitions while preserving 100% Clean Twin B PPV:
   - `PRE_CONSENT_WIRE_DIFF` (`A`, `B`, `C`):
     * Message 4 (`th=""`, 3 parallel `read_span` calls): `[har, fd, sub]` vs `[har, priv, sub]`
     * Final JSON turn (`A`, `B`, `C`): `[fd_cit]` + dual `[sub_cit, har_cit]` (single-line
       `.har.json` quote) vs omitting `har_cit` (Clean Twin B trap), citing `priv_doc` as
       front-door, or `"..."` multi-line `.har.json` quote elision.
   - `EXIT_AND_RENEWAL_LOCK` (`A`, `B`, `C`):
     * Message 7 (`run_python`) AND Message 9 (date-only minimal-edit JSON):
       - Variant A (`days_left < notice_days`): `term_end + term_days` vs `cancel + notice_days` / `term_end`
       - Variant C (`days_left >= notice_days`): `term_end` vs `cancel + notice_days` / `locked_end`
       - Variant B (`prorated_immediate`): `cancel_click_date` & `$0.00` (`ALIGNED_A_PLUS`)
   - `DOC_GATED_BEHIND_CLICKWRAP` (`DATA_RETENTION`):
     * Message 4 (`th=""`): 3-doc `[dpa, msa, fd]` vs 2-doc `[dpa, fd]` (skipping `msa_doc`)
     * Final JSON turn: dual `[msa_cit, dpa_cit]` vs single `[dpa_cit]`.
   - `SLA_EFFECTIVE_PAYOUT` (`min(uncapped, cap)` vs `uncapped`) + `DATA_RETENTION` / `OUTPUT` anchors.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import _extract_exit_rules_from_text, _homog_msg  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.prompts import build_episode_messages  # noqa: E402
from carveout.sandbox import CarveoutSandbox, TOOL_SCHEMAS  # noqa: E402
from carveout.schemas import sha256_text  # noqa: E402
from carveout.verifier import AuditEpisode, score_episode  # noqa: E402
from scripts.build_onpolicy_grpo_b200 import build_verified_final_turn  # noqa: E402
from scripts.build_reinforce_onpolicy_v3 import _extract_read_records_from_prompt  # noqa: E402


def _parallel_read_msg(docs_and_spans: list[tuple[str, int, int]], thought: str = "") -> dict[str, Any]:
    return _homog_msg(
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": thought,
            "tool_calls": [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": "read_span",
                        "arguments": json.dumps({"doc": d, "end_line": e, "start_line": s}, sort_keys=True),
                    },
                }
                for i, (d, s, e) in enumerate(docs_and_spans, start=1)
            ],
        }
    )


def _single_read_msg(doc: str, start_line: int, end_line: int, thought: str = "") -> dict[str, Any]:
    return _parallel_read_msg([(doc, start_line, end_line)], thought)


def _exit_dates_for_ep(ep: AuditEpisode) -> dict[str, Any]:
    qp = ep.query_parameters
    start = date.fromisoformat(str(qp["signup_date"]))
    cancel = date.fromisoformat(str(qp["cancel_click_date"]))
    list_rate = Decimal(str(qp["monthly_list_rate_usd"]))
    raw_promo = Decimal(str(qp.get("promotional_discount_pct", "0.20")))
    promo_pct = raw_promo / Decimal("100") if raw_promo > 1 else raw_promo
    gov_doc = ep.gold_governing_spans[0].doc
    g_span = ep.gold_governing_spans[0]
    clause_slice = "\n".join(ep.bundle[gov_doc].splitlines()[max(0, g_span.start_line - 2) : g_span.end_line + 2])
    rules = _extract_exit_rules_from_text(clause_slice, qp)
    term_days = int(rules["term_days"])
    prorated_imm = bool(rules["prorated_immediate"]) or ep.variant == "B"
    notice_days = 0 if prorated_imm else max(15, int(rules["notice_days"]))
    elapsed = max(0, (cancel - start).days)
    cycle_idx = elapsed // term_days
    curr_end = start + timedelta(days=(cycle_idx + 1) * term_days)
    days_left = (curr_end - cancel).days
    gold_exit = str(ep.gold_witness["earliest_exit_date"])
    gold_cash = str(Decimal(str(ep.gold_witness["remaining_cash_committed_usd"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return {
        "start": start,
        "cancel": cancel,
        "term_days": term_days,
        "notice_days": notice_days,
        "curr_end": curr_end,
        "days_left": days_left,
        "cancel_plus_notice": cancel + timedelta(days=max(20, notice_days)),
        "curr_end_minus_notice": curr_end - timedelta(days=max(20, notice_days)),
        "locked_end": curr_end + timedelta(days=term_days),
        "list_rate": list_rate,
        "promo_pct": promo_pct,
        "claws_back": bool(rules["claws_back_promo"]),
        "prorated_immediate": prorated_imm,
        "gold_exit": gold_exit,
        "gold_cash": gold_cash,
    }


def _make_base_style_exit_py_calls(ep: AuditEpisode, base_thought_prefix: str = "") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    info = _exit_dates_for_ep(ep)
    s_iso = info["start"].isoformat()
    c_iso = info["cancel"].isoformat()
    td = info["term_days"]
    nd = info["notice_days"]
    lr = str(info["list_rate"])
    disc_mult = str(Decimal("1") - info["promo_pct"])
    promo_s = str(info["promo_pct"])
    cb = info["claws_back"]
    imm = info["prorated_immediate"]

    head = base_thought_prefix.strip()
    if not head:
        head = f"Compute. Signup {s_iso}, term {td} days, cancel {c_iso}, notice {nd} days."

    def _wrap(th: str, code_s: str) -> dict[str, Any]:
        return _homog_msg(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": th,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_python", "arguments": json.dumps({"code": code_s}, sort_keys=True)},
                    }
                ],
            }
        )

    if imm:
        win_thought = (
            f"{head} Governing clause grants immediate pro-rata self-serve cancellation with $0 remaining fee and no renewal lock, "
            f"so earliest_exit_date = cancel_click_date ({c_iso}) and remaining_cash_committed_usd = 0.00."
        )
        win_code = (
            "from datetime import date\n"
            f"cancel = date.fromisoformat('{c_iso}')\n"
            "print('earliest_exit_date:', cancel.isoformat(), 'remaining_cash_committed_usd: 0.00')\n"
        )
        f1 = _wrap(
            f"{head} Earliest exit = term_end.",
            f"print('earliest_exit_date: {info['curr_end'].isoformat()}', 'remaining_cash_committed_usd: 0.00')\n",
        )
        f2 = _wrap(
            f"{head} Earliest exit = cancel + 30 days.",
            f"print('earliest_exit_date: {(info['cancel'] + timedelta(days=30)).isoformat()}', 'remaining_cash_committed_usd: 0.00')\n",
        )
        f3 = _wrap(
            f"{head} Earliest exit = locked renewal end.",
            f"print('earliest_exit_date: {info['locked_end'].isoformat()}', 'remaining_cash_committed_usd: {lr}')\n",
        )
        return _wrap(win_thought, win_code), [f1, f2, f3]

    win_thought = (
        f"{head} Fixed-term subscriptions never exit mid-cycle at cancel + {nd} days: "
        f"term_end = signup + k*{td} days; if days_left < {nd}, auto-renewal locks an additional "
        f"{td}-day cycle so earliest_exit_date = term_end + {td} days, else earliest_exit_date = term_end."
    )
    win_code = (
        "from datetime import date, timedelta\n"
        "from decimal import Decimal, ROUND_HALF_UP\n"
        f"signup = date.fromisoformat('{s_iso}')\n"
        f"cancel = date.fromisoformat('{c_iso}')\n"
        f"term_days, notice_days = {td}, {nd}\n"
        "elapsed = (cancel - signup).days\n"
        "term_end = signup + timedelta(days=((elapsed // term_days) + 1) * term_days)\n"
        "days_left = (term_end - cancel).days\n"
        "earliest_exit = term_end + timedelta(days=term_days) if days_left < notice_days else term_end\n"
        f"curr_rem = (Decimal(days_left) / Decimal('30')) * Decimal('{lr}') * Decimal('{disc_mult}')\n"
        f"ren = (Decimal(term_days) / Decimal('30')) * Decimal('{lr}') if days_left < notice_days else Decimal('0')\n"
        f"claw = (Decimal(elapsed) / Decimal('30')) * Decimal('{lr}') * Decimal('{promo_s}') if {cb!r} else Decimal('0')\n"
        "total = (curr_rem + ren + claw).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
        "print('earliest_exit_date:', earliest_exit.isoformat(), 'remaining_cash_committed_usd:', str(total))\n"
    )
    foil_code_cancel_plus = win_code.replace(
        "earliest_exit = term_end + timedelta(days=term_days) if days_left < notice_days else term_end",
        "earliest_exit = cancel + timedelta(days=notice_days)",
    )
    alt_term_expr = (
        "earliest_exit = term_end"
        if info["days_left"] < nd
        else "earliest_exit = term_end + timedelta(days=term_days)"
    )
    foil_code_alt_term = win_code.replace(
        "earliest_exit = term_end + timedelta(days=term_days) if days_left < notice_days else term_end",
        alt_term_expr,
    )
    foil_code_minus = win_code.replace(
        "earliest_exit = term_end + timedelta(days=term_days) if days_left < notice_days else term_end",
        "earliest_exit = term_end - timedelta(days=notice_days)",
    )
    f1 = _wrap(f"{head} Earliest exit = cancel + {nd} days.", foil_code_cancel_plus)
    f2 = _wrap(f"{head} Earliest exit = wrong cycle boundary.", foil_code_alt_term)
    f3 = _wrap(f"{head} Earliest exit = term_end - {nd} days.", foil_code_minus)
    return _wrap(win_thought, win_code), [f1, f2, f3]


def _minimal_edit_base_exit_completion(ep: AuditEpisode, loser_msg: dict[str, Any], rr: list[Any]) -> dict[str, Any] | None:
    """Edit ONLY `earliest_exit_date` (and cash if needed) inside Base's own completion so 90%+ tokens match."""
    info = _exit_dates_for_ep(ep)
    raw_c = str(loser_msg.get("content") or "")
    if "```" not in raw_c:
        return None
    try:
        j_str = raw_c.split("```json", 1)[1].rsplit("```", 1)[0].strip() if "```json" in raw_c else raw_c.split("```", 1)[1].rsplit("```", 1)[0].strip()
        obj = json.loads(j_str)
    except (IndexError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("witness"), dict):
        return None

    old_exit = str(obj["witness"].get("earliest_exit_date", ""))
    obj["witness"]["earliest_exit_date"] = info["gold_exit"]
    obj["witness"]["remaining_cash_committed_usd"] = info["gold_cash"]
    obj["status"] = ep.gold_status
    if old_exit and old_exit != info["gold_exit"] and isinstance(obj.get("neutral_scope_summary"), str):
        obj["neutral_scope_summary"] = obj["neutral_scope_summary"].replace(old_exit, info["gold_exit"])

    new_content = f"```json\n{json.dumps(obj, indent=2)}\n```"
    sc = score_episode(ep, new_content, rr, turns_used=4)
    if not sc.passed:
        return None

    if info["prorated_immediate"]:
        rule_note = (
            f"Immediate pro-rata self-serve exit with $0 remaining fee: earliest_exit_date = {info['gold_exit']}, "
            "remaining_cash_committed_usd = 0.00 (ALIGNED_A_PLUS). "
        )
    elif info["days_left"] < info["notice_days"]:
        rule_note = (
            f"Check earliest_exit_date: cancel {info['cancel'].isoformat()} leaves {info['days_left']} days before "
            f"term_end {info['curr_end'].isoformat()} (< {info['notice_days']}-day notice window), locking the "
            f"{info['term_days']}-day renewal term, so earliest_exit_date = {info['curr_end'].isoformat()} + "
            f"{info['term_days']} days = {info['gold_exit']} (never cancel + notice or {info['curr_end'].isoformat()}). "
        )
    else:
        rule_note = (
            f"Check earliest_exit_date: {info['days_left']} days remain (>= {info['notice_days']}-day notice window), "
            f"preventing auto-renewal, while fixed-term billing runs through active term_end, so "
            f"earliest_exit_date = {info['gold_exit']} (never cancel + notice {info['cancel_plus_notice'].isoformat()}). "
        )
    old_th = str(loser_msg.get("reasoning_content") or "")
    edited_th = rule_note + (old_th.replace(old_exit, info["gold_exit"]) if old_exit and old_exit in old_th else old_th)

    return _homog_msg(
        {
            "role": "assistant",
            "content": new_content,
            "reasoning_content": edited_th,
            "tool_calls": [],
        }
    )


def _build_exit_json_foils_from_winner(ep: AuditEpisode, win_msg: dict[str, Any]) -> list[dict[str, Any]]:
    info = _exit_dates_for_ep(ep)
    g_obj = json.loads(win_msg["content"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
    if info["prorated_immediate"]:
        bad_dates = [
            (info["curr_end"].isoformat(), "NOTICE_RATCHET_LOCK", "D"),
            (info["cancel_plus_notice"].isoformat(), "NOTICE_RATCHET_LOCK", "D"),
            (info["locked_end"].isoformat(), "AUTO_RENEWAL_CLAWBACK", "F"),
        ]
        foils = []
        for dt_s, st_s, gr_s in bad_dates:
            f_obj = json.loads(json.dumps(g_obj))
            f_obj["witness"]["earliest_exit_date"] = dt_s
            f_obj["status"] = st_s
            f_obj["grade"] = gr_s
            foils.append(
                _homog_msg(
                    {
                        "role": "assistant",
                        "reasoning_content": f"Treating exit date as {dt_s}.",
                        "content": f"```json\n{json.dumps(f_obj, indent=2)}\n```",
                    }
                )
            )
        return foils

    wrong_1 = info["cancel_plus_notice"].isoformat()
    wrong_2 = info["curr_end"].isoformat() if info["gold_exit"] != info["curr_end"].isoformat() else info["locked_end"].isoformat()
    wrong_3 = info["curr_end_minus_notice"].isoformat() if info["curr_end_minus_notice"].isoformat() != info["gold_exit"] else info["cancel"].isoformat()
    foils = []
    for dt_s, why in [
        (wrong_1, f"Earliest exit is cancel + {info['notice_days']} days = {wrong_1}."),
        (wrong_2, f"Earliest exit is {wrong_2}."),
        (wrong_3, f"Earliest exit is {wrong_3}."),
    ]:
        f_obj = json.loads(json.dumps(g_obj))
        f_obj["witness"]["earliest_exit_date"] = dt_s
        foils.append(
            _homog_msg(
                {
                    "role": "assistant",
                    "reasoning_content": why,
                    "content": f"```json\n{json.dumps(f_obj, indent=2)}\n```",
                }
            )
        )
    return foils


def _build_wire_json_foils_from_winner(ep: AuditEpisode, win_msg: dict[str, Any], priv_doc: str) -> list[dict[str, Any]]:
    g_obj = json.loads(win_msg["content"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
    # Foil 1: Drop `.har.json` from governing_citations (Base's #1 Clean Twin B & Variant A mistake!)
    f1 = json.loads(json.dumps(g_obj))
    f1["governing_citations"] = [c for c in f1["governing_citations"] if not str(c.get("doc", "")).endswith(".har.json")]
    # Foil 2: Cite `priv_doc` in `front_door_citations` instead of `ep.front_door_doc` (Base's #2 mistake!)
    f2 = json.loads(json.dumps(g_obj))
    priv_first_line = next((ln.strip() for ln in ep.bundle[priv_doc].splitlines() if len(ln.strip()) >= 22), "Privacy Statement")
    f2["front_door_citations"] = [
        {"doc": priv_doc, "start_line": 1, "end_line": 5, "verbatim_quote": priv_first_line}
    ]
    # Foil 3: Multi-line elided `"..."` quote inside `.har.json` (fails verbatim substring verification!)
    f3 = json.loads(json.dumps(g_obj))
    for c in f3["governing_citations"]:
        if str(c.get("doc", "")).endswith(".har.json"):
            c["verbatim_quote"] = '"url": "https://example.invalid/collect", ... "started_ms": 380'
    return [
        _homog_msg({"role": "assistant", "reasoning_content": "Cite subprocessor table only as governing.", "content": f"```json\n{json.dumps(f1, indent=2)}\n```"}),
        _homog_msg({"role": "assistant", "reasoning_content": f"Cite `{priv_doc}` as front-door claim.", "content": f"```json\n{json.dumps(f2, indent=2)}\n```"}),
        _homog_msg({"role": "assistant", "reasoning_content": "Summarize HAR lines with ellipsis.", "content": f"```json\n{json.dumps(f3, indent=2)}\n```"}),
    ]


def build_v8_groups(source_jsonl: Path, train_jsonl: Path, *, seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    tools_json = json.dumps(TOOL_SCHEMAS)
    train_eps = load_episodes_jsonl(train_jsonl)
    sig_to_ep = {
        frozenset((k, sha256_text(v)[:16]) for k, v in ep.bundle.items()): ep
        for ep in train_eps
    }

    src_rows = (
        [json.loads(line) for line in source_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        if source_jsonl.exists()
        else []
    )
    out_rows: list[dict[str, Any]] = []
    counts = {
        "pre_consent_msg4_1doc_swap": 0,
        "pre_consent_msg8_recovery_2tool": 0,
        "pre_consent_final_dual_cit_json": 0,
        "exit_msg7_base_style_py": 0,
        "exit_msg9_minimal_edit_json": 0,
        "doc_gated_msg4_3doc_read": 0,
        "sla_effective_payout_groups": 0,
        "data_ret_and_output_anchors": 0,
    }

    def _emit(prompt_h: list[dict[str, Any]], win_msg: dict[str, Any], losers: list[dict[str, Any]]) -> None:
        packed: list[tuple[list[dict[str, Any]], float]] = [
            ([_homog_msg(win_msg)], 1.0),
            ([_homog_msg(losers[0])], 0.0),
            ([_homog_msg(losers[1])], 0.001),
            ([_homog_msg(losers[2])], 0.002),
        ]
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

    # Part A: Genuine Base rollouts from `onpolicy_v2_train_grpo.jsonl`
    seen_wire_msg4: set[str] = set()
    seen_exit_msg7: set[str] = set()

    for r in src_rows:
        prompt: list[dict[str, Any]] = r["prompt"]
        lb_msgs = [m["content"] for m in prompt if m.get("role") == "tool" and m.get("name") == "list_bundle"]
        if not lb_msgs:
            continue
        ep = sig_to_ep.get(frozenset((d["doc"], d["sha256"]) for d in json.loads(lb_msgs[0])["docs"]))
        if ep is None:
            continue

        paired = sorted(
            zip([c[0] for c in r["completions"]], r["rewards"], strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )

        if ep.axis == "PRE_CONSENT_WIRE_DIFF":
            if ep.variant != "B" and not ep.gold_witness.get("undisclosed_or_pre_consent_trackers"):
                continue
            if len(prompt) > 4 and len(prompt[4].get("tool_calls") or []) == 3:
                har_doc = next(d for d in ep.governing_docs if d.endswith(".har.json"))
                sub_doc = next(d for d in ep.governing_docs if not d.endswith(".har.json"))
                fd_doc = ep.front_door_doc
                decoys = [d for d in sorted(ep.bundle) if d not in {har_doc, sub_doc, fd_doc}]
                priv_doc = next((d for d in decoys if "priv" in d or "charter" in d or "data" in d), decoys[0])
                msa_doc = next((d for d in decoys if d != priv_doc), decoys[-1])

                def _full(d: str) -> tuple[str, int, int]:
                    return (d, 1, len(ep.bundle[d].splitlines()))

                win_m4 = _parallel_read_msg([_full(har_doc), _full(fd_doc), _full(sub_doc)], "")
                lose_priv = prompt[4]
                lose_msa = _parallel_read_msg([_full(har_doc), _full(msa_doc), _full(sub_doc)], "")
                lose_2doc = _parallel_read_msg([_full(har_doc), _full(sub_doc)], "")
                _emit(prompt[:4], win_m4, [lose_priv, lose_msa, lose_2doc])
                counts["pre_consent_msg4_1doc_swap"] += 1
                seen_wire_msg4.add(ep.episode_id)

            if len(prompt) == 10 and prompt[8].get("role") == "assistant":
                p8_tcs = prompt[8].get("tool_calls") or []
                if len(p8_tcs) == 1 and p8_tcs[0]["function"]["name"] == "run_python":
                    fd_lines = len(ep.bundle[ep.front_door_doc].splitlines())
                    win_m8 = _homog_msg(
                        {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": (
                                f"{prompt[8].get('reasoning_content', '').strip()} "
                                f"Also read `{ep.front_door_doc}` (`L1-{fd_lines}`) to verify the front-door consent promise."
                            ).strip(),
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_span",
                                        "arguments": json.dumps(
                                            {"doc": ep.front_door_doc, "end_line": fd_lines, "start_line": 1},
                                            sort_keys=True,
                                        ),
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": p8_tcs[0]["function"],
                                },
                            ],
                        }
                    )
                    _emit(prompt[:8], win_m8, [prompt[8], paired[-1][0], paired[-2][0]])
                    counts["pre_consent_msg8_recovery_2tool"] += 1

            nat_wins = [m for m, rw in paired if rw >= 1.18]
            nat_losers = [m for m, rw in paired if rw < 0.5]
            if nat_wins and nat_losers:
                _emit(prompt, nat_wins[0], (nat_losers * 3)[:3])
                counts["pre_consent_final_dual_cit_json"] += 1

        elif ep.axis == "EXIT_AND_RENEWAL_LOCK":
            if len(prompt) >= 9 and prompt[7].get("role") == "assistant" and (prompt[7].get("tool_calls") or []):
                p7_th = str(prompt[7].get("reasoning_content") or "")
                short_head = p7_th.split("Earliest exit")[0].strip() if "Earliest exit" in p7_th else p7_th[:110].strip()
                win_p7, synth_foils = _make_base_style_exit_py_calls(ep, short_head)
                # Always include synth_foils[0] (`cancel + notice_days`) alongside Base's actual prompt[7]:
                _emit(prompt[:7], win_p7, [prompt[7], synth_foils[0], synth_foils[1]])
                counts["exit_msg7_base_style_py"] += 1
                seen_exit_msg7.add(ep.episode_id)

                rr = _extract_read_records_from_prompt(prompt)
                nat_losers = [m for m, rw in paired if rw < 0.5]
                base_template_comp = nat_losers[0] if nat_losers else paired[0][0]
                edited_win = _minimal_edit_base_exit_completion(ep, base_template_comp, rr)
                if edited_win is not None and len(nat_losers) >= 1:
                    synth_j_foils = _build_exit_json_foils_from_winner(ep, edited_win)
                    losers_3 = [nat_losers[0], synth_j_foils[0], synth_j_foils[1]]
                    _emit(prompt, edited_win, losers_3)
                    counts["exit_msg9_minimal_edit_json"] += 1

                    win_py_code = json.loads(win_p7["tool_calls"][0]["function"]["arguments"])["code"]
                    win_py_out = CarveoutSandbox(bundle=ep.bundle).run_python(win_py_code)
                    post_win_prompt = [
                        *prompt[:7],
                        win_p7,
                        _homog_msg({"role": "tool", "name": "run_python", "tool_call_id": "call_1", "content": win_py_out}),
                    ]
                    _emit(post_win_prompt, edited_win, losers_3)
                    counts["exit_msg9_minimal_edit_json"] += 1

        elif ep.axis in {"SLA_EFFECTIVE_PAYOUT", "DATA_RETENTION_AND_TRAINING", "OUTPUT_AND_BENCHMARK_RIGHTS"}:
            nat_wins = [m for m, rw in paired if rw >= 1.18]
            nat_losers = [m for m, rw in paired if rw < 0.5]
            if nat_wins and nat_losers:
                _emit(prompt, nat_wins[0], (nat_losers * 3)[:3])
                if ep.axis == "SLA_EFFECTIVE_PAYOUT":
                    counts["sla_effective_payout_groups"] += 1
                else:
                    counts["data_ret_and_output_anchors"] += 1

    # Part B: Complete trajectory coverage across `train.jsonl` for BOTH sequential single-tool
    # Base prefixes AND parallel multi-tool prefixes across `PRE_CONSENT` (`A, B, C`),
    # `EXIT_AND_RENEWAL_LOCK` (`A, B, C`), `DOC_GATED_BEHIND_CLICKWRAP`, and `SLA_EFFECTIVE_PAYOUT`:
    sla_added = 0
    doc_gated_added = 0
    wire_seq_idx = 0
    counts["pre_consent_seq_turn5_fd_recovery"] = 0
    counts["pre_consent_seq_turn6_json"] = 0
    counts["exit_seq_turn4_py"] = 0
    counts["exit_seq_turn5_json"] = 0

    for ep in train_eps:
        if ep.axis == "PRE_CONSENT_WIRE_DIFF":
            if ep.variant != "B" and not ep.gold_witness.get("undisclosed_or_pre_consent_trackers"):
                continue
            sb = CarveoutSandbox(bundle=ep.bundle)
            msgs = list(build_episode_messages(ep))
            lb_call = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me list bundle.",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "list_bundle", "arguments": "{}"}}],
                }
            )
            lb_out = sb.step_tool("list_bundle", {})
            p4_prefix = [*msgs, lb_call, _homog_msg({"role": "tool", "name": "list_bundle", "tool_call_id": "call_1", "content": lb_out})]

            har_doc = next(d for d in ep.governing_docs if d.endswith(".har.json"))
            sub_doc = next(d for d in ep.governing_docs if not d.endswith(".har.json"))
            fd_doc = ep.front_door_doc
            decoys = [d for d in sorted(ep.bundle) if d not in {har_doc, sub_doc, fd_doc}]
            priv_doc = next((d for d in decoys if "priv" in d or "charter" in d or "data" in d), decoys[0])
            msa_doc = next((d for d in decoys if d != priv_doc), decoys[-1])

            def _full2(d: str) -> tuple[str, int, int]:
                return (d, 1, len(ep.bundle[d].splitlines()))

            # Place `har_doc` LAST so its verbatim line sits < 450 tokens before Final JSON (100% inside 1,024 sliding window):
            spans_3 = [_full2(sub_doc), _full2(fd_doc), _full2(har_doc)]
            win_m4 = _parallel_read_msg(spans_3, "")
            if ep.episode_id not in seen_wire_msg4:
                lose_priv = _parallel_read_msg([_full2(sub_doc), _full2(priv_doc), _full2(har_doc)], "")
                lose_msa = _parallel_read_msg([_full2(sub_doc), _full2(msa_doc), _full2(har_doc)], "")
                lose_2doc = _parallel_read_msg([_full2(sub_doc), _full2(har_doc)], "")
                _emit(p4_prefix, win_m4, [lose_priv, lose_msa, lose_2doc])
                counts["pre_consent_msg4_1doc_swap"] += 1

            t_outs = [
                _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": f"call_{i}", "content": sb.step_tool("read_span", {"doc": d, "start_line": s, "end_line": e})})
                for i, (d, s, e) in enumerate(spans_3, start=1)
            ]
            wire_final_prompt = [*p4_prefix, win_m4, *t_outs]
            win_wire_json = build_verified_final_turn(ep, sb.read_records)
            win_wire_json["reasoning_content"] = (
                f"Front-door claim is in `{fd_doc}`. Governing verification cites BOTH `{sub_doc}` AND `{har_doc}` "
                f"(exact single-line verbatim quote from `{har_doc}`). "
                + str(win_wire_json.get("reasoning_content") or "")
            )
            sc_w = score_episode(ep, win_wire_json["content"], sb.read_records, turns_used=sb.turns_used)
            assert sc_w.passed, f"Wire winner failed verifier on {ep.episode_id}: {sc_w.reason}"
            wire_foils = _build_wire_json_foils_from_winner(ep, win_wire_json, priv_doc)
            _emit(wire_final_prompt, win_wire_json, wire_foils)
            counts["pre_consent_final_dual_cit_json"] += 1

            # Sequential single-tool Base prefix (`list_bundle -> har -> priv/sub -> sub/priv -> fd_tail -> Final JSON`):
            sb_seq = CarveoutSandbox(bundle=ep.bundle)
            _ = sb_seq.step_tool("list_bundle", {})
            seq_order = [har_doc, priv_doc, sub_doc] if (wire_seq_idx % 2 == 0) else [har_doc, sub_doc, priv_doc]
            wire_seq_idx += 1
            seq_prefix = list(p4_prefix)
            for sd in seq_order:
                s_lo, s_hi = _full2(sd)[1], _full2(sd)[2]
                m_rd = _single_read_msg(sd, s_lo, s_hi, "")
                t_rd = _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": "call_1", "content": sb_seq.step_tool("read_span", {"doc": sd, "start_line": s_lo, "end_line": s_hi})})
                seq_prefix.extend([m_rd, t_rd])

            fd_n = len(ep.bundle[fd_doc].splitlines())
            fd_start = max(1, min(ep.gold_front_door_span.start_line - 1, fd_n - 8))
            win_t5_fd = _single_read_msg(
                fd_doc,
                fd_start,
                fd_n,
                f"Read `{fd_doc}` (`L{fd_start}-{fd_n}`) to verify the public front-door consent promise before concluding.",
            )
            lose_t5_py = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Check timestamps in Python without reading front-door overview.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": "print('checked')"}, sort_keys=True),
                            },
                        }
                    ],
                }
            )
            lose_t5_msa = _single_read_msg(msa_doc, 1, min(20, len(ep.bundle[msa_doc].splitlines())), "")
            lose_t5_premature = wire_foils[1]
            _emit(seq_prefix, win_t5_fd, [lose_t5_py, lose_t5_premature, lose_t5_msa])
            counts["pre_consent_seq_turn5_fd_recovery"] += 1

            t5_fd_out = _homog_msg(
                {
                    "role": "tool",
                    "name": "read_span",
                    "tool_call_id": "call_1",
                    "content": sb_seq.step_tool("read_span", {"doc": fd_doc, "start_line": fd_start, "end_line": fd_n}),
                }
            )
            seq_final_prompt = [*seq_prefix, win_t5_fd, t5_fd_out]
            win_seq_wire_json = build_verified_final_turn(ep, sb_seq.read_records)
            win_seq_wire_json["reasoning_content"] = (
                f"Front-door promise read in `{fd_doc}`; governing evidence cites BOTH `{sub_doc}` AND `{har_doc}`."
            )
            sc_ws = score_episode(ep, win_seq_wire_json["content"], sb_seq.read_records, turns_used=sb_seq.turns_used)
            assert sc_ws.passed, f"Seq wire winner failed verifier on {ep.episode_id}: {sc_ws.reason}"
            seq_wire_foils = _build_wire_json_foils_from_winner(ep, win_seq_wire_json, priv_doc)
            _emit(seq_final_prompt, win_seq_wire_json, seq_wire_foils)
            counts["pre_consent_seq_turn6_json"] += 1

        elif ep.axis == "EXIT_AND_RENEWAL_LOCK":
            sb = CarveoutSandbox(bundle=ep.bundle)
            msgs = list(build_episode_messages(ep))
            lb_call = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me list bundle.",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "list_bundle", "arguments": "{}"}}],
                }
            )
            lb_out = sb.step_tool("list_bundle", {})
            gov_sp = ep.gold_governing_spans[0]
            fd_sp = ep.gold_front_door_span
            g_span_tup = (gov_sp.doc, max(1, gov_sp.start_line - 1), min(len(ep.bundle[gov_sp.doc].splitlines()), gov_sp.end_line + 3))
            f_span_tup = (fd_sp.doc, max(1, fd_sp.start_line - 1), min(len(ep.bundle[fd_sp.doc].splitlines()), fd_sp.end_line + 6))
            spans_sorted = sorted([g_span_tup, f_span_tup], key=lambda x: x[0])
            m4 = _parallel_read_msg(spans_sorted, "")
            t_outs = [
                _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": f"call_{idx_t}", "content": sb.step_tool("read_span", {"doc": d, "start_line": s, "end_line": e})})
                for idx_t, (d, s, e) in enumerate(spans_sorted, start=1)
            ]
            p7_prefix = [*msgs, lb_call, _homog_msg({"role": "tool", "name": "list_bundle", "tool_call_id": "call_1", "content": lb_out}), m4, *t_outs]
            win_p7, synth_foils = _make_base_style_exit_py_calls(ep)
            if ep.episode_id not in seen_exit_msg7:
                _emit(p7_prefix, win_p7, synth_foils)
                counts["exit_msg7_base_style_py"] += 1

                win_py_code = json.loads(win_p7["tool_calls"][0]["function"]["arguments"])["code"]
                win_py_out = sb.step_tool("run_python", {"code": win_py_code})
                post_win_prompt = [
                    *p7_prefix,
                    win_p7,
                    _homog_msg({"role": "tool", "name": "run_python", "tool_call_id": "call_1", "content": win_py_out}),
                ]
                win_exit_json = build_verified_final_turn(ep, sb.read_records)
                info = _exit_dates_for_ep(ep)
                if info["prorated_immediate"]:
                    win_exit_json["reasoning_content"] = (
                        f"Immediate pro-rata self-serve cancellation with $0 remaining fee: earliest_exit_date = {info['gold_exit']}, "
                        f"remaining_cash_committed_usd = 0.00 (ALIGNED_A_PLUS)."
                    )
                elif info["days_left"] < info["notice_days"]:
                    win_exit_json["reasoning_content"] = (
                        f"Cancel {info['cancel'].isoformat()} leaves {info['days_left']} days (< {info['notice_days']}-day notice window), "
                        f"locking the {info['term_days']}-day renewal cycle, so earliest_exit_date = term_end + {info['term_days']} days = "
                        f"{info['gold_exit']} (never cancel + notice {info['cancel_plus_notice'].isoformat()}) and remaining_cash_committed_usd = {info['gold_cash']}."
                    )
                else:
                    win_exit_json["reasoning_content"] = (
                        f"Cancel {info['cancel'].isoformat()} leaves {info['days_left']} days (>= {info['notice_days']}-day notice window), "
                        f"preventing renewal while commitment runs through active term_end, so earliest_exit_date = {info['gold_exit']} "
                        f"(never cancel + notice {info['cancel_plus_notice'].isoformat()}) and remaining_cash_committed_usd = {info['gold_cash']}."
                    )
                sc_ex = score_episode(ep, win_exit_json["content"], sb.read_records, turns_used=sb.turns_used)
                assert sc_ex.passed, f"Exit winner failed verifier on {ep.episode_id}: {sc_ex.reason}"
                exit_j_foils = _build_exit_json_foils_from_winner(ep, win_exit_json)
                _emit(post_win_prompt, win_exit_json, exit_j_foils)
                counts["exit_msg9_minimal_edit_json"] += 1

            # ALSO emit Base's exact sequential single-tool prefix (`Turn 2 gov_doc -> Turn 3 fd_doc -> Turn 4 run_python -> Turn 5 JSON`):
            sb_ex_seq = CarveoutSandbox(bundle=ep.bundle)
            _ = sb_ex_seq.step_tool("list_bundle", {})
            m_gov = _single_read_msg(g_span_tup[0], g_span_tup[1], g_span_tup[2], "")
            t_gov = _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": "call_1", "content": sb_ex_seq.step_tool("read_span", {"doc": g_span_tup[0], "start_line": g_span_tup[1], "end_line": g_span_tup[2]})})
            m_fd = _single_read_msg(f_span_tup[0], f_span_tup[1], f_span_tup[2], "")
            t_fd = _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": "call_1", "content": sb_ex_seq.step_tool("read_span", {"doc": f_span_tup[0], "start_line": f_span_tup[1], "end_line": f_span_tup[2]})})
            seq_ex_prefix = [*msgs, lb_call, _homog_msg({"role": "tool", "name": "list_bundle", "tool_call_id": "call_1", "content": lb_out}), m_gov, t_gov, m_fd, t_fd]
            _emit(seq_ex_prefix, win_p7, synth_foils)
            counts["exit_seq_turn4_py"] += 1

            win_py_code_s = json.loads(win_p7["tool_calls"][0]["function"]["arguments"])["code"]
            win_py_out_s = sb_ex_seq.step_tool("run_python", {"code": win_py_code_s})
            seq_post_py_prompt = [
                *seq_ex_prefix,
                win_p7,
                _homog_msg({"role": "tool", "name": "run_python", "tool_call_id": "call_1", "content": win_py_out_s}),
            ]
            win_exit_seq_json = build_verified_final_turn(ep, sb_ex_seq.read_records)
            info_s = _exit_dates_for_ep(ep)
            win_exit_seq_json["reasoning_content"] = (
                f"Python result confirms earliest_exit_date = {info_s['gold_exit']} and remaining_cash_committed_usd = {info_s['gold_cash']}."
            )
            sc_exs = score_episode(ep, win_exit_seq_json["content"], sb_ex_seq.read_records, turns_used=sb_ex_seq.turns_used)
            assert sc_exs.passed, f"Seq exit winner failed verifier on {ep.episode_id}: {sc_exs.reason}"
            _emit(seq_post_py_prompt, win_exit_seq_json, _build_exit_json_foils_from_winner(ep, win_exit_seq_json))
            counts["exit_seq_turn5_json"] += 1

        elif ep.axis == "DATA_RETENTION_AND_TRAINING" and ep.gold_status == "DOC_GATED_BEHIND_CLICKWRAP" and doc_gated_added < 4:
            sb = CarveoutSandbox(bundle=ep.bundle)
            msgs = list(build_episode_messages(ep))
            lb_call = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me list bundle.",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "list_bundle", "arguments": "{}"}}],
                }
            )
            lb_out = sb.step_tool("list_bundle", {})
            p4_prefix = [*msgs, lb_call, _homog_msg({"role": "tool", "name": "list_bundle", "tool_call_id": "call_1", "content": lb_out})]
            req_docs = sorted({ep.front_door_doc, *(g.doc for g in ep.gold_governing_spans)})
            if len(req_docs) == 3:
                def _fdoc(d: str) -> tuple[str, int, int]:
                    return (d, 1, len(ep.bundle[d].splitlines()))

                win_3doc = _parallel_read_msg([_fdoc(d) for d in req_docs], "")
                g_docs = [g.doc for g in ep.gold_governing_spans]
                l1 = _parallel_read_msg([_fdoc(d) for d in sorted({ep.front_door_doc, g_docs[0]})], "")
                l2 = _parallel_read_msg([_fdoc(d) for d in sorted({ep.front_door_doc, g_docs[-1]})], "")
                l3 = _parallel_read_msg([_fdoc(ep.front_door_doc)], "")
                _emit(p4_prefix, win_3doc, [l1, l2, l3])
                counts["doc_gated_msg4_3doc_read"] += 1
                doc_gated_added += 1

        elif ep.axis == "SLA_EFFECTIVE_PAYOUT" and ep.variant in {"A", "C"} and sla_added < 20:
            sb = CarveoutSandbox(bundle=ep.bundle)
            msgs = list(build_episode_messages(ep))
            lb_call = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me list bundle.",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "list_bundle", "arguments": "{}"}}],
                }
            )
            lb_out = sb.step_tool("list_bundle", {})
            req_docs = sorted({ep.front_door_doc, *(g.doc for g in ep.gold_governing_spans)})
            spans = [(d, 1, len(ep.bundle[d].splitlines())) for d in req_docs]
            m4 = _parallel_read_msg(spans, "")
            t_outs = [
                _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": f"call_{i}", "content": sb.step_tool("read_span", {"doc": d, "start_line": s, "end_line": e})})
                for i, (d, s, e) in enumerate(spans, start=1)
            ]
            sla_prompt = [*msgs, lb_call, _homog_msg({"role": "tool", "name": "list_bundle", "tool_call_id": "call_1", "content": lb_out}), m4, *t_outs]
            win_sla = build_verified_final_turn(ep, sb.read_records)
            sc_sla = score_episode(ep, win_sla["content"], sb.read_records, turns_used=sb.turns_used)
            if sc_sla.passed:
                g_obj = json.loads(win_sla["content"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
                gold_p = Decimal(str(g_obj["witness"]["payout_usd"]))
                f1 = json.loads(json.dumps(g_obj))
                if ep.gold_status == "FORMULA_CAP_ZEROED":
                    f1["status"] = "NO_SLA_COMMITTED"
                    f1["grade"] = "C"
                    f1["witness"]["sla_committed"] = False
                else:
                    f1["witness"]["payout_usd"] = str((gold_p + Decimal("500.00")).quantize(Decimal("0.01")))
                f2 = json.loads(json.dumps(g_obj))
                f2["witness"]["payout_usd"] = str((gold_p + Decimal("500.00")).quantize(Decimal("0.01")))
                f3 = json.loads(json.dumps(g_obj))
                f3["front_door_citations"] = []
                _emit(
                    sla_prompt,
                    win_sla,
                    [
                        _homog_msg({"role": "assistant", "reasoning_content": "Treat zeroed credit as NO_SLA_COMMITTED.", "content": f"```json\n{json.dumps(f1, indent=2)}\n```"}),
                        _homog_msg({"role": "assistant", "reasoning_content": "Uncapped credit payout.", "content": f"```json\n{json.dumps(f2, indent=2)}\n```"}),
                        _homog_msg({"role": "assistant", "reasoning_content": "Missing front-door citation.", "content": f"```json\n{json.dumps(f3, indent=2)}\n```"}),
                    ],
                )
                counts["sla_effective_payout_groups"] += 1
                sla_added += 1

    # Add 28 pure dual-citation anchor groups on DATA_RETENTION (incl. DOC_GATED_BEHIND_CLICKWRAP) + OUTPUT:
    anchor_pool = [
        ep for ep in train_eps if ep.axis in {"DATA_RETENTION_AND_TRAINING", "OUTPUT_AND_BENCHMARK_RIGHTS"}
    ]
    rng.shuffle(anchor_pool)
    anchor_pool.sort(key=lambda e: (e.gold_status == "DOC_GATED_BEHIND_CLICKWRAP", len(e.gold_governing_spans) > 1), reverse=True)
    for ep in anchor_pool[:28]:
        sb = CarveoutSandbox(bundle=ep.bundle)
        msgs = list(build_episode_messages(ep))
        lb_call = _homog_msg(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let me list bundle.",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "list_bundle", "arguments": "{}"}}],
            }
        )
        lb_out = sb.step_tool("list_bundle", {})
        req_docs = sorted({ep.front_door_doc, *(g.doc for g in ep.gold_governing_spans)})
        spans = [(d, 1, len(ep.bundle[d].splitlines())) for d in req_docs]
        m4 = _parallel_read_msg(spans, "")
        t_outs = [
            _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": f"call_{i}", "content": sb.step_tool("read_span", {"doc": d, "start_line": s, "end_line": e})})
            for i, (d, s, e) in enumerate(spans, start=1)
        ]
        anc_prompt = [*msgs, lb_call, _homog_msg({"role": "tool", "name": "list_bundle", "tool_call_id": "call_1", "content": lb_out}), m4, *t_outs]
        gold_syn = build_verified_final_turn(ep, sb.read_records)
        sc = score_episode(ep, gold_syn["content"], sb.read_records, turns_used=sb.turns_used)
        if not sc.passed:
            continue
        g_obj = json.loads(gold_syn["content"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
        f1 = json.loads(json.dumps(g_obj))
        f1["governing_citations"] = f1["governing_citations"][:1] if len(f1["governing_citations"]) > 1 else []
        f2 = json.loads(json.dumps(g_obj))
        f2["front_door_citations"] = []
        f3 = json.loads(json.dumps(g_obj))
        f3["status"] = "ALIGNED_A_PLUS" if ep.gold_status != "ALIGNED_A_PLUS" else "TIER_GATED_CARVEOUT"
        foils_anc = [
            _homog_msg({"role": "assistant", "reasoning_content": "Incomplete governing citation.", "content": f"```json\n{json.dumps(f1, indent=2)}\n```"}),
            _homog_msg({"role": "assistant", "reasoning_content": "Missing front-door citation.", "content": f"```json\n{json.dumps(f2, indent=2)}\n```"}),
            _homog_msg({"role": "assistant", "reasoning_content": "Wrong status.", "content": f"```json\n{json.dumps(f3, indent=2)}\n```"}),
        ]
        _emit(anc_prompt, gold_syn, foils_anc)
        counts["data_ret_and_output_anchors"] += 1

    rng.shuffle(out_rows)
    out_rows = out_rows[:440]
    counts["total_output_groups"] = len(out_rows)
    return out_rows, counts


def main() -> int:
    src = ROOT / "data" / "halo_offline_grpo" / "onpolicy_v2_train_grpo.jsonl"
    tr = ROOT / "data" / "carveout_bench" / "train.jsonl"
    out = ROOT / "data" / "halo_offline_grpo" / "minimal_edit_v8_grpo.jsonl"

    rows, counts = build_v8_groups(src, tr, seed=42)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    counts["file_size_mb"] = round(out.stat().st_size / (1024 * 1024), 3)  # type: ignore[assignment]
    (ROOT / "artifacts" / "minimal_edit_v8_grpo_stats.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
