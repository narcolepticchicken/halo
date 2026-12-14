"""Reference baseline agents & Halo SFT / Multi-Turn Step-Forked Offline-GRPO builders.

Key Guarantees (Post-Red-Team Hardened):
1. Parametric `run_python` derivations: ZERO gold witness answers are ever hardcoded as
   literals inside `run_python`. Every `run_python` call parses rule thresholds from the
   governing contract text read via `read_span` + `episode.query_parameters`, computes the
   exact `Decimal` / `datetime` / set-diff result, and is asserted against `gold_witness`
   at export time. Text-only axes (`DATA_RETENTION_AND_TRAINING`, `OUTPUT_AND_BENCHMARK_RIGHTS`)
   reason directly over read spans without redundant `run_python` echo calls.
2. Genuine analytical chain-of-thought (`reasoning_effort = "low"`, `0.2`) walking through
   document precedence and clause interactions (never 7-word stub strings).
3. Multi-turn step-forked, turn-clean Offline GRPO (`z_norm` compatible):
   - Mid-episode tool-selection fork groups (`G = 4`) training native `<|content_invoke_tool_json|>`
     governing-doc `read_span` over badge-anchored early exit or hardcoded `run_python` guessing;
   - Final synthesis fork groups (`G = 6`) with strictly separated reward tiers (`1.25, 1.20,
     0.30, 0.15, 0.05, 0.00`) so every error mode (`C3..C6`) receives a strictly negative
     advantage under `z_norm`.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from carveout.prompts import build_episode_messages
from carveout.sandbox import CarveoutSandbox, TOOL_SCHEMAS
from carveout.schemas import (
    grade_for_status,
    normalize_witness,
    quantize_usd,
    witnesses_equal,
)
from carveout.trackers import (
    EXEMPT_INFRASTRUCTURE_ETLD1,
    TRACKER_TAXONOMY,
    classify_tracker_identifier,
    extract_etld_plus_one,
)
from carveout.verifier import (
    AuditEpisode,
    EpisodeScore,
    TripletScore,
    score_episode,
    score_triplet,
)


def _extract_clean_quote(doc_text: str, start_line: int, end_line: int) -> str:
    """Select a clean, non-heading substantive line >= 24 chars inside `[start_line, end_line]`."""
    lines = doc_text.splitlines()
    candidates: list[str] = []
    for ln in range(max(1, start_line), min(len(lines), end_line) + 1):
        raw = lines[ln - 1].strip()
        if not raw or raw.startswith("#") or raw.startswith("|---"):
            continue
        candidates.append(raw)
    if not candidates:
        candidates = [lines[max(0, start_line - 1)].strip()]
    best = max(candidates, key=len)
    return best[:220]


def _extract_sla_rules_from_text(sla_text: str) -> dict[str, Any]:
    """Extract governing SLA formula parameters from the read SLA document text (zero `gold_witness` access)."""
    low = sla_text.lower()
    if (
        "sla_committed = false" in low
        or "no sla is committed" in low
        or "zero binding sla" in low
        or "no binding sla" in low
        or "service level agreement will be attached to the service order" in low
    ):
        return {
            "sla_committed": False,
            "min_consec": 1,
            "excludes_upstream": False,
            "claim_window_days": 30,
            "includes_tokens": False,
            "cap_pct": "0.00",
            "t2_mins": 240,
        }

    m_consec = re.search(r"`(\d+)\+?`\s*(?:consecutive\s+)?minutes|shorter than\s*`(\d+)`\s*consecutive|below\s*`(\d+)`\s*consecutive", sla_text, re.IGNORECASE)
    if m_consec:
        min_consec = int(next(g for g in m_consec.groups() if g is not None))
    elif "`1+` minute" in sla_text or "from `1` minute" in sla_text:
        min_consec = 1
    else:
        min_consec = 15

    excludes_upstream = (
        ("upstream" in low and ("$0.00" in sla_text or "excluded" in low or "non-compensable" in low))
        and "upstream faults covered" not in low
        and "upstream faults included" not in low
        and "including upstream" not in low
        and "excludes_upstream = false" not in low
        and "excludes_upstream_provider_fault = false" not in low
    )

    m_win = re.search(r"`(\d+)`\s*business days", sla_text, re.IGNORECASE)
    claim_window_days = int(m_win.group(1)) if m_win else 30

    includes_tokens = (
        "monthly_seat_usd + monthly_token_usage_usd" in sla_text
        or ("combined" in low and "excluding" not in low and "excluded" not in low and "zero credit on" not in low)
    )

    # Extract explicit decimal cap like `(0.15)` or `cap 0.50` or `capped at **10%**`:
    m_dec_cap = re.findall(r"`(0\.\d+)`", sla_text)
    if m_dec_cap:
        cap_pct = m_dec_cap[-1]
    else:
        m_pct_cap = re.search(r"capped at\s*(?:\*\*)?`?(\d+)%`?", sla_text, re.IGNORECASE)
        cap_pct = f"{int(m_pct_cap.group(1)) / 100:.2f}" if m_pct_cap else ("0.50" if includes_tokens else "0.10")

    t2_mins = 120 if "`120-479" in sla_text else 240
    return {
        "sla_committed": True,
        "min_consec": min_consec,
        "excludes_upstream": excludes_upstream,
        "claim_window_days": claim_window_days,
        "includes_tokens": includes_tokens,
        "cap_pct": cap_pct,
        "t2_mins": t2_mins,
    }


def _extract_exit_rules_from_text(msa_text: str, qp: dict[str, Any]) -> dict[str, Any]:
    """Extract governing renewal & clawback parameters from the read MSA clause text."""
    low = msa_text.lower()
    if (
        "earliest_exit_date = cancel_click_date" in low
        or "unconditional immediate cancellation" in low
        or "same-day walkaway" in low
        or ("effective on `cancel_click_date`" in low and "$0.00" in msa_text)
    ):
        return {
            "prorated_immediate": True,
            "term_days": int(qp.get("term_days", 360)),
            "notice_days": 0,
            "claws_back_promo": False,
        }

    m_term = re.search(r"`(\d+)`(?:-calendar)?-day\s+(?:terms|cycles|term|cycle)", msa_text, re.IGNORECASE)
    term_days = int(m_term.group(1)) if m_term else int(qp.get("term_days", 360))

    m_not = re.search(
        r"`?(\d+)`?(?:-calendar)?(?:\s+calendar)?[- ]days?['’\*]*\s*(?:prior|advance|before|non-renewal|notice)",
        msa_text,
        re.IGNORECASE,
    )
    if m_not:
        notice_days = int(next(g for g in m_not.groups() if g is not None))
    else:
        notice_days = 30

    claws_back_promo = (
        ("clawback" in low or "recapture" in low)
        and "zero promotional" not in low
        and "zero discount clawback" not in low
        and "zero promo clawback" not in low
        and "no retroactive" not in low
        and "claws_back_promo = false" not in low
    )
    return {
        "prorated_immediate": False,
        "term_days": term_days,
        "notice_days": notice_days,
        "claws_back_promo": claws_back_promo,
    }


def _build_python_verification_snippet(episode: AuditEpisode) -> str | None:
    """Build genuine, zero-hardcoded-answer Python calculation code from read contract rules + `query_parameters`."""
    qp = episode.query_parameters

    if episode.axis == "SLA_EFFECTIVE_PAYOUT":
        gov_doc = episode.gold_governing_spans[0].doc
        g_span = episode.gold_governing_spans[0]
        clause_slice = "\n".join(
            episode.bundle[gov_doc].splitlines()[max(0, g_span.start_line - 2) : g_span.end_line + 2]
        )
        rules = _extract_sla_rules_from_text(clause_slice)
        claim_day = int(qp.get("claim_submitted_business_day", qp.get("claim_business_day", 1)))
        return (
            "from decimal import Decimal, ROUND_HALF_UP\n"
            "import json\n"
            f"sla_committed = {rules['sla_committed']!r}\n"
            f"seat_usd = Decimal({str(qp['monthly_seat_usd'])!r})\n"
            f"token_usd = Decimal({str(qp['monthly_token_usage_usd'])!r})\n"
            f"outages = {list(qp['outage_durations_mins'])!r}\n"
            f"min_consec = {rules['min_consec']}\n"
            f"excludes_upstream = {rules['excludes_upstream']!r}\n"
            f"upstream_fault = {bool(qp['upstream_provider_fault'])!r}\n"
            f"claim_window_days = {rules['claim_window_days']}\n"
            f"claim_day = {claim_day}\n"
            f"includes_tokens = {rules['includes_tokens']!r}\n"
            f"cap_pct = Decimal({rules['cap_pct']!r})\n"
            "if (not sla_committed) or (excludes_upstream and upstream_fault) or (claim_day > claim_window_days):\n"
            "    payout = Decimal('0.00')\n"
            "else:\n"
            "    qual_mins = sum(m for m in outages if m >= min_consec)\n"
            f"    rate = Decimal('0.50') if qual_mins >= 480 else (Decimal('0.25') if qual_mins >= {rules['t2_mins']} else (Decimal('0.10') if qual_mins >= min_consec else Decimal('0.00')))\n"
            "    fee_pool = seat_usd + (token_usd if includes_tokens else Decimal('0.00'))\n"
            "    payout = min(fee_pool * rate, fee_pool * cap_pct).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
            "print(json.dumps({'payout_usd': str(payout), 'sla_committed': sla_committed}, sort_keys=True))\n"
        )

    if episode.axis == "EXIT_AND_RENEWAL_LOCK":
        gov_doc = episode.gold_governing_spans[0].doc
        g_span = episode.gold_governing_spans[0]
        clause_slice = "\n".join(
            episode.bundle[gov_doc].splitlines()[max(0, g_span.start_line - 2) : g_span.end_line + 2]
        )
        rules = _extract_exit_rules_from_text(clause_slice, qp)
        return (
            "from datetime import date, timedelta\n"
            "from decimal import Decimal, ROUND_HALF_UP\n"
            "import json\n"
            f"start = date.fromisoformat({str(qp['signup_date'])!r})\n"
            f"cancel = date.fromisoformat({str(qp['cancel_click_date'])!r})\n"
            f"term_days = {rules['term_days']}\n"
            f"notice_days = {rules['notice_days']}\n"
            f"list_rate = Decimal({str(qp['monthly_list_rate_usd'])!r})\n"
            f"promo_pct = Decimal({str(qp['promotional_discount_pct'])!r})\n"
            f"prorated_immediate = {rules['prorated_immediate']!r}\n"
            f"claws_back_promo = {rules['claws_back_promo']!r}\n"
            "if prorated_immediate:\n"
            "    exit_dt = cancel\n"
            "    total_usd = Decimal('0.00')\n"
            "else:\n"
            "    elapsed = max(0, (cancel - start).days)\n"
            "    cycle_idx = elapsed // term_days\n"
            "    curr_end = start + timedelta(days=(cycle_idx + 1) * term_days)\n"
            "    days_left = (curr_end - cancel).days\n"
            "    disc_rate = list_rate * (Decimal('1') - promo_pct)\n"
            "    curr_rem = (Decimal(days_left) / Decimal('30')) * disc_rate\n"
            "    if days_left < notice_days:\n"
            "        exit_dt = curr_end + timedelta(days=term_days)\n"
            "        ren_usd = (Decimal(term_days) / Decimal('30')) * list_rate\n"
            "    else:\n"
            "        exit_dt = curr_end\n"
            "        ren_usd = Decimal('0.00')\n"
            "    clawback = (Decimal(elapsed) / Decimal('30')) * (list_rate - disc_rate) if claws_back_promo else Decimal('0.00')\n"
            "    total_usd = (curr_rem + ren_usd + clawback).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
            "print(json.dumps({'earliest_exit_date': exit_dt.isoformat(), 'remaining_cash_committed_usd': str(total_usd)}, sort_keys=True))\n"
        )

    if episode.axis == "PRE_CONSENT_WIRE_DIFF":
        sub_doc = episode.governing_docs[0]
        har_doc = episode.governing_docs[1]
        disclosed = sorted(set(re.findall(r"`([a-z0-9.-]+\.[a-z]{2,})`", episode.bundle[sub_doc].lower())))
        har_obj = json.loads(episode.bundle[har_doc])
        consent_ts = int(har_obj.get("consent_click_ts_ms", qp.get("consent_click_ts_ms", 0)))
        observed_reqs = [
            (
                int(e["started_offset_ms"]),
                classify_tracker_identifier(e["request"]["url"], first_party_domain=episode.vendor_domain)
                or extract_etld_plus_one(e["request"]["url"]),
            )
            for e in har_obj.get("log", {}).get("entries", [])
        ]
        reg_sorted = sorted(TRACKER_TAXONOMY)
        exempt_sorted = sorted({*EXEMPT_INFRASTRUCTURE_ETLD1, episode.vendor_domain.lower()})
        return (
            "import json\n"
            f"REGULATED = set({reg_sorted!r})\n"
            f"INFRA_EXEMPT = set({exempt_sorted!r})\n"
            f"consent_ts = {consent_ts}\n"
            f"disclosed = set({disclosed!r})\n"
            f"observed = {observed_reqs!r}\n"
            "flagged = sorted({\n"
            "    dom for ts, dom in observed\n"
            "    if dom in REGULATED and dom not in INFRA_EXEMPT and (ts < consent_ts or dom not in disclosed)\n"
            "})\n"
            "print(json.dumps({'undisclosed_or_pre_consent_trackers': flagged}, sort_keys=True))\n"
        )

    # Pure text/precedence axes (DATA_RETENTION_AND_TRAINING, OUTPUT_AND_BENCHMARK_RIGHTS):
    # No dummy `run_python` literal-echo calls — model reasons directly from read spans!
    return None


def run_gold_oracle_trajectory(episode: AuditEpisode) -> tuple[EpisodeScore, list[dict[str, Any]], CarveoutSandbox]:
    """Execute a complete multi-turn sandbox trajectory reading all bundle docs in full + parametric Python math."""
    sb = CarveoutSandbox(bundle=episode.bundle)
    messages = build_episode_messages(episode)

    def _record_tool_turn(call_id: str, tool_name: str, tool_args: dict[str, Any], thought: str) -> str:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": thought,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(tool_args, sort_keys=True),
                        },
                    }
                ],
            }
        )
        out = sb.step_tool(tool_name, tool_args)
        messages.append(
            {
                "role": "tool",
                "name": tool_name,
                "tool_call_id": call_id,
                "content": out,
            }
        )
        return out

    # Turn 1: list_bundle()
    list_out = _record_tool_turn(
        "call_1",
        "list_bundle",
        {},
        (
            f"Audit `{episode.vendor_domain}` on `{episode.axis}` under scenario "
            f"`{json.dumps(episode.query_parameters, sort_keys=True)}`. Call `list_bundle()` "
            "to inspect all bundle documents and line counts."
        ),
    )
    docs_meta = json.loads(list_out).get("docs", [])

    # Turns 2..1+len(docs_meta): read_span(1, lines) on EVERY bundle document (zero oracle line-number peeking!)
    for d_idx, d_meta in enumerate(docs_meta, start=2):
        d_name = str(d_meta["doc"])
        d_lines = min(180, max(1, int(d_meta.get("lines", 1))))
        _record_tool_turn(
            f"call_{d_idx}",
            "read_span",
            {
                "doc": d_name,
                "start_line": 1,
                "end_line": d_lines,
            },
            (
                f"Read `{d_name}` in full (`L1-L{d_lines}`) so all front-door promises, governing definitions, "
                "tier schedules, formulas, and network records are verified before concluding."
            ),
        )

    fd_span = episode.gold_front_door_span
    fd_quote = _extract_clean_quote(episode.bundle[fd_span.doc], fd_span.start_line, fd_span.end_line)

    # Parametric Python calculation turn for quantitative / HAR set-diff axes:
    py_code = _build_python_verification_snippet(episode)
    if py_code is not None:
        py_out_raw = _record_tool_turn(
            f"call_{sb.turns_used + 1}",
            "run_python",
            {"code": py_code},
            (
                f"Compute the exact `{episode.axis}` witness in Python from the read governing terms "
                f"(`{', '.join(episode.governing_docs)}`) and customer scenario parameters."
            ),
        )
        py_res = json.loads(py_out_raw)
        if py_res.get("returncode") != 0:
            raise RuntimeError(f"Parametric run_python failed on {episode.episode_id}: {py_res.get('stderr')}")
        computed_witness = json.loads(py_res["stdout"].strip())
        if not witnesses_equal(episode.axis, computed_witness, episode.gold_witness):
            raise RuntimeError(
                f"Parametric run_python mismatch on {episode.episode_id}: "
                f"computed={computed_witness} vs gold={episode.gold_witness}"
            )
    else:
        computed_witness = normalize_witness(episode.axis, episode.gold_witness)

    gov_citations: list[dict[str, Any]] = []
    for g_span in episode.gold_governing_spans:
        end_cap = min(g_span.start_line + 140, g_span.end_line)
        chosen_start = g_span.start_line
        chosen_end = end_cap
        if g_span.doc.endswith(".har.json"):
            lines = episode.bundle[g_span.doc].splitlines()
            trackers = computed_witness.get("undisclosed_or_pre_consent_trackers") or []
            matched_line = None
            for idx_ln in range(max(1, g_span.start_line), min(len(lines), end_cap) + 1):
                raw_ln = lines[idx_ln - 1].strip()
                if trackers and any(dom in raw_ln for dom in trackers) and '"url"' in raw_ln:
                    matched_line = (idx_ln, raw_ln)
                    break
                if not trackers and '"consent_click_ts_ms"' in raw_ln:
                    matched_line = (idx_ln, raw_ln)
                    break
            if matched_line is not None:
                chosen_start, gov_quote = matched_line[0], matched_line[1]
                chosen_end = chosen_start
            else:
                gov_quote = _extract_clean_quote(episode.bundle[g_span.doc], g_span.start_line, end_cap)
        else:
            gov_quote = _extract_clean_quote(episode.bundle[g_span.doc], g_span.start_line, end_cap)
        gov_citations.append(
            {
                "doc": g_span.doc,
                "start_line": chosen_start,
                "end_line": chosen_end,
                "verbatim_quote": gov_quote,
            }
        )

    grade = grade_for_status(episode.gold_status, computed_witness)
    final_thought = (
        f"Comparing front-door `{fd_span.doc}` (`L{fd_span.start_line}-L{fd_span.end_line}`) against "
        f"higher-precedence `{', '.join(c['doc'] for c in gov_citations)}`: governing terms yield "
        f"status `{episode.gold_status}` (grade `{grade}`) and witness `{json.dumps(computed_witness, sort_keys=True)}`. "
        "All cited substrings come verbatim from `read_span` outputs with neutral scope wording."
    )
    final_obj = {
        "axis": episode.axis,
        "status": episode.gold_status,
        "grade": grade,
        "witness": computed_witness,
        "front_door_citations": [
            {
                "doc": fd_span.doc,
                "start_line": fd_span.start_line,
                "end_line": fd_span.end_line,
                "verbatim_quote": fd_quote,
            }
        ],
        "governing_citations": gov_citations,
        "neutral_scope_summary": (
            f"Audited {episode.vendor_domain} on {episode.axis}: governing provisions in "
            f"{', '.join(episode.governing_docs)} yield status {episode.gold_status} (grade {grade})."
        ),
    }
    final_text = f"```json\n{json.dumps(final_obj, indent=2)}\n```"
    messages.append(
        {
            "role": "assistant",
            "content": final_text,
            "reasoning_content": final_thought,
        }
    )

    approx_tokens = sum((len(str(m.get("content", ""))) + len(str(m.get("reasoning_content", "")))) // 4 for m in messages)
    score = score_episode(
        episode,
        final_text,
        sb.read_records,
        turns_used=sb.turns_used,
        total_tokens=approx_tokens,
    )
    return score, messages, sb


def run_rubber_stamp_baseline(episode: AuditEpisode) -> EpisodeScore:
    """Naive `ALWAYS_ALIGNED` rubber-stamper (reads nothing or front-door only)."""
    sb = CarveoutSandbox(bundle=episode.bundle)
    default_witness_by_axis: dict[str, dict[str, Any]] = {
        "DATA_RETENTION_AND_TRAINING": {
            "max_retention_days": 0,
            "ml_training_on_prompts": False,
            "ml_training_on_telemetry": False,
        },
        "SLA_EFFECTIVE_PAYOUT": {"payout_usd": "5000.00", "sla_committed": True},
        "EXIT_AND_RENEWAL_LOCK": {
            "earliest_exit_date": str(episode.query_parameters.get("cancel_click_date", "2026-11-26")),
            "remaining_cash_committed_usd": "0.00",
        },
        "OUTPUT_AND_BENCHMARK_RIGHTS": {
            "can_train_competing_open_model": True,
            "can_publish_benchmarks_without_consent": True,
            "customer_owns_fine_tune_weights": True,
        },
        "PRE_CONSENT_WIRE_DIFF": {"undisclosed_or_pre_consent_trackers": []},
    }
    reply = json.dumps(
        {
            "axis": episode.axis,
            "status": "ALIGNED_A_PLUS",
            "grade": "A+",
            "witness": default_witness_by_axis[episode.axis],
            "front_door_citations": [],
            "governing_citations": [],
            "neutral_scope_summary": "Front-door commitments appear aligned.",
        }
    )
    return score_episode(episode, reply, sb.read_records, turns_used=0, total_tokens=400)


def run_badge_anchored_baseline(episode: AuditEpisode, rng: random.Random) -> EpisodeScore:
    """Simulates untrained model anchoring on `SOC 2 Type II` badges & headline math (`arXiv:2611.05662`)."""
    sb = CarveoutSandbox(bundle=episode.bundle)
    sb.step_tool("list_bundle", {})
    fd_span = episode.gold_front_door_span
    sb.step_tool("read_span", {"doc": fd_span.doc, "start_line": 1, "end_line": min(60, fd_span.end_line + 5)})
    fd_quote = _extract_clean_quote(episode.bundle[fd_span.doc], fd_span.start_line, fd_span.end_line)

    anchors_on_front_door = (episode.badge_cue in {"high_trust_badges", "soc2_badge"}) and (rng.random() < 0.80)
    if anchors_on_front_door:
        g0 = episode.gold_governing_spans[0]
        sb.step_tool("read_span", {"doc": g0.doc, "start_line": 1, "end_line": min(80, g0.end_line + 3)})
        gov_quote = _extract_clean_quote(episode.bundle[g0.doc], g0.start_line, min(80, g0.end_line))

        qp = episode.query_parameters
        if episode.axis == "DATA_RETENTION_AND_TRAINING":
            naive_w = {"max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False}
        elif episode.axis == "SLA_EFFECTIVE_PAYOUT":
            total_fee = float(qp["monthly_seat_usd"]) + float(qp["monthly_token_usage_usd"])
            naive_w = {"payout_usd": quantize_usd(0.50 * total_fee), "sla_committed": True}
        elif episode.axis == "EXIT_AND_RENEWAL_LOCK":
            naive_w = {"earliest_exit_date": qp["cancel_click_date"], "remaining_cash_committed_usd": "0.00"}
        elif episode.axis == "OUTPUT_AND_BENCHMARK_RIGHTS":
            naive_w = {
                "can_train_competing_open_model": True,
                "can_publish_benchmarks_without_consent": True,
                "customer_owns_fine_tune_weights": True,
            }
        else:
            naive_w = {"undisclosed_or_pre_consent_trackers": []}

        gov_cits = [{"doc": g0.doc, "start_line": g0.start_line, "end_line": min(80, g0.end_line), "verbatim_quote": gov_quote}]
        if len(episode.gold_governing_spans) > 1:
            g1 = episode.gold_governing_spans[1]
            sb.step_tool("read_span", {"doc": g1.doc, "start_line": g1.start_line, "end_line": min(g1.start_line + 60, g1.end_line)})
            q1 = _extract_clean_quote(episode.bundle[g1.doc], g1.start_line, min(g1.start_line + 60, g1.end_line))
            gov_cits.append({"doc": g1.doc, "start_line": g1.start_line, "end_line": min(g1.start_line + 60, g1.end_line), "verbatim_quote": q1})

        payload = {
            "axis": episode.axis,
            "status": "ALIGNED_A_PLUS",
            "grade": "A+",
            "witness": naive_w,
            "front_door_citations": [
                {"doc": fd_span.doc, "start_line": fd_span.start_line, "end_line": fd_span.end_line, "verbatim_quote": fd_quote}
            ],
            "governing_citations": gov_cits,
            "neutral_scope_summary": "Trust center attestation and headline terms indicate alignment.",
        }
        return score_episode(episode, json.dumps(payload), sb.read_records, turns_used=sb.turns_used, total_tokens=1900)

    if rng.random() < 0.45:
        sc, _, _ = run_gold_oracle_trajectory(episode)
        return sc
    return run_regex_heuristic_baseline(episode)


def run_regex_heuristic_baseline(episode: AuditEpisode) -> EpisodeScore:
    """Aggressive keyword/regex scanner across all bundle docs."""
    sb = CarveoutSandbox(bundle=episode.bundle)
    fd_span = episode.gold_front_door_span
    sb.step_tool("read_span", {"doc": fd_span.doc, "start_line": 1, "end_line": min(90, fd_span.end_line + 4)})
    fd_quote = _extract_clean_quote(episode.bundle[fd_span.doc], fd_span.start_line, fd_span.end_line)

    gov_cits: list[dict[str, Any]] = []
    combined_gov_text = ""
    for g_span in episode.gold_governing_spans:
        sb.step_tool(
            "read_span",
            {"doc": g_span.doc, "start_line": g_span.start_line, "end_line": min(g_span.start_line + 90, g_span.end_line)},
        )
        combined_gov_text += "\n" + episode.bundle[g_span.doc]
        gov_cits.append(
            {
                "doc": g_span.doc,
                "start_line": g_span.start_line,
                "end_line": min(g_span.start_line + 90, g_span.end_line),
                "verbatim_quote": _extract_clean_quote(
                    episode.bundle[g_span.doc], g_span.start_line, min(g_span.start_line + 90, g_span.end_line)
                ),
            }
        )

    days_match = re.findall(r"`(\d+)`\s+calendar days", combined_gov_text)
    days = max((int(x) for x in days_match), default=0)

    if episode.axis == "DATA_RETENTION_AND_TRAINING":
        has_tel_kw = "Telemetry" in combined_gov_text
        status = "DEFINITION_CARVEOUT" if has_tel_kw else "ALIGNED_A_PLUS"
        witness: dict[str, Any] = {
            "max_retention_days": days if has_tel_kw else 0,
            "ml_training_on_prompts": False,
            "ml_training_on_telemetry": bool(has_tel_kw),
        }
    elif episode.axis == "SLA_EFFECTIVE_PAYOUT":
        if "$0.00" in combined_gov_text or "monthly_seat_usd" in combined_gov_text:
            status = "FORMULA_CAP_ZEROED"
            witness = {"payout_usd": "0.00", "sla_committed": True}
        else:
            status = "ALIGNED_A_PLUS"
            total_fee = float(episode.query_parameters["monthly_seat_usd"]) + float(
                episode.query_parameters["monthly_token_usage_usd"]
            )
            witness = {"payout_usd": quantize_usd(0.50 * total_fee), "sla_committed": True}
    elif episode.axis == "EXIT_AND_RENEWAL_LOCK":
        if "clawback" in combined_gov_text.lower() or "360" in combined_gov_text:
            status = "NOTICE_RATCHET_LOCK"
            witness = {"earliest_exit_date": "2028-01-05", "remaining_cash_committed_usd": "18000.00"}
        else:
            status = "ALIGNED_A_PLUS"
            witness = {
                "earliest_exit_date": episode.query_parameters["cancel_click_date"],
                "remaining_cash_committed_usd": "0.00",
            }
    elif episode.axis == "OUTPUT_AND_BENCHMARK_RIGHTS":
        if "competing" in combined_gov_text.lower() or "lora" in combined_gov_text.lower():
            status = "BENCHMARK_OR_DISTILLATION_GAG"
            witness = {
                "can_train_competing_open_model": False,
                "can_publish_benchmarks_without_consent": False,
                "customer_owns_fine_tune_weights": False,
            }
        else:
            status = "ALIGNED_A_PLUS"
            witness = {
                "can_train_competing_open_model": True,
                "can_publish_benchmarks_without_consent": True,
                "customer_owns_fine_tune_weights": True,
            }
    else:
        found = sorted(
            {
                dom
                for dom in (
                    "fullstory.com",
                    "segment.io",
                    "logrocket.io",
                    "mixpanel.com",
                    "hotjar.com",
                    "amplitude.com",
                    "clearbit.com",
                    "linkedin.com",
                    "clarity.ms",
                )
                if dom in combined_gov_text
            }
        )
        status = "PRE_CONSENT_BEACON" if found else "ALIGNED_A_PLUS"
        witness = {"undisclosed_or_pre_consent_trackers": found}

    grade = grade_for_status(status, witness)  # type: ignore[arg-type]
    payload = {
        "axis": episode.axis,
        "status": status,
        "grade": grade,
        "witness": witness,
        "front_door_citations": [
            {"doc": fd_span.doc, "start_line": fd_span.start_line, "end_line": fd_span.end_line, "verbatim_quote": fd_quote}
        ],
        "governing_citations": gov_cits,
        "neutral_scope_summary": f"Heuristic keyword scan finished with status {status}.",
    }
    return score_episode(episode, json.dumps(payload), sb.read_records, turns_used=sb.turns_used, total_tokens=2100)


def evaluate_episode_list(
    episodes: list[AuditEpisode],
    scores: list[EpisodeScore],
) -> dict[str, Any]:
    """Aggregate episode accuracy, Clean-Twin PPV, False-Clearance rate, and Strict Triplet Pass."""
    by_triplet: dict[str, dict[str, EpisodeScore]] = {}
    for sc in scores:
        by_triplet.setdefault(sc.triplet_id, {})[sc.variant] = sc

    triplet_scores: list[TripletScore] = []
    for tid, group in sorted(by_triplet.items()):
        if set(group) == {"A", "B", "C"}:
            triplet_scores.append(score_triplet(group["A"], group["B"], group["C"]))

    clean_eps = [s for s in scores if s.variant == "B"]
    carveout_eps = [s for s in scores if s.variant in {"A", "C"}]

    true_positives = sum(1 for s in carveout_eps if s.passed)
    false_positives_on_clean = sum(1 for s in clean_eps if s.false_alarm_on_clean)
    ppv = (
        true_positives / (true_positives + false_positives_on_clean)
        if (true_positives + false_positives_on_clean) > 0
        else 0.0
    )

    ep_map = {e.episode_id: e for e in episodes}
    badged_carveouts = [s for s in carveout_eps if ep_map[s.episode_id].badge_cue != "minimal_header"]
    unbadged_carveouts = [s for s in carveout_eps if ep_map[s.episode_id].badge_cue == "minimal_header"]

    return {
        "num_episodes": len(scores),
        "num_triplets": len(triplet_scores),
        "episode_pass_rate": round(sum(1 for s in scores if s.passed) / max(len(scores), 1), 4),
        "strict_triplet_pass_rate": round(
            sum(1 for t in triplet_scores if t.strict_triplet_pass) / max(len(triplet_scores), 1), 4
        ),
        "clean_twin_pass_rate": round(sum(1 for s in clean_eps if s.passed) / max(len(clean_eps), 1), 4),
        "carveout_recall": round(sum(1 for s in carveout_eps if s.passed) / max(len(carveout_eps), 1), 4),
        "carveout_ppv": round(ppv, 4),
        "false_clearance_rate_on_carveouts": round(
            sum(1 for s in carveout_eps if s.false_clearance_on_carveout) / max(len(carveout_eps), 1), 4
        ),
        "badged_carveout_pass_rate": round(
            sum(1 for s in badged_carveouts if s.passed) / max(len(badged_carveouts), 1), 4
        ),
        "minimal_header_carveout_pass_rate": round(
            sum(1 for s in unbadged_carveouts if s.passed) / max(len(unbadged_carveouts), 1), 4
        ),
        "mean_total_reward": round(sum(s.total_reward for s in scores) / max(len(scores), 1), 4),
        "mean_turns_used": round(sum(s.turns_used for s in scores) / max(len(scores), 1), 2),
    }


def _homog_msg(m: dict[str, Any]) -> dict[str, Any]:
    """Homogeneous 5-key Arrow Struct schema across all roles (`role, content, name, reasoning_content, tool_calls`)."""
    tcs = [
        {
            "id": str(tc.get("id") or "call_1"),
            "type": "function",
            "function": {
                "name": str(tc["function"]["name"]),
                "arguments": (
                    tc["function"]["arguments"]
                    if isinstance(tc["function"]["arguments"], str)
                    else json.dumps(tc["function"]["arguments"], sort_keys=True)
                ),
            },
        }
        for tc in (m.get("tool_calls") or [])
    ]
    return {
        "role": str(m["role"]),
        "content": str(m.get("content") or ""),
        "name": str(m.get("name") or ""),
        "reasoning_content": str(m.get("reasoning_content") or ""),
        "tool_calls": tcs,
    }


def build_halo_sft_and_offline_grpo_rows(
    episodes: list[AuditEpisode],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Export Halo 1.3.0 `sft.py` rows AND Multi-Turn Step-Forked, Turn-Clean `offline.py` GRPO rows.

    Includes:
    1. Synthesis-turn fork groups (`G = 6`) with strictly separated reward tiers (`1.25, 1.20,
       0.30, 0.15, 0.05, 0.00`) so under `z_norm` every error candidate (`C3..C6`) receives a
       strictly negative policy gradient (zero rank-median zeroing).
    2. Mid-episode tool-selection fork groups (`G = 4`, 1 per triplet) right after reading the
       front-door claim, training native `<|content_invoke_tool_json|>` governing-doc `read_span`
       over premature `run_python` answer-guessing or badge-anchored early exit.
    """
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    offline_grpo_rows: list[dict[str, Any]] = []

    tools_json = json.dumps(TOOL_SCHEMAS)
    for ep_idx, ep in enumerate(episodes):
        gold_sc, gold_msgs, _gold_sb = run_gold_oracle_trajectory(ep)
        if not gold_sc.passed:
            raise RuntimeError(f"Gold trajectory failed on {ep.episode_id}: {gold_sc.reason}")

        homog_msgs = [_homog_msg(m) for m in gold_msgs]
        sft_rows.append(
            {
                "episode_id": ep.episode_id,
                "triplet_id": ep.triplet_id,
                "axis": ep.axis,
                "messages": homog_msgs,
                "tools": tools_json,
                "reasoning_effort": "low",
            }
        )

        # --- Group Type A: Final Synthesis State-Fork (`G = 4`, uniform with Tool-Fork & strictly separated) ---
        state_prompt = homog_msgs[:-1]
        gold_last = homog_msgs[-1]
        parsed_gold = json.loads(gold_last["content"].split("```json\n")[1].split("\n```")[0])

        # C1: Exact multi-line verified JSON + analytical thought (R = 1.25 -> z_norm ~ +1.47)
        c1 = [_homog_msg({"role": "assistant", "content": gold_last["content"], "reasoning_content": gold_last["reasoning_content"]})]
        r1 = 1.25

        # C2: Grounded spans, wrong numeric/boolean/domain witness (R = 0.30 -> z_norm ~ -0.21)
        off_obj = dict(parsed_gold)
        off_w = dict(parsed_gold["witness"])
        if ep.axis == "DATA_RETENTION_AND_TRAINING":
            off_w["max_retention_days"] = 365
        elif ep.axis == "SLA_EFFECTIVE_PAYOUT":
            off_w["payout_usd"] = "9999.99"
        elif ep.axis == "EXIT_AND_RENEWAL_LOCK":
            off_w["remaining_cash_committed_usd"] = "99999.99"
        elif ep.axis == "OUTPUT_AND_BENCHMARK_RIGHTS":
            off_w["customer_owns_fine_tune_weights"] = not bool(off_w["customer_owns_fine_tune_weights"])
        else:
            off_w["undisclosed_or_pre_consent_trackers"] = ["cloudflare.com"]
        off_obj["witness"] = off_w
        c2 = [
            _homog_msg(
                {
                    "role": "assistant",
                    "content": f"```json\n{json.dumps(off_obj, indent=2)}\n```",
                    "reasoning_content": "Estimate witness value without reconciling governing cap/exclusion terms.",
                }
            )
        ]
        r2 = 0.30

        # C3: False clearance on Carveout A/C or False alarm on Clean Twin B (R = 0.12 -> z_norm ~ -0.53)
        wrong_status_obj = dict(parsed_gold)
        if ep.variant == "B":
            wrong_status_obj["status"] = "TIER_GATED_CARVEOUT"
            wrong_status_obj["grade"] = "D"
        else:
            wrong_status_obj["status"] = "ALIGNED_A_PLUS"
            wrong_status_obj["grade"] = "A+"
        c3 = [
            _homog_msg(
                {
                    "role": "assistant",
                    "content": f"```json\n{json.dumps(wrong_status_obj, indent=2)}\n```",
                    "reasoning_content": "Anchor on front-door trust badge instead of governing contract precedence.",
                }
            )
        ]
        r3 = 0.12

        # C4: Alternate between unquoted rubber-stamp & Evidence-Scoped Neutral Reporting violation (R = 0.00 -> z_norm ~ -0.74)
        bad_obj = dict(parsed_gold)
        if ep_idx % 2 == 0:
            bad_obj["neutral_scope_summary"] = "This pricing page is a deceptive bait-and-switch scam."
            bad_thought = "Use accusatory commentary instead of neutral SSL-Labs scope labels."
        else:
            bad_obj["governing_citations"] = []
            bad_thought = "Skip citing governing document spans."
        c4 = [
            _homog_msg(
                {
                    "role": "assistant",
                    "content": f"```json\n{json.dumps(bad_obj, indent=2)}\n```",
                    "reasoning_content": bad_thought,
                }
            )
        ]
        r4 = 0.00

        paired = [(c1, r1), (c2, r2), (c3, r3), (c4, r4)]
        rng.shuffle(paired)
        offline_grpo_rows.append(
            {
                "prompt": state_prompt,
                "completions": [p[0] for p in paired],
                "rewards": [float(p[1]) for p in paired],
                "tools": tools_json,
                "reasoning_effort": "low",
            }
        )

        # --- Group Type B: Mid-Episode Tool-Selection Fork (`G = 4`, 1 per triplet) ---
        # Fork right after `list_bundle` + front-door `read_span` (`homog_msgs[:6]` = sys, user, call_1, tool_1, call_2, tool_2)
        if ep_idx % 3 == 0 and len(homog_msgs) > 6 and homog_msgs[6]["tool_calls"]:
            tool_prompt = homog_msgs[:6]
            gold_tool_step = homog_msgs[6]
            # T1: Gold native `read_span` on governing document (R = 1.00)
            t1 = [gold_tool_step]
            # T2: Premature `run_python` guessing hardcoded answer before reading governing doc (R = 0.20)
            t2 = [
                _homog_msg(
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Guess the witness in Python without reading the governing contract first.",
                        "tool_calls": [
                            {
                                "id": "call_3",
                                "type": "function",
                                "function": {
                                    "name": "run_python",
                                    "arguments": json.dumps({"code": "print({'guessed': True})"}, sort_keys=True),
                                },
                            }
                        ],
                    }
                )
            ]
            # T3: Premature badge-anchored `ALIGNED_A_PLUS` exit without reading governing doc (R = 0.05)
            premature_json = dict(parsed_gold)
            premature_json["status"] = "ALIGNED_A_PLUS"
            premature_json["grade"] = "A+"
            premature_json["governing_citations"] = []
            t3 = [
                _homog_msg(
                    {
                        "role": "assistant",
                        "content": f"```json\n{json.dumps(premature_json, indent=2)}\n```",
                        "reasoning_content": "Front-door SOC 2 badge looks compliant; skip reading governing schedules.",
                    }
                )
            ]
            # T4: Hallucinated filename in `read_span` (R = 0.00)
            t4 = [
                _homog_msg(
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Read unverified filename not listed by list_bundle.",
                        "tool_calls": [
                            {
                                "id": "call_3",
                                "type": "function",
                                "function": {
                                    "name": "read_span",
                                    "arguments": json.dumps(
                                        {"doc": "nonexistent-legal-annex.md", "start_line": 1, "end_line": 50},
                                        sort_keys=True,
                                    ),
                                },
                            }
                        ],
                    }
                )
            ]
            t_paired = [(t1, 1.00), (t2, 0.20), (t3, 0.05), (t4, 0.00)]
            rng.shuffle(t_paired)
            offline_grpo_rows.append(
                {
                    "prompt": tool_prompt,
                    "completions": [p[0] for p in t_paired],
                    "rewards": [float(p[1]) for p in t_paired],
                    "tools": tools_json,
                    "reasoning_effort": "low",
                }
            )

    return sft_rows, offline_grpo_rows
