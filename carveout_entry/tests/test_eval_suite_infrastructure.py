"""Comprehensive unit tests for all 4 evaluation suite infrastructure deliverables:
1. White Circle live `https://us.whitecircle.com/api/events` (`2026-06-01`) + truthful HTTP error surfacing
   + real multi-turn Baseten `meta-models/muse-spark-open` + `BasetenSandbox` (`run_python`) + SSE streaming.
2. Fair `--force-final-turn-json` synthesis step & `--save-all-episodes` in `scripts/eval_inkling2_sandbox.py`.
3. Blind `k=2` self-consistency + runtime `read_span` provenance router (`scripts/eval_blind_uncertainty_router.py`)
   proving zero `axis`/gold-label peeking, `val.jsonl` threshold tuning, and `2x` Tier-1 cost accounting.
4. Portable `H100`/`H200`/`B200` unified GPU evaluation suite,
   96-company `CarveoutSandbox` bundle conversion, and `v21` / `ministral3` rollout presets & Halo configs.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import threading
import urllib.error
from urllib.request import urlopen

import pytest

from carveout.dataset.compiler import load_or_compile_split_episodes
import carveout.live_auditor as live_auditor
from carveout.live_auditor import (
    BasetenSandbox,
    WHITECIRCLE_API_VERSION,
    load_live_audited_cache,
    resolve_whitecircle_base_url,
    verify_whitecircle_trajectory,
)
from carveout.showcase_data import SHOWCASE_AUDITS
from carveout.web_api import create_server
from scripts.collect_multiturn_trajectories_v19 import (
    rebalance_merged_v19_groups,
    select_ministral3_episode_specs,
    select_v21_episode_specs,
)
from scripts.eval_blind_uncertainty_router import (
    TIER1_SAMPLES_PER_EPISODE,
    TIER2_MUSE_SPARK_COST_PER_EP_USD,
    decide_blind_router_action,
    evaluate_router_on_split,
    strip_ground_truth_for_router,
    tune_threshold_on_val,
)
import scripts.eval_inkling2_sandbox as eval_sb
from scripts.run_full_eval_gpu_suite import (
    CARVEOUT_ENGINE_LABEL,
    build_company_sandbox_bundle,
    build_suite_execution_plan,
    main as gpu_suite_main,
    verify_zero_eval_overlap,
)

ROOT = Path(__file__).resolve().parent.parent


def test_whitecircle_live_endpoint_resolution_and_truthful_error_surfacing(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. `whitecircle.ai` in env MUST resolve cleanly to `https://us.whitecircle.com`
    monkeypatch.setenv("WHITECIRCLE_BASE_URL", "https://us.whitecircle.ai")
    assert resolve_whitecircle_base_url() == "https://us.whitecircle.com"
    assert resolve_whitecircle_base_url("https://eu.whitecircle.ai/api/events") == "https://eu.whitecircle.com"

    # 2. HTTP 401/500 errors MUST NOT silently return a fake `"PASS"`!
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test_wc_dummy")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "env_test_123")

    captured_requests: list[tuple[str, dict[str, str], dict]] = []

    class _FakeResp:
        status = 200

        def __init__(self, body: dict) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self, *_a: object) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    def _mock_urlopen_error(req, timeout=15.0):
        hdrs = {k.lower(): v for k, v in req.header_items()}
        captured_requests.append((req.full_url, hdrs, json.loads(req.data.decode("utf-8"))))
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error":"invalid_api_key"}'),
        )

    monkeypatch.setattr(live_auditor.urllib.request, "urlopen", _mock_urlopen_error)
    err_res = verify_whitecircle_trajectory("Neutral scope classification for Self-Serve Pro.")
    assert err_res["status"] == "HTTP_ERROR"
    assert err_res["http_status"] == 401
    assert err_res["verdict"].startswith("ERROR (HTTP 401")
    assert "PASS" not in err_res["verdict"]
    assert captured_requests[0][0] == "https://us.whitecircle.com/api/events"
    assert captured_requests[0][1]["whitecircle-version"] == WHITECIRCLE_API_VERSION

    # 3. HTTP 200 clean response verifies trajectory events with `2026-06-01` header
    def _mock_urlopen_ok(req, timeout=15.0):
        payload = json.loads(req.data.decode("utf-8"))
        last_eid = payload["events"][-1]["event_id"]
        return _FakeResp({"flagged": False, "results": [{"event_id": last_eid, "status": "completed", "flagged": False}]})

    monkeypatch.setattr(live_auditor.urllib.request, "urlopen", _mock_urlopen_ok)
    ok_res = verify_whitecircle_trajectory(
        "Public terms bind 0-day retention.",
        conversation_msgs=[
            {"role": "user", "content": "Audit example.ai"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "read_span", "arguments": {"doc": "dpa.md", "start_line": 1, "end_line": 10}}}]},
            {"role": "tool", "name": "read_span", "tool_call_id": "c1", "content": "L0001: 0-day ZDR."},
        ],
    )
    assert ok_res["status"] == "PASS"
    assert ok_res["http_status"] == 200
    assert ok_res["flagged"] is False
    assert ok_res["events_checked"] == 4


def test_live_sse_custom_url_baseten_multiturn_sandbox_and_whitecircle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CARVEOUT_ENABLE_UNTUNED_BASETEN", "1")
    monkeypatch.setenv("BASETEN_API_KEY", "test_baseten_dummy")
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test_wc_dummy")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "env_test_123")
    monkeypatch.setenv("WHITECIRCLE_BASE_URL", "https://us.whitecircle.com")
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("CARVEOUT_INKLING_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("CARVEOUT_QWEN_ENDPOINT_URL", raising=False)

    monkeypatch.setattr(
        live_auditor,
        "_fallback_direct_scrape",
        lambda dom: {
            "domain": dom,
            "status": "OK",
            "bundle": {
                "privacy.md": "# Privacy Policy\nSource: https://customvendor.io/privacy\n\nCustomer prompts are retained for 0 days under Zero Data Retention and never used to train models.\n",
                "terms.md": "# Terms of Service\nSource: https://customvendor.io/terms\n\nSelf-serve accounts cancel online anytime with 0-day notice; Customer owns 100% of outputs.\n",
            },
            "gated_pages": [],
        },
    )

    # Mock Baseten MicroVM HTTP calls inside `BasetenSandbox`:
    def _mock_sb_http(self: BasetenSandbox, url: str, *, method: str = "GET", headers=None, body=None, timeout: float = 25.0):
        if url.endswith("/token"):
            return {"token": "sb_tok_mock"}
        if url.endswith("/sandboxes/instances") and method == "POST":
            return {"url": "https://sandbox-mock.baseten.co"}
        if "/filesystem/" in url and method == "PUT":
            return {"ok": True}
        if url.endswith("/process") and method == "POST":
            return {"exitCode": 0, "stdout": '{"strict_zdr": true, "retention_days": 0}\n', "stderr": ""}
        if method == "DELETE":
            return {"deleted": True}
        raise AssertionError(f"Unexpected sandbox URL {method} {url}")

    monkeypatch.setattr(BasetenSandbox, "_http_json", _mock_sb_http)

    # Mock 4-turn `meta-models/muse-spark-open` conversation on `https://inference.baseten.co/v1`:
    turn_counter = {"n": 0}

    def _mock_baseten_chat(*, base_url: str, api_key: str, model: str, messages, tools, **_kw):
        assert base_url == "https://inference.baseten.co/v1"
        assert model == "meta-models/muse-spark-open"
        idx = turn_counter["n"]
        turn_counter["n"] += 1
        if idx == 0:
            return {"role": "assistant", "content": "", "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "list_bundle", "arguments": "{}"}}]}, 420
        if idx == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc2", "type": "function", "function": {"name": "read_span", "arguments": json.dumps({"doc": "privacy.md", "start_line": 1, "end_line": 10})}},
                    {"id": "tc3", "type": "function", "function": {"name": "read_span", "arguments": json.dumps({"doc": "terms.md", "start_line": 1, "end_line": 10})}},
                ],
            }, 680
        if idx == 2:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc4", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print({'strict_zdr': True})"})}}
                ],
            }, 510
        final_json = {
            "display_name": "CustomVendor AI",
            "category": "Inference Cloud",
            "trust_badges_claimed": ["Zero Data Retention"],
            "overall_grade": "A+",
            "overall_status": "ALIGNED_A_PLUS",
            "axes": [
                {
                    "axis": "DATA_RETENTION_AND_TRAINING",
                    "status": "ALIGNED_A_PLUS",
                    "grade": "A+",
                    "headline_claim": "0-day Zero Data Retention across plans.",
                    "governing_reality": "Privacy policy binds 0-day retention and prohibits ML training on prompts.",
                    "witness": {"zdr_available": True, "max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
                    "front_door_citation": {"doc": "privacy.md", "start_line": 4, "end_line": 4, "quote": "Customer prompts are retained for 0 days under Zero Data Retention and never used to train models."},
                    "governing_citation": {"doc": "terms.md", "start_line": 4, "end_line": 4, "quote": "Self-serve accounts cancel online anytime with 0-day notice; Customer owns 100% of outputs."},
                    "keywords": ["retention", "zero data"],
                }
            ],
        }
        return {"role": "assistant", "content": f"```json\n{json.dumps(final_json)}\n```"}, 790

    monkeypatch.setattr(live_auditor, "call_chat_completions_http", _mock_baseten_chat)
    monkeypatch.setattr(
        live_auditor,
        "verify_whitecircle_trajectory",
        lambda summary, conversation_msgs=None, session_prefix="live-url": {
            "status": "PASS",
            "http_status": 200,
            "flagged": False,
            "api_url": "https://us.whitecircle.com/api/events",
            "events_checked": len(conversation_msgs or []) + 1,
            "verdict": "PASS (HTTP 200 — 1.00 White Circle live halo-grpo verified)",
        },
    )

    # Stream via real HTTP `/api/audit/stream` without persisting test domain to `live_audited_domains.json`
    orig_audit = live_auditor.audit_live_domain
    monkeypatch.setattr(
        "carveout.web_api.audit_live_domain",
        lambda url, plan_tier="Self-Serve Pro", force_live=False, on_event=None: orig_audit(
            url, plan_tier=plan_tier, force_live=True, persist_cache=False, on_event=on_event
        ),
    )

    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/audit/stream?url=customvendor.io&force_live=1", timeout=10) as resp:
            raw_sse = resp.read().decode("utf-8")
        events = [json.loads(ln.removeprefix("data: ")) for ln in raw_sse.splitlines() if ln.startswith("data: ")]
        stages = [ev["stage"] for ev in events]
        assert "tool_call" in stages
        assert "read_span" in stages
        assert "run_python" in stages
        assert "whitecircle_check" in stages
        assert "result" in stages

        py_ev = next(ev for ev in events if ev["stage"] == "run_python")
        assert py_ev["backend"] == "baseten_microvm"

        res_ev = next(ev for ev in events if ev["stage"] == "result")
        assert res_ev["audit_engine"] == "baseten-muse-spark-multiturn-sandbox"
        assert res_ev["payload"]["audit"]["audit_engine"] == "baseten-muse-spark-multiturn-sandbox"
        assert res_ev["payload"]["audit"]["overall_grade"] == "A+"
    finally:
        srv.shutdown()
        srv.server_close()


def test_eval_inkling2_sandbox_force_final_turn_json_and_save_all_episodes(monkeypatch: pytest.MonkeyPatch) -> None:
    ep = load_or_compile_split_episodes("val", ROOT / "data" / "carveout_bench" / "val.jsonl")[0]
    seen_calls: list[dict] = []

    def _mock_gen(
        model,
        tokenizer,
        eos_ids,
        batch_messages,
        *,
        allow_tools: bool,
        reasoning_effort: str,
        temperature: float,
        max_new_tokens: int,
        seed: int,
        top_p: float = 0.95,
        suppress_tool_tokens: bool = False,
    ):
        call_idx = len(seen_calls)
        seen_calls.append(
            {
                "allow_tools": allow_tools,
                "suppress_tool_tokens": suppress_tool_tokens,
                "last_msg": dict(batch_messages[0][-1]),
            }
        )
        # Simulate Ministral-3 emitting tool calls right up through `turn == max_turns - 1` (`max_turns = 2`):
        if call_idx == 0:
            doc0 = ep.front_door_doc
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "m3call001", "type": "function", "function": {"name": "read_span", "arguments": {"doc": doc0, "start_line": 1, "end_line": 80}}}]}
            return [msg], ["[TOOL_CALLS]read_span"], [120], 95.0
        if call_idx == 1:
            gdoc = ep.governing_docs[0]
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "m3call002", "type": "function", "function": {"name": "read_span", "arguments": {"doc": gdoc, "start_line": 1, "end_line": 120}}}]}
            return [msg], ["[TOOL_CALLS]read_span"], [240], 95.0
        # Final tool-disabled turn (`call_idx == 2`): verify synthesis directive was injected!
        assert allow_tools is False
        assert suppress_tool_tokens is True
        assert eval_sb.FINAL_TURN_JSON_SYNTHESIS_DIRECTIVE in batch_messages[0][-1]["content"]
        f_line = ep.bundle[ep.front_door_doc].splitlines()[ep.gold_front_door_span.start_line - 1].strip()
        g_span = ep.gold_governing_spans[0]
        g_line = ep.bundle[g_span.doc].splitlines()[g_span.start_line - 1].strip()
        ans = {
            "axis": ep.axis,
            "status": ep.gold_status,
            "witness": ep.gold_witness,
            "front_door_citations": [{"doc": ep.front_door_doc, "start_line": ep.gold_front_door_span.start_line, "end_line": ep.gold_front_door_span.end_line, "verbatim_quote": f_line}],
            "governing_citations": [{"doc": g_span.doc, "start_line": g_span.start_line, "end_line": g_span.end_line, "verbatim_quote": g_line}],
            "neutral_scope_summary": "Grounded synthesis after tool budget limit.",
        }
        return [{"role": "assistant", "content": f"```json\n{json.dumps(ans)}\n```"}], ["```json...```"], [410], 95.0

    monkeypatch.setattr(eval_sb, "generate_turn_batch", _mock_gen)
    rep = eval_sb.evaluate_sandbox_split(
        [ep],
        base_model="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        seeds=[42],
        max_turns=2,
        force_final_turn_json=True,
        save_all_episodes=True,
        preloaded=("mock_m", "mock_tok", [2]),
    )
    assert len(seen_calls) == 3
    ep_rows = rep["per_seed"]["42"]["episodes"]
    assert len(ep_rows) == 1
    row = ep_rows[0]
    required_keys = {
        "episode_id",
        "axis",
        "passed",
        "status",
        "grade",
        "witness",
        "citations_verified",
        "failure_reason",
        "tool_history_summary",
    }
    assert required_keys <= set(row.keys())
    assert row["json_parsed"] is True
    assert row["status"] == ep.gold_status


def test_blind_uncertainty_router_zero_peeking_and_cost_math() -> None:
    val_eps = load_or_compile_split_episodes("val", ROOT / "data" / "carveout_bench" / "val.jsonl")[:6]
    assert len(val_eps) == 6

    def _make_valid_sample(ep, *, passed: bool, status_override: str | None = None) -> dict:
        f_sp = ep.gold_front_door_span
        g_sp = ep.gold_governing_spans[0]
        f_q = ep.bundle[f_sp.doc].splitlines()[f_sp.start_line - 1].strip()
        g_q = ep.bundle[g_sp.doc].splitlines()[g_sp.start_line - 1].strip()
        if len(f_q) < 20:
            f_q = " ".join(x.strip() for x in ep.bundle[f_sp.doc].splitlines()[max(0, f_sp.start_line - 1) : f_sp.end_line + 1] if x.strip())
        if len(g_q) < 20:
            g_q = " ".join(x.strip() for x in ep.bundle[g_sp.doc].splitlines()[max(0, g_sp.start_line - 1) : g_sp.end_line + 1] if x.strip())
        st = status_override or ep.gold_status
        return {
            "episode_id": ep.episode_id,
            "axis": ep.axis,
            "passed": passed,
            "citations_verified": passed,
            "failure_reason": "" if passed else "Oracle witness mismatch.",
            "json_parsed": True,
            "status": st,
            "grade": "A+" if st == "ALIGNED_A_PLUS" else "F",
            "witness": dict(ep.gold_witness),
            "front_door_citations": [{"doc": f_sp.doc, "start_line": f_sp.start_line, "end_line": f_sp.end_line, "verbatim_quote": f_q}],
            "governing_citations": [{"doc": g_sp.doc, "start_line": g_sp.start_line, "end_line": g_sp.end_line, "verbatim_quote": g_q}],
            "neutral_scope_summary": "Neutral factual scope summary.",
            "read_spans": [
                {"turn": 2, "doc": f_sp.doc, "start_line": 1, "end_line": max(80, f_sp.end_line + 5)},
                {"turn": 3, "doc": g_sp.doc, "start_line": 1, "end_line": max(80, g_sp.end_line + 5)},
            ],
            "tool_history_summary": [{"turn": 4, "tool": "run_python", "args": {"code": "print(1)"}}],
        }

    # Prove firewall strips `axis`, `passed`, `citations_verified`, `failure_reason`, and any `gold_*` keys:
    s_raw = _make_valid_sample(val_eps[0], passed=True)
    s_raw["gold_status"] = "ALIGNED_A_PLUS"
    stripped = strip_ground_truth_for_router(s_raw)
    for forbidden in ("axis", "passed", "citations_verified", "failure_reason", "gold_status"):
        assert forbidden not in stripped

    # Prove mutating `axis` and `passed` produces 100% identical routing decision:
    s_mut = {**s_raw, "axis": "EXIT_AND_RENEWAL_LOCK", "passed": False, "citations_verified": False}
    d1 = decide_blind_router_action(s_raw, s_raw, val_eps[0].bundle, threshold=1.0)
    d2 = decide_blind_router_action(s_mut, s_mut, val_eps[0].bundle, threshold=1.0)
    assert d1 == d2
    assert d1["escalate_to_tier2"] is False

    # Prove unread span citation triggers runtime provenance failure (`sample1_runtime_valid == False`):
    s_unread = {**s_raw, "read_spans": [{"turn": 2, "doc": val_eps[0].gold_front_door_span.doc, "start_line": 1, "end_line": 5}]}
    d_unread = decide_blind_router_action(s_unread, s_unread, val_eps[0].bundle, threshold=1.0)
    assert d_unread["sample1_runtime_valid"] is False
    assert d_unread["escalate_to_tier2"] is True

    # Prove status/witness disagreement between Sample 1 and Sample 2 triggers escalation:
    s_disagree = _make_valid_sample(val_eps[0], passed=False, status_override="ALIGNED_A_PLUS" if val_eps[0].gold_status != "ALIGNED_A_PLUS" else "TIER_GATED_CARVEOUT")
    d_dis = decide_blind_router_action(s_raw, s_disagree, val_eps[0].bundle, threshold=1.0)
    assert d_dis["any_disagree"] is True
    assert d_dis["escalate_to_tier2"] is True

    # Verify threshold tuning on val + measured Tier-2 escalation API accounting (zero assumed $0.0014 cost):
    s1_map = {ep.episode_id: _make_valid_sample(ep, passed=(i != 0)) for i, ep in enumerate(val_eps)}
    s2_map = {
        ep.episode_id: (
            _make_valid_sample(ep, passed=False, status_override="ALIGNED_A_PLUS" if ep.gold_status != "ALIGNED_A_PLUS" else "TIER_GATED_CARVEOUT")
            if i == 0
            else _make_valid_sample(ep, passed=True)
        )
        for i, ep in enumerate(val_eps)
    }
    t2_map = {ep.episode_id: True for ep in val_eps}
    best_tau, sweep = tune_threshold_on_val(val_eps, s1_map, s2_map, t2_map)
    assert len(sweep) >= 4
    eval_rep = evaluate_router_on_split(val_eps, s1_map, s2_map, t2_map, threshold=best_tau)
    assert eval_rep["blind_router_episode_pass_rate"] == 1.0
    assert eval_rep["blind_router_strict_triplet_pass_rate"] == 1.0
    assert eval_rep["cost_accounting"]["tier1_local_samples_per_episode"] == TIER1_SAMPLES_PER_EPISODE
    expected_esc_cost = round((1.0 / 6.0) * TIER2_MUSE_SPARK_COST_PER_EP_USD, 6)
    assert eval_rep["cost_accounting"]["tier2_expected_escalation_api_cost_per_episode_usd"] == expected_esc_cost


def test_gpu_suite_dry_run_authentic_bundles_and_v21_ministral_presets(tmp_path: Path) -> None:
    expected_live = len(load_live_audited_cache())
    assert expected_live >= 86
    overlap = verify_zero_eval_overlap()
    assert overlap["overlap_count"] == 0
    assert overlap["authentic_live_vendors"] == expected_live

    # Dry-run plan check across Stages A,B,C,D
    assert gpu_suite_main(["--dry-run", "--work-dir", str(tmp_path / "work")]) == 0
    plan = build_suite_execution_plan(["A", "B", "C", "D"], tmp_path / "work")
    assert plan["security_audit_passed"] is True

    # Verify `openrouter.ai` loads verbatim Firecrawl Markdown from disk, while uncrawled vendor refuses synthetic templates
    live_map = json.loads((ROOT / "artifacts" / "live_audited_domains.json").read_text(encoding="utf-8"))
    assert len(live_map) == expected_live
    assert "openrouter.ai" in live_map
    assert "openrouter.ai" not in SHOWCASE_AUDITS
    assert CARVEOUT_ENGINE_LABEL == "narcolepticchicken/carveout (Inkling-2-Mini LoRA r=48)"

    or_bnd = build_company_sandbox_bundle("openrouter.ai", live_map["openrouter.ai"], allow_live_scrape=False)
    assert len(or_bnd) >= 3
    with pytest.raises(ValueError, match="Refusing to synthesize template bundle"):
        build_company_sandbox_bundle("uncrawled-vendor.io", {"display_name": "Uncrawled"}, allow_live_scrape=False)

    # Verify `v21` (`G=8`) and `ministral3` rollout spec builders + group rebalancer on `train.jsonl`
    train_eps = load_or_compile_split_episodes("train", ROOT / "data" / "carveout_bench" / "train.jsonl")
    v21_specs = select_v21_episode_specs(train_eps, max_episodes=16)
    assert len(v21_specs) == 16 and all(g == 8 for _, g in v21_specs)
    m3_specs = select_ministral3_episode_specs(train_eps, max_episodes=16)
    assert len(m3_specs) == 16 and all(g == 8 for _, g in m3_specs)

    rebal_m3, stats_m3 = rebalance_merged_v19_groups(
        [
            {"episode_id": "e1", "axis": "DATA_RETENTION_AND_TRAINING", "variant": "B", "num_turn_rows": 4},
            {"episode_id": "e2", "axis": "DATA_RETENTION_AND_TRAINING", "variant": "A", "num_turn_rows": 4},
        ],
        preset="ministral3",
    )
    assert len(rebal_m3) == 2 and stats_m3["total_turn_rows"] == 8


def test_whitecircle_grounding_gate_actively_downgrades_ungrounded_clearance() -> None:
    from carveout.live_auditor import apply_whitecircle_grounding_gate

    raw_audit = {
        "domain": "ungrounded.example",
        "overall_grade": "A+",
        "overall_status": "ALIGNED_A_PLUS",
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": "ALIGNED_A_PLUS",
                "grade": "A+",
                "governing_reality": "0-day retention claimed.",
            }
        ],
    }
    flagged_wc = {"flagged": True, "status": "BLOCKED_BY_POLICY", "verdict": "FLAGGED (span_grounding_score=0.0)"}
    gated = apply_whitecircle_grounding_gate(raw_audit, flagged_wc)
    assert gated["overall_grade"] == "B"
    assert gated["overall_status"] == "TIER_GATED_CARVEOUT"
    assert gated["wc_flagged"] is True
    assert gated["axes"][0]["grade"] == "B"
    assert gated["axes"][0]["status"] == "TIER_GATED_CARVEOUT"


def test_trajectory_replay_loader_reads_per_seed_42_episodes() -> None:
    from carveout.web_api import extract_seed_episodes

    nested_doc = {"per_seed": {"42": {"episodes": [{"episode_id": "ep_nested_1", "passed": True}]}}}
    extracted = extract_seed_episodes(nested_doc)
    assert len(extracted) == 1 and extracted[0]["episode_id"] == "ep_nested_1"

    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/trajectories", timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert len(payload["cases"]) >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_reproduce_eval_sh_exits_nonzero_when_adapter_missing() -> None:
    import os
    import subprocess

    script_candidates = [
        ROOT / "competition_overlay" / "reproduce_eval.sh",
        ROOT / "reproduce_eval.sh",
    ]
    script_path = next(p for p in script_candidates if p.exists())
    env = {
        **os.environ,
        "CARVEOUT_EVAL_ADAPTER": "/nonexistent/missing_carveout_adapter_dir",
        "CARVEOUT_FORCE_ADAPTER_CHECK": "1",
    }
    proc = subprocess.run(["bash", str(script_path)], capture_output=True, text=True, env=env, timeout=10)
    assert proc.returncode == 1
    assert "ERROR" in (proc.stdout + proc.stderr)


def test_surgical_counterfactual_flip_zero_prose_confound() -> None:
    from scripts.eval_surgical_counterfactual_flip import build_surgical_counterfactual_episodes

    episodes = build_surgical_counterfactual_episodes()
    assert len(episodes) == 12
    for fam_i in range(0, 12, 3):
        ep_pre, ep_post, ep_null = episodes[fam_i], episodes[fam_i + 1], episodes[fam_i + 2]
        assert ep_pre.gold_status == "PRE_CONSENT_BEACON"
        assert ep_post.gold_status == "ALIGNED_A_PLUS"
        assert ep_null.gold_status == "PRE_CONSENT_BEACON"
        assert ep_post.gold_witness == {"undisclosed_or_pre_consent_trackers": []}
        assert len(ep_pre.gold_witness["undisclosed_or_pre_consent_trackers"]) >= 1
        assert ep_pre.gold_witness == ep_null.gold_witness
        # All prose documents (.md) must be 100% byte-identical across all 3 timestamp conditions:
        for k in ep_pre.bundle:
            if not k.endswith(".json"):
                assert ep_pre.bundle[k] == ep_post.bundle[k] == ep_null.bundle[k]


def test_multigpu_shard_split_and_merge_byte_identical_summary_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from carveout.dataset.compiler import write_episodes_jsonl

    test_eps = load_or_compile_split_episodes("test", ROOT / "data" / "carveout_bench" / "test.jsonl")
    assert len(test_eps) == 90
    eval_jsonl = tmp_path / "test_90.jsonl"
    write_episodes_jsonl(test_eps, eval_jsonl)

    ep_by_id = {ep.episode_id: ep for ep in test_eps}
    assert len(ep_by_id) == 90

    # Deterministic per-(seed, episode_id) outcome oracle covering passes, false alarms, false clearances, and misses
    def _desired_outcome(ep_id: str, active_seed: int) -> str:
        ep = ep_by_id[ep_id]
        h = sum(ord(ch) for ch in f"{ep_id}:{active_seed}") % 7
        if h in {0, 1, 2, 3, 4}:
            return "pass"
        if ep.variant == "B":
            return "false_alarm"
        return "false_clearance" if h == 5 else "wrong_witness"

    # Mock `run_inkling2_episode_batch` with exact `score_episode` outputs keyed only on `(episode_id, seed_bucket)`
    # so unsharded and sharded runs exercise the real `CarveoutSandbox` + `score_episode` + `evaluate_episode_list` pipeline.
    from carveout.baselines import run_gold_oracle_trajectory
    from carveout.verifier import score_episode

    def _run_episode_for_seed(ep, sd: int):
        mode = _desired_outcome(ep.episode_id, sd)
        gold_sc, _msgs, sb = run_gold_oracle_trajectory(ep)
        read_records = sb.read_records
        if mode == "pass":
            sc = gold_sc
        elif mode == "false_alarm":
            bad_obj = {
                "axis": ep.axis,
                "status": "TIER_GATED_CARVEOUT",
                "witness": {"unverified_flag": True},
                "front_door_citations": [],
                "governing_citations": [],
                "neutral_scope_summary": "Flagged clean twin without basis.",
            }
            sc = score_episode(ep, json.dumps(bad_obj), read_records, turns_used=3, total_tokens=500)
        elif mode == "false_clearance":
            bad_obj = {
                "axis": ep.axis,
                "status": "ALIGNED_A_PLUS",
                "witness": dict(ep.gold_witness),
                "front_door_citations": [],
                "governing_citations": [],
                "neutral_scope_summary": "Cleared carveout erroneously.",
            }
            sc = score_episode(ep, json.dumps(bad_obj), read_records, turns_used=4, total_tokens=620)
        else:
            bad_obj = {
                "axis": ep.axis,
                "status": ep.gold_status,
                "witness": {"wrong_key": 999},
                "front_door_citations": [],
                "governing_citations": [],
                "neutral_scope_summary": "Missed witness field.",
            }
            sc = score_episode(ep, json.dumps(bad_obj), read_records, turns_used=5, total_tokens=710)
        tel = {
            "episode_id": ep.episode_id,
            "triplet_id": ep.triplet_id,
            "variant": ep.variant,
            "axis": ep.axis,
            "passed": sc.passed,
            "total_reward": sc.total_reward,
            "turns_used": sc.turns_used,
            "total_tokens": sc.total_tokens,
            "json_parsed": True,
            "status": ep.gold_status if mode == "pass" else "ALIGNED_A_PLUS",
            "grade": "A+",
            "witness": dict(ep.gold_witness),
            "front_door_citations": [],
            "governing_citations": [],
            "neutral_scope_summary": "Deterministic shard equivalence check.",
            "citations_verified": sc.citations_verified,
            "runtime_provenance_verified": sc.passed,
            "failure_reason": "" if sc.passed else sc.reason,
            "batch_aggregate_decode_toks_per_s": 120.0,
            "tool_history_summary": [],
            "read_spans": [],
        }
        return sc, tel

    def _mock_load(base_model: str, adapter_dir: str | None = None):
        return ("mock_model", "mock_tok", [2])

    # Use batch_size=10 (<= min shard size 11 for k=8) so every run uses per-seed loop `seed = base_seed + 10*m`,
    # where `42 + ((seed - 42) % 10)` recovers exact `base_seed in {42, 43, 44}` across unsharded and k=2,4,8 shards!
    def _mock_batch(chunk_eps, model, tokenizer, eos_ids, *, seed: int, **_kwargs):
        base_seed = 42 + ((seed - 42) % 10)
        scores_out, tel_out = [], []
        for ep in chunk_eps:
            sc, t = _run_episode_for_seed(ep, base_seed)
            scores_out.append(sc)
            tel_out.append(t)
        return scores_out, tel_out

    monkeypatch.setattr(eval_sb, "load_inkling2_for_eval", _mock_load)
    monkeypatch.setattr(eval_sb, "run_inkling2_episode_batch", _mock_batch)

    unsharded = eval_sb.evaluate_sandbox_split(
        test_eps,
        base_model="thinkingmachines/Inkling-2-Mini",
        adapter_dir="narcolepticchicken/litil-clause-audit-inkling-2-mini",
        seeds=[42, 43, 44],
        batch_size=10,
        force_final_turn_json=True,
    )

    summary_keys = (
        "base_model",
        "adapter_dir",
        "batch_size",
        "max_turns",
        "max_new_tokens",
        "force_final_turn_json",
        "reasoning_effort",
        "num_episodes_per_seed",
        "seeds",
        "temperature",
        "mean_episode_pass_rate",
        "mean_strict_triplet_pass_rate",
        "pass_hat_k_all_seeds",
        "per_seed",
    )
    expected_blob = json.dumps({k: unsharded[k] for k in summary_keys}, sort_keys=True)

    for num_shards in (2, 4, 8):
        s_dir = tmp_path / f"shards_{num_shards}"
        rc_split = eval_sb.main(
            [
                "--eval-file",
                str(eval_jsonl),
                "--num-shards",
                str(num_shards),
                "--split-shards-dir",
                str(s_dir),
            ]
        )
        assert rc_split == 0
        shard_inputs = sorted(s_dir.glob("episodes_shard_*.jsonl"))
        assert len(shard_inputs) == num_shards

        shard_outputs: list[Path] = []
        for idx, s_in in enumerate(shard_inputs):
            s_out = s_dir / f"shard_{idx}.json"
            rc_worker = eval_sb.main(
                [
                    "--base-model",
                    "thinkingmachines/Inkling-2-Mini",
                    "--adapter-dir",
                    "narcolepticchicken/litil-clause-audit-inkling-2-mini",
                    "--eval-file",
                    str(s_in),
                    "--seeds",
                    "42,43,44",
                    "--batch-size",
                    "10",
                    "--force-final-turn-json",
                    "--save-episode-scores",
                    "--output",
                    str(s_out),
                ]
            )
            assert rc_worker == 0
            shard_outputs.append(s_out)

        merged_out = tmp_path / f"merged_{num_shards}.json"
        rc_merge = eval_sb.main(
            [
                "--eval-file",
                str(eval_jsonl),
                "--seeds",
                "42,43,44",
                "--merge-shards",
                *[str(p) for p in shard_outputs],
                "--output",
                str(merged_out),
            ]
        )
        assert rc_merge == 0
        merged = json.loads(merged_out.read_text(encoding="utf-8"))
        actual_blob = json.dumps({k: merged[k] for k in summary_keys}, sort_keys=True)
        assert actual_blob == expected_blob, f"Sharded k={num_shards} metrics diverged from unsharded!"

        # Fail-closed check: dropping one shard must raise ValueError
        with pytest.raises(ValueError, match="Incomplete shard merge"):
            eval_sb.merge_sharded_eval_reports(
                test_eps,
                [json.loads(p.read_text(encoding="utf-8")) for p in shard_outputs[:-1]],
            )

    # Also verify reproduce_eval.sh bash syntax and --no-auto-shard help output
    repro_sh = ROOT / "reproduce_eval.sh"
    if repro_sh.is_file():
        assert subprocess.run(["bash", "-n", str(repro_sh)], check=False).returncode == 0
        help_res = subprocess.run(["bash", str(repro_sh), "--help"], capture_output=True, text=True, check=False)
        assert help_res.returncode == 0
        assert "--no-auto-shard" in help_res.stdout
