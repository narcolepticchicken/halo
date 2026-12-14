"""End-to-end system tests for Waves 3, 4, and 5:
- Halo 1.3.0 YAML config validation & Turn-Clean Offline GRPO supervision invariant
- Minimal 3-Tool JSON-RPC 2.0 MCP server (in-process + live `stdio` subprocess)
- Live 100%-2D Web App & REST API server (`GET /`, `/api/presets`, `/api/audit`, `/api/simulate`, `/api/redline`)
- Competition manifest (`submission.yaml`), Evidence-Scoped Neutral Reporting, IP firewall, and `<10 MB` file ceiling
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.request import Request, urlopen

import yaml

from carveout.live_auditor import load_live_audited_cache
from carveout.mcp_server import handle_jsonrpc_request
from carveout.sandbox import extract_tool_calls_from_message, parse_inkling2_raw_turn
from carveout.schemas import find_defamatory_tokens
from carveout.showcase_data import SHOWCASE_AUDITS
from carveout.web_api import create_server
from scripts.outbound_security_audit import audit_directory
from scripts.validate_halo_configs import validate_all_halo_configs

ROOT = Path(__file__).resolve().parent.parent


def test_halo_yaml_configs_all_valid() -> None:
    report = validate_all_halo_configs()
    assert len(report) >= 7
    for item in report:
        assert item["valid"] is True, f"Invalid Halo config {item['file']}"


def test_turn_clean_offline_grpo_supervision_invariant() -> None:
    for split_name, expected_rows in [("train_offline_grpo.jsonl", 330), ("val_offline_grpo.jsonl", 80)]:
        path = ROOT / "data" / "halo_offline_grpo" / split_name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected_rows
        for raw in lines[:40]:
            row = json.loads(raw)
            assert isinstance(row["prompt"], list) and len(row["prompt"]) >= 2
            expected_keys = {"role", "content", "name", "reasoning_content", "tool_calls"}
            assert all(set(m.keys()) == expected_keys for m in row["prompt"])
            assert isinstance(row["tools"], str)
            assert row["reasoning_effort"] == "low"
            completions = row["completions"]
            rewards = row["rewards"]
            assert len(completions) == 4
            assert len(rewards) == 4
            for comp in completions:
                # Every completion fork MUST be a single assistant turn — never tool output tokens
                assert len(comp) == 1
                assert set(comp[0].keys()) == expected_keys
                assert comp[0]["role"] == "assistant"
                assert bool(comp[0]["content"].strip() or comp[0]["tool_calls"])
            assert max(rewards) >= 1.0
            assert min(rewards) <= 0.2 and max(rewards) > min(rewards)


def test_mcp_server_jsonrpc_and_stdio_subprocess() -> None:
    init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "carveout-mcp"

    assert handle_jsonrpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert tool_names == ["audit_url", "simulate_sla_and_exit", "diff_policy_snapshot"]

    for dom, expected_grade in [
        ("https://www.vaultcode.dev/pricing", "F"),
        ("openrouter.ai", "B"),
        ("safebase-gated.demo", "GATED"),
    ]:
        call_resp = handle_jsonrpc_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "audit_url", "arguments": {"url": dom}},
            }
        )
        assert call_resp is not None and call_resp["result"]["isError"] is False
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        assert payload["audit"]["overall_grade"] == expected_grade

    sim_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "simulate_sla_and_exit", "arguments": {}},
        }
    )
    sim_data = json.loads(sim_resp["result"]["content"][0]["text"])
    assert sim_data["implied_headline_sla_payout_usd"] == "12600.00"
    assert sim_data["fine_print_carveout_sla_payout_usd"] == "0.00"
    assert sim_data["renewal_ratchet_exit"]["remaining_cash_committed_usd"] == "22950.00"

    diff_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "diff_policy_snapshot",
                "arguments": {
                    "old_bundle": {"dpa.md": "Retention: 0 days.\n"},
                    "new_bundle": {"dpa.md": "Retention: 30 days on Self-Serve Pro.\n"},
                },
            },
        }
    )
    diff_data = json.loads(diff_resp["result"]["content"][0]["text"])
    assert diff_data["has_changes"] is True
    assert diff_data["changed_documents"][0]["doc"] == "dpa.md"

    # Real stdio subprocess check
    proc = subprocess.run(
        [sys.executable, "-m", "carveout.mcp_server"],
        input=json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}) + "\n",
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        env={"PYTHONPATH": str(ROOT)},
        timeout=10,
        check=True,
    )
    stdio_out = json.loads(proc.stdout.strip())
    assert stdio_out["id"] == 99
    assert len(stdio_out["result"]["tools"]) == 3


def test_web_api_and_2d_frontend_live_http() -> None:
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(f"{base}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200
            assert "Litil Clause Check" in html
            assert "band-decision" in html
            assert "data-clearance-table" in html
            assert "btn-copy-stack-link" in html
            assert "btn-copy-stack-memo" in html
            assert "five-checks-list" in html
            assert "signoff-sheet-box" in html
            assert "three.module.js" not in html.lower()

        for asset in ["/styles.css", "/app.js"]:
            with urlopen(f"{base}{asset}", timeout=5) as r:
                assert r.status == 200
                assert len(r.read()) > 500

        with urlopen(f"{base}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["version"] == "4.0"

        with urlopen(f"{base}/api/presets", timeout=5) as r:
            presets = json.loads(r.read().decode("utf-8"))
            expected_real = len(load_live_audited_cache())
            expected_total = expected_real + len(SHOWCASE_AUDITS)
            assert expected_real >= 86
            assert len(presets["audits"]) == expected_total
            assert presets["ai100_census"]["total_platforms"] == expected_total
            assert presets["ai100_census"]["real_platforms_evaluated"] == expected_real
            assert set(presets["audits"]) >= {
                "vaultcode.dev",
                "pulsecloud.dev",
                "agentgrid.dev",
                "openrouter.ai",
                "safebase-gated.demo",
            }
            assert presets["benchmarks_endpoint"] == "/api/benchmarks"

        with urlopen(f"{base}/api/benchmarks", timeout=5) as rb:
            benchmarks = json.loads(rb.read().decode("utf-8"))
            assert benchmarks["pareto_6family"]["y_axis_floor_pct"] == 0.0

        def _post(path: str, body: dict) -> dict:
            req = Request(
                f"{base}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        aud = _post("/api/audit", {"url": "openrouter.ai"})
        assert aud["audit"]["overall_grade"] == "B"

        sim = _post(
            "/api/simulate",
            {
                "monthly_seat_usd": 200,
                "monthly_token_usage_usd": 25000,
                "outage_mins": 840,
                "claim_business_day": 6,
                "upstream_provider_fault": False,
                "monthly_list_rate_usd": 1500,
                "promo_discount_pct": 20,
                "cancel_day_of_360": 315,
                "notice_window_days": 60,
                "has_promo_clawback": True,
            },
        )
        assert sim["headline_sla_payout_usd"] == "12600.00"
        assert sim["fine_print_sla_payout_usd"] == "0.00"
        assert sim["remaining_cash_committed_usd"] == "22950.00"

        red = _post("/api/redline", {"domain": "vaultcode.dev"})
        assert len(red["redline_cures"]) >= 2
        assert "chosen" in red["halo_dpo_preference_row"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_submission_manifest_non_defamation_ip_firewall_and_file_sizes() -> None:
    sub_candidates = [
        ROOT.parent / "competition" / "submission.yaml",
        ROOT / "competition_overlay" / "competition" / "submission.yaml",
    ]
    sub_path = next(p for p in sub_candidates if p.exists())
    manifest = yaml.safe_load(sub_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == 1
    assert manifest["track"] == "ft-inkling"
    assert manifest["base_commit"] == "71fadc48426797d70e9f69a90944587dd86d839a"
    assert set(manifest["partner_tracks"]) >= {
        "white-circle",
        "modal",
        "baseten",
        "openrouter",
        "firecrawl",
        "lovable",
    }

    # Verify multi-format tool parser handles both `<tool_call>` JSON and Inkling-2 XML blocks:
    xml_calls = extract_tool_calls_from_message(
        {
            "role": "assistant",
            "content": '<invoke name="read_span"><parameter name="doc">dpa.md</parameter><parameter name="start_line">10</parameter><parameter name="end_line">20</parameter></invoke>',
        }
    )
    assert len(xml_calls) == 1 and xml_calls[0]["name"] == "read_span"
    assert xml_calls[0]["arguments"] == {"doc": "dpa.md", "start_line": 10, "end_line": 20}

    native_turn = parse_inkling2_raw_turn(
        "<|message_model|><|content_thinking|>Check DPA.<|end_message|>"
        '<|message_model|>read_span<|content_invoke_tool_json|>{"name":"read_span","args":{"doc":"dpa.md","end_line":20,"start_line":10}}<|end_message|><|content_model_end_sampling|>'
    )
    native_calls = extract_tool_calls_from_message(native_turn)
    assert len(native_calls) == 1 and native_calls[0]["name"] == "read_span"
    assert native_calls[0]["arguments"] == {"doc": "dpa.md", "start_line": 10, "end_line": 20}

    # Verify live B200 segment edge cases (`list_bundle()}`, bare `<|message_model|>```json` without `<|content_text|>`,
    # and truncated `<|content_text|>` without `<|end_message|>` alongside non-empty thinking):
    drifted_lb = parse_inkling2_raw_turn(
        "<|message_model|><|content_thinking|>Let me list bundle.<|end_message|>"
        "<|message_model|>list_bundle()}<|end_message|><|content_model_end_sampling|>"
    )
    lb_calls = extract_tool_calls_from_message(drifted_lb)
    assert len(lb_calls) == 1 and lb_calls[0]["name"] == "list_bundle" and lb_calls[0]["arguments"] == {}

    bare_json_turn = parse_inkling2_raw_turn(
        "<|message_model|><|content_thinking|>Verify clauses.<|end_message|>"
        '<|message_model|>```json\n{"status": "ALIGNED_A_PLUS"}\n```<|end_message|><|content_model_end_sampling|>'
    )
    assert '"ALIGNED_A_PLUS"' in bare_json_turn["content"]

    trunc_text_turn = parse_inkling2_raw_turn(
        "<|message_model|><|content_thinking|>Verify clauses.<|end_message|>"
        '<|message_model|><|content_text|>```json\n{"status": "TIER_GATED_CARVEOUT"}\n```'
    )
    assert '"TIER_GATED_CARVEOUT"' in trunc_text_turn["content"]

    unsegmented_json_in_thought = parse_inkling2_raw_turn(
        '<|message_model|><|content_thinking|>Compare {a: 1} first. {"axis":"OUTPUT_AND_BENCHMARK_RIGHTS","status":"BENCHMARK_OR_DISTILLATION_GAG","witness":{"can_train_competing_open_model":false}}<|end_message|><|content_model_end_sampling|>'
    )
    assert '"BENCHMARK_OR_DISTILLATION_GAG"' in unsegmented_json_in_thought["content"]

    from carveout.verifier import parse_final_audit_json

    unclosed_tool_env = parse_inkling2_raw_turn(
        "<|message_model|><|content_thinking|>Output JSON.<|end_message|>"
        '<|message_model|>json<|content_invoke_tool_json|>{"name":"json","args":{"axis":"SLA_EFFECTIVE_PAYOUT","status":"NO_SLA_COMMITTED","witness":{"payout_usd":"0.00","sla_committed":false},"neutral_scope_summary":"ok"}<|end_message|><|content_model_end_sampling|>'
    )
    assert extract_tool_calls_from_message(unclosed_tool_env) == []
    parsed_unclosed = parse_final_audit_json(unclosed_tool_env["content"])
    assert parsed_unclosed is not None and parsed_unclosed["status"] == "NO_SLA_COMMITTED"

    closed_tool_env = parse_inkling2_raw_turn(
        "<|message_model|><|content_thinking|>Output JSON.<|end_message|>"
        '<|message_model|>json<|content_invoke_tool_json|>{"name":"json","args":{"axis":"DATA_RETENTION_AND_TRAINING","status":"TIER_GATED_CARVEOUT","witness":{"max_retention_days":12}}}<|end_message|><|content_model_end_sampling|>'
    )
    assert extract_tool_calls_from_message(closed_tool_env) == []
    parsed_closed = parse_final_audit_json(closed_tool_env["content"])
    assert parsed_closed is not None and parsed_closed["status"] == "TIER_GATED_CARVEOUT"

    hallucinated_tool = parse_inkling2_raw_turn(
        "<|message_model|><|content_thinking|>Retention 28 days.<|end_message|>"
        '<|message_model|>json<|content_invoke_tool_json|>{"name":"json","args":{"code":"print(\'ok\')"}}<|end_message|><|content_model_end_sampling|>'
    )
    h_calls = extract_tool_calls_from_message(hallucinated_tool)
    assert len(h_calls) == 1 and h_calls[0]["name"] == "json"

    # Check Evidence-Scoped Neutral Reporting across all pre-warmed showcase prose
    for dom, audit in SHOWCASE_AUDITS.items():
        for ax in audit["axes"]:
            assert find_defamatory_tokens(ax["headline_claim"]) == [], dom
            assert find_defamatory_tokens(ax["governing_reality"]) == [], dom

    # Check Terms §6 IP firewall + <10 MB Halo file limit across repo
    banned_ip = ("lex" + "ex", "norm" + "graph", "statutory_" + "cve", "zel" + "lic")
    this_file = Path(__file__).resolve()
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(ROOT).parts
        if (
            rel_parts[0] in {"halo-upstream", ".git", ".pytest_cache", "dist", "checkpoints"}
            or "__pycache__" in rel_parts
            or "eval_harvest_20261210" in rel_parts
            or "autoresearch_wave3_hil" in rel_parts
            or p.suffix == ".safetensors"
            or p.name.endswith(("_master.mp4", "_master.webm"))
        ):
            continue
        size_mb = p.stat().st_size / (1024 * 1024)
        assert size_mb < 10.0, f"File exceeds Halo 10 MB limit: {p} ({size_mb:.2f} MB)"
        if p.resolve() == this_file or p.suffix in {".gz", ".pyc"}:
            continue
        if p.suffix in {".py", ".md", ".yaml", ".yml", ".html", ".css", ".js", ".sh"}:
            txt_low = p.read_text(encoding="utf-8").lower()
            for term in banned_ip:
                assert term not in txt_low, f"IP firewall violation ({term}) in {p}"

    sec_audit = audit_directory(ROOT)
    assert sec_audit["passed"] is True, f"Outbound security firewall failed: {sec_audit['violations']}"


def test_firecrawl_url_selector_segment_boundaries_and_lora_combiner(tmp_path: Path) -> None:
    from scripts.firecrawl_ingest import select_policy_urls

    picked = select_policy_urls(
        [
            "https://openrouter.ai/",
            "https://openrouter.ai/jaredpalmer",
            "https://openrouter.ai/de/pricing",
            "https://openrouter.ai/terms",
            "https://openrouter.ai/privacy",
            "https://openrouter.ai/pricing",
        ],
        "openrouter.ai",
    )
    assert "https://openrouter.ai/jaredpalmer" not in picked
    assert "https://openrouter.ai/de/pricing" not in picked
    assert {"https://openrouter.ai", "https://openrouter.ai/terms", "https://openrouter.ai/privacy"} <= set(picked)

    from scripts.eval_general_non_regression import GENERAL_PROMPTS, main as gen_main, run_self_test
    import scripts.eval_inkling2_sandbox as eval_sb

    assert run_self_test()["num_prompts"] == 20

    # Exercise `eval_general_non_regression.main` end-to-end against `eval_inkling2_sandbox.generate_turn_batch`'s
    # exact signature (guards against positional/keyword mismatches before any GPU job runs):
    orig_load = eval_sb.load_inkling2_for_eval
    orig_gen = eval_sb.generate_turn_batch
    try:
        eval_sb.load_inkling2_for_eval = lambda base_model, adapter_dir=None: ("mock_m", "mock_t", [200006])  # type: ignore[assignment]

        def _checked_gen(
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
        ):
            assert allow_tools is False
            assert reasoning_effort == "low"
            assert max_new_tokens >= 1024
            assert len(batch_messages) == len(GENERAL_PROMPTS)
            msgs = [{"role": "assistant", "content": "18"} for _ in batch_messages]
            return msgs, ["18"] * len(batch_messages), [5] * len(batch_messages), 100.0

        eval_sb.generate_turn_batch = _checked_gen  # type: ignore[assignment]
        gen_out = tmp_path / "gen_mock_out.json"
        assert gen_main(["--output", str(gen_out)]) == 0
        assert json.loads(gen_out.read_text(encoding="utf-8"))["num_prompts"] == 20
    finally:
        eval_sb.load_inkling2_for_eval = orig_load  # type: ignore[assignment]
        eval_sb.generate_turn_batch = orig_gen  # type: ignore[assignment]

    try:
        import torch
        from safetensors.torch import save_file
    except ImportError:
        return

    from scripts.combine_peft_lora_adapters import combine_lora_checkpoints

    sft_dir = tmp_path / "sft"
    grpo_dir = tmp_path / "grpo"
    out_dir = tmp_path / "combined"
    sft_dir.mkdir()
    grpo_dir.mkdir()

    cfg1 = {"base_model_name_or_path": "thinkingmachines/Inkling-2-Mini", "r": 16, "lora_alpha": 32, "peft_type": "LORA"}
    cfg2 = {"base_model_name_or_path": "/mnt/halo/sft_merged", "r": 16, "lora_alpha": 32, "peft_type": "LORA"}
    (sft_dir / "adapter_config.json").write_text(json.dumps(cfg1), encoding="utf-8")
    (grpo_dir / "adapter_config.json").write_text(json.dumps(cfg2), encoding="utf-8")

    torch.manual_seed(0)
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.linear.lora_A.weight": torch.randn(16, 64, dtype=torch.bfloat16),
            "base_model.model.layers.0.self_attn.q_proj.linear.lora_B.weight": torch.randn(64, 16, dtype=torch.bfloat16),
        },
        str(sft_dir / "adapter_model.safetensors"),
    )
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.linear.lora_A.weight": torch.randn(16, 64, dtype=torch.bfloat16),
            "base_model.model.layers.0.self_attn.q_proj.linear.lora_B.weight": torch.randn(64, 16, dtype=torch.bfloat16),
        },
        str(grpo_dir / "adapter_model.safetensors"),
    )

    summary = combine_lora_checkpoints(sft_dir, grpo_dir, out_dir)
    assert summary["r_combined"] == 32
    assert summary["lora_alpha_combined"] == 64
    assert summary["base_model_name_or_path"] == "thinkingmachines/Inkling-2-Mini"
    assert summary["max_fp32_relative_error"] < 1e-5

    # Verify `fold_halo_adapter_in_memory` folds Halo mixed `LORA_WITH_EP_EXPERT_LORA`
    # (`o_proj.linear` + `F.linear`-transposed `[E, out, in]` `gate_up_proj`/`down_proj`) exact in fp32->bf16:
    import torch.nn as nn
    from scripts.combine_peft_lora_adapters import scale_lora_checkpoint
    from scripts.eval_inkling2_sandbox import fold_halo_adapter_in_memory

    class _MockOProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)

    class _MockAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.o_proj = _MockOProj()

    class _MockExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Square [E, 16, 16] `gate_up_proj` (mirrors Inkling-2-Mini's square [128, 2304, 2304] where 2*M == H!)
            # plus rectangular [E, 16, 8] `down_proj` in F.linear [E, out, in] convention:
            self.gate_up_proj = nn.Parameter(torch.zeros(4, 16, 16, dtype=torch.bfloat16))
            self.down_proj = nn.Parameter(torch.zeros(4, 16, 8, dtype=torch.bfloat16))

    class _MockMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = _MockExperts()

    class _MockLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _MockAttn()
            self.mlp = _MockMlp()

    class _MockLang(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MockLayer()])

    class _MockInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _MockLang()

    class _MockInkling(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _MockInner()

    mock_m = _MockInkling()
    nn.init.zeros_(mock_m.model.language_model.layers[0].self_attn.o_proj.linear.weight)

    mixed_dir = tmp_path / "mixed_expert_lora"
    mixed_dir.mkdir()
    mixed_cfg = {
        "peft_type": "LORA_WITH_EP_EXPERT_LORA",
        "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini",
        "r": 8,
        "lora_alpha": 16,
        "target_modules": ["linear"],
        "ep_expert_lora": {"r": 8, "lora_alpha": 16, "use_rslora": False, "expert_projections": ["down", "gate", "up"]},
    }
    (mixed_dir / "adapter_config.json").write_text(json.dumps(mixed_cfg), encoding="utf-8")
    la_attn = torch.ones(8, 16, dtype=torch.bfloat16)
    lb_attn = torch.full((16, 8), 0.5, dtype=torch.bfloat16)
    # Runtime grouped GEMM convention: [E, in=16, r=8] @ [E, r=8, out=16] with asymmetric entries so missing
    # `.transpose(1, 2)` on square `gate_up_proj` fails immediately!
    la_gu = torch.zeros(4, 16, 8, dtype=torch.bfloat16)
    la_gu[:, 0, :] = 1.0  # only input feature 0 active -> in F.linear [E, out, in], column 0 must be non-zero!
    lb_gu = torch.zeros(4, 8, 16, dtype=torch.bfloat16)
    lb_gu[:, :, 3] = 0.5  # only output feature 3 active -> in F.linear [E, out, in], row 3 must be non-zero!
    la_dn = torch.ones(4, 8, 8, dtype=torch.bfloat16)
    lb_dn = torch.full((4, 8, 16), 0.125, dtype=torch.bfloat16)
    save_file(
        {
            "base_model.model.model.language_model.layers.0.self_attn.o_proj.linear.lora_A.weight": la_attn,
            "base_model.model.model.language_model.layers.0.self_attn.o_proj.linear.lora_B.weight": lb_attn,
            "base_model.model.model.language_model.layers.0.mlp.experts.gate_up_proj.lora_A": la_gu,
            "base_model.model.model.language_model.layers.0.mlp.experts.gate_up_proj.lora_B": lb_gu,
            "base_model.model.model.language_model.layers.0.mlp.experts.down_proj.lora_A": la_dn,
            "base_model.model.model.language_model.layers.0.mlp.experts.down_proj.lora_B": lb_dn,
        },
        str(mixed_dir / "adapter_model.safetensors"),
    )

    scaled_dir = tmp_path / "mixed_scaled"
    scale_lora_checkpoint(mixed_dir, scaled_dir, 0.5)
    fold_halo_adapter_in_memory(mock_m, scaled_dir)

    # scaling = 16/8 = 2.0, scaled by 0.5 -> effective 1.0:
    assert torch.allclose(
        mock_m.model.language_model.layers[0].self_attn.o_proj.linear.weight.float(),
        torch.full((16, 16), 4.0),
    )
    gu_folded = mock_m.model.language_model.layers[0].mlp.experts.gate_up_proj.float()
    assert torch.allclose(gu_folded[:, 3, 0], torch.full((4,), 4.0))
    assert torch.allclose(gu_folded[:, 0, 3], torch.zeros(4))
    assert torch.allclose(
        mock_m.model.language_model.layers[0].mlp.experts.down_proj.float(),
        torch.full((4, 16, 8), 1.0),
    )


def test_live_sse_har_upload_trajectory_replays_and_live_domains() -> None:
    # 1. Verify pre-audited authentic Firecrawl vendor domains artifact + Evidence-Scoped Neutral Reporting
    live_path = ROOT / "artifacts" / "live_audited_domains.json"
    assert live_path.exists()
    assert live_path.stat().st_size < 5 * 1024 * 1024
    live_blob = live_path.read_text(encoding="utf-8")
    assert find_defamatory_tokens(live_blob) == []
    live_map = json.loads(live_blob)
    expected_real = len(load_live_audited_cache())
    expected_total = expected_real + len(SHOWCASE_AUDITS)
    assert expected_real >= 86
    assert len(live_map) == expected_real
    assert len({**live_map, **SHOWCASE_AUDITS}) == expected_total
    assert set(live_map.keys()) >= {
        "openrouter.ai",
        "whitecircle.ai",
        "huggingface.co",
        "lovable.dev",
        "anthropic.com",
        "openai.com",
    }
    for dom, rec in live_map.items():
        assert rec["is_self_owned_canary"] is False
        assert rec["overall_grade"] in {"A+", "A", "B", "C", "GATED", "UNVERIFIED"}
        axes = {a["axis"] for a in rec["axes"]}
        assert "DATA_RETENTION_AND_TRAINING" in axes
        for ax in rec["axes"]:
            assert ax["grade"] in {"A+", "A", "B", "C", "GATED", "UNVERIFIED"}

    # 2. Verify live HTTP SSE stream, HAR dropzone endpoint, and B200 trajectory replays
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(f"{base}/api/trajectories", timeout=5) as r:
            traj = json.loads(r.read().decode("utf-8"))
            assert len(traj["cases"]) >= 4
            assert len(traj["cases"][0]["runs"]) >= 2

        with urlopen(f"{base}/api/audit/stream?url=openrouter.ai&plan_tier=Self-Serve+Pro", timeout=10) as r:
            raw_sse = r.read().decode("utf-8")
            events = [
                json.loads(ln.removeprefix("data: "))
                for ln in raw_sse.splitlines()
                if ln.startswith("data: ")
            ]
            assert any(e["stage"] == "result" and e["payload"]["audit"]["domain"] == "openrouter.ai" for e in events)

        def _post(path: str, body: dict) -> dict:
            req = Request(
                f"{base}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        har_preset_res = _post("/api/audit_har", {"preset_id": "canary_pre_consent_leak"})
        assert har_preset_res["grade"] == "F"
        assert set(har_preset_res["witness"]["undisclosed_or_pre_consent_trackers"]) == {"fullstory.com", "segment.io"}

        raw_chrome_har = {
            "first_party_domain": "demoapp.io",
            "consent_click_ts_ms": 2000,
            "disclosed_subprocessors": ["posthog.com"],
            "har": {
                "log": {
                    "entries": [
                        {"startedDateTime": "2026-12-05T12:00:00.000Z", "request": {"method": "GET", "url": "https://demoapp.io/"}},
                        {"startedDateTime": "2026-12-05T12:00:00.150Z", "request": {"method": "GET", "url": "https://challenges.cloudflare.com/turnstile/v0/api.js"}},
                        {"startedDateTime": "2026-12-05T12:00:02.400Z", "request": {"method": "POST", "url": "https://us.posthog.com/e/"}},
                    ]
                }
            },
        }
        har_clean_res = _post("/api/audit_har", raw_chrome_har)
        assert har_clean_res["grade"] == "A+"
        assert har_clean_res["witness"]["undisclosed_or_pre_consent_trackers"] == []
    finally:
        srv.shutdown()
        srv.server_close()
