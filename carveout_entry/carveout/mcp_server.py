"""Minimal 3-Tool MCP Server (`carveout-mcp`) over JSON-RPC 2.0 `stdio`.

Minimal-schema 3-tool MCP design: exposes ONLY 3 sharp,
deterministic tools so coding agents in Cursor / Claude Code / Windsurf can
audit SaaS dependencies, simulate SLA/renewal exposure, and diff ToS changes
without bloating context windows:
  1. `audit_url`
  2. `simulate_sla_and_exit`
  3. `diff_policy_snapshot`
"""

from __future__ import annotations

import json
import sys
from typing import Any
from urllib.parse import urlparse

from carveout.live_auditor import audit_live_domain, normalize_domain
from carveout.schemas import (
    compute_exit_and_renewal_oracle,
    compute_sla_payout_oracle,
)
from carveout.showcase_data import SHOWCASE_AUDITS
from scripts.firecrawl_ingest import diff_policy_snapshots


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "audit_url",
        "description": (
            "Audit an AI or SaaS product URL/domain across CARVEOUT's 5 deterministic axes "
            "(data retention/training, SLA effective payout, renewal ratchet, output/benchmark "
            "rights, and pre-consent wire beacons), returning an SSL-Labs grade (A+ to F or GATED) "
            "and verbatim SHA-256 clause diffs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Product URL or domain (e.g. 'vaultcode.dev' or 'openrouter.ai')."},
                "plan_tier": {"type": "string", "default": "Self-Serve Pro"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "simulate_sla_and_exit",
        "description": (
            "Run exact Decimal SLA payout and ISO calendar renewal/clawback arithmetic for "
            "custom monthly seat spend, metered token spend, outage minutes, and cancel click date."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "monthly_seat_usd": {"type": "number", "default": 200.0},
                "monthly_token_usage_usd": {"type": "number", "default": 25000.0},
                "outage_mins": {"type": "integer", "default": 840},
                "claim_submitted_business_day": {"type": "integer", "default": 6},
                "upstream_provider_fault": {"type": "boolean", "default": False},
                "signup_date_iso": {"type": "string", "default": "2026-01-15"},
                "cancel_click_date_iso": {"type": "string", "default": "2026-11-26"},
                "monthly_list_rate_usd": {"type": "number", "default": 1500.0},
                "promotional_discount_pct": {"type": "number", "default": 0.20},
            },
            "required": [],
        },
    },
    {
        "name": "diff_policy_snapshot",
        "description": (
            "Compute SHA-256 digests and unified line-by-line diffs between two policy "
            "bundle snapshots to detect newly introduced carveouts or retention changes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_bundle": {"type": "object", "additionalProperties": {"type": "string"}},
                "new_bundle": {"type": "object", "additionalProperties": {"type": "string"}},
            },
            "required": ["old_bundle", "new_bundle"],
        },
    },
]


def _normalize_domain(url_or_domain: str) -> str:
    raw = url_or_domain.strip().lower()
    if "://" in raw:
        host = urlparse(raw).hostname or raw
    else:
        host = raw.split("/")[0]
    return host.removeprefix("www.")


def execute_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "audit_url":
        dom = normalize_domain(str(arguments.get("url", "")))
        plan_tier = str(arguments.get("plan_tier", "Self-Serve Pro"))
        force_live = bool(arguments.get("force_live", False))
        return audit_live_domain(dom, plan_tier=plan_tier, force_live=force_live)

    if name == "simulate_sla_and_exit":
        seat = str(arguments.get("monthly_seat_usd", "200.00"))
        tokens = str(arguments.get("monthly_token_usage_usd", "25000.00"))
        outage = int(arguments.get("outage_mins", 840))
        claim_day = int(arguments.get("claim_submitted_business_day", 6))
        up_fault = bool(arguments.get("upstream_provider_fault", False))

        headline_sla = compute_sla_payout_oracle(
            sla_committed=True,
            monthly_seat_usd=seat,
            monthly_token_usage_usd=tokens,
            outage_durations_mins=[outage],
            min_consecutive_outage_mins=1,
            excludes_upstream_provider_fault=False,
            upstream_provider_fault=up_fault,
            claim_window_business_days=30,
            claim_submitted_business_day=claim_day,
            credit_tiers=[(15, "0.10"), (120, "0.25"), (480, "0.50")],
            cap_pct_of_fee_pool="0.50",
            fee_pool_includes_token_usage=True,
        )
        carveout_sla = compute_sla_payout_oracle(
            sla_committed=True,
            monthly_seat_usd=seat,
            monthly_token_usage_usd=tokens,
            outage_durations_mins=[outage],
            min_consecutive_outage_mins=45,
            excludes_upstream_provider_fault=True,
            upstream_provider_fault=up_fault,
            claim_window_business_days=5,
            claim_submitted_business_day=claim_day,
            credit_tiers=[(45, "0.10"), (240, "0.25"), (480, "0.50")],
            cap_pct_of_fee_pool="0.10",
            fee_pool_includes_token_usage=False,
        )
        exit_carveout = compute_exit_and_renewal_oracle(
            signup_date_iso=str(arguments.get("signup_date_iso", "2026-01-15")),
            cancel_click_date_iso=str(arguments.get("cancel_click_date_iso", "2026-11-26")),
            term_days=360,
            notice_days_before_renewal=60,
            monthly_list_rate_usd=str(arguments.get("monthly_list_rate_usd", "1500.00")),
            promotional_discount_pct=str(arguments.get("promotional_discount_pct", "0.20")),
            early_cancel_claws_back_promo_discount=True,
        )
        return {
            "implied_headline_sla_payout_usd": headline_sla["payout_usd"],
            "fine_print_carveout_sla_payout_usd": carveout_sla["payout_usd"],
            "renewal_ratchet_exit": exit_carveout,
        }

    if name == "diff_policy_snapshot":
        old_b = arguments.get("old_bundle") or {}
        new_b = arguments.get("new_bundle") or {}
        return diff_policy_snapshots(old_b, new_b)

    raise ValueError(f"Unknown MCP tool: {name!r}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return response (or None for notifications)."""
    method = req.get("method", "")
    req_id = req.get("id")

    if method.startswith("notifications/"):
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "carveout-mcp", "version": "0.1.0"},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": MCP_TOOLS},
        }

    if method == "tools/call":
        params = req.get("params") or {}
        tool_name = str(params.get("name", ""))
        tool_args = params.get("arguments") or {}
        try:
            data = execute_mcp_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            req = json.loads(stripped)
            resp = handle_jsonrpc_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
