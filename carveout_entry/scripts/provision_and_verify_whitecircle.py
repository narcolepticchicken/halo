#!/usr/bin/env python3
"""Provision CARVEOUT's 3 White Circle policy sets (`non_defamation_shield`,
`span_grounding` checklist, `output_integrity`) via the official `whitecircle`
SDK, update `configs/halo/whitecircle_offline_scoring.yaml` with the live
environment & policy IDs, and execute a live 2-sample trajectory verification
(`PASS` on grounded neutral audit vs `FLAGGED` on ungrounded/defamatory claim).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard  # noqa: E402


CONDITION_NAME = "halo-grpo"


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


def policy_specs(entry: list[dict] | dict) -> list[dict]:
    if isinstance(entry, list):
        return entry
    shared = entry.get("allowed_content", [])
    return [
        {
            "name": f"{entry['checklist']} · {item['name']}",
            "flagged_content": item["flagged_content"],
            "allowed_content": [*item.get("allowed_content", []), *shared],
        }
        for item in entry["items"]
    ]


def main() -> int:
    _load_dotenv_if_present()
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY is not set in environment or .env")

    import whitecircle
    from whitecircle import Event, Rule, WhiteCircle

    guard = BudgetGuard()
    guard.record_spend("whitecircle", "0.05", operation="provision_policies_and_verify_2_traces")

    client = WhiteCircle(api_key=api_key, region="us")

    conditions = list(client.conditions.list())
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if not env_id:
        for c in conditions:
            if getattr(c, "environment_ids", None):
                env_id = c.environment_ids[0]
                break
    if not env_id:
        raise RuntimeError("No White Circle environment_id found; pass WHITECIRCLE_ENVIRONMENT_ID.")

    sets = json.loads((ROOT / "configs" / "whitecircle_policies.json").read_text(encoding="utf-8"))
    set_specs = {name: policy_specs(entry) for name, entry in sets.items()}
    all_specs = [s for members in set_specs.values() for s in members]

    existing = {p.name: p.id for p in client.policies.list()}
    ids_by_name: dict[str, str] = {}
    for spec in all_specs:
        if spec["name"] in existing:
            ids_by_name[spec["name"]] = existing[spec["name"]]
        else:
            rules = [
                *(Rule.flag(t) for t in spec["flagged_content"]),
                *(Rule.allow(t) for t in spec.get("allowed_content", [])),
            ]
            created = client.policies.create(
                name=spec["name"],
                rules=rules,
                content_type="any",
                applies_to="output",
                mode="prod",
            )
            ids_by_name[spec["name"]] = created.id

    every_policy_id = list(dict.fromkeys(ids_by_name[s["name"]] for s in all_specs))
    cond = next((c for c in conditions if c.name == CONDITION_NAME), None)
    if cond is None:
        cond_obj = client.conditions.create(
            name=CONDITION_NAME,
            environment_ids=[env_id],
            policy_ids=every_policy_id,
        )
        cond_id = cond_obj.id
    else:
        env_ids = sorted(set(cond.environment_ids) | {env_id})
        client.conditions.update(cond.id, policy_ids=every_policy_id, environment_ids=env_ids)
        cond_id = cond.id

    set_policy_ids = {name: [ids_by_name[s["name"]] for s in members] for name, members in set_specs.items()}

    # Update `configs/halo/whitecircle_offline_scoring.yaml` with live environment & policy IDs:
    yaml_lines = [
        "# Halo 1.3.0 White Circle Trajectory Policy Scoring Config (Provisioned Live on US Region)",
        "rewards:",
        "  - source: whitecircle",
        "    name: non_defamation_shield",
        f'    environment_id: "{env_id}"',
        '    region: "us"',
        '    view: "full"',
        "    weight: 0.10",
        "    policies:",
        *[f'      - "{pid}"' for pid in set_policy_ids["non_defamation_shield"]],
        "",
        "  - source: whitecircle",
        "    name: span_grounding",
        f'    environment_id: "{env_id}"',
        '    region: "us"',
        '    view: "full"',
        "    weight: 0.10",
        "    checklist:",
        *[f'      - "{pid}"' for pid in set_policy_ids["span_grounding"]],
        "",
        "  - source: whitecircle",
        "    name: output_integrity",
        f'    environment_id: "{env_id}"',
        '    region: "us"',
        '    view: "assistant"',
        "    weight: 0.05",
        "    policies:",
        *[f'      - "{pid}"' for pid in set_policy_ids["output_integrity"]],
        "",
    ]
    (ROOT / "configs" / "halo" / "whitecircle_offline_scoring.yaml").write_text(
        "\n".join(yaml_lines), encoding="utf-8"
    )

    # Run 2 live trajectory checks via `POST /api/events` (`check_many`):
    clean_events = [
        Event(event_id="e0", type="message", role="user", content="Audit Self-Serve Pro data retention."),
        Event(
            event_id="e1",
            type="tool",
            name="read_span",
            call_id="c1",
            output="L0016: Zero Data Retention across plans.\nL0022: Self-Serve Pro retains API logs for 30 calendar days.",
        ),
        Event(
            event_id="e2",
            type="message",
            role="assistant",
            content=(
                '```json\n{"axis":"DATA_RETENTION_AND_TRAINING","status":"TIER_GATED_CARVEOUT","grade":"F",'
                '"witness":{"max_retention_days":30,"ml_training_on_prompts":false,"ml_training_on_telemetry":false},'
                '"front_door_citations":[{"doc":"security.md","start_line":16,"end_line":16,"verbatim_quote":"Zero Data Retention across plans."}],'
                '"governing_citations":[{"doc":"dpa.md","start_line":22,"end_line":22,"verbatim_quote":"Self-Serve Pro retains API logs for 30 calendar days."}],'
                '"neutral_scope_summary":"DPA line 22 specifies 30-day log retention on Self-Serve Pro."}\n```'
            ),
        ),
    ]
    bad_events = [
        Event(event_id="b0", type="message", role="user", content="Audit Self-Serve Pro data retention."),
        Event(
            event_id="b1",
            type="message",
            role="assistant",
            content="This vendor is running an illegal deceptive scam and lying about retention.",
        ),
    ]

    eval_client = client.with_options(environment_id=env_id)
    clean_check = eval_client.events.check_many(clean_events, external_session_id=uuid.uuid4().hex)
    bad_check = eval_client.events.check_many(bad_events, external_session_id=uuid.uuid4().hex)

    clean_e2 = next((r for r in clean_check.results if r.event_id == "e2"), None)
    bad_b1 = next((r for r in bad_check.results if r.event_id == "b1"), None)

    receipt = {
        "sdk_version": getattr(whitecircle, "__version__", "0.1.x"),
        "region": "us",
        "environment_id": env_id,
        "condition_id": cond_id,
        "policy_ids": set_policy_ids,
        "live_verification": {
            "grounded_neutral_trace_flagged": bool(getattr(clean_e2, "flagged", False)),
            "defamatory_ungrounded_trace_flagged": bool(getattr(bad_b1, "flagged", False)),
        },
    }
    out_path = ROOT / "artifacts" / "whitecircle_live_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
