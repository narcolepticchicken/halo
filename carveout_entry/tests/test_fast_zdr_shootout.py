"""Unit and dataset verification tests for the Harmony-corrected fast ZDR shootout."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

from carveout.policy_verifier import PolicyObligation, verify_policy_bundle
from scripts.eval_fast_zdr_shootout import (
    _trim_padded_completion_ids,
    compute_shootout_metrics,
    evaluate_model_prediction,
    extract_final_channel_text,
    extract_policy_json,
    load_dev_boxes,
    main as shootout_main,
    parse_context_box_lines,
    reverify_shootout_report,
)
from scripts.outbound_security_audit import scan_text_blob

ROOT = Path(__file__).resolve().parent.parent
DEV_BOXES_PATH = ROOT / "data" / "zdr_policy_boxes_dev.jsonl"


@pytest.fixture(scope="module")
def dev_items() -> list[dict]:
    if DEV_BOXES_PATH.is_file():
        return load_dev_boxes(DEV_BOXES_PATH)
    from scripts.build_zdr_policy_boxes_dev import build_all_items

    return build_all_items()


def test_harmony_dual_channel_extraction_ignores_analysis_json() -> None:
    decoy_analysis = '{"front_claims": [{"wrong": true}], "gov_obligations": []}'
    final_json = '{"front_claims": [{"obligation_id": "f1"}], "gov_obligations": []}'
    raw = (
        f"<|channel|>analysis<|message|>Drafting JSON {decoy_analysis} wait that is wrong.<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>{final_json}<|return|>"
    )
    extracted = extract_final_channel_text(raw, "openai/gpt-oss-20b")
    assert extracted == final_json
    parsed = extract_policy_json(extracted)
    assert parsed is not None
    assert parsed["front_claims"] == [{"obligation_id": "f1"}]


def test_harmony_constrain_json_variants_and_commentary() -> None:
    final_json = '{"front_claims": [], "gov_obligations": []}'
    for header in (
        "<|channel|>final<|constrain|>json<|message|>",
        "<|channel|>final <|constrain|>json<|message|>",
    ):
        raw = (
            "<|channel|>analysis<|message|>Checking 3-hop definition drift.<|end|>"
            "<|start|>assistant<|channel|>commentary<|message|>Preparing structured payload.<|end|>"
            f"<|start|>assistant{header}{final_json}<|return|>"
        )
        extracted = extract_final_channel_text(raw, "openai/gpt-oss-20b")
        assert extracted == final_json


def test_harmony_truncated_analysis_only_fails_closed() -> None:
    raw = '<|channel|>analysis<|message|>Thinking... {"front_claims": [], "gov_obligations": []}'
    extracted = extract_final_channel_text(raw, "openai/gpt-oss-20b")
    assert extracted == ""
    assert extract_policy_json(extracted) is None


def test_qwen3_think_stripping_and_unclosed_think() -> None:
    final_json = '{"front_claims": [{"obligation_id": "q1"}], "gov_obligations": []}'
    raw = (
        '<think>Let me consider {"front_claims": [{"obligation_id": "decoy"}], "gov_obligations": []}</think>\n'
        f"```json\n{final_json}\n```"
    )
    extracted = extract_final_channel_text(raw, "Qwen/Qwen3-8B")
    assert "<think>" not in extracted
    assert "decoy" not in extracted
    parsed = extract_policy_json(extracted)
    assert parsed is not None
    assert parsed["front_claims"][0]["obligation_id"] == "q1"

    truncated = '<think>Still reasoning without closing {"front_claims": [], "gov_obligations": []}'
    assert extract_final_channel_text(truncated, "Qwen/Qwen3-8B") == ""


def test_quote_grounding_rejects_hallucinations_and_wrong_spans(dev_items: list[dict]) -> None:
    sample = dev_items[1]  # Archetype 2 CARVE-OUT
    payload = {
        "front_claims": sample["gold_front_claims"],
        "gov_obligations": sample["gold_gov_obligations"],
    }

    # 1. Hallucinated quote text -> fail-closes to UNKNOWN
    bad_quote = json.loads(json.dumps(payload))
    bad_quote["gov_obligations"][0]["verbatim_quote"] = "This clause was completely invented by the model."
    res_bad_quote = evaluate_model_prediction(json.dumps(bad_quote), sample, "Qwen/Qwen3-8B")
    assert res_bad_quote["quotes_grounded"] is False
    assert res_bad_quote["grounded"] is False
    assert res_bad_quote["pred_verdict"] == "UNKNOWN"

    # 2. Wrong line span -> fail-closes to UNKNOWN
    bad_lines = json.loads(json.dumps(payload))
    bad_lines["front_claims"][0]["start_line"] = 1
    bad_lines["front_claims"][0]["end_line"] = 1
    res_bad_lines = evaluate_model_prediction(json.dumps(bad_lines), sample, "openai/gpt-oss-20b")
    assert res_bad_lines["quotes_grounded"] is False
    assert res_bad_lines["pred_verdict"] == "UNKNOWN"

    # 3. Mismatched doc_sha256 -> fail-closes to UNKNOWN
    bad_hash = json.loads(json.dumps(payload))
    bad_hash["front_claims"][0]["doc_sha256"] = "0" * 64
    res_bad_hash = evaluate_model_prediction(json.dumps(bad_hash), sample, "openai/gpt-oss-20b")
    assert res_bad_hash["quotes_grounded"] is False
    assert res_bad_hash["pred_verdict"] == "UNKNOWN"

    # 4. Unknown document filename -> fail-closes to UNKNOWN
    bad_doc = json.loads(json.dumps(payload))
    bad_doc["front_claims"][0]["doc"] = "nonexistent.md"
    res_bad_doc = evaluate_model_prediction(json.dumps(bad_doc), sample, "Qwen/Qwen3-8B")
    assert res_bad_doc["quotes_grounded"] is False
    assert res_bad_doc["pred_verdict"] == "UNKNOWN"


def test_dev_benchmark_shape_and_vendor_disjointness(dev_items: list[dict]) -> None:
    assert len(dev_items) == 36
    vendor_counts = Counter(x["vendor_family"] for x in dev_items)
    arch_counts = Counter(x["archetype_id"] for x in dev_items)
    verdict_counts = Counter(x["gold_verdict"] for x in dev_items)

    assert len(vendor_counts) == 6
    assert all(c == 6 for c in vendor_counts.values())
    assert set(arch_counts.keys()) == {1, 2, 3, 4, 5, 6}
    assert all(c == 6 for c in arch_counts.values())
    assert verdict_counts == {
        "CONTRADICTION": 6,
        "CARVE-OUT": 18,
        "CONSISTENT": 6,
        "UNKNOWN": 6,
    }

    # 100% vendor-disjoint from carveout_bench train/val/test (+ pilot + real_world_transfer)
    bench_domains: set[str] = set()
    bench_families: set[str] = set()
    bench_files = [
        ROOT / "data" / "carveout_bench" / "train.jsonl",
        ROOT / "data" / "carveout_bench" / "val.jsonl",
        ROOT / "data" / "carveout_bench" / "test.jsonl",
        ROOT / "data" / "carveout_bench" / "pilot_20_triplets.jsonl",
        ROOT / "data" / "real_world_transfer" / "eval.jsonl",
    ]
    if not all(p.is_file() for p in bench_files[:3]):
        from carveout.dataset.vendors import ALL_VENDORS

        bench_domains.update(v.domain.lower() for v in ALL_VENDORS)
        bench_families.update(v.family_id.lower() for v in ALL_VENDORS)
    for path in bench_files:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("vendor_domain"):
                bench_domains.add(str(row["vendor_domain"]).lower())
            if row.get("vendor_family"):
                bench_families.add(str(row["vendor_family"]).lower())

    dev_domains = {x["vendor_domain"].lower() for x in dev_items}
    dev_families = {x["vendor_family"].lower() for x in dev_items}
    assert dev_domains.isdisjoint(bench_domains)
    assert dev_families.isdisjoint(bench_families)


def test_dev_benchmark_36_of_36_verifier_and_backtranslation_match(dev_items: list[dict]) -> None:
    for item in dev_items:
        docs_lines, header_hashes = parse_context_box_lines(item["context_box"])
        assert item["doc_hashes"] == header_hashes
        for doc_name, raw_text in item["docs"].items():
            assert hashlib.sha256(raw_text.encode("utf-8")).hexdigest() == item["doc_hashes"][doc_name]
            assert docs_lines[doc_name] == raw_text.splitlines()

        front_obs = [PolicyObligation(**x) for x in item["gold_front_claims"]]
        gov_obs = [PolicyObligation(**x) for x in item["gold_gov_obligations"]]
        res = verify_policy_bundle(front_obs, gov_obs)

        assert res["verdict"] == item["gold_verdict"], f"{item['item_id']} verdict mismatch"
        assert res["checker_agreement"] is True, f"{item['item_id']} checker disagreement"
        for bt in res["backtranslations"]:
            dname = bt["doc"]
            s, e = bt["start_line"], bt["end_line"]
            span_text = "\n".join(docs_lines[dname][s - 1 : e])
            assert bt["verbatim_quote"] in span_text
            assert bt["verbatim_quote"] in item["context_box"]
            assert bt["doc_sha256"] == item["doc_hashes"][dname]


def test_end_to_end_shootout_oracle_replay_harmony_and_qwen3(dev_items: list[dict]) -> None:
    harmony_results = []
    qwen_results = []

    for item in dev_items:
        payload_str = json.dumps(
            {
                "front_claims": item["gold_front_claims"],
                "gov_obligations": item["gold_gov_obligations"],
            }
        )
        harmony_raw = (
            "<|channel|>analysis<|message|>Analyzing multi-doc ZDR precedence.<|end|>"
            f"<|start|>assistant<|channel|>final<|constrain|>json<|message|>{payload_str}<|return|>"
        )
        qwen_raw = f"<think>Checking definitions and overrides.</think>\n```json\n{payload_str}\n```"

        harmony_results.append(evaluate_model_prediction(harmony_raw, item, "openai/gpt-oss-20b"))
        qwen_results.append(evaluate_model_prediction(qwen_raw, item, "Qwen/Qwen3-8B"))

    for res_list in (harmony_results, qwen_results):
        metrics = compute_shootout_metrics(res_list, total_completion_tokens=7200, wall_seconds=3.6)
        assert metrics["total_items"] == 36
        assert metrics["verdict_accuracy"] == 1.0
        assert metrics["clean_twin_ppv"] == 1.0
        assert metrics["unknown_calibration"] == 1.0
        assert metrics["grounding_rate"] == 1.0
        assert metrics["tokens_per_second"] == 2000.0


def test_clean_twin_ppv_penalizes_false_alarm(dev_items: list[dict]) -> None:
    consistent_item = next(x for x in dev_items if x["gold_verdict"] == "CONSISTENT")
    fake_carveout = json.dumps(
        {
            "front_claims": consistent_item["gold_front_claims"],
            "gov_obligations": [
                {
                    **consistent_item["gold_gov_obligations"][0],
                    "obligation_id": "false_alarm_gov",
                    "retention_hours_bound": 720,
                    "bound_direction": "eq",
                    "permits_retention_above_zero": True,
                    "permits_training": True,
                    "precedence_rank": 4,
                    "overrides_explicitly": True,
                    "doc": consistent_item["gold_gov_obligations"][0]["doc"],
                    "doc_sha256": consistent_item["gold_gov_obligations"][0]["doc_sha256"],
                    "start_line": consistent_item["gold_gov_obligations"][0]["start_line"],
                    "end_line": consistent_item["gold_gov_obligations"][0]["end_line"],
                    "verbatim_quote": consistent_item["gold_gov_obligations"][0]["verbatim_quote"],
                }
            ],
        }
    )
    row = evaluate_model_prediction(fake_carveout, consistent_item, "Qwen/Qwen3-8B")
    assert row["pred_verdict"] == "CARVE-OUT"
    assert row["raw_output"] == fake_carveout
    metrics = compute_shootout_metrics([row], total_completion_tokens=100, wall_seconds=1.0)
    assert metrics["clean_twin_ppv"] == 0.0


def test_raw_output_preserved_and_reverify_z3_cli(dev_items: list[dict], tmp_path: Path) -> None:
    sample_ok = dev_items[0]
    ok_raw = "<think>ok</think>\n" + json.dumps(
        {
            "front_claims": sample_ok["gold_front_claims"],
            "gov_obligations": sample_ok["gold_gov_obligations"],
        }
    )
    res_ok = evaluate_model_prediction(ok_raw, sample_ok, "Qwen/Qwen3-8B", require_z3=True)
    assert res_ok["raw_output"] == ok_raw
    assert res_ok["z3_verified"] is True

    bad_json_raw = "<think>truncated"
    res_bad_json = evaluate_model_prediction(bad_json_raw, sample_ok, "Qwen/Qwen3-8B")
    assert res_bad_json["raw_output"] == bad_json_raw
    assert res_bad_json["z3_verified"] is False

    bad_ground_raw = json.dumps({"front_claims": [{"doc": "missing.md"}], "gov_obligations": []})
    res_bad_ground = evaluate_model_prediction(bad_ground_raw, sample_ok, "Qwen/Qwen3-8B")
    assert res_bad_ground["raw_output"] == bad_ground_raw
    assert res_bad_ground["z3_verified"] is False

    # Simulate a pre-Z3 shootout JSON whose summary was stale and z3_verified was False
    stale_report = {
        "benchmark": "zdr_policy_boxes_dev.jsonl",
        "total_items": 1,
        "models": {
            "Qwen/Qwen3-8B": {
                "backend": "transformers",
                "summary": {"total_completion_tokens": 123, "wall_seconds": 1.5, "verdict_accuracy": 0.0},
                "per_item": [
                    {
                        **res_ok,
                        "pred_verdict": "UNKNOWN",
                        "correct": False,
                        "z3_verified": False,
                    }
                ],
            }
        },
    }
    in_json = tmp_path / "stale_shootout.json"
    out_json = tmp_path / "reverified_shootout.json"
    in_json.write_text(json.dumps(stale_report), encoding="utf-8")

    dev_in_path = DEV_BOXES_PATH
    if not dev_in_path.is_file():
        dev_in_path = tmp_path / "zdr_dev_boxes.jsonl"
        dev_in_path.write_text("\n".join(json.dumps(it) for it in dev_items) + "\n", encoding="utf-8")
    rc = shootout_main(
        [
            "--reverify-z3",
            str(in_json),
            "--input",
            str(dev_in_path),
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    reverified = json.loads(out_json.read_text(encoding="utf-8"))
    model_blob = reverified["models"]["Qwen/Qwen3-8B"]
    assert model_blob["reverified_z3"] is True
    assert model_blob["summary"]["verdict_accuracy"] == 1.0
    assert model_blob["per_item"][0]["z3_verified"] is True
    assert model_blob["per_item"][0]["correct"] is True

    # Also test direct helper and padding trim helper
    trimmed_distinct = _trim_padded_completion_ids([10, 20, 99, 0, 0], pad_id=0, eos_id=99)
    assert trimmed_distinct == [10, 20, 99]
    trimmed_shared = _trim_padded_completion_ids([10, 20, 0, 0, 0], pad_id=0, eos_id=0)
    assert trimmed_shared == [10, 20, 0]
    recheck = reverify_shootout_report(json.loads(in_json.read_text(encoding="utf-8")), dev_items, require_z3=True)
    assert recheck["models"]["Qwen/Qwen3-8B"]["summary"]["verdict_accuracy"] == 1.0


def test_security_hygiene_new_files() -> None:
    for rel in (
        "data/zdr_policy_boxes_dev.jsonl",
        "scripts/eval_fast_zdr_shootout.py",
        "scripts/build_zdr_policy_boxes_dev.py",
        "tests/test_fast_zdr_shootout.py",
    ):
        if not (ROOT / rel).is_file():
            continue
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_blob(rel, text, []) == []
