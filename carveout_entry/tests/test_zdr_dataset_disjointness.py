"""Disjointness, 5-gram Jaccard, Z3 verification, and Halo export tests for ZDR train/val datasets."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics

import pytest

from carveout.policy_verifier import PolicyObligation, verify_policy_bundle
from carveout.zdr_grpo_reward import compute_zdr_reward
from scripts.eval_fast_zdr_shootout import load_dev_boxes, parse_context_box_lines
from scripts.outbound_security_audit import scan_text_blob

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "zdr_policy_boxes_train.jsonl"
VAL_PATH = ROOT / "data" / "zdr_policy_boxes_val.jsonl"
DEV_PATH = ROOT / "data" / "zdr_policy_boxes_dev.jsonl"
BENCH_TEST_PATH = ROOT / "data" / "carveout_bench" / "test.jsonl"
HALO_DIR = ROOT / "data" / "halo_zdr_qwen3"


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < 5:
        return set()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


def _extract_doc_text(row: dict) -> str:
    if isinstance(row.get("docs"), dict):
        return "\n".join(row["docs"].values())
    if isinstance(row.get("bundle"), dict):
        return "\n".join(row["bundle"].values())
    return str(row.get("context_box", ""))


@pytest.fixture(scope="module")
def train_items() -> list[dict]:
    if TRAIN_PATH.is_file():
        return load_dev_boxes(TRAIN_PATH)
    from scripts.build_zdr_policy_boxes_train import TRAIN_VENDORS, build_split_items

    return build_split_items(TRAIN_VENDORS, "train")


@pytest.fixture(scope="module")
def val_items() -> list[dict]:
    if VAL_PATH.is_file():
        return load_dev_boxes(VAL_PATH)
    from scripts.build_zdr_policy_boxes_train import VAL_VENDORS, build_split_items

    return build_split_items(VAL_VENDORS, "val")


def test_train_and_val_shape_and_archetype_balance(train_items: list[dict], val_items: list[dict]) -> None:
    assert len(train_items) == 240
    assert len(val_items) == 36

    for items, expected_vendors in ((train_items, 40), (val_items, 6)):
        v_counts = Counter(x["vendor_family"] for x in items)
        a_counts = Counter(x["archetype"] for x in items)
        assert len(v_counts) == expected_vendors
        assert all(c == 6 for c in v_counts.values())
        assert set(a_counts.keys()) == {
            "route_toggle_split",
            "safety_flag_override",
            "cache_or_upload_split",
            "telemetry_definition_drift",
            "clean_twin_or_signed_cure",
            "nda_gate_or_unresolved_ambiguity",
        }
        assert all(c == expected_vendors for c in a_counts.values())


def test_zero_vendor_overlap_with_dev_val_and_carveout_bench(
    train_items: list[dict],
    val_items: list[dict],
) -> None:
    train_fams = {x["vendor_family"].lower() for x in train_items}
    train_doms = {x["vendor_domain"].lower() for x in train_items}
    val_fams = {x["vendor_family"].lower() for x in val_items}
    val_doms = {x["vendor_domain"].lower() for x in val_items}

    # Train vs Val strictly disjoint
    assert train_fams.isdisjoint(val_fams)
    assert train_doms.isdisjoint(val_doms)

    heldout_files = [
        DEV_PATH,
        BENCH_TEST_PATH,
        ROOT / "data" / "carveout_bench" / "train.jsonl",
        ROOT / "data" / "carveout_bench" / "val.jsonl",
        ROOT / "data" / "carveout_bench" / "pilot_20_triplets.jsonl",
        ROOT / "data" / "real_world_transfer" / "eval.jsonl",
    ]
    other_fams: set[str] = set()
    other_doms: set[str] = set()
    if not DEV_PATH.is_file():
        from scripts.build_zdr_policy_boxes_dev import build_all_items

        for row in build_all_items():
            other_fams.add(str(row["vendor_family"]).lower())
            other_doms.add(str(row["vendor_domain"]).lower())
    if not BENCH_TEST_PATH.is_file():
        from carveout.dataset.vendors import ALL_VENDORS

        other_fams.update(v.family_id.lower() for v in ALL_VENDORS)
        other_doms.update(v.domain.lower() for v in ALL_VENDORS)
    for p in heldout_files:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("vendor_family"):
                other_fams.add(str(row["vendor_family"]).lower())
            if row.get("vendor_domain"):
                other_doms.add(str(row["vendor_domain"]).lower())

    assert (train_fams | val_fams).isdisjoint(other_fams)
    assert (train_doms | val_doms).isdisjoint(other_doms)


def test_five_gram_jaccard_below_threshold_against_dev_and_bench_test(
    train_items: list[dict],
    val_items: list[dict],
) -> None:
    if DEV_PATH.is_file():
        dev_items = load_dev_boxes(DEV_PATH)
    else:
        from scripts.build_zdr_policy_boxes_dev import build_all_items

        dev_items = build_all_items()
    if BENCH_TEST_PATH.is_file():
        bench_test_items = load_dev_boxes(BENCH_TEST_PATH)
    else:
        from carveout.dataset.compiler import load_or_compile_split_episodes

        bench_test_items = [ep.to_dict() for ep in load_or_compile_split_episodes("test")]

    src_grams = [(_extract_doc_text(r), r["context_box"]) for r in (*train_items, *val_items)]
    src_doc_5g = [_word_5grams(d) for d, _ in src_grams]
    src_cb_5g = [_word_5grams(cb) for _, cb in src_grams]

    tgt_rows = [*dev_items, *bench_test_items]
    tgt_doc_5g = [_word_5grams(_extract_doc_text(r)) for r in tgt_rows]
    tgt_cb_5g = [_word_5grams(r.get("context_box") or _extract_doc_text(r)) for r in tgt_rows]

    max_doc_j = 0.0
    max_cb_j = 0.0
    for sg_doc, sg_cb in zip(src_doc_5g, src_cb_5g):
        for tg_doc, tg_cb in zip(tgt_doc_5g, tgt_cb_5g):
            u_doc = sg_doc | tg_doc
            if u_doc:
                max_doc_j = max(max_doc_j, len(sg_doc & tg_doc) / len(u_doc))
            u_cb = sg_cb | tg_cb
            if u_cb:
                max_cb_j = max(max_cb_j, len(sg_cb & tg_cb) / len(u_cb))

    assert max_doc_j < 0.55, f"max docs 5-gram Jaccard too high: {max_doc_j:.4f}"
    assert max_cb_j < 0.55, f"max context_box 5-gram Jaccard too high: {max_cb_j:.4f}"


def test_all_276_train_and_val_items_pass_z3_bundle_verification(
    train_items: list[dict],
    val_items: list[dict],
) -> None:
    for item in (*train_items, *val_items):
        docs_lines, header_hashes = parse_context_box_lines(item["context_box"])
        assert item["doc_hashes"] == header_hashes
        for dname, dtext in item["docs"].items():
            assert hashlib.sha256(dtext.encode("utf-8")).hexdigest() == item["doc_hashes"][dname]
            assert docs_lines[dname] == dtext.splitlines()

        front_obs = [PolicyObligation(**x) for x in item["gold_front_claims"]]
        gov_obs = [PolicyObligation(**x) for x in item["gold_gov_obligations"]]
        res = verify_policy_bundle(front_obs, gov_obs, require_z3=True)
        assert res["verdict"] == item["gold_verdict"]
        assert res["checker_agreement"] is True
        assert res["z3_verdict"] == item["gold_verdict"]


def test_halo_qwen3_sft_and_offline_grpo_exports(train_items: list[dict], val_items: list[dict]) -> None:
    if (HALO_DIR / "sft_train.jsonl").is_file():
        sft_train = load_dev_boxes(HALO_DIR / "sft_train.jsonl")
        sft_val = load_dev_boxes(HALO_DIR / "sft_val.jsonl")
        grpo_train = load_dev_boxes(HALO_DIR / "offline_grpo_train.jsonl")
    else:
        import tempfile
        from scripts.build_zdr_policy_boxes_train import export_halo_datasets

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            export_halo_datasets(train_items, val_items, td_p)
            sft_train = load_dev_boxes(td_p / "sft_train.jsonl")
            sft_val = load_dev_boxes(td_p / "sft_val.jsonl")
            grpo_train = load_dev_boxes(td_p / "offline_grpo_train.jsonl")

    assert len(sft_train) == 240
    assert len(sft_val) == 36
    assert len(grpo_train) == 240

    for row in (*sft_train, *sft_val):
        msgs = row["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[2]["content"].startswith("<think>\n")
        assert "\n</think>\n{" in msgs[2]["content"]

    total_completions = 0
    for item, row in zip(train_items, grpo_train):
        assert set(row.keys()) == {"prompt", "completions", "rewards"}
        assert [m["role"] for m in row["prompt"]] == ["system", "user"]
        assert len(row["completions"]) == 4
        assert len(row["rewards"]) == 4
        assert statistics.pstdev(row["rewards"]) > 0.0
        for comp_msgs, stored_reward in zip(row["completions"], row["rewards"]):
            assert len(comp_msgs) == 1 and comp_msgs[0]["role"] == "assistant"
            recomputed = compute_zdr_reward(comp_msgs[0]["content"], item, require_z3=True)
            assert recomputed == pytest.approx(stored_reward)
        total_completions += len(row["completions"])

    assert total_completions == 960


def test_security_hygiene_train_artifacts() -> None:
    for rel in (
        "scripts/build_zdr_policy_boxes_train.py",
        "tests/test_zdr_dataset_disjointness.py",
        "data/zdr_policy_boxes_train.jsonl",
        "data/zdr_policy_boxes_val.jsonl",
        "data/halo_zdr_qwen3/sft_train.jsonl",
        "data/halo_zdr_qwen3/sft_val.jsonl",
        "data/halo_zdr_qwen3/offline_grpo_train.jsonl",
    ):
        if not (ROOT / rel).is_file():
            continue
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert scan_text_blob(rel, text, []) == []
