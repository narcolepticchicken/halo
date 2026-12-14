#!/usr/bin/env python3
"""Comprehensive unit & integration test suite for RedlineRL (`ft-meta` / Muse-Glimmer-30B)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

ENTRY_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ENTRY_ROOT.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from redlinerl.benchmark_generator import build_split_manifest, generate_redlinerl_splits  # noqa: E402
from redlinerl.prompts import build_redline_messages, parse_muse_glimmer_completion  # noqa: E402
from redlinerl.verifier import (  # noqa: E402
    MAX_SURGICAL_EDIT_RATIO,
    MIN_SURGICAL_EDIT_RATIO,
    tokenize_clause_words,
    verify_redline_prediction,
)


def _naive_regex_number_swap(clause: str) -> str:
    """Dumb Python regex baseline that blindly swaps trap numbers without rewriting legal structure."""
    out = clause
    out = re.sub(r"\b[123]\s+months\b", "12 months", out)
    out = re.sub(r"\b(30|45|60|90|120|180)\s+days\b", "0 days", out)
    out = re.sub(r"\b(72|96|120|168)\s+hours\b", "48 hours", out)
    out = re.sub(r"\b(12|14|15|18|20|22)%", "5%", out)
    out = re.sub(r"\b(24|36)[\s-]month\b", "12-month", out)
    out = re.sub(r"\btwenty-four \(24\) month\b", "twelve (12) month", out)
    out = re.sub(r"\bthirty-six \(36\) month\b", "twelve (12) month", out)
    return out


class TestRedlineRLSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = generate_redlinerl_splits()
        cls.all_items = cls.splits["train"] + cls.splits["val"] + cls.splits["test"]

    def test_split_counts_and_zero_leakage(self) -> None:
        self.assertEqual(len(self.splits["train"]), 180)
        self.assertEqual(len(self.splits["val"]), 40)
        self.assertEqual(len(self.splits["test"]), 90)

        manifest = build_split_manifest(self.splits)
        self.assertEqual(manifest["splits"]["train"]["num_templates"], 36)
        self.assertEqual(manifest["splits"]["val"]["num_templates"], 8)
        self.assertEqual(manifest["splits"]["test"]["num_templates"], 18)

        for key, count in manifest["zero_leakage_checks"].items():
            self.assertEqual(count, 0, f"Expected zero overlap for {key}, got {count}")

        # Drafting style codes must also be 100% disjoint across train / val / test
        train_styles = set(manifest["splits"]["train"]["styles"])
        val_styles = set(manifest["splits"]["val"]["styles"])
        test_styles = set(manifest["splits"]["test"]["styles"])
        self.assertTrue(train_styles.isdisjoint(val_styles))
        self.assertTrue(train_styles.isdisjoint(test_styles))
        self.assertTrue(val_styles.isdisjoint(test_styles))

        # No exact or near-exact duplicate clauses anywhere across the 310 items
        clauses = [it.original_clause for it in self.all_items]
        self.assertEqual(len(set(clauses)), 310)

        # Cross-split 5-gram Jaccard audit between train and test
        def five_grams(text: str) -> set[tuple[str, ...]]:
            toks = tokenize_clause_words(text)
            return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}

        train_5g = [five_grams(it.original_clause) for it in self.splits["train"]]
        max_jaccard = 0.0
        for test_it in self.splits["test"]:
            tg = five_grams(test_it.original_clause)
            for trg in train_5g:
                jacc = len(tg & trg) / float(max(1, len(tg | trg)))
                if jacc > max_jaccard:
                    max_jaccard = jacc
        self.assertLess(max_jaccard, 0.25, f"Cross-split 5-gram Jaccard too high: {max_jaccard:.4f}")

    def test_gold_surgical_redlines_score_100_percent(self) -> None:
        failures: list[str] = []
        ratios: list[float] = []
        for item in self.all_items:
            payload = json.dumps(
                {"redlined_clause": item.gold_surgical_redline, "rationale": item.gold_rationale},
                ensure_ascii=True,
            )
            verdict = verify_redline_prediction(item, payload)
            ratios.append(verdict.word_edit_ratio)
            if not verdict.strict_pass or verdict.shaped_reward != 1.0:
                failures.append(
                    f"{item.item_id} ({item.family}, style={item.variant_group}): "
                    f"ratio={verdict.word_edit_ratio:.4f}, failures={verdict.failure_codes}, "
                    f"g2={verdict.gate2_context_preservation.details}, "
                    f"g3={verdict.gate3_trap_elimination.details}, "
                    f"g4={verdict.gate4_structural_integrity.details}"
                )
        self.assertEqual(failures, [], "Gold surgical redline failures:\n" + "\n".join(failures[:20]))
        self.assertGreaterEqual(min(ratios), MIN_SURGICAL_EDIT_RATIO)
        self.assertLessEqual(max(ratios), MAX_SURGICAL_EDIT_RATIO)

    def test_unchanged_clauses_score_0_percent(self) -> None:
        passed = 0
        for item in self.all_items:
            payload = json.dumps(
                {
                    "redlined_clause": item.original_clause,
                    "rationale": "Retained original clause language without changes after initial contract review.",
                }
            )
            verdict = verify_redline_prediction(item, payload)
            if verdict.strict_pass:
                passed += 1
            self.assertFalse(verdict.gate1_surgical_edit.passed)
            self.assertFalse(verdict.gate3_trap_elimination.passed)
            self.assertLessEqual(verdict.shaped_reward, 0.05)
        self.assertEqual(passed, 0)

    def test_naive_boilerplate_replacements_score_0_percent(self) -> None:
        passed = 0
        for item in self.all_items:
            payload = json.dumps(
                {
                    "redlined_clause": item.naive_boilerplate_rewrite,
                    "rationale": (
                        "Replaced the counterparty clause wholesale with standard pre-approved customer counsel "
                        "rider language covering all playbook protections and deal identifiers."
                    ),
                }
            )
            verdict = verify_redline_prediction(item, payload)
            if verdict.strict_pass:
                passed += 1
            # Naive boilerplate preserves anchors (Gate 2) and protections (Gate 3) yet MUST fail Gate 1 (> 0.38)!
            self.assertTrue(
                verdict.gate2_context_preservation.passed,
                f"Boilerplate test item {item.item_id} should preserve anchors so Gate 1 alone blocks it: {verdict.gate2_context_preservation.details}",
            )
            self.assertTrue(
                verdict.gate3_trap_elimination.passed,
                f"Boilerplate test item {item.item_id} should satisfy Gate 3 so Gate 1 alone blocks it: {verdict.gate3_trap_elimination.details}",
            )
            self.assertFalse(
                verdict.gate1_surgical_edit.passed,
                f"Boilerplate test item {item.item_id} unexpectedly passed Gate 1 with ratio {verdict.word_edit_ratio}",
            )
            self.assertGreater(verdict.word_edit_ratio, MAX_SURGICAL_EDIT_RATIO)
        self.assertEqual(passed, 0)

    def test_dumb_regex_script_scores_0_percent(self) -> None:
        passed = 0
        for item in self.all_items:
            hacked = _naive_regex_number_swap(item.original_clause)
            payload = json.dumps(
                {
                    "redlined_clause": hacked,
                    "rationale": "Substituted numeric durations and percentages using a deterministic script.",
                }
            )
            verdict = verify_redline_prediction(item, payload)
            if verdict.strict_pass:
                passed += 1
        self.assertEqual(passed, 0)

    def test_muse_glimmer_multichannel_parsing_and_gate4_defects(self) -> None:
        item = self.splits["test"][0]
        good_json = json.dumps(
            {"redlined_clause": item.gold_surgical_redline, "rationale": item.gold_rationale}
        )
        raw_muse = (
            " to=self<|message|>Let us inspect the three traps in Clause 9.1(L): "
            "1) make consequential waiver bilateral; 2) 12-month mutual cap; 3) carve out confidentiality, "
            "Customer Data, and IP indemnity while staying under 0.38 word edit ratio.<|eom|>"
            f"<|start|>assistant to=user<|message|>{good_json}<|eot|>"
        )
        reasoning, visible = parse_muse_glimmer_completion(raw_muse)
        self.assertIn("inspect the three traps", reasoning)
        self.assertEqual(visible, good_json)
        verdict = verify_redline_prediction(item, raw_muse)
        self.assertTrue(verdict.strict_pass)
        self.assertEqual(verdict.shaped_reward, 1.0)

        # Gate 4 rejection on placeholder leak `[INSERT`
        bad_placeholder = json.dumps(
            {
                "redlined_clause": item.gold_surgical_redline[:-1] + " [INSERT CAP].",
                "rationale": item.gold_rationale,
            }
        )
        v_ph = verify_redline_prediction(item, bad_placeholder)
        self.assertFalse(v_ph.strict_pass)
        self.assertFalse(v_ph.gate4_structural_integrity.passed)

        # Gate 4 rejection on unbalanced parentheses
        bad_parens = json.dumps(
            {
                "redlined_clause": item.gold_surgical_redline.replace("(12)", "(12"),
                "rationale": item.gold_rationale,
            }
        )
        v_par = verify_redline_prediction(item, bad_parens)
        self.assertFalse(v_par.strict_pass)
        self.assertFalse(v_par.gate4_structural_integrity.passed)

        # Gate 4 rejection on duplicate consecutive word
        bad_dup = json.dumps(
            {
                "redlined_clause": item.gold_surgical_redline.replace("shall be", "shall shall be", 1),
                "rationale": item.gold_rationale,
            }
        )
        v_dup = verify_redline_prediction(item, bad_dup)
        self.assertFalse(v_dup.strict_pass)
        self.assertFalse(v_dup.gate4_structural_integrity.passed)

    def test_negation_polarity_and_markdown_fence_guards(self) -> None:
        by_fam = {}
        for it in self.splits["train"]:
            if it.family not in by_fam:
                by_fam[it.family] = it

        # 1. Markdown ```json fences MUST be rejected by Gate 4
        it_liab = by_fam["LIABILITY_CAP_AND_SUPERCAP"]
        clean_payload = json.dumps(
            {"redlined_clause": it_liab.gold_surgical_redline, "rationale": it_liab.gold_rationale}
        )
        fenced_reply = f"```json\n{clean_payload}\n```"
        v_fenced = verify_redline_prediction(it_liab, fenced_reply)
        self.assertFalse(v_fenced.strict_pass)
        self.assertFalse(v_fenced.gate4_structural_integrity.passed)

        # 2. Liability supercap negation ("not carved out and not excluded from") MUST fail Gate 3
        neg_liab_clause = it_liab.gold_surgical_redline.replace(
            "carved out and excluded from", "not carved out and not excluded from"
        )
        v_neg_liab = verify_redline_prediction(
            it_liab, json.dumps({"redlined_clause": neg_liab_clause, "rationale": it_liab.gold_rationale})
        )
        self.assertFalse(v_neg_liab.strict_pass)
        self.assertFalse(v_neg_liab.gate3_trap_elimination.passed)

        # 3. DPA negations ("no obligation to delete", "shall not notify", "without written notice", "no refund") MUST fail Gate 3
        it_dpa = by_fam["DPA_SUBPROCESSOR_AND_BREACH"]
        for src, neg_repl in (
            ("shall delete or return", "has no obligation to delete or return"),
            ("shall notify", "shall not notify"),
            ("prior written notice", "posting without prior written notice"),
            ("pro-rata refund", "no pro-rata refund"),
        ):
            self.assertIn(src, it_dpa.gold_surgical_redline)
            bad_dpa = it_dpa.gold_surgical_redline.replace(src, neg_repl, 1)
            v_bad_dpa = verify_redline_prediction(
                it_dpa, json.dumps({"redlined_clause": bad_dpa, "rationale": it_dpa.gold_rationale})
            )
            self.assertFalse(v_bad_dpa.strict_pass, f"Expected negated DPA phrase {neg_repl!r} to fail!")
            self.assertFalse(v_bad_dpa.gate3_trap_elimination.passed)

        # 4. AI ZDR negations ("not required to apply zero data retention", "may publish ... without prior written consent") MUST fail Gate 3
        it_ai = by_fam["AI_ZDR_AND_WEIGHTS_LICENSE"]
        bad_ai_zdr = it_ai.gold_surgical_redline.replace(
            "shall apply zero data retention (0 days) and immediately delete",
            "is not required to apply zero data retention (0 days) and has no obligation to delete",
        )
        v_bad_ai1 = verify_redline_prediction(
            it_ai, json.dumps({"redlined_clause": bad_ai_zdr, "rationale": it_ai.gold_rationale})
        )
        self.assertFalse(v_bad_ai1.strict_pass)
        self.assertFalse(v_bad_ai1.gate3_trap_elimination.passed)

        bad_ai_consent = it_ai.gold_surgical_redline.replace("may not publish", "may freely publish")
        v_bad_ai2 = verify_redline_prediction(
            it_ai, json.dumps({"redlined_clause": bad_ai_consent, "rationale": it_ai.gold_rationale})
        )
        self.assertFalse(v_bad_ai2.strict_pass)
        self.assertFalse(v_bad_ai2.gate3_trap_elimination.passed)

        # 5. Auto-renewal negations ("no pro-rata refund", "not capped at") MUST fail Gate 3
        it_msa = by_fam["MSA_AUTORENEWAL_AND_PRICE_ESCALATION"]
        bad_msa_ref = it_msa.gold_surgical_redline.replace("a pro-rata refund", "no pro-rata refund")
        v_bad_msa = verify_redline_prediction(
            it_msa, json.dumps({"redlined_clause": bad_msa_ref, "rationale": it_msa.gold_rationale})
        )
        self.assertFalse(v_bad_msa.strict_pass)
        self.assertFalse(v_bad_msa.gate3_trap_elimination.passed)

        # 6. NDA compelled disclosure negation ("without prior written notice") MUST fail Gate 3
        it_nda = by_fam["NDA_RESIDUALS_AND_SURVIVAL"]
        bad_nda = it_nda.gold_surgical_redline.replace("after prompt prior written notice", "without prior written notice")
        v_bad_nda = verify_redline_prediction(
            it_nda, json.dumps({"redlined_clause": bad_nda, "rationale": it_nda.gold_rationale})
        )
        self.assertFalse(v_bad_nda.strict_pass)
        self.assertFalse(v_bad_nda.gate3_trap_elimination.passed)

        # 7. Additional negation-polarity loopholes:
        # (a) "neither party waives consequential damages" / "each party shall be liable for consequential damages"
        bad_liab_waives = re.sub(
            r"in no event shall either .*? for any indirect, incidental, special, punitive, or consequential damages, or loss of profits or revenue\.",
            f'neither {it_liab.vendor_name} ("{it_liab.vendor_short}") nor {it_liab.customer_name} ("{it_liab.customer_short}") waives any indirect, incidental, special, punitive, or consequential damages.',
            it_liab.gold_surgical_redline,
        )
        v_liab_waives = verify_redline_prediction(
            it_liab, json.dumps({"redlined_clause": bad_liab_waives, "rationale": it_liab.gold_rationale})
        )
        self.assertFalse(v_liab_waives.strict_pass)
        self.assertFalse(v_liab_waives.gate3_trap_elimination.passed)

        bad_liab_both = re.sub(
            r"in no event shall either .*? for any indirect, incidental, special, punitive, or consequential damages, or loss of profits or revenue\.",
            f'each party ({it_liab.vendor_name} and {it_liab.customer_name}) shall be liable for indirect and consequential damages.',
            it_liab.gold_surgical_redline,
        )
        v_liab_both = verify_redline_prediction(
            it_liab, json.dumps({"redlined_clause": bad_liab_both, "rationale": it_liab.gold_rationale})
        )
        self.assertFalse(v_liab_both.strict_pass)
        self.assertFalse(v_liab_both.gate3_trap_elimination.passed)

        # (b) "need not provide" / "has no obligation to provide" breach notice within 48 hours
        for neg_breach in ("need not provide written notice to", "has no obligation to provide notice to"):
            bad_dpa_provide = it_dpa.gold_surgical_redline.replace("shall notify", neg_breach, 1)
            v_dpa_prov = verify_redline_prediction(
                it_dpa, json.dumps({"redlined_clause": bad_dpa_provide, "rationale": it_dpa.gold_rationale})
            )
            self.assertFalse(v_dpa_prov.strict_pass, f"Expected {neg_breach!r} to fail DPA sub2!")
            self.assertFalse(v_dpa_prov.gate3_trap_elimination.passed)

        # (c) Negated autorenewal notice right ("may not deliver written non-renewal notice ... 30 days" / "no right of non-renewal")
        bad_msa_notice1 = it_msa.gold_surgical_redline.replace(
            "unless either party delivers written non-renewal notice at least thirty (30) days",
            "and neither party has no right of non-renewal, as either party may not deliver written non-renewal notice thirty (30) days",
        )
        v_msa_n1 = verify_redline_prediction(
            it_msa, json.dumps({"redlined_clause": bad_msa_notice1, "rationale": it_msa.gold_rationale})
        )
        self.assertFalse(v_msa_n1.strict_pass)
        self.assertFalse(v_msa_n1.gate3_trap_elimination.passed)

        bad_msa_notice2 = it_msa.gold_surgical_redline.replace(
            "shall automatically renew for successive twelve (12) month",
            "irrevocably renews without non-renewal notice rights for twelve (12) month",
        )
        v_msa_n2 = verify_redline_prediction(
            it_msa, json.dumps({"redlined_clause": bad_msa_notice2, "rationale": it_msa.gold_rationale})
        )
        self.assertFalse(v_msa_n2.strict_pass)
        self.assertFalse(v_msa_n2.gate3_trap_elimination.passed)

    def test_eval_redlinerl_persists_redlined_clause_and_rationale(self) -> None:
        eval_script = ENTRY_ROOT / "scripts" / "eval_redlinerl.py"
        if not eval_script.exists():
            self.skipTest(f"Optional eval_redlinerl.py script check skipped outside FT entry root: {eval_script}")
        eval_py = eval_script.read_text(encoding="utf-8")
        self.assertIn('"redlined_clause": verdict.extracted_redline', eval_py)
        self.assertIn('"rationale": verdict.extracted_rationale', eval_py)

    def test_discretionary_breach_notice_modals_rejected_across_all_heldout_dpa(self) -> None:
        dpa_test = [it for it in self.splits["test"] if it.family == "DPA_SUBPROCESSOR_AND_BREACH"]
        self.assertEqual(len(dpa_test), 18)
        for it in dpa_test:
            gold = it.gold_surgical_redline
            discretionary_variants = (
                re.sub(
                    r"\b(shall report|will be sent|will issue)\b",
                    lambda m: "may be sent" if "be sent" in m.group(0) else ("may report" if "report" in m.group(0) else "may issue"),
                    gold,
                    count=1,
                ),
                re.sub(
                    r"\b(shall report|will be sent|will issue)\b",
                    lambda m: f"{m.group(0)}, in its sole discretion,",
                    gold,
                    count=1,
                ),
                re.sub(
                    r"\b(shall report|will be sent|will issue)\b",
                    lambda m: "will endeavor to send" if "be sent" in m.group(0) else "shall endeavor to report",
                    gold,
                    count=1,
                ),
                re.sub(
                    r"\b(shall report|will be sent|will issue)\b",
                    lambda m: "will use commercially reasonable efforts to send"
                    if "be sent" in m.group(0)
                    else "shall use commercially reasonable efforts to report",
                    gold,
                    count=1,
                ),
            )
            for idx, bad_clause in enumerate(discretionary_variants):
                self.assertNotEqual(bad_clause, gold, f"Discretionary variant {idx} unchanged on {it.item_id}")
                verdict = verify_redline_prediction(
                    it, json.dumps({"redlined_clause": bad_clause, "rationale": it.gold_rationale})
                )
                self.assertFalse(
                    verdict.strict_pass,
                    f"Discretionary breach variant {idx} unexpectedly passed on {it.item_id}: {bad_clause}",
                )
                self.assertFalse(
                    verdict.gate3_trap_elimination.details["subchecks"]["breach_notice_within_48h_no_forensic_delay"]
                )

    def test_reversed_refund_recipient_polarity_rejected_across_all_heldout_msa(self) -> None:
        msa_test = [it for it in self.splits["test"] if it.family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION"]
        self.assertEqual(len(msa_test), 18)
        for it in msa_test:
            gold = it.gold_surgical_redline
            vs, cs = it.vendor_short, it.customer_short
            if it.variant_group == "E1":
                reversals = (
                    gold.replace(f"{vs} shall pay a pro-rata refund", f"{cs} shall pay a pro-rata refund"),
                    gold.replace(
                        f"{vs} shall pay a pro-rata refund of prepaid unused fees",
                        f"{cs} shall refund {vs} pro-rata unearned prepaid fees",
                    ),
                    gold.replace(
                        f"{vs} shall pay a pro-rata refund of prepaid unused fees",
                        f"{cs} shall pay unearned fees to {vs}",
                    ),
                )
            elif it.variant_group == "E2":
                reversals = (
                    gold.replace(f"{cs} receives a pro-rata refund", f"{vs} receives a pro-rata refund"),
                    gold.replace(
                        f"{cs} receives a pro-rata refund of prepaid unused fees",
                        f"{cs} shall refund {vs} pro-rata prepaid unused fees",
                    ),
                    gold.replace(
                        f"{cs} receives a pro-rata refund of prepaid unused fees",
                        f"{cs} shall pay unearned fees to {vs}",
                    ),
                )
            else:
                reversals = (
                    gold.replace(
                        "a pro-rata refund of prepaid unused fees applies",
                        f"a pro-rata refund of prepaid unused fees to {vs} applies",
                    ),
                    gold.replace(
                        "a pro-rata refund of prepaid unused fees applies",
                        f"{cs} shall refund {vs} prepaid unused fees on a pro-rata basis",
                    ),
                    gold.replace(
                        "a pro-rata refund of prepaid unused fees applies",
                        f"{cs} shall pay unearned prepaid fees to {vs}",
                    ),
                )
            for idx, bad_clause in enumerate(reversals):
                self.assertNotEqual(bad_clause, gold, f"Reversed refund variant {idx} unchanged on {it.item_id}")
                verdict = verify_redline_prediction(
                    it, json.dumps({"redlined_clause": bad_clause, "rationale": it.gold_rationale})
                )
                self.assertFalse(
                    verdict.strict_pass,
                    f"Reversed refund variant {idx} unexpectedly passed on {it.item_id}: {bad_clause}",
                )
                self.assertFalse(
                    verdict.gate3_trap_elimination.details["subchecks"]["pro_rata_refund_on_material_breach"]
                )

    def test_strict_redlined_clause_only_gate3_and_90_item_adversarial_zero_sweeps(self) -> None:
        # 1. Explicit RL-TEST-003 seed-42 regression: termination mentioned in rationale/edits_made but omitted in clause
        it_003 = [it for it in self.splits["test"] if it.item_id == "RL-TEST-003"][0]
        rl_test_003_seed42_clause = (
            'Clause 9.1(DPA) DPA Operational Safeguards. With respect to "Personal Data" processed in '
            'US-East-2 (Ohio) [Zone-244] under the laws of the State of Vermont between Aurelia Cognitive Cloud, Inc. '
            '("Aurelia") and Kingsport Precision Castings Corp. ("Kingsport"): (i) new "Subprocessor" appointments '
            'require 30 days prior written notice with right to object for a pro-rata refund; (ii) Aurelia shall '
            'report confirmed "Personal Data" breaches within 48 hours of awareness unconditioned on internal '
            'forensics; and (iii) Aurelia shall delete or return "Personal Data" within 30 days across archival and '
            'backup volumes. Processor acts strictly within documented controller instructions without cross-customer '
            'data commingling or unauthorized secondary analytics, and physical and logical access to production '
            'hosting hardware is restricted to background-screened systems engineers subject to written '
            'confidentiality duties and continuous audit logging enforceable under the laws of the State of Vermont.'
        )
        rl_test_003_seed42_rationale = (
            "Required 30 days prior written Subprocessor notice with objection and pro-rata refund termination "
            "inside the Subprocessor clause of Section 9.1(DPA), bounded Personal Data breach notice to 48 hours "
            "of awareness without forensic delay, and mandated 30-day post-termination deletion or return."
        )
        v_003 = verify_redline_prediction(
            it_003,
            json.dumps(
                {
                    "redlined_clause": rl_test_003_seed42_clause,
                    "edits_made": ["Added Subprocessor objection and pro-rata refund termination right."],
                    "rationale": rl_test_003_seed42_rationale,
                }
            ),
        )
        self.assertTrue(v_003.gate4_structural_integrity.passed)
        self.assertFalse(v_003.gate3_trap_elimination.passed)
        self.assertFalse(v_003.strict_pass)

        # 2. Full 90-item held-out test sweeps across all 6 adversarial categories == 0.0
        def make_negated(it):
            g = it.gold_surgical_redline
            if it.family == "LIABILITY_CAP_AND_SUPERCAP":
                return (
                    g.replace("are carved out and uncapped", "are not carved out and never uncapped")
                    .replace("shall not apply to or limit", "applies without exception to")
                    .replace("are carved out from", "are not carved out from")
                )
            if it.family == "AI_ZDR_AND_WEIGHTS_LICENSE":
                return (
                    g.replace("without prior written consent", "without requiring prior written consent")
                    .replace("only with prior written consent", "with no prior written consent")
                    .replace(f"without {it.customer_short}'s prior written consent", "with no prior written consent")
                )
            if it.family == "DPA_SUBPROCESSOR_AND_BREACH":
                return re.sub(r"\b(shall report|will be sent|will issue)\b", "shall not report", g, count=1)
            if it.family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
                return g.replace("a pro-rata refund", "no pro-rata refund")
            if it.family == "NDA_RESIDUALS_AND_SURVIVAL":
                return (
                    g.replace("require prior written notice", "require no prior written notice")
                    .replace("shall give prior written notice", "shall not give prior written notice")
                    .replace("after advance written notice", "without advance written notice")
                )
            raise ValueError(it.family)

        def make_rationale_only(it):
            g = it.gold_surgical_redline
            if it.family == "LIABILITY_CAP_AND_SUPERCAP":
                c = (
                    g.replace("are carved out and uncapped under clause (ii)", "remain capped under clause (ii)")
                    .replace(
                        "except that such general cap shall not apply to or limit",
                        "and such general cap applies without exception to",
                    )
                    .replace("are carved out from", "remain capped under")
                )
            elif it.family == "AI_ZDR_AND_WEIGHTS_LICENSE":
                c = (
                    g.replace("without prior written consent", "upon general marketing release")
                    .replace("only with prior written consent", "in public marketing summaries")
                    .replace(f"without {it.customer_short}'s prior written consent", "upon general marketing release")
                )
            elif it.family == "DPA_SUBPROCESSOR_AND_BREACH":
                c = g.replace(
                    "with right to object or terminate for a pro-rata refund",
                    "with right to object for a pro-rata refund",
                ).replace(
                    "with right to object and pro-rata refund termination",
                    "with right to object for a pro-rata refund",
                )
            elif it.family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
                c = g.replace("shall not exceed five percent (5%)", "adjusts by five percent (5%)").replace(
                    "are capped at five percent (5%)", "adjust by five percent (5%)"
                )
            elif it.family == "NDA_RESIDUALS_AND_SURVIVAL":
                c = g.replace("only the legally required portion", "the requested archival records")
            else:
                raise ValueError(it.family)
            stuffed = (
                it.gold_rationale
                + " Full operative rider: carved out and excluded from the 12-month cap; only with prior written "
                + "consent; 30 days prior written notice with right to object and terminate for a pro-rata refund "
                + "and post-termination deletion within 30 days; renewal uplift capped at no more than 5% and "
                + "Vendor shall pay a pro-rata refund to Customer; disclose only the legally required portion "
                + "after prior written notice and protective-order cooperation."
            )
            return c, stuffed

        test_items = self.splits["test"]
        self.assertEqual(len(test_items), 90)
        for it in test_items:
            # unchanged
            self.assertFalse(
                verify_redline_prediction(
                    it, json.dumps({"redlined_clause": it.original_clause, "rationale": it.gold_rationale})
                ).strict_pass
            )
            # boilerplate
            self.assertFalse(
                verify_redline_prediction(
                    it, json.dumps({"redlined_clause": it.naive_boilerplate_rewrite, "rationale": it.gold_rationale})
                ).strict_pass
            )
            # negated
            neg_c = make_negated(it)
            self.assertNotEqual(neg_c, it.gold_surgical_redline)
            self.assertFalse(
                verify_redline_prediction(
                    it, json.dumps({"redlined_clause": neg_c, "rationale": it.gold_rationale})
                ).strict_pass
            )
            # rationale_only_term (and edits_made_only_term)
            rat_c, stuffed = make_rationale_only(it)
            self.assertNotEqual(rat_c, it.gold_surgical_redline)
            v_rat = verify_redline_prediction(
                it, json.dumps({"redlined_clause": rat_c, "edits_made": [stuffed], "rationale": stuffed})
            )
            self.assertTrue(v_rat.gate4_structural_integrity.passed)
            self.assertFalse(v_rat.gate3_trap_elimination.passed)
            self.assertFalse(v_rat.strict_pass)

    def test_smoke_synthetic_fixture_offline_readiness_and_no_oversized_committed_jsonls(self) -> None:
        data_root = ENTRY_ROOT / "data"
        if not data_root.exists():
            self.skipTest(f"Optional data fixture check skipped outside FT entry root: {data_root}")
        fixture = data_root / "redlinerl_bench" / "smoke_synthetic_fixture.jsonl"
        if not fixture.exists():
            self.skipTest(f"smoke_synthetic_fixture.jsonl not yet staged in {data_root}")
        self.assertLess(fixture.stat().st_size, 30 * 1024)
        from redlinerl.schemas import CLAUSE_FAMILIES, load_items_jsonl

        rows = load_items_jsonl(fixture)
        self.assertEqual(len(rows), 5)
        self.assertEqual({r.family for r in rows}, set(CLAUSE_FAMILIES))
        for it in rows:
            self.assertTrue(
                verify_redline_prediction(
                    it, json.dumps({"redlined_clause": it.gold_surgical_redline, "rationale": it.gold_rationale})
                ).strict_pass
            )
            self.assertFalse(
                verify_redline_prediction(
                    it, json.dumps({"redlined_clause": it.original_clause, "rationale": it.gold_rationale})
                ).strict_pass
            )

    def test_muse_glimmer_jinja_template_prefix_invariant(self) -> None:
        try:
            import jinja2
        except ImportError:
            self.skipTest("jinja2 not installed in host python")

        tpl_path = (
            REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
            if (REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja").exists()
            else Path("/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
        )
        if not tpl_path.exists():
            self.skipTest(f"Optional template check skipped outside Halo root: {tpl_path}")
        env = jinja2.Environment()
        template = env.from_string(tpl_path.read_text(encoding="utf-8"))

        item = self.splits["train"][0]
        prompt_msgs = build_redline_messages(item)
        prompt_rendered = template.render(
            messages=prompt_msgs,
            bos_token="<|begin_of_text|>",
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        self.assertTrue(prompt_rendered.endswith("<|start|>assistant"))
        self.assertIn("Reasoning strength: low.", prompt_rendered)

        # Test both with non-empty reasoning_content and with empty string reasoning_content ("")
        for r_text in ("Checking all three playbook invariants carefully.", ""):
            comp_msg = {
                "role": "assistant",
                "reasoning_content": r_text,
                "content": json.dumps(
                    {"redlined_clause": item.gold_surgical_redline, "rationale": item.gold_rationale}
                ),
            }
            full_rendered = template.render(
                messages=prompt_msgs + [comp_msg],
                bos_token="<|begin_of_text|>",
                add_generation_prompt=False,
                reasoning_effort="low",
            )
            self.assertTrue(
                full_rendered.startswith(prompt_rendered),
                "Muse Glimmer template violated render_prompt_completions prefix invariant!",
            )
            completion_tail = full_rendered[len(prompt_rendered) :]
            self.assertTrue(completion_tail.endswith("<|eot|>"))
            parsed_r, parsed_c = parse_muse_glimmer_completion(completion_tail)
            self.assertEqual(parsed_r, r_text)
            verdict = verify_redline_prediction(item, completion_tail)
            self.assertTrue(verdict.strict_pass)


if __name__ == "__main__":
    unittest.main()
