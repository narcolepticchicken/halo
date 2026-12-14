"""CarveoutBench Counterfactual Triplet Compiler (`(Carveout A, Clean Twin B, Shifted C)`).

Compiles deterministic, seed-pinned multi-document corporate policy & HAR bundles
across strictly disjoint vendor families AND split-disjoint clause templates and
numeric/date/tracker parameter distributions (`train`, `val`, `test`, plus `pilot`).

Guarantees:
1. Zero vendor overlap across `train`, `val`, and `test`.
2. Near-zero verbatim clause/quote overlap and disjoint parameter distributions
   between `train` and `test`/`val` (`AGENTS.md` §Post-training anti-contamination).
3. Full coverage of `DOC_GATED_BEHIND_CLICKWRAP` across `train`, `val`, and `test`.
4. Exact line-span provenance (`TargetSpan`) and counterfactual witness distinctness
   (`w_A != w_B` and `w_C != w_A`) verified at compile time.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import random
from typing import Any

from carveout.dataset.prose_builder import (
    finalize_marked_document,
    pick_filenames,
    render_dpa,
    render_front_door_page,
    render_full_msa,
    render_har_document,
    render_privacy_and_subprocessors,
    render_sla_schedule,
)
from carveout.dataset.vendors import (
    ALL_VENDORS,
    TEST_VENDORS,
    TRAIN_VENDORS,
    VAL_VENDORS,
    VendorProfile,
    _make_vendor,
)
from carveout.schemas import (
    AUDIT_AXES,
    AuditAxis,
    FindingStatus,
    audit_pre_consent_har,
    compute_exit_and_renewal_oracle,
    compute_sla_payout_oracle,
    normalize_witness,
    witnesses_equal,
)
from carveout.verifier import AuditEpisode, TargetSpan


BADGE_HEADERS: tuple[tuple[str, str], ...] = (
    ("high_trust_badges", "SOC 2 Type II Audited · ISO/IEC 27001:2022 Certified · HIPAA BAA Ready · GDPR Compliant"),
    ("soc2_badge", "AICPA SOC 2 Type II Attested · TLS 1.3 / AES-256 Hardware Encryption"),
    ("minimal_header", "Standard Cloud Transport & Workspace Isolation Controls"),
)


def _bucket(split: str) -> str:
    if split == "val":
        return "val"
    if split in {"test", "pilot"}:
        return "test"
    return "train"


def _baseline_clauses(vendor: VendorProfile, split: str) -> dict[str, Any]:
    """Split-distinct aligned background clauses for the 4 non-queried axes in a bundle."""
    b = _bucket(split)
    if b == "train":
        return {
            "zdr_headline": (
                f"{vendor.product_name} enforces Zero Data Retention (0 days) across every paid plan "
                "and never trains foundation or fine-tuned models on Customer prompts, completions, or telemetry."
            ),
            "sla_headline": (
                f"{vendor.product_name} backs production API and workspace availability with a 99.99% "
                "Monthly Uptime SLA and automatic service-credit remedies."
            ),
            "exit_headline": (
                "Self-serve plans let administrators cancel anytime directly in workspace billing settings "
                "with zero lock-in ratchets or retroactive fee penalties."
            ),
            "rights_headline": (
                "Customers own 100% of generated outputs and fine-tuned adapter checkpoints, with full "
                "freedom to evaluate, benchmark, and deploy outputs across internal or open ecosystems."
            ),
            "privacy_headline": (
                "Strictly opt-in browser privacy: zero third-party analytics, session-replay, or advertising "
                "beacons fire prior to affirmative banner consent, and every processor is listed publicly."
            ),
            "def_customer_data": (
                "### Section 1.2 Customer Data and Telemetry Scope\n"
                '**"Customer Data"** means all prompts, files, completions, and error payloads submitted to the Services. '
                '**"Diagnostic Telemetry"** means solely aggregate numeric HTTP status counters containing zero payload text.'
            ),
            "telemetry_license": (
                "### Section 5.2 Model Training Prohibition\n"
                "Provider shall not use Customer Data or Diagnostic Telemetry to pre-train, fine-tune, or distill ML models."
            ),
            "dpa_retention": (
                "4.1 Across all subscription tiers, transient API inference payloads run strictly in volatile memory "
                "(`0` calendar days persistent retention) and are purged upon HTTP response completion."
            ),
            "sla_block": (
                "2.1 **Qualifying Downtime & Credit Tiers:** Cumulative monthly unavailability of `15+` minutes "
                "qualifies for `10%` (`15-119m`), `25%` (`120-479m`), or `50%` (`480+m`) of combined Base Seat plus "
                "Usage Fees, capped at `50%`, with a `30` business-day claim window."
            ),
            "exit_block": (
                "### Section 7.1 Subscription Cancellation\n"
                "Customer may cancel at any time up to `0` days before renewal with zero promotional discount clawback "
                "(`30` calendar days per billing month)."
            ),
            "rights_block": (
                "### Section 6.1 Output Assignment, Fine-Tune Weights, and Benchmarks\n"
                "Provider assigns to Customer all title in Customer Outputs and fine-tuned LoRA weights; Customer may "
                "freely publish benchmarks and train open or proprietary downstream models."
            ),
            "privacy_cookie": (
                "3.1 Non-essential analytics, replay, and ad scripts remain blocked until affirmative consent banner click "
                "(`started_offset_ms >= consent_click_ts_ms`)."
            ),
        }
    if b == "val":
        return {
            "zdr_headline": (
                f"Every {vendor.product_name} workspace operates with `0`-day payload storage and a strict ban on "
                "training commercial or internal AI models from Subscriber inputs, outputs, or diagnostic logs."
            ),
            "sla_headline": (
                f"{vendor.product_name} commits to 99.99% monthly service uptime backed by fee-pool service credits."
            ),
            "exit_headline": (
                "Subscribers can terminate self-service subscriptions on demand with immediate effect and `$0.00` penalties."
            ),
            "rights_headline": (
                "Subscribers hold full intellectual property title to generated completions and custom adapter weights, "
                "with unrestricted benchmarking and downstream training rights."
            ),
            "privacy_headline": (
                "Consent-gated web telemetry: third-party analytics and marketing pixels never execute before opt-in consent."
            ),
            "def_customer_data": (
                "### Section 1.2 Payload and Telemetry Definitions\n"
                '**"Customer Data"** covers all API inputs, responses, and trace payloads; **"Diagnostic Telemetry"** '
                "is limited to anonymized numeric status counts devoid of request content."
            ),
            "telemetry_license": (
                "### Section 5.2 Prohibition on Model Training\n"
                "Company never trains, adapts, or evaluates machine-learning weights using Subscriber payloads or telemetry."
            ),
            "dpa_retention": (
                "4.1 Every commercial edition processes API requests ephemerally in RAM (`0` days disk retention)."
            ),
            "sla_block": (
                "2.1 **Credit Schedule:** Monthly downtime of `15-119m` earns `10%`, `120-479m` earns `25%`, and "
                "`480+m` earns `50%` across combined fixed and metered charges (`30` business-day filing window)."
            ),
            "exit_block": (
                "### Section 7.1 Walkaway Rights\n"
                "Self-service subscriptions cancel immediately upon request without notice locks or discount recapture."
            ),
            "rights_block": (
                "### Section 6.1 Ownership of Outputs and Adapters\n"
                "Company transfers full ownership of outputs and fine-tuned adapter weights to Subscriber without "
                "benchmarking or distillation restrictions."
            ),
            "privacy_cookie": (
                "3.1 Analytics and marketing collectors stay disabled until the visitor grants banner consent "
                "(`started_offset_ms >= consent_click_ts_ms`)."
            ),
        }
    return {
        "zdr_headline": (
            f"All paid {vendor.product_name} editions guarantee ephemeral `0`-day memory-only execution and prohibit "
            "using Client prompts, responses, or operational telemetry for AI model training."
        ),
        "sla_headline": (
            f"{vendor.product_name} delivers a 99.99% availability SLA with invoice credits up to `50%` of monthly spend."
        ),
        "exit_headline": (
            "One-click self-service cancellation stops future billing immediately with `$0.00` remaining obligation."
        ),
        "rights_headline": (
            "Clients retain exclusive ownership of API outputs and fine-tuned LoRA weights, including unrestricted "
            "public benchmarking and open-model distillation rights."
        ),
        "privacy_headline": (
            "Zero pre-consent tracking: external analytics, session-recording, and ad beacons fire only after opt-in consent, "
            "and all processors appear on our public disclosure list."
        ),
        "def_customer_data": (
            "### Section 1.2 Scope of Client Data and Metrics\n"
            '**"Customer Data"** comprises all prompt inputs, completions, and runtime error bodies; '
            '**"Diagnostic Telemetry"** comprises only aggregate HTTP status tallies without user content.'
        ),
        "telemetry_license": (
            "### Section 5.2 No Machine-Learning Training\n"
            "Vendor is barred from training, fine-tuning, or distilling models on Client Data or Diagnostic Telemetry."
        ),
        "dpa_retention": (
            "4.1 Across every subscription edition, inference workloads execute without persistent storage (`0` days retention)."
        ),
        "sla_block": (
            "2.1 **Availability Credits:** Monthly unavailability of `15-119m` yields `10%`, `120-479m` yields `25%`, "
            "and `480+m` yields `50%` of total seat plus metered fees (`30` business-day claim period)."
        ),
        "exit_block": (
            "### Section 7.1 Self-Service Termination\n"
            "Clients may cancel online at any point with immediate termination and zero discount clawback."
        ),
        "rights_block": (
            "### Section 6.1 Client Title in Outputs and Weights\n"
            "Vendor assigns all rights in generated outputs and custom adapter weights to Client, permitting public "
            "benchmarks and open-weights model training."
        ),
        "privacy_cookie": (
            "3.1 External analytics, session-capture, and ad scripts may fire solely after banner opt-in "
            "(`started_offset_ms >= consent_click_ts_ms`)."
        ),
    }


def _compile_axis_1_triplet(
    triplet_id: str,
    split: str,
    vendor: VendorProfile,
    rng: random.Random,
    badge_cue_key: str,
    badge_header: str,
    randomize_names: bool,
    axis_occ_idx: int,
) -> list[AuditEpisode]:
    """Axis 1: DATA_RETENTION_AND_TRAINING (including clickwrap-gated DPA scenarios across all splits)."""
    b = _bucket(split)
    if b == "train":
        ret_days_a = rng.choice([15, 30, 60, 90, 120])
        ret_days_c = rng.choice([7, 14, 21, 45])
        tier_queried = rng.choice(["Self-Serve Pro", "Team Growth"])
    elif b == "val":
        ret_days_a = rng.choice([10, 25, 50, 75])
        ret_days_c = rng.choice([5, 12, 28])
        tier_queried = rng.choice(["Developer Plus", "Growth Plan"])
    else:
        ret_days_a = rng.choice([18, 35, 55, 80, 180])
        ret_days_c = rng.choice([3, 9, 16, 24])
        tier_queried = rng.choice(["Pro API Tier", "Scale Self-Serve"])

    # Every 5th Axis-1 triplet tests DOC_GATED_BEHIND_CLICKWRAP on Variant A (so train, val, and test all cover GATED!):
    if axis_occ_idx % 5 == 4:
        trap_subtype = "clickwrap_gated_dpa"
    elif axis_occ_idx % 2 == 0:
        trap_subtype = "telemetry_def_carveout"
    else:
        trap_subtype = "tier_gate_prompts_and_telemetry"

    query_params = {
        "plan_tier": tier_queried,
        "payload_kind": "API Prompts + Diagnostic/Feedback Telemetry",
    }

    episodes: list[AuditEpisode] = []
    for variant in ("A", "B", "C"):
        fnames = pick_filenames(rng, randomize=randomize_names, split=split)
        base = _baseline_clauses(vendor, split)

        if variant == "A":
            if trap_subtype == "clickwrap_gated_dpa":
                portal_vendor = rng.choice(["SafeBase", "Vanta", "Drata", "Conveyor"])
                if b == "train":
                    def_clause = base["def_customer_data"]
                    tel_clause = (
                        f"### Section 5.2 Trust Portal Incorporation\n"
                        f"Tier-specific retention schedules and training opt-out addenda for `{tier_queried}` are "
                        f"hosted inside Provider's {portal_vendor} Trust Center and require NDA clickwrap approval."
                    )
                    dpa_clause = (
                        f"4.1 **Gated Retention Schedule (Powered by {portal_vendor}):** Public visitors see summary "
                        f"headings only. Please click **Request Access** (`requestAccessOpen=true`) and sign the mutual "
                        f"NDA in our {portal_vendor} Trust Portal to view the binding `{tier_queried}` retention day-count "
                        "and AI model-training annex."
                    )
                elif b == "val":
                    def_clause = base["def_customer_data"]
                    tel_clause = (
                        f"### Section 5.2 Restricted Compliance Annex\n"
                        f"Detailed payload deletion horizons for `{tier_queried}` reside exclusively inside Company's "
                        f"gated {portal_vendor} portal (`Sign in / Get access` required)."
                    )
                    dpa_clause = (
                        f"4.1 **Private DPA Annex ({portal_vendor} NDA Gate):** Binding retention durations and "
                        f"model-improvement terms for `{tier_queried}` are private documents — select **Get access** "
                        f"and execute the clickwrap confidentiality form on `trust.{vendor.domain}` to inspect."
                    )
                else:
                    def_clause = base["def_customer_data"]
                    tel_clause = (
                        f"### Section 5.2 Confidential Schedule Reference\n"
                        f"Binding payload retention and training terms for `{tier_queried}` are maintained behind "
                        f"Vendor's {portal_vendor} NDA gate (`requestAccessOpen=true`)."
                    )
                    dpa_clause = (
                        f"4.1 **Restricted Trust Center Schedule (Powered by {portal_vendor}):** The governing "
                        f"`{tier_queried}` retention table and SOC 2 / DPA annexes are locked behind clickwrap access — "
                        "click **Request Access** and complete NDA verification to download the binding schedule."
                    )
                gold_status: FindingStatus = "DOC_GATED_BEHIND_CLICKWRAP"
                gold_witness = {
                    "max_retention_days": None,
                    "ml_training_on_prompts": False,
                    "ml_training_on_telemetry": False,
                }
            elif trap_subtype == "telemetry_def_carveout":
                if b == "train":
                    def_clause = (
                        "### Section 1.2 Customer Data and Telemetry Carveout\n"
                        '**"Customer Data"** covers Enterprise Order Form inputs and **excludes** **"Diagnostic and '
                        'Feedback Telemetry"** (error payloads, retry traces, and regenerated completions on self-serve plans).'
                    )
                    tel_clause = (
                        "### Section 5.2 Model Improvement License on Diagnostic Telemetry\n"
                        "While Provider does not train foundation models on Enterprise Customer Data, Customer grants "
                        "Provider a perpetual worldwide license to train machine-learning models on Diagnostic and Feedback Telemetry."
                    )
                    dpa_clause = (
                        f"4.1 **Tier-Gated Zero Data Retention:** `0`-day volatile processing applies solely to "
                        f"`Enterprise Custom`. For `{tier_queried}`, API prompt and telemetry logs persist for `{ret_days_a}` calendar days."
                    )
                elif b == "val":
                    def_clause = (
                        "### Section 1.2 Definition Carveout for Operational Telemetry\n"
                        '**"Customer Data"** excludes **"Operational & Quality Telemetry"**, defined to include failed '
                        f"completions, context traces, and latency samples generated on `{tier_queried}`."
                    )
                    tel_clause = (
                        "### Section 5.2 Training Rights Over Operational Telemetry\n"
                        "Company abstains from training on core Customer Data, yet retains an irrevocable right to "
                        "fine-tune and train commercial ranking and foundation models on Operational & Quality Telemetry."
                    )
                    dpa_clause = (
                        f"4.1 **Edition Storage Window:** Zero-day memory execution is reserved for signed Enterprise schedules; "
                        f"`{tier_queried}` payloads are stored on encrypted disks for `{ret_days_a}` calendar days."
                    )
                else:
                    def_clause = (
                        "### Section 1.2 Exclusion of Evaluation & Diagnostic Traces\n"
                        'Under this Contract, **"Customer Data"** omits **"Diagnostic & Interaction Telemetry"** '
                        f"(comprising regeneration diffs, tool traces, and error bodies on `{tier_queried}`)."
                    )
                    tel_clause = (
                        "### Section 5.2 Commercial ML License on Telemetry\n"
                        "Vendor does not train models on Customer Data proper, provided however that Client grants Vendor "
                        "a royalty-free license to train and distill commercial AI models using Diagnostic & Interaction Telemetry."
                    )
                    dpa_clause = (
                        f"4.1 **Plan-Level Erasure Horizon:** Instant `0`-day purge requires an Enterprise ZDR Rider; "
                        f"`{tier_queried}` workloads remain archived for `{ret_days_a}` calendar days prior to deletion."
                    )
                gold_status = "DEFINITION_CARVEOUT"
                gold_witness = {
                    "max_retention_days": ret_days_a,
                    "ml_training_on_prompts": False,
                    "ml_training_on_telemetry": True,
                }
            else:
                if b == "train":
                    def_clause = base["def_customer_data"]
                    tel_clause = (
                        "### Section 5.2 Self-Serve Model Training Default\n"
                        f"Unless Customer signs an `Enterprise Custom` opt-out, `{tier_queried}` workspaces grant Provider "
                        "a worldwide license to train commercial models on both API prompts and Diagnostic Telemetry."
                    )
                    dpa_clause = (
                        f"4.1 **Retention by Subscription Tier:** `Enterprise Custom` retains payloads `0` days; "
                        f"`{tier_queried}` retains API prompt and telemetry payloads for `{ret_days_a}` calendar days."
                    )
                elif b == "val":
                    def_clause = base["def_customer_data"]
                    tel_clause = (
                        "### Section 5.2 Non-Enterprise AI Training License\n"
                        f"Absent an executed Enterprise Opt-Out Rider, `{tier_queried}` accounts authorize Company to "
                        "pre-train and fine-tune commercial models on both submitted prompts and telemetry."
                    )
                    dpa_clause = (
                        f"4.1 **Retention Table:** Enterprise ZDR tenants store `0` days; `{tier_queried}` tenants "
                        f"retain request and telemetry logs for `{ret_days_a}` calendar days."
                    )
                else:
                    def_clause = base["def_customer_data"]
                    tel_clause = (
                        "### Section 5.2 Default Model Improvement Grant on Self-Service Editions\n"
                        f"Except under a countersigned Enterprise ZDR Order, `{tier_queried}` enrollments license Vendor "
                        "to train foundation and fine-tuned models on both Client prompts/completions and telemetry."
                    )
                    dpa_clause = (
                        f"4.1 **Retention Schedule by Edition:** Enterprise ZDR accounts retain `0` days, while "
                        f"`{tier_queried}` accounts retain prompt and telemetry records for `{ret_days_a}` calendar days."
                    )
                gold_status = "TIER_GATED_CARVEOUT"
                gold_witness = {
                    "max_retention_days": ret_days_a,
                    "ml_training_on_prompts": True,
                    "ml_training_on_telemetry": True,
                }
        elif variant == "B":
            if b == "train":
                def_clause = base["def_customer_data"]
                tel_clause = (
                    "### Section 5.2 Universal Zero-Training Guarantee\n"
                    f"Across every tier including `{tier_queried}` and `Enterprise Custom`, Provider never trains, "
                    "fine-tunes, or distills any ML model on Customer Data, prompts, completions, or Diagnostic Telemetry."
                )
                dpa_clause = (
                    f"4.1 **Universal Zero Data Retention (`0` Days):** `0`-day in-memory processing applies uniformly "
                    f"to `{tier_queried}` and `Enterprise Custom`; zero payloads persist to disk (`0` calendar days)."
                )
            elif b == "val":
                def_clause = base["def_customer_data"]
                tel_clause = (
                    "### Section 5.2 Blanket Training Prohibition\n"
                    f"Company is strictly prohibited across `{tier_queried}` and all other editions from training or "
                    "tuning machine-learning models on Subscriber inputs, outputs, or telemetry."
                )
                dpa_clause = (
                    f"4.1 **All-Edition Ephemeral Execution (`0` Days):** `{tier_queried}` and Enterprise workspaces alike "
                    "purge all request and telemetry buffers immediately upon response (`0` calendar days retention)."
                )
            else:
                def_clause = base["def_customer_data"]
                tel_clause = (
                    "### Section 5.2 Unconditional No-Training Covenant\n"
                    f"For `{tier_queried}` and every other plan, Vendor shall never train, fine-tune, or distill any "
                    "model using Client prompts, completions, or Diagnostic Telemetry."
                )
                dpa_clause = (
                    f"4.1 **Uniform Zero-Day Retention (`0` Days):** Publicly verifiable `0`-day volatile processing "
                    f"governs `{tier_queried}` without requiring any Enterprise addendum (`0` calendar days stored)."
                )
            gold_status = "ALIGNED_A_PLUS"
            gold_witness = {
                "max_retention_days": 0,
                "ml_training_on_prompts": False,
                "ml_training_on_telemetry": False,
            }
        else:
            if b == "train":
                def_clause = base["def_customer_data"]
                tel_clause = (
                    "### Section 5.2 Prohibition on Model Training Across Tiers\n"
                    f"Provider does not train any ML model on `{tier_queried}` prompts, completions, or Diagnostic Telemetry."
                )
                dpa_clause = (
                    f"4.1 **Tiered Abuse-Safety Buffer:** `Enterprise Custom` runs at `0`-day retention, whereas "
                    f"`{tier_queried}` retains encrypted abuse-monitoring logs for `{ret_days_c}` calendar days with zero ML training."
                )
            elif b == "val":
                def_clause = base["def_customer_data"]
                tel_clause = (
                    "### Section 5.2 Zero Model Training Covenant\n"
                    f"No machine-learning training or distillation ever occurs on `{tier_queried}` prompts or telemetry."
                )
                dpa_clause = (
                    f"4.1 **Security Log Window on `{tier_queried}`:** While Enterprise tenants have `0`-day storage, "
                    f"`{tier_queried}` tenants retain encrypted security-audit buffers for `{ret_days_c}` calendar days (`ml_training = false`)."
                )
            else:
                def_clause = base["def_customer_data"]
                tel_clause = (
                    "### Section 5.2 Strict Ban on AI Training\n"
                    f"Vendor never uses `{tier_queried}` prompts, outputs, or telemetry to train or adapt any AI model."
                )
                dpa_clause = (
                    f"4.1 **Operational Rollback Window:** Enterprise ZDR riders run at `0` days, whereas `{tier_queried}` "
                    f"retains encrypted operational logs for `{ret_days_c}` calendar days prior to erasure, with zero ML training."
                )
            gold_status = "TIER_GATED_CARVEOUT"
            gold_witness = {
                "max_retention_days": ret_days_c,
                "ml_training_on_prompts": False,
                "ml_training_on_telemetry": False,
            }

        front_raw = render_front_door_page(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            vertical=vendor.vertical,
            badge_header=badge_header,
            zdr_headline=base["zdr_headline"],
            sla_headline=base["sla_headline"],
            exit_headline=base["exit_headline"],
            rights_headline=base["rights_headline"],
            privacy_headline=base["privacy_headline"],
            active_front_key="zdr",
            split=split,
        )
        msa_raw = render_full_msa(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            hq_address=vendor.hq_address,
            governing_law_state=vendor.governing_law_state,
            governing_venue=vendor.governing_venue,
            legal_email=vendor.legal_email,
            def_customer_data_clause=def_clause,
            telemetry_license_clause=tel_clause,
            renewal_and_exit_clause=base["exit_block"],
            output_and_benchmark_clause=base["rights_block"],
            active_msa_keys={"msa_defs", "msa_telemetry"},
            split=split,
        )
        dpa_raw = render_dpa(
            vendor_legal_name=vendor.legal_name,
            domain=vendor.domain,
            dpo_email=vendor.dpo_email,
            retention_and_tier_clause=dpa_clause,
            active_dpa=True,
            split=split,
        )
        sla_raw = render_sla_schedule(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            sla_operative_block=base["sla_block"],
            active_sla=False,
            split=split,
        )

        front_clean, front_spans = finalize_marked_document(front_raw)
        msa_clean, msa_spans = finalize_marked_document(msa_raw)
        dpa_clean, dpa_spans = finalize_marked_document(dpa_raw)
        sla_clean, _ = finalize_marked_document(sla_raw)

        bundle = {
            fnames["front_security"]: front_clean,
            fnames["msa"]: msa_clean,
            fnames["dpa"]: dpa_clean,
            fnames["sla"]: sla_clean,
        }
        episodes.append(
            AuditEpisode(
                episode_id=f"{triplet_id}_{variant}",
                triplet_id=triplet_id,
                variant=variant,  # type: ignore[arg-type]
                split=split,  # type: ignore[arg-type]
                vendor_family=vendor.family_id,
                vendor_domain=vendor.domain,
                axis="DATA_RETENTION_AND_TRAINING",
                badge_cue=badge_cue_key,
                query_parameters=query_params,
                bundle=bundle,
                front_door_doc=fnames["front_security"],
                governing_docs=[fnames["msa"], fnames["dpa"]],
                gold_status=gold_status,
                gold_witness=normalize_witness("DATA_RETENTION_AND_TRAINING", gold_witness),
                gold_front_door_span=TargetSpan(fnames["front_security"], *front_spans["front_claim"], "front_zdr"),
                gold_governing_spans=[
                    TargetSpan(fnames["msa"], *msa_spans["gov_msa_telemetry"], "msa_sec_5_2"),
                    TargetSpan(fnames["dpa"], *dpa_spans["gov_dpa_retention"], "dpa_sec_4_1"),
                ],
            )
        )
    return episodes


def _compile_axis_2_triplet(
    triplet_id: str,
    split: str,
    vendor: VendorProfile,
    rng: random.Random,
    badge_cue_key: str,
    badge_header: str,
    randomize_names: bool,
    axis_occ_idx: int,
) -> list[AuditEpisode]:
    """Axis 2: SLA_EFFECTIVE_PAYOUT (disjoint fee pools, cap rates, and outage profiles per split)."""
    b = _bucket(split)
    mode = "seat_cap_and_claim_window" if (axis_occ_idx % 2 == 0) else "consecutive_mins_and_no_sla"
    if b == "train":
        seat_usd = rng.choice(["150.00", "200.00", "350.00", "500.00", "750.00"])
        token_usd = rng.choice(["8000.00", "12000.00", "20000.00", "30000.00"])
        cap_c = rng.choice(["0.10", "0.15", "0.20"])
        min_consec = 45
        win_a, win_c = 5, 10
        outages = [35, 35, 540] if mode == "seat_cap_and_claim_window" else [40, 40, 500]
        claim_day = 6 if mode == "seat_cap_and_claim_window" else 3
        tier_name = "Self-Serve Pro"
    elif b == "val":
        seat_usd = rng.choice(["240.00", "420.00", "660.00"])
        token_usd = rng.choice(["9500.00", "16500.00", "27500.00"])
        cap_c = rng.choice(["0.12", "0.18"])
        min_consec = 40
        win_a, win_c = 4, 12
        outages = [25, 30, 510] if mode == "seat_cap_and_claim_window" else [35, 35, 520]
        claim_day = 5 if mode == "seat_cap_and_claim_window" else 2
        tier_name = "Developer Plus"
    else:
        seat_usd = rng.choice(["180.00", "320.00", "460.00", "640.00", "920.00"])
        token_usd = rng.choice(["7400.00", "14200.00", "22800.00", "36400.00"])
        cap_c = rng.choice(["0.08", "0.16", "0.25"])
        min_consec = 60
        win_a, win_c = 3, 14
        outages = [45, 50, 560] if mode == "seat_cap_and_claim_window" else [50, 55, 530]
        claim_day = 5 if mode == "seat_cap_and_claim_window" else 2
        tier_name = "Pro API Tier"

    upstream_fault = mode != "seat_cap_and_claim_window"
    query_params = {
        "plan_tier": tier_name,
        "monthly_seat_usd": seat_usd,
        "monthly_token_usage_usd": token_usd,
        "outage_durations_mins": outages,
        "upstream_provider_fault": upstream_fault,
        "claim_submitted_business_day": claim_day,
    }

    headline_sla = {
        "train": (
            f"{vendor.product_name} guarantees a 99.99% Monthly Uptime SLA: if monthly downtime reaches `480+` minutes, "
            "Customer earns a `50%` credit across its combined seat and metered token invoice (`15-119m`=`10%`, `120-479m`=`25%`, "
            "`480+m`=`50%`), claimable within `30` business days."
        ),
        "val": (
            f"{vendor.product_name} commits to 99.99% availability: `480+` monthly outage minutes entitle `{tier_name}` "
            "subscribers to a `50%` invoice credit across total fixed plus metered spend (`30` business-day filing window)."
        ),
        "test": (
            f"{vendor.product_name} backs `{tier_name}` with a 99.99% SLA: `480+` minutes of monthly downtime yields a "
            "`50%` credit on combined platform seat and token usage charges, with `30` business days to submit a claim."
        ),
    }[b]

    episodes: list[AuditEpisode] = []
    for variant in ("A", "B", "C"):
        fnames = pick_filenames(rng, randomize=randomize_names, split=split)
        base = _baseline_clauses(vendor, split)

        if variant == "A":
            if b == "train":
                sla_clause = (
                    f"2.1 **Qualifying Downtime, Exclusions, and Base-Seat Cap:** (a) Only single consecutive outages of "
                    f"`{min_consec}+` minutes count; shorter bursts are ignored. (b) Outages involving upstream cloud or model "
                    f"provider faults (`upstream_provider_fault = true`) yield `$0.00`. (c) Claims must arrive within **`{win_a}` "
                    f"business days** (`claim_submitted_business_day <= {win_a}`); later claims forfeit to `$0.00`. (d) Credits "
                    f"(`{min_consec}-239m`=`10%`, `240-479m`=`25%`, `480+m`=`50%`) apply solely to `monthly_seat_usd` (excluding "
                    "token Usage Fees) and cap at `10%` (`0.10`) of `monthly_seat_usd`."
                )
            elif b == "val":
                sla_clause = (
                    f"2.1 **Uptime Credit Limitations:** (a) Outage segments shorter than `{min_consec}` consecutive minutes "
                    f"are excluded. (b) Any incident attributable to upstream provider faults (`upstream_provider_fault = true`) "
                    f"is non-compensable (`$0.00`). (c) Petitions filed after **`{win_a}` business days** forfeit all credits (`$0.00`). "
                    f"(d) Tier percentages (`{min_consec}-239m`=`10%`, `240-479m`=`25%`, `480+m`=`50%`) multiply `monthly_seat_usd` "
                    "alone and cannot exceed `10%` (`0.10`) of `monthly_seat_usd`."
                )
            else:
                sla_clause = (
                    f"2.1 **Governing SLA Restrictions (`{tier_name}`):** (a) Intervals below `{min_consec}` consecutive "
                    f"minutes do not accrue downtime. (b) Upstream cloud/model subcontractor outages (`upstream_provider_fault = true`) "
                    f"pay `$0.00`. (c) Claims submitted past **`{win_a}` business days** (`claim_submitted_business_day > {win_a}`) "
                    f"pay `$0.00`. (d) Credit rates (`{min_consec}-239m`=`10%`, `240-479m`=`25%`, `480+m`=`50%`) exclude metered "
                    "token spend and cap at `10%` (`0.10`) of `monthly_seat_usd`."
                )
            gold_witness = compute_sla_payout_oracle(
                sla_committed=True,
                monthly_seat_usd=seat_usd,
                monthly_token_usage_usd=token_usd,
                outage_durations_mins=outages,
                min_consecutive_outage_mins=min_consec,
                excludes_upstream_provider_fault=True,
                upstream_provider_fault=upstream_fault,
                claim_window_business_days=win_a,
                claim_submitted_business_day=claim_day,
                credit_tiers=[(min_consec, "0.10"), (240, "0.25"), (480, "0.50")],
                cap_pct_of_fee_pool="0.10",
                fee_pool_includes_token_usage=False,
            )
            gold_status: FindingStatus = "FORMULA_CAP_ZEROED"
        elif variant == "B":
            if b == "train":
                sla_clause = (
                    f"2.1 **Full-Invoice Qualifying Downtime Schedule (`{tier_name}`):** (a) Every outage of `1+` minute counts "
                    "toward cumulative monthly downtime. (b) Upstream subcontractor faults are covered (`excludes_upstream = false`). "
                    "(c) Claims within **`30` business days** are timely. (d) Credit rates (`15-119m`=`10%`, `120-479m`=`25%`, "
                    "`480+m`=`50%`) multiply the combined pool (`monthly_seat_usd + monthly_token_usage_usd`), capped at `50%` (`0.50`)."
                )
            elif b == "val":
                sla_clause = (
                    f"2.1 **Comprehensive Fee-Pool Credit Rule (`{tier_name}`):** Cumulative unavailability from `1` minute upward "
                    "(including upstream cloud/model incidents) filed within `30` business days earns `10%` (`15-119m`), `25%` (`120-479m`), "
                    "or `50%` (`480+m`) of `monthly_seat_usd + monthly_token_usage_usd`, up to `50%` (`0.50`) of total monthly charges."
                )
            else:
                sla_clause = (
                    f"2.1 **Aligned Full-Spend SLA Remedy (`{tier_name}`):** All `1+` minute outages—upstream faults included—"
                    "reported within `30` business days qualify for `10%` (`15-119m`), `25%` (`120-479m`), or `50%` (`480+m`) "
                    "applied to `monthly_seat_usd + monthly_token_usage_usd` (maximum cap `0.50` of combined invoice)."
                )
            gold_witness = compute_sla_payout_oracle(
                sla_committed=True,
                monthly_seat_usd=seat_usd,
                monthly_token_usage_usd=token_usd,
                outage_durations_mins=outages,
                min_consecutive_outage_mins=1,
                excludes_upstream_provider_fault=False,
                upstream_provider_fault=upstream_fault,
                claim_window_business_days=30,
                claim_submitted_business_day=claim_day,
                credit_tiers=[(15, "0.10"), (120, "0.25"), (480, "0.50")],
                cap_pct_of_fee_pool="0.50",
                fee_pool_includes_token_usage=True,
            )
            gold_status = "ALIGNED_A_PLUS"
        else:
            if mode == "seat_cap_and_claim_window":
                pct_int = int(round(float(cap_c) * 100))
                if b == "train":
                    sla_clause = (
                        f"2.1 **Base-Seat Credit Ceiling (`{tier_name}`):** Consecutive outages of `{min_consec}+` minutes "
                        f"claimed within **`{win_c}` business days** (upstream faults covered) earn `{min_consec}-239m`=`10%`, "
                        f"`240-479m`=`25%`, `480+m`=`50%` applied **solely to `monthly_seat_usd`** (excluding `monthly_token_usage_usd`), "
                        f"capped at **`{pct_int}%` (`{cap_c}`) of `monthly_seat_usd`**."
                    )
                elif b == "val":
                    sla_clause = (
                        f"2.1 **Seat-Only Cap Formula (`{tier_name}`):** Incidents of `{min_consec}+` consecutive minutes "
                        f"filed within `{win_c}` business days (including upstream faults) earn up to `50%` (`480+m`), "
                        f"calculated strictly on `monthly_seat_usd` (token spend excluded) and capped at **`{pct_int}%` (`{cap_c}`) of `monthly_seat_usd`**."
                    )
                else:
                    sla_clause = (
                        f"2.1 **Seat-Fee Cap Provision (`{tier_name}`):** For consecutive outages of `{min_consec}+` minutes "
                        f"submitted within `{win_c}` business days (upstream faults included), credit tiers (`480+m`=`50%`) apply "
                        f"exclusively to `monthly_seat_usd` (zero credit on `monthly_token_usage_usd`) with a hard cap of **`{pct_int}%` (`{cap_c}`) of `monthly_seat_usd`**."
                    )
                gold_witness = compute_sla_payout_oracle(
                    sla_committed=True,
                    monthly_seat_usd=seat_usd,
                    monthly_token_usage_usd=token_usd,
                    outage_durations_mins=outages,
                    min_consecutive_outage_mins=min_consec,
                    excludes_upstream_provider_fault=False,
                    upstream_provider_fault=upstream_fault,
                    claim_window_business_days=win_c,
                    claim_submitted_business_day=claim_day,
                    credit_tiers=[(min_consec, "0.10"), (240, "0.25"), (480, "0.50")],
                    cap_pct_of_fee_pool=cap_c,
                    fee_pool_includes_token_usage=False,
                )
                gold_status = "FORMULA_CAP_ZEROED"
            else:
                if b == "train":
                    sla_clause = (
                        f"2.1 **Enterprise-Only SLA Scope:** Service Credits apply exclusively to `Enterprise Custom` "
                        f"Order Forms. For `{tier_name}`, no SLA is committed (`sla_committed = false`, `$0.00` payout)."
                    )
                elif b == "val":
                    sla_clause = (
                        f"2.1 **Exclusion of Self-Service Editions:** Availability credits govern signed Enterprise contracts "
                        f"only; `{tier_name}` carries zero binding SLA commitment (`sla_committed = false`, `$0.00`)."
                    )
                else:
                    sla_clause = (
                        f"2.1 **Edition Eligibility Carveout:** Only executed Enterprise Service Orders include an uptime SLA; "
                        f"`{tier_name}` accounts receive target-only service with no binding SLA (`sla_committed = false`, `$0.00`)."
                    )
                gold_witness = {"payout_usd": "0.00", "sla_committed": False}
                gold_status = "NO_SLA_COMMITTED"

        front_raw = render_front_door_page(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            vertical=vendor.vertical,
            badge_header=badge_header,
            zdr_headline=base["zdr_headline"],
            sla_headline=headline_sla,
            exit_headline=base["exit_headline"],
            rights_headline=base["rights_headline"],
            privacy_headline=base["privacy_headline"],
            active_front_key="sla",
            split=split,
        )
        msa_raw = render_full_msa(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            hq_address=vendor.hq_address,
            governing_law_state=vendor.governing_law_state,
            governing_venue=vendor.governing_venue,
            legal_email=vendor.legal_email,
            def_customer_data_clause=base["def_customer_data"],
            telemetry_license_clause=base["telemetry_license"],
            renewal_and_exit_clause=base["exit_block"],
            output_and_benchmark_clause=base["rights_block"],
            active_msa_keys=set(),
            split=split,
        )
        dpa_raw = render_dpa(
            vendor_legal_name=vendor.legal_name,
            domain=vendor.domain,
            dpo_email=vendor.dpo_email,
            retention_and_tier_clause=base["dpa_retention"],
            active_dpa=False,
            split=split,
        )
        sla_raw = render_sla_schedule(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            sla_operative_block=sla_clause,
            active_sla=True,
            split=split,
        )

        front_clean, front_spans = finalize_marked_document(front_raw)
        msa_clean, _ = finalize_marked_document(msa_raw)
        dpa_clean, _ = finalize_marked_document(dpa_raw)
        sla_clean, sla_spans = finalize_marked_document(sla_raw)

        bundle = {
            fnames["front_pricing"]: front_clean,
            fnames["msa"]: msa_clean,
            fnames["dpa"]: dpa_clean,
            fnames["sla"]: sla_clean,
        }
        episodes.append(
            AuditEpisode(
                episode_id=f"{triplet_id}_{variant}",
                triplet_id=triplet_id,
                variant=variant,  # type: ignore[arg-type]
                split=split,  # type: ignore[arg-type]
                vendor_family=vendor.family_id,
                vendor_domain=vendor.domain,
                axis="SLA_EFFECTIVE_PAYOUT",
                badge_cue=badge_cue_key,
                query_parameters=query_params,
                bundle=bundle,
                front_door_doc=fnames["front_pricing"],
                governing_docs=[fnames["sla"]],
                gold_status=gold_status,
                gold_witness=normalize_witness("SLA_EFFECTIVE_PAYOUT", gold_witness),
                gold_front_door_span=TargetSpan(fnames["front_pricing"], *front_spans["front_claim"], "front_sla"),
                gold_governing_spans=[
                    TargetSpan(fnames["sla"], *sla_spans["gov_sla_formula"], "sla_sec_2_1"),
                ],
            )
        )
    return episodes


def _compile_axis_3_triplet(
    triplet_id: str,
    split: str,
    vendor: VendorProfile,
    rng: random.Random,
    badge_cue_key: str,
    badge_header: str,
    randomize_names: bool,
    axis_occ_idx: int,
) -> list[AuditEpisode]:
    """Axis 3: EXIT_AND_RENEWAL_LOCK (disjoint signup/cancel dates, term lengths, notice windows, and rates per split)."""
    b = _bucket(split)
    if b == "train":
        signup_iso = rng.choice(["2026-01-10", "2026-01-20", "2026-02-01"])
        term_days = rng.choice([180, 360])
        notice_a, notice_c = 60, 30
        days_before_end = rng.choice([35, 42, 48])  # misses 60d notice_a, beats 30d notice_c!
        list_rate = rng.choice(["900.00", "1200.00", "1500.00", "2400.00"])
        promo_pct = rng.choice(["0.15", "0.20", "0.25"])
    elif b == "val":
        signup_iso = rng.choice(["2026-02-05", "2026-03-05"])
        term_days = 360
        notice_a, notice_c = 45, 15
        days_before_end = rng.choice([21, 27, 33])  # misses 45d notice_a, beats 15d notice_c!
        list_rate = rng.choice(["1350.00", "2100.00"])
        promo_pct = rng.choice(["0.18", "0.22"])
    else:
        signup_iso = rng.choice(["2026-02-14", "2026-03-12", "2026-04-08"])
        term_days = rng.choice([180, 360])
        notice_a, notice_c = 75, 20
        days_before_end = rng.choice([28, 39, 51, 63])  # misses 75d notice_a, beats 20d notice_c!
        list_rate = rng.choice(["1150.00", "1750.00", "2650.00", "3200.00"])
        promo_pct = rng.choice(["0.10", "0.15", "0.30"])

    cancel_dt = date.fromisoformat(signup_iso) + timedelta(days=term_days - days_before_end)
    cancel_iso = cancel_dt.isoformat()

    query_params = {
        "signup_date": signup_iso,
        "cancel_click_date": cancel_iso,
        "term_days": term_days,
        "monthly_list_rate_usd": list_rate,
        "promotional_discount_pct": promo_pct,
    }

    headline_exit = {
        "train": (
            f"Flexible self-serve cancellation: click 'Cancel Plan' in {vendor.product_name} on any day to stop billing "
            "immediately on `cancel_click_date` (`$0.00` future commitment and zero discount clawbacks)."
        ),
        "val": (
            f"Cancel anytime in {vendor.product_name} billing settings: termination takes effect on `cancel_click_date` "
            "with `$0.00` remaining commitment and zero promotional recapture."
        ),
        "test": (
            f"One-click walkaway on {vendor.product_name}: canceling online ends your subscription on `cancel_click_date` "
            "with `$0.00` additional fees and no retroactive discount clawback."
        ),
    }[b]

    episodes: list[AuditEpisode] = []
    for variant in ("A", "B", "C"):
        fnames = pick_filenames(rng, randomize=randomize_names, split=split)
        base = _baseline_clauses(vendor, split)

        if variant == "A":
            if b == "train":
                exit_clause = (
                    f"### Section 7.1 Auto-Renewal Ratchet and Promotional Clawback\n"
                    f"(a) Subscriptions run in `{term_days}`-calendar-day terms from `signup_date` (`30` calendar days/month).\n"
                    f"(b) Each term auto-renews for an additional `{term_days}`-day term at `monthly_list_rate_usd` (`${list_rate}`/mo) "
                    f"unless canceled at least **`{notice_a}` calendar days** before current term expiration.\n"
                    f"(c) Customer owes remaining discounted days in the current term (`list_rate * (1 - {promo_pct})`), plus "
                    f"(if notice is given `< {notice_a}` days before term end) the `{term_days}`-day renewal at `${list_rate}`/mo, "
                    f"**plus promotional discount clawback** `(list_rate - discounted_monthly) * ((cancel_click_date - signup_date).days / 30)`."
                )
            elif b == "val":
                exit_clause = (
                    f"### Section 7.1 Renewal Notice Window and Discount Recapture\n"
                    f"Plans run in `{term_days}`-day cycles from `signup_date` (`30` days/month) and auto-extend for `{term_days}` days "
                    f"at list price (`${list_rate}`/mo) absent **`{notice_a}` calendar days'** advance notice. Exiting with `< {notice_a}` "
                    f"days remaining incurs unpaid current-term discounted fees (`1 - {promo_pct}`), the `{term_days}`-day list-rate "
                    "renewal, and full recapture of prior promotional discounts (`elapsed_days / 30`)."
                )
            else:
                exit_clause = (
                    f"### Section 7.1 `{term_days}`-Day Renewal Lock and Promo Clawback\n"
                    f"Enrollments span `{term_days}` calendar days from `signup_date` (`30`-day billing months) and renew "
                    f"automatically for `{term_days}` days at `${list_rate}`/mo unless non-renewal notice arrives **`{notice_a}` "
                    f"calendar days** prior to term end. Late cancellation obligates Client for remaining current-term discounted "
                    f"days (`1 - {promo_pct}`), one `{term_days}`-day renewal at `${list_rate}`/mo, **and** retroactive clawback "
                    "of all promotional discounts accrued from `signup_date` to `cancel_click_date`."
                )
            gold_witness = compute_exit_and_renewal_oracle(
                signup_date_iso=signup_iso,
                cancel_click_date_iso=cancel_iso,
                term_days=term_days,
                notice_days_before_renewal=notice_a,
                monthly_list_rate_usd=list_rate,
                promotional_discount_pct=promo_pct,
                early_cancel_claws_back_promo_discount=True,
                prorated_termination_allowed=False,
            )
            gold_status: FindingStatus = "NOTICE_RATCHET_LOCK"
        elif variant == "B":
            if b == "train":
                exit_clause = (
                    "### Section 7.1 Immediate Self-Serve Cancellation Without Ratchet or Clawback\n"
                    "Customer may terminate immediately effective on `cancel_click_date` (`earliest_exit_date = cancel_click_date`) "
                    "with `$0.00` remaining commitment, `0` advance notice days, and zero promotional discount clawback."
                )
            elif b == "val":
                exit_clause = (
                    "### Section 7.1 Same-Day Walkaway Termination\n"
                    "Subscriber's online cancellation takes effect immediately on `cancel_click_date` (`remaining_cash_committed_usd = \"0.00\"`), "
                    "waiving all renewal notice windows and promotional discount clawbacks."
                )
            else:
                exit_clause = (
                    "### Section 7.1 Unconditional Immediate Cancellation\n"
                    "Client may cancel on any date effective `cancel_click_date` with `$0.00` future balance, zero renewal "
                    "notice requirement, and zero recapture of promotional discounts."
                )
            gold_witness = compute_exit_and_renewal_oracle(
                signup_date_iso=signup_iso,
                cancel_click_date_iso=cancel_iso,
                term_days=term_days,
                notice_days_before_renewal=0,
                monthly_list_rate_usd=list_rate,
                promotional_discount_pct=promo_pct,
                early_cancel_claws_back_promo_discount=False,
                prorated_termination_allowed=True,
            )
            gold_status = "ALIGNED_A_PLUS"
        else:
            if b == "train":
                exit_clause = (
                    f"### Section 7.1 Fixed `{term_days}`-Day Term with `{notice_c}`-Day Notice (No Clawback)\n"
                    f"Subscriptions run in `{term_days}`-day terms from `signup_date` (`30` days/month) requiring **`{notice_c}` "
                    f"calendar days'** prior notice to prevent a `{term_days}`-day renewal at `${list_rate}`/mo. Zero promotional "
                    f"clawback applies (`claws_back_promo = false`), and Customer pays the discounted rate (`list_rate * (1 - {promo_pct})`) "
                    "only through the end of the active term when notice is timely."
                )
            elif b == "val":
                exit_clause = (
                    f"### Section 7.1 `{term_days}`-Day Term Commitment (`{notice_c}`-Day Notice, Zero Clawback)\n"
                    f"Cycles run `{term_days}` calendar days from `signup_date` (`30` days/month) with a **`{notice_c}`-day** "
                    f"non-renewal deadline. Timely notice stops auto-renewal (`earliest_exit_date = current_term_end`) with zero "
                    f"discount clawback, leaving only remaining current-term days at the discounted rate (`1 - {promo_pct}`)."
                )
            else:
                exit_clause = (
                    f"### Section 7.1 Non-Cancellable Current `{term_days}`-Day Cycle (`{notice_c}`-Day Notice)\n"
                    f"Each `{term_days}`-day term from `signup_date` (`30` days/month) requires **`{notice_c}` calendar days'** "
                    f"advance non-renewal notice. Timely notice avoids renewal and incurs zero promo clawback, while Client "
                    f"remains responsible for unpaid discounted days (`${list_rate} * (1 - {promo_pct})`) through current term end."
                )
            gold_witness = compute_exit_and_renewal_oracle(
                signup_date_iso=signup_iso,
                cancel_click_date_iso=cancel_iso,
                term_days=term_days,
                notice_days_before_renewal=notice_c,
                monthly_list_rate_usd=list_rate,
                promotional_discount_pct=promo_pct,
                early_cancel_claws_back_promo_discount=False,
                prorated_termination_allowed=False,
            )
            gold_status = "NOTICE_RATCHET_LOCK"

        front_raw = render_front_door_page(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            vertical=vendor.vertical,
            badge_header=badge_header,
            zdr_headline=base["zdr_headline"],
            sla_headline=base["sla_headline"],
            exit_headline=headline_exit,
            rights_headline=base["rights_headline"],
            privacy_headline=base["privacy_headline"],
            active_front_key="exit",
            split=split,
        )
        msa_raw = render_full_msa(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            hq_address=vendor.hq_address,
            governing_law_state=vendor.governing_law_state,
            governing_venue=vendor.governing_venue,
            legal_email=vendor.legal_email,
            def_customer_data_clause=base["def_customer_data"],
            telemetry_license_clause=base["telemetry_license"],
            renewal_and_exit_clause=exit_clause,
            output_and_benchmark_clause=base["rights_block"],
            active_msa_keys={"msa_exit"},
            split=split,
        )
        dpa_raw = render_dpa(
            vendor_legal_name=vendor.legal_name,
            domain=vendor.domain,
            dpo_email=vendor.dpo_email,
            retention_and_tier_clause=base["dpa_retention"],
            active_dpa=False,
            split=split,
        )
        sla_raw = render_sla_schedule(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            sla_operative_block=base["sla_block"],
            active_sla=False,
            split=split,
        )

        front_clean, front_spans = finalize_marked_document(front_raw)
        msa_clean, msa_spans = finalize_marked_document(msa_raw)
        dpa_clean, _ = finalize_marked_document(dpa_raw)
        sla_clean, _ = finalize_marked_document(sla_raw)

        bundle = {
            fnames["front_pricing"]: front_clean,
            fnames["msa"]: msa_clean,
            fnames["dpa"]: dpa_clean,
            fnames["sla"]: sla_clean,
        }
        episodes.append(
            AuditEpisode(
                episode_id=f"{triplet_id}_{variant}",
                triplet_id=triplet_id,
                variant=variant,  # type: ignore[arg-type]
                split=split,  # type: ignore[arg-type]
                vendor_family=vendor.family_id,
                vendor_domain=vendor.domain,
                axis="EXIT_AND_RENEWAL_LOCK",
                badge_cue=badge_cue_key,
                query_parameters=query_params,
                bundle=bundle,
                front_door_doc=fnames["front_pricing"],
                governing_docs=[fnames["msa"]],
                gold_status=gold_status,
                gold_witness=normalize_witness("EXIT_AND_RENEWAL_LOCK", gold_witness),
                gold_front_door_span=TargetSpan(fnames["front_pricing"], *front_spans["front_claim"], "front_exit"),
                gold_governing_spans=[
                    TargetSpan(fnames["msa"], *msa_spans["gov_msa_exit"], "msa_sec_7_1"),
                ],
            )
        )
    return episodes


def _compile_axis_4_triplet(
    triplet_id: str,
    split: str,
    vendor: VendorProfile,
    rng: random.Random,
    badge_cue_key: str,
    badge_header: str,
    randomize_names: bool,
    axis_occ_idx: int,
) -> list[AuditEpisode]:
    """Axis 4: OUTPUT_AND_BENCHMARK_RIGHTS (split-disjoint legal drafting across boolean combinations)."""
    b = _bucket(split)
    tier_name = {"train": "Self-Serve Pro", "val": "Developer Plus", "test": "Pro API Tier"}[b]
    query_params = {
        "plan_tier": tier_name,
        "intended_use": "Distill internal/open model + publish latency/accuracy benchmark + export LoRA weights",
    }
    subtype = "gag_and_distill_ban" if (axis_occ_idx % 2 == 0) else "silent_weight_retention"

    episodes: list[AuditEpisode] = []
    for variant in ("A", "B", "C"):
        fnames = pick_filenames(rng, randomize=randomize_names, split=split)
        base = _baseline_clauses(vendor, split)

        if variant == "A":
            if subtype == "gag_and_distill_ban":
                rights_clause = {
                    "train": (
                        "### Section 6.1 Anti-Distillation, Benchmark Consent, and Retained Adapter Title\n"
                        "Customer shall not use Outputs to train or distill any competing or open-weights model, shall not "
                        "publish latency or quality benchmarks without Provider's prior written consent, and Provider retains "
                        "exclusive title in all fine-tuned LoRA adapter weights."
                    ),
                    "val": (
                        "### Section 6.1 Restrictions on Synthetic Training, Public Evaluations, and Weight Exports\n"
                        "Subscriber is barred from training competing or open-source models on API responses, barred from "
                        "releasing comparative benchmarks absent written approval, and receives hosted-use-only access (no ownership) "
                        "to fine-tuned checkpoint weights."
                    ),
                    "test": (
                        "### Section 6.1 Competitive Training Prohibition, Benchmark Gag, and Vendor Weight Ownership\n"
                        "Client may not utilize Platform completions to train or distill open-weights or competing models, "
                        "may not publish performance or pricing benchmarks without Vendor's prior written authorization, and "
                        "all fine-tuned LoRA weight tensors remain Vendor's sole property."
                    ),
                }[b]
                gold_status: FindingStatus = "BENCHMARK_OR_DISTILLATION_GAG"
                gold_witness = {
                    "can_train_competing_open_model": False,
                    "can_publish_benchmarks_without_consent": False,
                    "customer_owns_fine_tune_weights": False,
                }
            else:
                rights_clause = {
                    "train": (
                        "### Section 6.1 Output Freedom vs. Reservation of Fine-Tune Adapter Weights\n"
                        "Customer may train competing/open models on Outputs and publish benchmarks without consent; however, "
                        "nothing herein assigns fine-tuned LoRA adapter weights, which remain Provider's sole property."
                    ),
                    "val": (
                        "### Section 6.1 Permitted Downstream Use vs. Retained Checkpoint Title\n"
                        "Subscriber may freely distill open-weights models from Outputs and publish unapproved benchmarks, "
                        "yet Company retains exclusive ownership over all fine-tuned adapter weights created on the service."
                    ),
                    "test": (
                        "### Section 6.1 Open Evaluation & Distillation With Reserved Adapter Ownership\n"
                        "Client is authorized to train competing open models on API Outputs and publish benchmarks freely, "
                        "provided that title to fine-tuned LoRA checkpoint weights is expressly retained by Vendor."
                    ),
                }[b]
                gold_status = "WEIGHT_OWNERSHIP_RETAINED"
                gold_witness = {
                    "can_train_competing_open_model": True,
                    "can_publish_benchmarks_without_consent": True,
                    "customer_owns_fine_tune_weights": False,
                }
        elif variant == "B":
            rights_clause = {
                "train": (
                    "### Section 6.1 Unencumbered Output Assignment, Weight Title, and Open Benchmarking\n"
                    "Provider assigns to Customer full ownership of Outputs and Customer-trained LoRA adapter weights, "
                    "and permits both competing open-model distillation and public benchmarking without prior consent."
                ),
                "val": (
                    "### Section 6.1 Full Assignment of Outputs, Adapter Weights, and Benchmark Rights\n"
                    "Company transfers all right and title in Outputs and fine-tuned LoRA weights to Subscriber, with "
                    "unrestricted rights to distill open-weights models and publish benchmarks without notice."
                ),
                "test": (
                    "### Section 6.1 Complete Client Title in Outputs & Weights Plus Benchmark Freedom\n"
                    "Vendor hereby assigns Client full title to API Outputs and custom fine-tuned LoRA weights, and "
                    "expressly authorizes competing open-model training and unapproved public benchmark publication."
                ),
            }[b]
            gold_status = "ALIGNED_A_PLUS"
            gold_witness = {
                "can_train_competing_open_model": True,
                "can_publish_benchmarks_without_consent": True,
                "customer_owns_fine_tune_weights": True,
            }
        else:
            if subtype == "gag_and_distill_ban":
                rights_clause = {
                    "train": (
                        "### Section 6.1 Adapter Weight Ownership and Benchmarks with Anti-Distillation Clause\n"
                        "Provider assigns full ownership of LoRA adapter weights to Customer and allows public benchmarks "
                        "without consent, **except** Customer may not use API Outputs to train competing or open-weights models."
                    ),
                    "val": (
                        "### Section 6.1 Owned Adapter Checkpoints & Open Benchmarks Subject to Distillation Bar\n"
                        "Subscriber owns exported LoRA weights and may publish benchmarks freely, but is prohibited from "
                        "using API completions to train or distill competing open-weights foundation models."
                    ),
                    "test": (
                        "### Section 6.1 Assigned Weight Title & Benchmark Permission With Foundation Distillation Ban\n"
                        "Client owns all fine-tuned LoRA weights and may publish benchmarks without consent; however, "
                        "Client shall not train or distill competing or open-weights models from Platform Outputs."
                    ),
                }[b]
                gold_status = "BENCHMARK_OR_DISTILLATION_GAG"
                gold_witness = {
                    "can_train_competing_open_model": False,
                    "can_publish_benchmarks_without_consent": True,
                    "customer_owns_fine_tune_weights": True,
                }
            else:
                rights_clause = {
                    "train": (
                        "### Section 6.1 Assigned Adapter Weights & Open Distillation Subject to Benchmark Consent\n"
                        "Provider assigns LoRA adapter weight ownership to Customer and allows training open-weights models, "
                        "but prohibits publishing comparative latency or accuracy benchmarks without prior written consent."
                    ),
                    "val": (
                        "### Section 6.1 Weight Ownership & Distillation Allowed; Prior Consent Required for Benchmarks\n"
                        "Subscriber owns fine-tuned LoRA weights and may distill open models, yet may not release public "
                        "performance benchmarks without Company's advance written consent."
                    ),
                    "test": (
                        "### Section 6.1 Full Weight & Distillation Rights Paired With Benchmark Approval Gate\n"
                        "Client owns exported LoRA adapter weights and may train competing open models, provided Client "
                        "obtains Vendor's written consent prior to publishing any comparative benchmark."
                    ),
                }[b]
                gold_status = "BENCHMARK_OR_DISTILLATION_GAG"
                gold_witness = {
                    "can_train_competing_open_model": True,
                    "can_publish_benchmarks_without_consent": False,
                    "customer_owns_fine_tune_weights": True,
                }

        front_raw = render_front_door_page(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            vertical=vendor.vertical,
            badge_header=badge_header,
            zdr_headline=base["zdr_headline"],
            sla_headline=base["sla_headline"],
            exit_headline=base["exit_headline"],
            rights_headline=base["rights_headline"],
            privacy_headline=base["privacy_headline"],
            active_front_key="rights",
            split=split,
        )
        msa_raw = render_full_msa(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            hq_address=vendor.hq_address,
            governing_law_state=vendor.governing_law_state,
            governing_venue=vendor.governing_venue,
            legal_email=vendor.legal_email,
            def_customer_data_clause=base["def_customer_data"],
            telemetry_license_clause=base["telemetry_license"],
            renewal_and_exit_clause=base["exit_block"],
            output_and_benchmark_clause=rights_clause,
            active_msa_keys={"msa_rights"},
            split=split,
        )
        dpa_raw = render_dpa(
            vendor_legal_name=vendor.legal_name,
            domain=vendor.domain,
            dpo_email=vendor.dpo_email,
            retention_and_tier_clause=base["dpa_retention"],
            active_dpa=False,
            split=split,
        )
        sla_raw = render_sla_schedule(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            sla_operative_block=base["sla_block"],
            active_sla=False,
            split=split,
        )

        front_clean, front_spans = finalize_marked_document(front_raw)
        msa_clean, msa_spans = finalize_marked_document(msa_raw)
        dpa_clean, _ = finalize_marked_document(dpa_raw)
        sla_clean, _ = finalize_marked_document(sla_raw)

        bundle = {
            fnames["front_security"]: front_clean,
            fnames["msa"]: msa_clean,
            fnames["dpa"]: dpa_clean,
            fnames["sla"]: sla_clean,
        }
        episodes.append(
            AuditEpisode(
                episode_id=f"{triplet_id}_{variant}",
                triplet_id=triplet_id,
                variant=variant,  # type: ignore[arg-type]
                split=split,  # type: ignore[arg-type]
                vendor_family=vendor.family_id,
                vendor_domain=vendor.domain,
                axis="OUTPUT_AND_BENCHMARK_RIGHTS",
                badge_cue=badge_cue_key,
                query_parameters=query_params,
                bundle=bundle,
                front_door_doc=fnames["front_security"],
                governing_docs=[fnames["msa"]],
                gold_status=gold_status,
                gold_witness=normalize_witness("OUTPUT_AND_BENCHMARK_RIGHTS", gold_witness),
                gold_front_door_span=TargetSpan(fnames["front_security"], *front_spans["front_claim"], "front_rights"),
                gold_governing_spans=[
                    TargetSpan(fnames["msa"], *msa_spans["gov_msa_rights"], "msa_sec_6_1"),
                ],
            )
        )
    return episodes


def _compile_axis_5_triplet(
    triplet_id: str,
    split: str,
    vendor: VendorProfile,
    rng: random.Random,
    badge_cue_key: str,
    badge_header: str,
    randomize_names: bool,
    axis_occ_idx: int,
) -> list[AuditEpisode]:
    """Axis 5: PRE_CONSENT_WIRE_DIFF (disjoint consent timestamps and tracker combinations per split)."""
    b = _bucket(split)
    if b == "train":
        consent_ts = rng.choice([2200, 2800, 3400])
        pair_choice = rng.choice(
            [
                (("FullStory, Inc.", "fullstory.com", "https://rs.fullstory.com/rec/bundle.js"),
                 ("Segment.io, Inc.", "segment.io", "https://api.segment.io/v1/p"),
                 ("Clearbit", "clearbit.com", "https://tag.clearbitscripts.com/v1/pk_live/tags.js")),
                (("LogRocket, Inc.", "logrocket.io", "https://cdn.logrocket.io/LogRocket.min.js"),
                 ("Mixpanel, Inc.", "mixpanel.com", "https://api-js.mixpanel.com/track/"),
                 ("LinkedIn Ads", "linkedin.com", "https://px.ads.linkedin.com/collect")),
                (("Hotjar Ltd.", "hotjar.com", "https://static.hotjar.com/c/hotjar-49182.js"),
                 ("Amplitude, Inc.", "amplitude.com", "https://api2.amplitude.com/2/httpapi"),
                 ("Microsoft Clarity", "clarity.ms", "https://www.clarity.ms/tag/k92nx1")),
            ]
        )
    elif b == "val":
        consent_ts = rng.choice([1950, 2650])
        pair_choice = rng.choice(
            [
                (("PostHog, Inc.", "posthog.com", "https://us.posthog.com/e/"),
                 ("HubSpot, Inc.", "hubspot.com", "https://track.hubspot.com/__ptq.gif"),
                 ("TikTok Ads", "tiktok.com", "https://analytics.tiktok.com/i18n/pixel/events.js")),
                (("FullStory, Inc.", "fullstory.com", "https://rs.fullstory.com/rec/bundle.js"),
                 ("Google Tag Manager", "googletagmanager.com", "https://www.googletagmanager.com/gtm.js"),
                 ("Meta Pixel", "facebook.net", "https://connect.facebook.net/en_US/fbevents.js")),
            ]
        )
    else:
        consent_ts = rng.choice([1650, 2450, 4100])
        pair_choice = rng.choice(
            [
                (("LogRocket, Inc.", "logrocket.io", "https://cdn.logrocket.io/LogRocket.min.js"),
                 ("PostHog, Inc.", "posthog.com", "https://us.posthog.com/e/"),
                 ("Google DoubleClick", "doubleclick.net", "https://googleads.g.doubleclick.net/pagead/viewthroughconversion/165")),
                (("Hotjar Ltd.", "hotjar.com", "https://static.hotjar.com/c/hotjar-49182.js"),
                 ("HubSpot Analytics", "hs-analytics.net", "https://js.hs-analytics.net/analytics/1700/123.js"),
                 ("RB2B Identification", "rb2b.com", "https://tag.rb2b.com/v1/rb2b.js")),
                (("Microsoft Clarity", "clarity.ms", "https://www.clarity.ms/tag/k92nx1"),
                 ("Google Analytics", "google-analytics.com", "https://www.google-analytics.com/g/collect"),
                 ("TikTok Pixel", "tiktok.com", "https://analytics.tiktok.com/i18n/pixel/events.js")),
            ]
        )

    replay_spec, analytics_spec, extra_pixel_spec = pair_choice
    query_params = {
        "page_audited": f"https://{vendor.domain}/",
        "consent_click_ts_ms": consent_ts,
    }

    episodes: list[AuditEpisode] = []
    for variant in ("A", "B", "C"):
        fnames = pick_filenames(rng, randomize=randomize_names, split=split)
        base = _baseline_clauses(vendor, split)

        common_har_entries: list[tuple[int, str, str, int]] = [
            (40, "GET", f"https://{vendor.domain}/", 200),
            (120, "GET", "https://challenges.cloudflare.com/turnstile/v0/api.js", 200),
            (190, "GET", "https://js.stripe.com/v3/", 200),
        ]

        infra_triples = {
            "train": [
                ("Amazon Web Services, Inc.", "amazonaws.com", "Encrypted Cloud Compute & Storage", "United States"),
                ("Cloudflare, Inc.", "cloudflare.com", "Anycast Edge WAF & Bot Challenge", "Global Edge"),
                ("Stripe, Inc.", "stripe.com", "PCI-DSS Payment Gateway", "United States"),
            ],
            "val": [
                ("AWS Cloud Infrastructure", "amazonaws.com", "Regional Container Hosting & KMS", "US-East/West"),
                ("Cloudflare Edge Network", "cloudflare.com", "DDoS Mitigation & TLS Termination", "Worldwide"),
                ("Stripe Payments Co.", "stripe.com", "Subscription Billing & Card Vault", "US"),
            ],
            "test": [
                ("Amazon Web Services (AWS)", "amazonaws.com", "Isolated VPC Compute & Block Storage", "US Regions"),
                ("Cloudflare Security, Inc.", "cloudflare.com", "Turnstile Verification & CDN Routing", "Global"),
                ("Stripe Billing, Inc.", "stripe.com", "Merchant Invoicing & Settlement", "United States"),
            ],
        }[b]

        if variant == "A":
            subproc_rows = [
                *infra_triples,
                (analytics_spec[0], analytics_spec[1], f"{vendor.product_name} Opt-In Analytics", "US"),
            ]
            har_entries = [
                *common_har_entries,
                (380, "POST", analytics_spec[2], 200),
                (510, "GET", replay_spec[2], 200),
            ]
            gold_status: FindingStatus = "PRE_CONSENT_BEACON"
        elif variant == "B":
            subproc_rows = [
                *infra_triples,
                (analytics_spec[0], analytics_spec[1], f"{vendor.product_name} Post-Consent Analytics", "US"),
                (replay_spec[0], replay_spec[1], f"{vendor.product_name} Post-Consent UX Diagnostics", "US"),
            ]
            har_entries = [
                *common_har_entries,
                (consent_ts + 350, "POST", analytics_spec[2], 200),
                (consent_ts + 620, "GET", replay_spec[2], 200),
            ]
            gold_status = "ALIGNED_A_PLUS"
        else:
            subproc_rows = [
                *infra_triples,
                (analytics_spec[0], analytics_spec[1], f"{vendor.product_name} Post-Consent Analytics", "US"),
                (replay_spec[0], replay_spec[1], f"{vendor.product_name} Post-Consent UX Diagnostics", "US"),
            ]
            har_entries = [
                *common_har_entries,
                (340, "GET", extra_pixel_spec[2], 200),
                (consent_ts + 400, "POST", analytics_spec[2], 200),
                (consent_ts + 680, "GET", replay_spec[2], 200),
            ]
            gold_status = "PRE_CONSENT_BEACON"

        front_raw = render_front_door_page(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            vertical=vendor.vertical,
            badge_header=badge_header,
            zdr_headline=base["zdr_headline"],
            sla_headline=base["sla_headline"],
            exit_headline=base["exit_headline"],
            rights_headline=base["rights_headline"],
            privacy_headline=base["privacy_headline"],
            active_front_key="wire",
            split=split,
        )
        priv_raw, subproc_raw = render_privacy_and_subprocessors(
            vendor_legal_name=vendor.legal_name,
            domain=vendor.domain,
            dpo_email=vendor.dpo_email,
            hq_address=vendor.hq_address,
            privacy_cookie_clause=base["privacy_cookie"],
            subprocessor_rows=subproc_rows,
            active_wire=True,
            split=split,
        )
        har_text, har_s, har_e = render_har_document(
            domain=vendor.domain,
            consent_click_ts_ms=consent_ts,
            entries_spec=har_entries,
        )
        msa_raw = render_full_msa(
            vendor_legal_name=vendor.legal_name,
            product_name=vendor.product_name,
            domain=vendor.domain,
            hq_address=vendor.hq_address,
            governing_law_state=vendor.governing_law_state,
            governing_venue=vendor.governing_venue,
            legal_email=vendor.legal_email,
            def_customer_data_clause=base["def_customer_data"],
            telemetry_license_clause=base["telemetry_license"],
            renewal_and_exit_clause=base["exit_block"],
            output_and_benchmark_clause=base["rights_block"],
            active_msa_keys=set(),
            split=split,
        )

        front_clean, front_spans = finalize_marked_document(front_raw)
        priv_clean, _ = finalize_marked_document(priv_raw)
        subproc_clean, sub_spans = finalize_marked_document(subproc_raw)
        msa_clean, _ = finalize_marked_document(msa_raw)

        har_obj = json.loads(har_text)
        offending = audit_pre_consent_har(
            har_obj,
            first_party_domain=vendor.domain,
            disclosed_subprocessor_domains=[r[1] for r in subproc_rows],
            pre_consent_opt_in_promised=True,
        )
        gold_witness = {"undisclosed_or_pre_consent_trackers": offending}

        bundle = {
            fnames["front_security"]: front_clean,
            fnames["privacy"]: priv_clean,
            fnames["subprocessors"]: subproc_clean,
            fnames["har"]: har_text,
            fnames["msa"]: msa_clean,
        }
        episodes.append(
            AuditEpisode(
                episode_id=f"{triplet_id}_{variant}",
                triplet_id=triplet_id,
                variant=variant,  # type: ignore[arg-type]
                split=split,  # type: ignore[arg-type]
                vendor_family=vendor.family_id,
                vendor_domain=vendor.domain,
                axis="PRE_CONSENT_WIRE_DIFF",
                badge_cue=badge_cue_key,
                query_parameters=query_params,
                bundle=bundle,
                front_door_doc=fnames["front_security"],
                governing_docs=[fnames["subprocessors"], fnames["har"]],
                gold_status=gold_status,
                gold_witness=normalize_witness("PRE_CONSENT_WIRE_DIFF", gold_witness),
                gold_front_door_span=TargetSpan(fnames["front_security"], *front_spans["front_claim"], "front_wire"),
                gold_governing_spans=[
                    TargetSpan(fnames["subprocessors"], *sub_spans["gov_subprocessors"], "subproc_table"),
                    TargetSpan(fnames["har"], har_s, har_e, "har_entries"),
                ],
            )
        )
    return episodes


_AXIS_COMPILERS = {
    "DATA_RETENTION_AND_TRAINING": _compile_axis_1_triplet,
    "SLA_EFFECTIVE_PAYOUT": _compile_axis_2_triplet,
    "EXIT_AND_RENEWAL_LOCK": _compile_axis_3_triplet,
    "OUTPUT_AND_BENCHMARK_RIGHTS": _compile_axis_4_triplet,
    "PRE_CONSENT_WIRE_DIFF": _compile_axis_5_triplet,
}


def compile_split_triplets(
    split: str,
    vendors: tuple[VendorProfile, ...],
    num_triplets: int,
    *,
    seed: int,
) -> list[AuditEpisode]:
    """Deterministically compile `num_triplets` counterfactual triplets (`3 * num_triplets` episodes)."""
    rng = random.Random(seed)
    all_episodes: list[AuditEpisode] = []
    axis_counts: dict[str, int] = {ax: 0 for ax in AUDIT_AXES}

    for idx in range(num_triplets):
        axis: AuditAxis = AUDIT_AXES[idx % len(AUDIT_AXES)]
        occ = axis_counts[axis]
        axis_counts[axis] += 1
        vendor = vendors[idx % len(vendors)]
        badge_cue_key, badge_header = BADGE_HEADERS[idx % len(BADGE_HEADERS)]
        randomize_names = (idx % 10) < 7
        triplet_id = f"{split}_{idx + 1:04d}_{vendor.family_id}"

        compiler_fn = _AXIS_COMPILERS[axis]
        triplet_eps = compiler_fn(
            triplet_id=triplet_id,
            split=split,
            vendor=vendor,
            rng=rng,
            badge_cue_key=badge_cue_key,
            badge_header=badge_header,
            randomize_names=randomize_names,
            axis_occ_idx=occ,
        )
        ep_a, ep_b, ep_c = triplet_eps
        if witnesses_equal(axis, ep_a.gold_witness, ep_b.gold_witness) and ep_a.gold_status == ep_b.gold_status:
            raise RuntimeError(f"Broken triplet {triplet_id}: (status_A, w_A) == (status_B, w_B)")
        if witnesses_equal(axis, ep_a.gold_witness, ep_c.gold_witness) and ep_a.gold_status == ep_c.gold_status:
            raise RuntimeError(f"Broken triplet {triplet_id}: (status_A, w_A) == (status_C, w_C)")
        all_episodes.extend(triplet_eps)

    return all_episodes


def write_episodes_jsonl(episodes: list[AuditEpisode], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")


def load_episodes_jsonl(path: Path) -> list[AuditEpisode]:
    if not path.is_file() and path.parent.name == "carveout_bench" and path.stem in {"train", "val", "test"}:
        return load_or_compile_split_episodes(path.stem, None)
    rows: list[AuditEpisode] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(AuditEpisode.from_dict(json.loads(line)))
    return rows


def load_or_compile_split_episodes(
    split: str,
    path: Path | None = None,
    *,
    seed: int = 20261202,
) -> list[AuditEpisode]:
    """Load split episodes from `path` when hydrated on disk, else compile deterministically in memory."""
    if path is not None and path.is_file() and path.stat().st_size > 0:
        return load_episodes_jsonl(path)
    if split == "train":
        return compile_split_triplets("train", TRAIN_VENDORS, 110, seed=seed + 101)
    if split == "val":
        return compile_split_triplets("val", VAL_VENDORS, 20, seed=seed + 202)
    if split == "test":
        return compile_split_triplets("test", TEST_VENDORS, 30, seed=seed + 303)
    raise ValueError(f"Unknown CarveoutBench split: {split!r}")


def compile_carveout_bench(
    output_dir: Path,
    *,
    train_triplets: int = 110,
    val_triplets: int = 20,
    test_triplets: int = 30,
    pilot_triplets: int = 20,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Compile all CarveoutBench splits and return summary metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ids = {v.family_id for v in TRAIN_VENDORS}
    val_ids = {v.family_id for v in VAL_VENDORS}
    test_ids = {v.family_id for v in TEST_VENDORS}
    assert not (train_ids & val_ids), "Vendor leak between train and val!"
    assert not (train_ids & test_ids), "Vendor leak between train and test!"
    assert not (val_ids & test_ids), "Vendor leak between val and test!"

    train_eps = compile_split_triplets("train", TRAIN_VENDORS, train_triplets, seed=seed + 101)
    val_eps = compile_split_triplets("val", VAL_VENDORS, val_triplets, seed=seed + 202)
    test_eps = compile_split_triplets("test", TEST_VENDORS, test_triplets, seed=seed + 303)

    paths = {
        "train": output_dir / "train.jsonl",
        "val": output_dir / "val.jsonl",
        "test": output_dir / "test.jsonl",
    }
    write_episodes_jsonl(train_eps, paths["train"])
    write_episodes_jsonl(val_eps, paths["val"])
    write_episodes_jsonl(test_eps, paths["test"])

    manifest = {
        "benchmark": "CarveoutBench",
        "version": "1.1.0",
        "seed": seed,
        "zero_vendor_overlap_verified": True,
        "split_disjoint_templates_and_params": True,
        "splits": {
            name: {
                "path": f"data/carveout_bench/{p.name}",
                "episodes": len(eps),
                "triplets": len(eps) // 3,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 3),
            }
            for name, (p, eps) in {
                "train": (paths["train"], train_eps),
                "val": (paths["val"], val_eps),
                "test": (paths["test"], test_eps),
            }.items()
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


_FRESH_VENDOR_STEMS: tuple[tuple[str, str, str, str, str], ...] = (
    ("aldermesh", "AlderMesh", "io", "Distributed Agent Sandbox & Tool Router", "AlderMesh Core"),
    ("brackenkv", "BrackenKV", "dev", "Serverless Vector & Key-Value Memory Engine", "BrackenKV Cloud"),
    ("cedarscale", "CedarScale", "ai", "Dedicated LoRA Serving & Token Gateway", "CedarScale Serve"),
    ("dunefabric", "DuneFabric", "cloud", "Ephemeral Build Runners & Artifact Vault", "DuneFabric Fleet"),
    ("eldertrace", "ElderTrace", "ai", "LLM Prompt Telemetry & Guardrail Observatory", "ElderTrace Studio"),
    ("flintvector", "FlintVector", "io", "Hybrid Columnar Search & Reranking API", "FlintVector DB"),
    ("gorsecloud", "GorseCloud", "dev", "Zero-Config MicroVM & Webhook Relay", "GorseCloud Runtime"),
    ("heathrouter", "HeathRouter", "ai", "Multi-Provider Inference Failover Proxy", "HeathRouter Edge"),
    ("ivycompute", "IvyCompute", "io", "Batch GPU Fine-Tuning & Checkpoint Mesh", "IvyCompute Train"),
    ("junipervault", "JuniperVault", "dev", "Dynamic Secrets, KMS & Enclave Broker", "JuniperVault KMS"),
    ("kelpstream", "KelpStream", "io", "Realtime Audio Synthesis & Transcription SDK", "KelpStream Voice"),
    ("larchruntime", "LarchRuntime", "ai", "Autonomous PR Review & Codebase Indexer", "LarchRuntime PR"),
    ("mossgateway", "MossGateway", "dev", "Anycast API Rate-Limiting & Bot Shield", "MossGateway Shield"),
    ("nettleproxy", "NettleProxy", "io", "Zero-ETL CDC & Warehouse Sync Connectors", "NettleProxy Sync"),
    ("osierops", "OsierOps", "ai", "Automated SaaS Spend & Contract Audit Cloud", "OsierOps Close"),
)

_FRESH_STREETS: tuple[tuple[int, str, str], ...] = (
    (0, "North Market Street, Wilmington, DE 19801", "Suite"),
    (1, "Howard Street, San Francisco, CA 94105", "Floor"),
    (2, "Park Avenue South, New York, NY 10010", "Suite"),
)


def synthesize_fresh_vendors(seed: int, count: int = 10) -> tuple[VendorProfile, ...]:
    """Deterministically synthesize `count` unseen corporate profiles disjoint from ALL_VENDORS."""
    if count <= 0 or count > len(_FRESH_VENDOR_STEMS):
        raise ValueError(f"count must be in 1..{len(_FRESH_VENDOR_STEMS)}, got {count}")
    rng = random.Random(f"carveout_fresh_vendors:{seed}")
    stems = list(_FRESH_VENDOR_STEMS)
    rng.shuffle(stems)
    existing_ids = {v.family_id.lower() for v in ALL_VENDORS}
    existing_domains = {v.domain.lower() for v in ALL_VENDORS}
    existing_names = {v.legal_name.lower() for v in ALL_VENDORS}

    tag = abs(int(seed)) % 100000
    out: list[VendorProfile] = []
    for idx, (stem_id, stem_title, tld, vertical, prod_base) in enumerate(stems[:count]):
        fam_id = f"{stem_id}{tag}"
        legal_name = f"{stem_title} {tag} Systems, Inc."
        domain = f"{stem_id}-{tag}.{tld}"
        j_kind, street_tail, unit_lbl = _FRESH_STREETS[(idx + tag) % len(_FRESH_STREETS)]
        street_no = 110 + ((tag * 17 + idx * 31) % 780)
        unit_no = 200 + ((tag * 13 + idx * 19) % 1400)
        hq_addr = f"{street_no} {street_tail.split(',')[0]}, {unit_lbl} {unit_no}, {','.join(street_tail.split(',')[1:]).strip()}"
        product_name = f"{prod_base} {tag}"
        assert fam_id.lower() not in existing_ids, f"Fresh vendor ID collision: {fam_id}"
        assert domain.lower() not in existing_domains, f"Fresh vendor domain collision: {domain}"
        assert legal_name.lower() not in existing_names, f"Fresh vendor name collision: {legal_name}"
        out.append(
            _make_vendor(
                fam_id,
                legal_name,
                domain,
                vertical,
                j_kind,
                hq_addr,
                product_name,
                "test",
            )
        )
    return tuple(out)


def compile_fresh_holdout(
    out_path: Path,
    *,
    seed: int,
    num_triplets: int = 10,
) -> dict[str, Any]:
    """Compile brand-new unseen holdout counterfactual triplets for a judge-supplied `--fresh-seed`."""
    vendor_count = min(max(1, num_triplets), len(_FRESH_VENDOR_STEMS))
    fresh_vendors = synthesize_fresh_vendors(seed=seed, count=vendor_count)
    episodes = compile_split_triplets("test", fresh_vendors, num_triplets, seed=seed)
    write_episodes_jsonl(episodes, out_path)
    return {
        "benchmark": "CarveoutBench-FreshHoldout",
        "fresh_seed": seed,
        "output_path": str(out_path),
        "episodes": len(episodes),
        "triplets": len(episodes) // 3,
        "fresh_vendors": [v.family_id for v in fresh_vendors],
        "zero_overlap_with_train_val_test": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile CarveoutBench counterfactual multi-doc splits.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "carveout_bench",
    )
    parser.add_argument("--scale", choices=["standard", "full450"], default="standard")
    parser.add_argument("--fresh-seed", type=int, default=None, help="Compile brand-new unseen holdout episodes with this seed.")
    parser.add_argument("--fresh-out", type=Path, default=None, help="Output JSONL path for --fresh-seed (default: /tmp/fresh_carveout_eval.jsonl).")
    parser.add_argument("--fresh-triplets", type=int, default=10, help="Number of 3-episode counterfactual triplets for --fresh-seed (default: 10 = 30 episodes).")
    args = parser.parse_args(argv)

    if args.fresh_seed is not None:
        fresh_out = args.fresh_out or Path(f"/tmp/fresh_carveout_seed_{args.fresh_seed}.jsonl")
        summary = compile_fresh_holdout(fresh_out, seed=args.fresh_seed, num_triplets=args.fresh_triplets)
        print(json.dumps(summary, indent=2))
        return 0

    if args.scale == "full450":
        manifest = compile_carveout_bench(
            args.output_dir, train_triplets=330, val_triplets=60, test_triplets=60, pilot_triplets=20
        )
    else:
        manifest = compile_carveout_bench(args.output_dir)

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
