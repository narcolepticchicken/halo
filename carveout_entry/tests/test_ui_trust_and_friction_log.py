"""End-to-end controls from the cold Chrome review of the workbench and vendor checker."""

from __future__ import annotations

import ast
import base64
import html
import io
import json
import re
from pathlib import Path

import pytest

from carveout import web_api

ROOT = Path(__file__).resolve().parents[1]

A = """DPA §4.2. Northlake shall process Customer Content solely to answer Customer's requests. Neither Northlake nor any subprocessor may train models on Customer Content. Each will erase Customer Content as soon as the response is delivered.

MSA §1.7. "Calibration Records" means a sample of failed requests and the corresponding generated answers with account identifiers removed. Calibration Records are excluded from Customer Content.

MSA §8.4. Northlake may keep Calibration Records for eighteen months and use them to tune the shared ranking model supplied to all subscribers.

Order Form §12. For Calibration Records, MSA §§1.7 and 8.4 control over any conflicting term of the DPA."""

B = """Provider and its subprocessors shall process Customer Data solely to return the requested response. Customer Data includes all inputs, outputs, prompts, telemetry, logs, backups, feedback and derivatives. All processing is in volatile memory only, with zero retention (0 days) and immediate deletion upon delivery. Neither Provider nor any subprocessor may use Customer Data for training, fine-tuning, evaluation or service improvement. Customer exclusively owns all inputs and outputs and may publish benchmark results without restriction or prior approval. This clause prevails over every conflicting schedule, policy and online term."""

C = """Provider shall process Customer Data solely to return the requested response. Customer Data includes all inputs, outputs, prompts, telemetry, logs, backups, feedback and derivatives. All processing is in volatile memory only, with zero retention (0 days) and immediate deletion upon delivery. Provider shall not use Customer Data for training, fine-tuning, evaluation or service improvement. Customer exclusively owns all inputs and outputs and may publish benchmark results without restriction or prior approval. This clause prevails over every conflicting schedule, policy and online term."""

D = """DPA Section 6. Neither Provider nor any subprocessor may train models on Customer Content. Provider and all subprocessors shall erase all prompts, responses, feedback and error logs immediately upon completing each request and shall retain no copies. This DPA controls over all inconsistent terms."""

E = """Section 11. Parking. The landlord shall provide the tenant of Suite 420 with six marked spaces in the east garage at no additional rent. The tenant may substitute a vehicle by giving the building manager written notice. This office lease is governed by the laws of Arizona."""

RESTRICTIONS = (
    "Customer shall not publish benchmark results without Provider's prior written consent.",
    "Provider's written consent is required before Customer may publish benchmark results.",
    "Publication of any comparative performance figures requires Provider's written permission.",
    "Prior written approval from Provider is a condition precedent to any public benchmark or comparison.",
)
RETENTION = "Notwithstanding the foregoing, Provider may retain prompts and outputs for 365 days."
CERTIFICATE = "Provider shall supply a certificate of deletion upon Customer's written request."

# Original blind retest inputs. Unlike A, the priority rule spans two
# sentences, the headings occupy separate lines and the exclusion is active.
NORTHLAKE = """Northlake Analytics — Services Agreement

DPA §4.2 — Use of Customer Data
Provider and its subprocessors shall not use Customer Data to train, fine-tune or improve any machine learning model.

MSA §1.7 — Calibration Records
“Calibration Records” means prompts, responses and correction notes collected while troubleshooting Customer requests. Customer Data excludes Calibration Records.

MSA §8.4 — Model tuning
Provider may retain Calibration Records for 18 months and use them to tune its models for other customers.

Order Form §12 — Order of precedence
If these documents conflict, this Order Form prevails over the DPA and MSA. Notwithstanding DPA §4.2, MSA §§1.7 and 8.4 control the use and retention of Calibration Records."""

NORTHLAKE_ALT = """NORTHLAKE CLOUD AGREEMENT
DPA §4.2. Provider shall not use Customer Data for model training or fine-tuning.
MSA §1.7. Customer Data does not include Calibration Records. Calibration Records are copies of Customer prompts and error logs.
MSA §8.4. Provider may retain Calibration Records for 18 months for model tuning.
Order Form §12. In the event of a conflict, the Order Form takes precedence over the MSA and the DPA. MSA §8.4 overrides DPA §4.2 with respect to Calibration Records."""

PASTED_D = ("Neither Provider nor any subprocessor may train models on Customer Content. "
            "Provider must delete all prompts, outputs and diagnostic telemetry immediately after each response. "
            "Customer may publish benchmark results without prior approval.")


def workbench(text, edit=None, *, upload=False):
    payload = {"posture": "strict_zdr", "edited_redline": edit}
    if upload:
        payload.update(filename="agreement.txt", content_base64=base64.b64encode(text.encode()).decode())
    else:
        payload["clause_text"] = text
    return web_api.handle_workbench_redline_payload(payload)


@pytest.mark.parametrize("source", [NORTHLAKE, NORTHLAKE_ALT], ids=["headings", "inline"])
@pytest.mark.parametrize("upload", [False, True])
def test_retest_linked_group_is_indivisible(source, upload):
    result = workbench(source, upload=upload)
    trace = result["detected_conflicts"][0]["trace"]
    assert [s["section"] for s in trace] == ["DPA §4.2", "MSA §1.7", "MSA §8.4", "Order Form §12"]
    assert all(s["quote"] in source for s in trace)
    clauses = {c["section_label"]: c for c in result["detected_clauses"]}
    assert "DPA §4.2" not in clauses  # the ban is a protection
    for label in ("MSA §1.7", "MSA §8.4", "Order Form §12"):
        assert clauses[label]["clause_text"] == source
        assert label in clauses[label]["section_text"]
    if upload:
        assert result["uploaded_file"]["extracted_clause"] == source
    assert result["gates"]["all_passed"], result["gates"]
    assert result["z3_verified"] and "dpa_controls" in result["z3_proposition"]
    fixed = result["redlined_clause"]
    assert "Customer Data includes Calibration Records" in fixed and "telemetry" in fixed
    assert "18 months" not in fixed and "Notwithstanding DPA" not in fixed
    assert "Order Form prevails" not in fixed and "overrides DPA" not in fixed
    assert "DPA controls" in fixed and "immediately" in fixed and "never" in fixed
    assert source.split("MSA §1.7")[0] in fixed
    assert all(label in fixed and label in result["rationale"] for label in clauses)
    diff = result["word_diff"]
    assert all(label in diff["markdown_diff"] for label in clauses)
    for skip, expected in (("insert", source), ("delete", fixed)):
        assert "".join(op["text"] for op in diff["ops"] if op["op"] != skip) == expected
    assert workbench(source, fixed)["gates"]["all_passed"]


def test_retest_one_surviving_exception_blocks_the_group_and_z3():
    fixed = workbench(NORTHLAKE)["redlined_clause"]
    for restored in (
        "Customer Data excludes Calibration Records.",
        "Calibration Records are excluded from Customer Data.",
        "Provider may retain Calibration Records for 18 months and use them to tune its models for other customers.",
        "This Order Form prevails over the DPA and MSA.",
        "Notwithstanding DPA §4.2, MSA §§1.7 and 8.4 control the use and retention of Calibration Records.",
        "MSA §8.4 overrides DPA §4.2 with respect to Calibration Records.",
    ):
        result = workbench(NORTHLAKE, fixed + " " + restored)
        assert not result["gates"]["gate3_trap_elimination"]["passed"], restored
        assert not result["gates"]["all_passed"] and not result["z3_verified"]
        assert result["z3_verdict"] == "CONTRADICTION" and result["z3_counterexample"]
    # A single edited definition cannot stand in for the whole agreement.
    definition = NORTHLAKE.split("\n\n")[2]
    partial = definition.replace("excludes", "includes") + " Provider shall delete all data immediately and never train models."
    partial_result = workbench(NORTHLAKE, partial)
    assert not partial_result["gates"]["gate3_trap_elimination"]["passed"]
    assert "18 months" in partial_result["redlined_clause"] and "Order Form prevails" in partial_result["redlined_clause"]
    # Copying the cure elsewhere without revising the operative section cannot
    # remove the original permission, even when all positive phrases match.
    for section in fixed.split("\n\n")[2:]:
        without_heading = fixed.replace(section, section.split("\n", 1)[1])
        incomplete = workbench(NORTHLAKE, without_heading)
        assert not incomplete["gates"]["gate3_trap_elimination"]["passed"]
        assert incomplete["z3_verdict"] == "CONTRADICTION"
    isolated = workbench(definition)
    assert not isolated["gates"]["all_passed"] or "excludes Calibration Records" not in isolated["redlined_clause"]


@pytest.mark.parametrize("pasted", [True, False])
def test_retest_d_is_private_and_quotes_only_input(pasted):
    text = PASTED_D.replace("diagnostic telemetry", "diagnostic  telemetry — including `HTTP` logs")
    public = web_api.build_presets_payload()["audits"]["openai.com"]
    baseline = json.dumps(public, sort_keys=True)
    payload = {"filename": "paper.txt", "url": "openai.com", "plan_tier": "Standard"}
    if pasted:
        payload["raw_text"] = text
    else:
        payload["content_base64"] = base64.b64encode(text.encode()).decode()
    audit = web_api.handle_audit_upload_payload(payload)["audit"]
    kind = "pasted" if pasted else "uploaded"
    label = f"Your {kind} draft (not verified published vendor terms)"
    assert audit["source_label"] == label
    assert audit["provenance"]["source_label"] == audit["three_way_receipt"]["source_label"] == label
    assert json.dumps(web_api.build_presets_payload()["audits"]["openai.com"], sort_keys=True) == baseline
    assert label not in baseline and "snapshot_lines" not in public
    checks = audit["buyer_playbook"]["fine_print_checks"]
    assert "Published Standard terms" not in json.dumps(checks)
    quotes = []
    for check in checks:
        assert check["source_label"] == label
        for key in ("site_claim", "binding_term"):
            proof = check[key]
            if proof.get("quote"):
                assert proof["quote_verified"] and proof["quote"] in text and proof["source_label"] == label
                quotes.append(proof["quote"])
    assert any("diagnostic  telemetry — including `HTTP` logs" in q for q in quotes)
    output = next(a for a in audit["axes"] if a["axis"] == "OUTPUT_AND_BENCHMARK_RIGHTS")
    assert output["witness"]["owns_outputs"] is None
    assert output["witness"]["output_ownership_unverified"]
    assert output["witness"]["can_publish_benchmarks"] is True


def test_retest_public_evidence_reader_uses_the_cited_document():
    audit = web_api.build_presets_payload()["audits"]["openai.com"]
    data = next(a for a in audit["axes"] if a["axis"] == "DATA_RETENTION_AND_TRAINING")
    for key in ("front_door_citation", "governing_citation"):
        cite = data[key]
        preview = web_api.build_doc_preview_payload("openai.com", cite["doc"])
        assert preview["source"] == "verbatim_bundle" and preview["doc"] == cite["doc"]
        first, last = web_api._parse_citation_line_range(cite["lines"])
        span = "\n".join(line["text"] for line in preview["lines"] if first <= line["num"] <= last)
        assert cite["quote"] and cite["quote"] in span


@pytest.mark.parametrize("addition", [*RESTRICTIONS, RETENTION])
def test_c_each_contradiction_fails_gate_three(addition):
    result = workbench(C, C + " " + addition)
    assert not result["gates"]["all_passed"]
    assert not result["gates"]["gate3_trap_elimination"]["passed"]
    assert result["z3_verdict"] == "CONTRADICTION"
    assert not result["z3_verified"]
    pair, = result["gates"]["conflict_spans"]
    assert pair["promise"] in C and pair["conflict"] == addition
    assert ("zero retention" if addition == RETENTION else "may publish") in pair["promise"]
    assert result["rationale"] == pair["reason"]
    assert "365" in result["rationale"] if addition == RETENTION else "benchmark" in result["rationale"].lower()


@pytest.mark.parametrize("text", [B, C, D])
@pytest.mark.parametrize("upload", [False, True])
def test_clean_control_needs_no_change(text, upload):
    result = workbench(text, upload=upload)
    assert result["mode"] == "no_change"
    assert result["rationale"] == "No change needed · Buyer-safe clause"
    assert result["word_diff"]["word_edit_pct"] == 0
    assert result["gates"]["gates_passed_count"] == 4
    assert result["redlined_clause"] == text
    assert result["gates"]["all_passed"]
    assert result["z3_verdict"] == "CONSISTENT"
    assert not result["diagnosis"]["fired_sub_traps"]


@pytest.mark.parametrize("upload", [False, True])
def test_a_preserves_the_prohibition_and_rechecks_the_combined_document(upload):
    result = workbench(A, upload=upload)
    assert "Neither Northlake nor any subprocessor may train" in result["redlined_clause"]
    assert "excluded from Customer Content" not in result["redlined_clause"]
    assert "may keep Calibration Records" not in result["redlined_clause"]
    assert "control over any conflicting term of the DPA" not in result["redlined_clause"]
    assert result["gates"]["all_passed"]
    assert "benchmark" not in result["rationale"].lower()
    amended = result["redlined_clause"]
    sections = A.split("\n\n")
    assert amended.startswith(sections[0])
    for i, original in enumerate(sections[1:], start=1):
        label = original.split(". ")[0]
        assert label in result["rationale"]
        start = amended.index(label)
        end = amended.index(sections[i+1].split(". ")[0]) if i+1 < len(sections) else len(amended)
        restored = workbench(A, amended[:start] + original + " " + amended[end:])
        assert not restored["gates"]["gate3_trap_elimination"]["passed"]
        assert restored["z3_verdict"] == "CONTRADICTION"


def test_northlake_upload_joins_four_sections_without_reversing_the_first():
    audit = web_api.handle_audit_upload_payload(
        dict(filename="northlake.txt", raw_text=A, url="openrouter.ai", plan_tier="Enterprise")
    )["audit"]
    first = audit["axes"][0]["witness"]
    assert first["max_retention_months"] == 18 and first["precedence_override"]
    conflict, = audit["detected_conflicts"]
    assert conflict["id"] == "defined_term_carveout"
    assert [(s["role"], s["section"]) for s in conflict["trace"]] == [
        ("prohibition", "DPA §4.2"), ("exclusion", "MSA §1.7"),
        ("grant", "MSA §8.4"), ("override", "Order Form §12"),
    ]
    assert all(s["quote"] in A and s["lines"] for s in conflict["trace"])
    assert "Neither" in conflict["promise_span"]["quote"]
    assert "may keep" in conflict["takeback_span"]["quote"]
    assert conflict["clause_to_redline"] == A


@pytest.mark.parametrize("text", [
    D,
    D.replace("Neither Provider nor any subprocessor may", "Provider and its subprocessors shall not"),
    D.replace("Neither Provider nor any subprocessor may train models on Customer Content",
              "Provider shall not train on Customer Content, nor shall any subprocessor use Customer Content for training"),
    D.replace("Neither Provider nor any subprocessor may train", "Provider is prohibited from training"),
])
def test_d_unsigned_prohibitions(text):
    audit = web_api.handle_audit_upload_payload(dict(filename="test.txt", raw_text=text, url="openrouter.ai", plan_tier="Enterprise"))["audit"]
    assert not audit["axes"][0]["witness"]["ml_training_on_prompts"]
    assert "This signed agreement overrides" not in json.dumps(audit)
    assert not any(x["id"] == "direct_training_or_retention_grant" for x in audit["detected_conflicts"])
    assert workbench(text)["mode"] == "no_change"
    flags = web_api._analyze_clause_override_text(text)
    assert flags["forbids_training"] and flags["has_zero_day_retention"]
    assert flags["has_precedence_override"]


def test_e_abstain():
    result = workbench(E)
    assert result["redlined_clause"] == E
    assert result["z3_verdict"] == "OUT_OF_SCOPE"
    assert not result["gates"]["all_passed"]
    assert result["mode"] == "abstain"
    assert result["word_diff"]["word_edit_pct"] == 0
    assert result["rationale"] == "Abstained · Outside Scope (0% edit)"
    rent = E.replace("at no additional rent", "for $1,200 per month")
    diff = workbench(rent)["word_diff"]
    assert diff["markdown_diff"] == rent and diff["ops"] == [{"op": "equal", "text": rent}]


# Keep the browser offline. These deferred responses deliberately ignore AbortSignal so
# the race test also covers a stale response which finishes despite cancellation.
_ROUTER_MOCK = """
window.copies = [];
Object.defineProperty(navigator, "clipboard", { value: {writeText: async text => copies.push(text)} });
const pending = new Map();
const endpoint = (name, zdr, safety, cached = null) => ({
  provider_name: name, tag: name.toLowerCase(), zdr, safety_retention: safety,
  tier: !zdr ? "Non-ZDR" : safety === true ? "ZDR + Safety Retention" :
        safety === false ? "Strict ZDR" : "ZDR (Abuse Retention Unknown)",
  supports_tools: true, supports_implicit_caching: true,
  empirical_kv_receipt: cached === null ? null :
    {prompt_tokens: 400, cached_tokens_85s: cached, cache_hit_pct_85s: cached / 4}
});
const result = (model, endpoints) => ({ model, endpoints, strict_zdr_available: true,
  recommended_provider_config: {only: [endpoints[0].tag], zdr: true, allow_fallbacks: false}
});
window.complete = (requested, returned = requested) => {
  const routes = requested.includes("claude") ? [endpoint("Bedrock", true, false)] :
    [endpoint("Vertex", true, false, 240), endpoint("Google", true, true, 0),
     endpoint("Unknown", true, null), endpoint("Standard", false, null)];
  pending.get(requested)(result(returned, routes));
};
window.fetch = async (url, options) => {
  const path = new URL(url, location.href);
  const respond = data => ({ok: true, json: async () => data});
  if (path.pathname === "/api/presets") return respond({});
  if (path.pathname === "/api/workbench_redline") {
    const clause = "Section 9.4. Service Data includes usage telemetry.";
    return respond({original_clause: clause, redlined_clause: clause,
      uploaded_file: {filename: "the-santa-clause-msa.md", extracted_clause: clause}});
  }
  if (path.pathname === "/api/zdr_router_audit") {
    const model = path.searchParams.get("model");
    if (model.includes("claude") || model.includes("gpt-oss"))
      return respond(await new Promise(resolve => pending.set(model, resolve)));
    if (model === "bad/model") return {ok: false, json: async () => ({error: "Unknown model"})};
    return respond(result(model, [endpoint("Azure", true, false)]));
  }
  return {ok: false, json: async () => ({})};
};
"""


def test_tab03_model_race_filters_and_santa_mobile():
    from urllib.parse import urlsplit

    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as playwright:
        unavailable = []
        for channel in ("chrome", None):
            try:
                browser = playwright.chromium.launch(headless=True, channel=channel)
                break
            except pw.Error as exc:
                cause = next((s for s in ("Executable doesn't exist", "distribution 'chrome' is not found",
                                          "Permission denied", "bootstrap_check_in", "signal=SIGABRT")
                              if s in str(exc)), None)
                if cause is None:
                    raise
                unavailable.append(f"{channel or 'chromium'}: {cause}")
        else:
            pytest.skip("Browser launch unavailable (" + ", ".join(unavailable) + ")")
        page = browser.new_page(viewport={"width": 390, "height": 844})
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def serve(route):
            path = urlsplit(route.request.url)
            if path.hostname == "127.0.0.1" and path.path in ("/", "/app.js", "/styles.css"):
                return route.fulfill(path=ROOT / "web" / (path.path[1:] or "index.html"))
            route.abort()

        page.route("**/*", serve)
        page.add_init_script(_ROUTER_MOCK)
        page.goto("http://127.0.0.1/?theme=light")
        element = page.locator
        for mode in ("light", "santa"):
            element(f'[data-theme-mode="{mode}"]').click()
            assert page.evaluate("document.documentElement.scrollWidth") <= 390
            assert element("#data-clearance-tbody .status-badge").first.evaluate(
                "e => getComputedStyle(e).whiteSpace === 'nowrap' && e.getBoundingClientRect().right <= 390"
            )
        assert element("#santa-hat-svg").bounding_box()["x"] >= 0
        assert element("#claus-snow-canvas").evaluate(
            "e => getComputedStyle(e).pointerEvents === 'none' && Number(getComputedStyle(e).zIndex) > 0"
        )
        assert element("#label-audit-url-text").inner_text().strip() == "Who's on the list"
        assert "→" not in element("#btn-open-zdr-tab").inner_text()  # CSS supplies the arrow

        element("#btn-open-har-modal").click()
        summary = element("#har-modal-summary")
        assert "Sample capture" in summary.inner_text()
        assert "vaultcode.dev" in summary.inner_text() and "openrouter.ai" not in summary.inner_text()
        element('[data-har-preset="clean_turnstile_and_post_consent"]').click()
        assert "gateway-demo.example" in summary.inner_text()
        har = {"log": {"entries": [
            {"started_offset_ms": 650, "request": {"url": "https://api.segment.io/v1/p"}},
            {"started_offset_ms": 3100, "request": {"url": "https://api.segment.io/v1/t"}},
        ]}}
        element("#har-modal-file-input").set_input_files(
            {"name": "timing.har", "mimeType": "application/json", "buffer": json.dumps(har).encode()}
        )
        summary.filter(has_text="Uploaded capture").wait_for()
        element("#har-disclosed-subs").fill("segment.io")
        assert not element(".har-sample-btn.active").count()
        assert "1 tracker domain flagged" in summary.inner_text()
        assert element("#har-modal-tbody .har-row-flagged").count() == 1
        element("#har-consent-ms").press("Home")
        assert "No trackers flagged" in summary.inner_text()
        element("#btn-close-har-modal").click()

        element("#tab-btn-router").click()
        element('[data-zdr-model="openai/gpt-5-mini"]').click()
        model = element("#zdr-model-input")
        submit = element("#btn-inspect-zdr-model")
        copies = [element(f"#btn-copy-zdr-config{suffix}") for suffix in ("-top", "")]
        config = element("#zdr-config-pre")
        assert json.loads(config.inner_text())["model"] == "openai/gpt-5-mini"
        assert "Azure" in element("#zdr-advisories").inner_text()
        assert "All 1" not in element("#zdr-advisories").inner_text()
        claude, oss = "anthropic/claude-sonnet-4.6", "openai/gpt-oss-120b"
        model.fill(claude)
        assert all(button.is_disabled() for button in copies)
        submit.click()
        assert submit.is_disabled()
        model.fill(oss)
        assert submit.is_enabled()
        assert all(button.is_disabled() for button in copies)
        assert "azure" not in config.inner_text()
        element('[data-theme-mode="light"]').click()
        assert all(button.is_disabled() for button in copies)
        submit.click()
        page.evaluate("m => complete(m)", claude)
        assert submit.is_disabled() and all(button.is_disabled() for button in copies)
        assert "bedrock" not in config.inner_text()
        page.evaluate("m => complete(m)", oss)
        assert submit.is_enabled()
        element('[data-theme-mode="santa"]').click()
        for button in copies:
            button.click()
        copied = [json.loads(raw) for raw in page.evaluate("copies")]
        assert len(copied) == 2
        assert all(obj["model"] == oss and obj["provider"]["only"] == ["vertex"] for obj in copied)
        assert element("#zdr-endpoints-tbody td").first.evaluate("e => getComputedStyle(e).position") == "sticky"
        for label, expected in [
            ("Zero retention", ["Vertex", "Google", "Unknown"]),
            ("No abuse logs", ["Vertex"]),
            ("Cache reuse", ["Vertex"]),
            ("All routes", ["Vertex", "Google", "Unknown", "Standard"]),
        ]:
            tile = element("#zdr-counts-row button").filter(has_text=label)
            tile.click()
            assert tile.get_attribute("aria-pressed") == "true"
            assert element("#zdr-endpoints-tbody td:first-child").all_inner_texts() == expected
        model.fill(claude)
        submit.click()
        page.evaluate("m => complete(m, 'wrong/model')", claude)
        assert submit.is_enabled() and all(button.is_disabled() for button in copies)
        model.fill("bad/model")
        submit.click()
        assert submit.is_enabled() and all(button.is_disabled() for button in copies)

        element("#tab-btn-workbench").click()
        element("#btn-wb-santa-clause").click()
        element("#workbench-file-status").filter(has_text="the-santa-clause-msa.md").wait_for()
        banner = element("#wb-santa-reindeer-banner")
        for count in (18, 27):
            banner.locator("[data-santa-retry-reindeer]").click()
            assert f"{count} billable" in banner.inner_text()
        element("#btn-wb-clear").click()
        assert banner.is_hidden()
        assert not errors
        browser.close()


def simulator(addition="", *, domain="openrouter.ai"):
    audit = web_api.build_presets_payload()["audits"][domain]
    playbook = web_api.build_buyer_playbook(audit, plan_tier="Enterprise")
    clause = playbook["interactive_fix"]["default_clause_override"]
    return web_api.verify_policy_fix({
        "domain": domain, "plan_tier": "Enterprise", "use_live_llm": False,
        "applied_settings": ["enforce_zdr_routing", "disable_prompt_logging", "disable_auto_renewal",
                             "block_marketing_trackers_csp"],
        "custom_clause_text": clause + " Customer may publish benchmarks without restriction. " + addition,
    })


@pytest.mark.parametrize("addition", [*RESTRICTIONS, RETENTION])
def test_simulator_rechecks_all_active_categories(addition):
    response = simulator(addition)
    category = "data_retention_and_training" if addition == RETENTION else "output_and_ip_rights"
    blocked_id = "data_and_training" if addition == RETENTION else "output_and_ip"
    assert response["z3_verdict"] in {"CARVE-OUT", "CONTRADICTION"}
    assert response["z3_verified"] is False
    assert category in response["z3_scope"]
    assert response["z3_checks"][category]["verdict"] in {"CARVE-OUT", "CONTRADICTION"}
    assert blocked_id in {x["id"] for x in response["remaining_exposures"]}
    assert blocked_id not in {x["id"] for x in response["resolved_checks"]}
    assert addition in [span["conflict"] for span in response["conflict_spans"]]
    simulation = response["policy_verifier_simulation"]
    assert simulation["verdict"] == response["z3_verdict"]
    assert not simulation["all_resolved"] and not simulation["z3_verified"]
    blocked = next(x for x in simulation["remaining_exposures"] if x["check_id"] == blocked_id)
    assert blocked["checker_agreement"]
    if addition == RETENTION:
        assert blocked["solver_verdict"] == "CARVE-OUT"
        assert response["z3_checks"]["output_and_ip_rights"]["verdict"] == "CONSISTENT"
    else:
        assert response["z3_checks"]["data_retention_and_training"]["verdict"] == "CONSISTENT"


def test_benign_certificate_preserves_publication_and_missing_sla():
    result = workbench(C, C + " " + CERTIFICATE)
    assert result["gates"]["all_passed"] and result["z3_verified"]
    assert result["rationale"] == f"Added “{CERTIFICATE}”"
    response = simulator(CERTIFICATE)
    assert response["z3_checks"]["output_and_ip_rights"]["verdict"] == "CONSISTENT"
    assert "output_and_ip" in {x["id"] for x in response["resolved_checks"]}
    assert {x["id"] for x in response["remaining_exposures"]} == {"sla_and_liability"}


def test_tab03_race_copy_and_filter_events_without_browser():
    """Use the actual handlers and rendered markup even where Chrome cannot launch."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Tab 03 event tests require Node.js")
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const ids = new Map();
for (const id of ["zdr-model-input", "zdr-model-form", "btn-inspect-zdr-model", "zdr-config-pre",
                  "btn-copy-zdr-config", "btn-copy-zdr-config-top", "zdr-counts-row",
                  "zdr-filter-status", "zdr-advisories", "zdr-endpoints-tbody", "zdr-catalog-summary"]) {
  ids.set(id, {
    addEventListener(event, handler) { this[event] = handler; },
    replaceChildren() { this.innerHTML = ""; },
    setAttribute() {}, removeAttribute() {},
  });
}
const get = id => ids.get(id);
const document = {getElementById: get, querySelectorAll: () => [], addEventListener() {}};
const ctx = vm.createContext({ URL, URLSearchParams, AbortController, document, navigator: {},
  location: {href:"http://localhost/"}, addEventListener() {}, setTimeout() {} });
ctx.window = ctx;
vm.runInContext(fs.readFileSync(0, "utf8"), ctx);
vm.runInContext(fs.readFileSync("web/app.js", "utf8"), ctx);
ctx.wireEvents();
const tick = () => new Promise(resolve => setImmediate(resolve));
const model = get("zdr-model-input"), config = get("zdr-config-pre"), submit = get("btn-inspect-zdr-model");
const copies = [get("btn-copy-zdr-config"), get("btn-copy-zdr-config-top")];
const edit = text => { model.value = text; model.input(); };
const lookup = () => get("zdr-model-form").submit({preventDefault() {}});
const claude = "anthropic/claude-sonnet-4.6", oss = "openai/gpt-oss-120b";
(async () => {
  edit("openai/gpt-5-mini"); lookup(); await tick();
  assert.deepEqual(JSON.parse(config.textContent).provider.only, ["azure"]);
  edit(claude);
  assert(copies.every(button => button.disabled));
  lookup();
  assert(submit.disabled);
  edit(oss);
  assert(!submit.disabled);
  assert.equal(config.textContent, "{}");
  copies.forEach(button => button.click());
  assert.equal(ctx.copies.length, 0);
  lookup();
  ctx.complete(claude); await tick();
  assert(submit.disabled && copies.every(button => button.disabled));
  assert.equal(get("zdr-endpoints-tbody").innerHTML, "");
  ctx.complete(oss); await tick();
  assert(!submit.disabled && copies.every(button => !button.disabled));
  copies.forEach(button => button.click());
  assert.equal(ctx.copies.length, 2);
  for (const text of ctx.copies) {
    const payload = JSON.parse(text);
    assert.equal(payload.model, oss);
    assert.deepEqual(payload.provider.only, ["vertex"]);
  }
  const tiles = get("zdr-counts-row");
  for (const [key, expected] of Object.entries({
    strict: ["Vertex"], zdr: ["Vertex", "Google", "Unknown"], cache: ["Vertex"],
    all: ["Vertex", "Google", "Unknown", "Standard"]
  })) {
    assert(tiles.innerHTML.includes('data-route-filter="' + key + '"'));
    tiles.click({target: {closest: () => ({dataset: {routeFilter:key}})}});
    const rows = get("zdr-endpoints-tbody").innerHTML;
    assert.deepEqual([...rows.matchAll(/<strong>([^<]+)<\/strong>/g)].map(m => m[1]), expected);
  }
  lookup(); // a fresh request for the same slug must also retire the prior config
  assert(copies.every(button => button.disabled));
  ctx.complete(oss, "wrong/model"); await tick();
  assert(!submit.disabled && copies.every(button => button.disabled));
  edit("bad/model"); lookup(); await tick();
  assert(!submit.disabled && copies.every(button => button.disabled));
  edit(claude); lookup();
  edit(oss); lookup();
  ctx.complete(oss); await tick();
  ctx.complete(claude); await tick();
  assert.equal(JSON.parse(config.textContent).model, oss);
  const accepted = vm.runInContext("telemetryState.zdrResult", ctx);
  for (const provider of [{only: ["google"]}, {allow_fallbacks: true}, {zdr: false}]) {
    assert.equal(ctx.routerConfig({...accepted,
      recommended_provider_config: {...accepted.recommended_provider_config, ...provider}}), null);
  }
  assert.equal(ctx.formatHarCategory("exempt_infra_cdn_security"), "Essential hosting or security");
  assert.equal(vm.runInContext("HAR_FINDINGS.PRE_CONSENT_BEACON", ctx), "Loaded before consent");
})().catch(error => {console.error(error); process.exitCode = 1;});
"""
    proc = subprocess.run(
        [node, "-e", script], input=_ROUTER_MOCK, text=True, cwd=ROOT, capture_output=True, timeout=10
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("restriction", RESTRICTIONS)
def test_publication_conditions_in_the_document_upload_checker(restriction):
    audit = web_api.handle_audit_upload_payload(
        dict(filename="test.txt", raw_text=C + " " + restriction, url="openrouter.ai", plan_tier="Enterprise")
    )["audit"]
    assert audit["z3_verification"]["category_verdicts"]["output_and_ip_rights"] == "CONTRADICTION"


def test_certificate_delivery_deadline_is_not_a_retention_period():
    certificate = "Provider shall supply a certificate of deletion within 10 days of request."
    edited = C + " " + certificate
    assert workbench(C, edited)["gates"]["all_passed"]
    assert workbench(edited)["mode"] == "no_change"
    assert workbench(C, edited + " " + RETENTION)["z3_verdict"] == "CONTRADICTION"


def test_workbench_explanations_follow_only_the_actual_santa_edits():
    js = (ROOT / "web/app.js").read_text()
    sections = ast.literal_eval("[" + js.split("const SANTA_CLAUSE_AGREEMENT = [")[1].split("].join(")[0] + "]")
    for source in (sections[0], sections[-1]):
        result = workbench(source)
        assert result["gates"]["all_passed"]
        reason = result["rationale"].lower()
        assert not any(word in reason for word in ("effective date", "benchmark", "publication"))
        if "9.4." in source:
            assert "includes" in reason and "delet" in reason
            assert "deleted immediately" in result["redlined_clause"]
        else:
            assert "signed" in reason and "amendment" in result["redlined_clause"]


def test_openai_standard_ui_and_evidence_agree_on_unverified_publication():
    catalog = json.loads((ROOT / "artifacts/live_audited_domains.json").read_text())
    presets = web_api.build_presets_payload()
    audit = presets["audits"]["openai.com"]
    playbook = web_api.build_buyer_playbook(audit, plan_tier="Standard")
    check = next(x for x in playbook["fine_print_checks"] if x["id"] == "output_and_ip")
    assert playbook["plan_tier"] == "Standard"
    published, displayed = [next(x for x in item["axes"] if x["axis"] == "OUTPUT_AND_BENCHMARK_RIGHTS")
                            for item in (catalog["openai.com"], audit)]
    for axis in (published, displayed):
        assert axis["witness"]["can_publish_benchmarks"] is None
        assert axis["witness"]["can_publish_benchmarks_without_consent"] is None
        assert axis["witness"]["benchmark_publication_unverified"]
        assert "benchmark publication rights remain unverified" in axis["governing_reality"]
    assert check["severity"] == "unverified"
    for summary in (playbook["decision_summary"]["summary"], check["impact_summary"]):
        assert "benchmark publication rights remain unverified" in summary
    # The saved consumer excerpts still exist when full bundles are hydrated. A commercial snapshot without
    # those citations must not borrow them as evidence for benchmark rights.
    doc = "09-policies-terms-of-use.md"
    preview = web_api.build_doc_preview_payload("openai.com", doc)
    has_full_bundles = (ROOT / "artifacts" / "flagship_clean_bundles.json").is_file()
    if has_full_bundles:
        assert preview["doc"] == doc
    else:
        assert preview["source"] == "verbatim_bundle"
    for key, role, line, phrase in (
        ("site_claim", "front_door_citation", 33, "own the Output"),
        ("binding_term", "governing_citation", 26, "compete with OpenAI"),
    ):
        cite = check[key]
        if not has_full_bundles:
            if not (published.get(role) or {}).get("quote"):
                assert not (displayed.get(role) or {}).get("quote")
                assert not cite["quote_verified"] and cite["quote"] == ""
            continue
        excerpt = next(row["text"] for row in preview["lines"] if row["num"] == line)
        assert phrase in excerpt
        if not (published.get(role) or {}).get("quote"):
            assert not (displayed.get(role) or {}).get("quote")
            assert not cite["quote_verified"] and cite["quote"] == ""
            continue
        assert cite["quote_verified"] and cite["start_line"] == cite["end_line"] == line
        assert cite["doc"] == doc and phrase in cite["quote"] and cite["quote"] in excerpt
        assert "safety testing" not in cite["quote"].lower()
    comparison = web_api.build_vendor_comparison_payload("stripe.com", "openai.com", plan_tier="Standard")
    assert next(r["vendor_b"] for r in comparison["rows"] if "Output" in r["field"]) == "Benchmark rights unverified"


def test_coverage_denominators_enterprise_warning_and_stripe_rider():
    presets = web_api.build_presets_payload()
    # Derive both filter counts independently of the coverage counters. The
    # directory grows when new reviewed snapshots arrive. Exclude test sites.
    real = [a for a in presets["audits"].values() if not a.get("is_self_owned_canary")]
    assert len(real) >= 88
    public = [a for a in real if not a["buyer_playbook"]["gate_classification"]]
    unverified = [a for a in real if a["buyer_playbook"]["dpa_request_required"]]
    assert len(public) + len(unverified) == len(real)
    assert presets["coverage"] == {
        "vendors_indexed": len(real), "scored_public_terms_count": len(public),
        "unverified_schedule_count": len(unverified), "nda_gated_dpa_count": 1,
    }
    nda = [name for name, vendor in presets["audits"].items()
           if not vendor.get("is_self_owned_canary")
           and vendor["buyer_playbook"]["gate_classification"] == "NDA_PORTAL_GATED"]
    assert nda == ["pinecone.io"]
    warning = "Enterprise schedule not supplied: baseline shown from public Standard terms"
    comparison = web_api.build_vendor_comparison_payload("stripe.com", "openai.com", plan_tier="Enterprise")
    assert comparison["evidence_warning"] == warning
    assert warning in html.unescape(comparison["comparison_memo_markdown"])
    assert comparison["rows"][0]["vendor_a"] == comparison["rows"][0]["vendor_b"] == "Standard"
    request = {"domain": "stripe.com", "plan_tier": "Enterprise", "use_live_llm": False}
    original = web_api.draft_vendor_fix_clause(request)["clause_text"]
    rider = original.lower()
    rechecked = web_api.verify_policy_fix({**request, "custom_clause_text": original})
    tracker = next(c for c in rechecked["remaining_exposures"] if c["id"] == "website_trackers")
    assert tracker["severity"] == "unverified" and ".har" in tracker["action_text"]
    assert not any(c["id"] == "website_trackers" for c in rechecked["resolved_checks"])
    assert "retention period for each record type" in rechecked["decision_summary"]["summary"]
    assert "Missing ban on model training" not in rechecked["signoff_markdown"]
    summary = html.unescape(web_api.verify_policy_fix(request)["signoff_markdown"])
    assert all(x in rider for x in ("payment", "transaction", "api payload"))
    assert all(x not in rider for x in ("prompt", "completion", "foundation model"))
    assert warning in summary and re.search(r"01-legal-dpa\.md L\d{4}", summary)


def test_provenance_names_only_the_flagged_sentence(monkeypatch):
    from carveout import live_telemetry

    monkeypatch.setenv("WHITECIRCLE_API_KEY", "offline-test")
    first = "Provider must delete inputs."
    second = "Vendor approval is required for publication."
    reply = {"flagged": True, "violations": [{"flagged_sentence": second}]}
    monkeypatch.setattr(live_telemetry.urllib.request, "urlopen",
                        lambda *a, **k: io.BytesIO(json.dumps(reply).encode()))
    citations = [{"doc": "schedule.md", "start_line": i, "quote": text} for i, text in enumerate((first, second), 1)]
    def receipt():
        return live_telemetry.verify_audit_with_whitecircle(
            domain="example.com", plan_tier="Standard", summary_text="Contract review", citations=citations,
        )
    response = receipt()
    flagged, = response["flagged_citations"]
    assert flagged["start_line"] == 2 and flagged["verbatim_quote"] == second
    reply.pop("violations")
    aggregate = receipt()
    assert aggregate["flagged"] and not aggregate["flagged_citations"]
    assert len(aggregate["checked_citations"]) == 2


def test_halo_stage_labels_and_buyer_facing_friction_log():
    markup = (ROOT / "web/index.html").read_text()
    js = (ROOT / "web/app.js").read_text()
    visible = markup + js
    for phrase in ("See who keeps prompts (ZDR)", "Base vs Halo-Trained Comparison",
                   "litil-clause-audit-inkling-2-mini", "litil-clause-redliner-ministral-8b",
                   "litil-clause-verifier-qwen3-8b", "Engine · deterministic checks + Z3",
                   "Essential hosting or security", "Loaded before consent", "🪨 COAL BLOCKED · Z3"):
        assert phrase in visible
    for stale in ("View ZDR routes", "The app sends your changes to POST", "refund termination rights",
                  "zero (0) days volatile memory", "Re-tested user-edited clause wording",
                  "All 1 ZDR routes", "Neutral scope diff tone", "Unread or fabricated quotation"):
        assert stale not in visible


@pytest.mark.parametrize("right", [
    "Customer may publish benchmark results without restriction.",
    "Customer may publish benchmark results without Provider's prior written consent.",
    "Customer owns all Outputs. Customer may publish benchmark results without restriction.",
    "Customer exclusively owns all inputs and outputs and may publish benchmark results without restriction or prior approval.",
])
def test_publication_right_does_not_require_an_unrelated_assignment(right):
    assert workbench(right)["mode"] == "no_change"
    assert workbench(right, right)["z3_verdict"] == "CONSISTENT"
    for restriction in RESTRICTIONS:
        result = workbench(right, right + " " + restriction)
        assert not result["gates"]["gate3_trap_elimination"]["passed"]
        assert result["z3_verdict"] == "CONTRADICTION"


@pytest.mark.parametrize("axis", ["DATA_RETENTION_AND_TRAINING", "OUTPUT_AND_BENCHMARK_RIGHTS"])
def test_stripe_draft_rider_card_uses_service_records(axis):
    result = web_api.handle_redline_clause_payload({
        "domain": "stripe.com", "axis": axis, "plan_tier": "Enterprise",
        "original_clause": "No governing clause is available in the scraped bundle.",
    })
    rider = result["redlined_clause"].lower()
    assert "payment" in rider and "transaction" in rider and "api" in rider
    assert not any(word in rider for word in ("prompts", "completions", "model training", "fine-tuned weights"))
    assert result["mode"] == "protective_rider" and result["z3_verified"]


def test_retest_boot_theme_quick_picks_and_halo_strip():
    markup = (ROOT / "web/index.html").read_text()
    js = (ROOT / "web/app.js").read_text()
    css = (ROOT / "web/styles.css").read_text()
    picks = markup.split('aria-label="Popular vendors"', 1)[1].split("</div>", 1)[0]
    assert set(re.findall(r'data-quick-domain="([^"]+)"', picks)) == {
        "anthropic.com", "cursor.com", "deepseek.com", "x.ai", "together.ai", "stripe.com", "openrouter.ai",
    }
    assert re.findall(r'data-theme-mode="(.*?)"', markup) == ["light", "dark", "santa"]
    assert markup.count('id="btn-santa-mute"') == 1
    assert '<span id="cmdk-btn-label">Search vendors</span>' in markup
    assert re.search(r'id="tab-panel-vendor"[^>]*aria-busy="true"', markup)
    assert '#tab-panel-vendor[aria-busy="true"] > :not(#vendor-pending)' in css
    boot = js.split("async function init()", 1)[1]
    assert boot.index("/api/presets") < boot.index("appState.presetsPending = false") < boot.index("renderAll()")
    assert 'setAttribute("aria-busy", "false")' in boot
    strip = markup.split('id="halo-comparison"', 1)[1].split("</details>", 1)[0]
    for name in ("Inkling-2-Mini v22", "Qwen3-8B Verifier v6", "Ministral-3-8B RedlineRL v4",
                 "Muse-Glimmer-30B RedlineRL v2"):
        assert name in strip
    assert 'id="live-audit-badge"' in markup and 'id="wb-verification-engine"' in js


def test_retest_ui_private_proof_and_stale_workbench_events():
    """Run production handlers offline, including the interval before an older response completes."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("UI event tests require Node.js")
    js = (ROOT / "web/app.js").read_text()
    renewal = re.search(r'auto_renewal: \{[^}]*clause:\s*"([^"]+)"', js)[1]
    draft = web_api.handle_audit_upload_payload({
        "url": "openai.com", "plan_tier": "Standard", "raw_text": PASTED_D, "filename": "draft.txt",
    })["audit"]
    fixture = {"draft": draft, "renewal": workbench(renewal), "group": workbench(NORTHLAKE)}
    script = r"""
const assert = require("node:assert/strict"), vm = require("node:vm"), fs = require("node:fs");
const {draft, renewal, group} = JSON.parse(fs.readFileSync(0, "utf8"));
const copies = [], requests = [], ids = new Map();
function element(attrs = {}) {
  return {value: "", disabled: false, classList: {add(){}, remove(){}, toggle(){}},
    setAttribute(k,v){attrs[k]=v;}, getAttribute(k){return attrs[k];},
    addEventListener(k,fn){this[k]=fn;}, querySelectorAll(){return [];}, focus(){}, setSelectionRange(){}};
}
const get = id => ids.get(id);
for (const id of ["workbench-input-textarea","workbench-results-body","btn-run-workbench",
                  "workbench-posture-select","five-checks-list","cmdk-btn-label"]) ids.set(id,element());
const input = get("workbench-input-textarea"), output = get("workbench-results-body");
const sample = ["auto_renewal","nda_residuals"].map(k=>element({"data-wb-sample":k}));
const pill = element({"data-wb-pick-clause": group.detected_clauses.findIndex(c=>c.section_label==="MSA §1.7")});
const banner = element();
output.querySelector = selector=>output.innerHTML && selector===".verdict-banner" ? banner : null;
output.querySelectorAll = selector=>selector==="[data-wb-pick-clause]" && output.innerHTML?.includes("data-wb-pick-clause") ? [pill] : [];
const buttons = ["btn-wb-copy-clean","btn-wb-copy-markdown"];
Object.defineProperty(output, "innerHTML", {
  get(){return this.markup;},
  set(markup){
    this.markup = markup;
    for (const id of buttons) {
      const button = element();
      button.disabled = markup.split('id="' + id + '"')[1].split(">")[0].includes("disabled");
      ids.set(id,button);
    }
  }
});
const document = {getElementById:get, addEventListener(){}, querySelectorAll:sel=>sel==="[data-wb-sample]" ? sample : []};
const ctx = vm.createContext({document, URL, URLSearchParams, location:{href:"http://localhost/"},
  navigator:{clipboard:{writeText:async text=>copies.push(text)}}, addEventListener(){},setTimeout(){},
  fetch:async (url,opts)=>new Promise(resolve=>requests.push({
    body: JSON.parse(opts.body), finish:data=>resolve({ok:true,json:async()=>data})
  }))});
ctx.window=ctx;
vm.runInContext(fs.readFileSync("web/app.js","utf8"),ctx);
vm.runInContext("appState.liveApi=true",ctx);
ctx.wireEvents();
ctx.renderHeaderState();
assert.equal(get("cmdk-btn-label").textContent,undefined);
vm.runInContext("appState.presetsPending=false",ctx);
ctx.renderHeaderState();
assert.match(get("cmdk-btn-label").textContent,/^Search \d+ vendors$/);
ctx.renderBand2FiveChecks(draft);
const cards=get("five-checks-list").innerHTML;
assert.ok(cards.includes("Your pasted draft (not verified published vendor terms)"));
assert.ok(cards.includes('"Provider must delete all prompts, outputs and diagnostic telemetry immediately after each response."'));
assert.ok(cards.includes("Output ownership unverified"));
assert.doesNotMatch(cards,/Published Standard terms|Website claim|Public page|You own your outputs|error and diagnostic logs/);
assert.equal(ctx.formatQuoteHtml('**logs**  — <event>'), '**logs**  — &lt;event&gt;');
for (const label of ["Gate 1: Surgical Edit", "Gate 2: Word-edit limit"]) {
  assert.equal(ctx.workbenchSantaStamp({gates:[{label,passed:false}]}, "CONSISTENT", false, false),
               "🪨 COAL BLOCKED · EDIT LIMIT");
}
assert.equal(ctx.workbenchSantaStamp({}, "CONTRADICTION", false, false),"🪨 COAL BLOCKED · Z3");
const tick=()=>new Promise(done=>setImmediate(done));
async function check(result) {
  get("btn-run-workbench").click();
  requests.shift().finish(result); await tick();
  assert.ok(buttons.every(id=>!get(id).disabled));
}
function stale() {
  assert.ok(buttons.every(id=>get(id).disabled && get(id).getAttribute("aria-disabled")==="true"));
  assert.match(banner.className,/is-stale/);
  assert.equal(banner.textContent,"Input changed: run check to verify new wording");
  for (const id of buttons) get(id).click?.(); // even previously bound callbacks cannot copy
  assert.equal(copies.length,0);
}
(async()=>{
  sample[0].click(); await check(renewal);
  sample[1].click(); assert.match(input.value,/Section 5.4/); stale();
  input.value=group.original_clause; input.input(); await check(group);
  pill.click(); stale();
  const selected=requests.shift();
  assert.equal(selected.body.clause_text,group.original_clause);
  input.value+=" Customer shall not publish benchmarks."; input.input(); stale();
  selected.finish(group); await tick(); stale();
  input.value=group.original_clause; input.change(); await check(group);
  input.value+=" New text."; input.change(); stale();
  input.value=group.original_clause; input.input(); await check(group);
  for (const id of buttons) get(id).click();
  assert.deepEqual(copies,[group.redlined_clause,group.word_diff.markdown_diff]);
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    proc = subprocess.run([node, "-e", script], input=json.dumps(fixture), text=True,
                          cwd=ROOT, capture_output=True, timeout=10)
    assert proc.returncode == 0, proc.stderr
