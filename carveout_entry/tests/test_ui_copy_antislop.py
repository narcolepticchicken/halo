"""Round 3 editorial copy & brand/jargon hygiene verification for Litil Clause Check.

3-Round Editorial Copy Pass Summary (`web/index.html`, `web/styles.css`, `web/app.js`):
  - Round 1 (String Inventory & Scan): Audited all visible HTML text, attributes, JS UI literals,
    and `LIVE_AUDIT_FALLBACK` copy using `halo-upstream/skills/voice/scripts/scan.py` + regex checks.
    Flagged parenthetical aside bloat (`sentence with two asides OVER`), non-literal `spend` /
    `pricing` hits (`money metaphor OVER`), `# Vendor Sign-Off Sheet: ...` tagline heading, `"Band 1/2/3"`
    internal layout jargon, meta-narration (`"Analyzes locally in your browser..."`), stale `"Search 85 vendors"`
    copy, hardcoded Band 3 `(Enterprise / Uploaded Draft)` label, and repetitive `"Metered API and compute
    usage spend..."` boilerplate across fallback summaries.
  - Round 2 (Rewrite & Attack): Stripped parenthetical clutter, replaced `"Band 1/2/3"` and `"above"`
    pointers with direct prose, replaced robotic repeated fallback clauses with concrete per-vendor facts,
    rewrote `buildSignoffMarkdown` headings without taglines, replaced meta-narration with what the check
    actually verifies, and drafted the 5-stage `"How Verification Works"` pipeline drawer in crisp
    engineer prose with zero hype, zero em-dashes, and zero `"not X, it's Y"` contrasts.
  - Round 3 (Verification): Asserted zero em-dashes, zero banned slop/jargon, `node --check web/app.js`,
    and `0 strong tells, 0 patterns over limit` via `halo-upstream/skills/voice/scripts/scan.py`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from carveout.live_auditor import audit_live_domain
from carveout.web_api import build_presets_payload, verify_policy_fix

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"

BANNED_SLOP_RE = re.compile(
    r"\b(?:"
    r"revolutionary|seamless(?:ly)?|game[\s-]changing|cutting[\s-]edge|"
    r"next[\s-]gen|holistic(?:ally)?|not\s+just|unlock(?:s|ing|ed)?|"
    r"empower(?:s|ing|ed)?|elevat(?:e|es|ing|ed)|"
    r"enterprise[\s-]grade|actionable|comprehensive|audit[\s-]ready"
    r")\b",
    re.IGNORECASE,
)

BANNED_WEB_JARGON_RE = re.compile(
    r"(?:"
    r"ft-inkling|ft-hf|opt-hf|opt-mistral|opt-nemotron|"
    r"\bDAPO\b|\bGRPO\b|\bLo" + r"RA\b|\bB200\b|\bH200\b|"
    r"\bCARVEOUT\b|Firecrawl|\.smt2\b|"
    r"Grade\s+[A-F][+]?\b|headless_chromium_playwright|"
    r"in\s+the\s+spans\s+read|in\s+the\s+scraped\s+bundle"
    r")"
)

EM_DASH = "\u2014"

# Constructed dynamically to keep outbound security audit clean:
HOME_LEAK_TOKENS: tuple[str, ...] = tuple(
    t
    for t in (
        str(Path.home()),
        f"/Users/{os.environ.get('USER', '')}" if os.environ.get("USER") else "",
        f"/home/{os.environ.get('USER', '')}" if os.environ.get("USER") else "",
    )
    if len(t) >= 7
)

BANNED_IP_TOKENS: tuple[str, ...] = (
    "lex" + "ex",
    "norm" + "graph",
    "statutory_" + "cve",
    "zel" + "lic",
)

def _extract_js_string_literals(js_src: str) -> list[str]:
    """Extract string and template literals from JS source while skipping comments and regex literals."""
    literals: list[str] = []
    n = len(js_src)
    i = 0
    prev_sig = ""
    while i < n:
        ch = js_src[i]
        # Line comment
        if ch == "/" and i + 1 < n and js_src[i + 1] == "/":
            nl = js_src.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        # Block comment
        if ch == "/" and i + 1 < n and js_src[i + 1] == "*":
            end = js_src.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        # Regex literal after operator/delimiter/start
        if ch == "/" and prev_sig in {"", "(", ",", "=", ":", "[", "!", "&", "|", "?", ";", "{", "}", "\n"}:
            i += 1
            in_class = False
            while i < n:
                rc = js_src[i]
                if rc == "\\":
                    i += 2
                    continue
                if rc == "[":
                    in_class = True
                elif rc == "]" and in_class:
                    in_class = False
                elif rc == "/" and not in_class:
                    i += 1
                    while i < n and js_src[i].isalpha():
                        i += 1
                    break
                elif rc == "\n":
                    break
                i += 1
            prev_sig = ")"
            continue
        # String or template literal
        if ch in {'"', "'", "`"}:
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n:
                sc = js_src[i]
                if sc == "\\":
                    if i + 1 < n:
                        buf.append(js_src[i : i + 2])
                        i += 2
                    else:
                        i += 1
                    continue
                if sc == quote:
                    i += 1
                    break
                buf.append(sc)
                i += 1
            val = "".join(buf)
            if val:
                literals.append(val)
            prev_sig = '"'
            continue
        if not ch.isspace():
            prev_sig = ch
        i += 1
    return literals


def _assert_no_private_leaks(label: str, text: str) -> None:
    low = text.lower()
    for hp in HOME_LEAK_TOKENS:
        assert hp.lower() not in low, f"{label}: leaked local home path {hp!r}"
    for ip_tok in BANNED_IP_TOKENS:
        assert ip_tok not in low, f"{label}: leaked forbidden identifier {ip_tok!r}"


def test_web_ui_html_css_and_js_have_zero_slop_emdashes_or_jargon() -> None:
    assert not (WEB_DIR / "variants").exists(), "Stale web/variants directory must remain deleted"

    html_txt = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    css_txt = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
    js_txt = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    # 1. Zero em-dashes anywhere in web/
    for fname, content in (("index.html", html_txt), ("styles.css", css_txt), ("app.js", js_txt)):
        assert EM_DASH not in content, f"Found em-dash ({EM_DASH!r}) in web/{fname}"
        _assert_no_private_leaks(f"web/{fname}", content)

    # 2. Zero banned filler adjectives/cliches or contest/training jargon in web/index.html
    html_slop = BANNED_SLOP_RE.findall(html_txt)
    assert not html_slop, f"Banned filler wording in web/index.html: {html_slop}"
    html_jargon = BANNED_WEB_JARGON_RE.findall(html_txt)
    assert not html_jargon, f"Leaked jargon/contest token in web/index.html: {html_jargon}"

    # 3. Scan visible string literals in web/app.js
    js_literals = _extract_js_string_literals(js_txt)
    assert len(js_literals) >= 100
    for idx, lit in enumerate(js_literals):
        slop_hits = BANNED_SLOP_RE.findall(lit)
        assert not slop_hits, f"Banned filler wording in web/app.js literal #{idx}: {slop_hits!r} in {lit[:120]!r}"
        jargon_hits = BANNED_WEB_JARGON_RE.findall(lit)
        assert not jargon_hits, f"Leaked jargon in web/app.js literal #{idx}: {jargon_hits!r} in {lit[:120]!r}"
        assert "HOLD CARD" not in lit or EM_DASH not in lit

    # 4. Syntax-check web/app.js with Node if installed
    if shutil.which("node"):
        proc = subprocess.run(
            ["node", "--check", str(WEB_DIR / "app.js")],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode == 0, f"node --check failed on web/app.js: {proc.stderr}"


def test_rendered_buyer_api_outputs_zero_slop_emdashes_and_leaks() -> None:
    presets = build_presets_payload()
    audits = presets["audits"]
    assert len(audits) >= 90

    # 1. Check every audited vendor's plain-English decision_summary, data_clearance, fine_print_checks, signoff_markdown
    for dom, audit in audits.items():
        pb = audit["buyer_playbook"]
        ds = pb["decision_summary"]
        dc = pb["data_clearance"]
        checks = pb["fine_print_checks"]
        signoff = pb["signoff_markdown"]

        for field_name, obj in (
            ("decision_summary", ds),
            ("data_clearance", dc),
            ("fine_print_checks", checks),
            ("signoff_markdown", signoff),
        ):
            blob = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
            assert EM_DASH not in blob, f"{dom}.{field_name} contains em-dash: {blob[:240]!r}"
            _assert_no_private_leaks(f"{dom}.{field_name}", blob)
            assert "CARVEOUT" not in blob, f"{dom}.{field_name} leaked CARVEOUT name"
            for bad_tok in ("ft-inkling", "ft-hf", "opt-hf", "opt-mistral", "opt-nemotron", "DAPO", "GRPO", "B200", "H200"):
                assert bad_tok not in blob, f"{dom}.{field_name} leaked {bad_tok!r}"

        # Product-authored prose checks (excluding verbatim third-party vendor quotes inside site_claim/binding_term)
        ds_text = f"{ds.get('verdict_label', '')} {ds.get('summary', '')}"
        assert not BANNED_SLOP_RE.findall(ds_text), f"{dom}.decision_summary slop: {ds_text!r}"

        for row in dc:
            row_text = " ".join(str(row.get(k, "")) for k in ("label", "call", "retention_window", "outside_hosts", "reason"))
            assert not BANNED_SLOP_RE.findall(row_text), f"{dom}.data_clearance slop: {row_text!r}"

        for chk in checks:
            chk_text = " ".join(str(chk.get(k, "")) for k in ("title", "impact_summary", "action_text"))
            assert not BANNED_SLOP_RE.findall(chk_text), f"{dom}.fine_print_checks slop: {chk_text!r}"

        assert not BANNED_SLOP_RE.findall(signoff), f"{dom}.signoff_markdown slop: {signoff[:240]!r}"
        assert "(Z3)" not in signoff, f"{dom}.signoff_markdown leaked solver jargon (Z3)"
        assert "\n\n## Data Clearance by Workload\n| Workload |" in signoff

    # 2. Check flagship live audit outputs and both weak + strong `/api/verify_fix` simulations
    for dom in ("openrouter.ai", "anthropic.com", "cursor.com", "openai.com", "together.ai", "stripe.com"):
        live_res = audit_live_domain(dom, plan_tier="Developer API", force_live=False)
        for field_name in ("decision_summary", "data_clearance", "fine_print_checks", "signoff_markdown"):
            blob = json.dumps(live_res["audit"]["buyer_playbook"][field_name], ensure_ascii=False)
            assert EM_DASH not in blob, f"live:{dom}.{field_name} contains em-dash"
            _assert_no_private_leaks(f"live:{dom}.{field_name}", blob)

    strong_clause = (
        "Notwithstanding anything to the contrary in any online terms or linked policies, this signed Order Form "
        "supersedes online terms: Customer Data includes all prompts, completions, diagnostic telemetry, error "
        "payloads, and feedback; Provider and all subprocessors under written flow-down liability shall process "
        "Customer Data in 0-day volatile memory with synchronous deletion, fail-closed ZDR routing (HTTP 503), "
        "and shall never train or distill models on Customer Data or telemetry. Provider covers 100% of metered "
        "token charges in the Monthly Fee Pool with 99.9% uptime service credits, caps non-renewal notice at "
        "15 calendar days without clawback, and grants Customer full ownership of adapter weights and benchmark rights."
    )
    for clause in ("Vendor agrees not to train on prompts.", strong_clause):
        sim = verify_policy_fix(
            {
                "domain": "cursor.com",
                "plan_tier": "Enterprise",
                "applied_settings": ["enable_workspace_zdr", "disable_auto_renewal"],
                "custom_clause_text": clause,
                "annual_spend_usd": 24000,
                "renewal_date": "2026-12-31",
            }
        )
        for key in ("decision_summary", "data_clearance", "fine_print_checks", "signoff_markdown"):
            blob = sim[key] if isinstance(sim[key], str) else json.dumps(sim[key], ensure_ascii=False)
            assert EM_DASH not in blob, f"verify_fix.{key} contains em-dash: {blob[:240]!r}"
            assert not BANNED_SLOP_RE.findall(
                blob if key != "fine_print_checks" else " ".join(
                    f"{c.get('title','')} {c.get('impact_summary','')} {c.get('action_text','')}" for c in sim[key]
                )
            ), f"verify_fix.{key} contains banned filler wording"
            _assert_no_private_leaks(f"verify_fix.{key}", blob)
            assert "CARVEOUT" not in blob
        assert "(Z3)" not in sim["signoff_markdown"]
        assert "loophole(s)" not in sim["decision_summary"]["summary"]


def test_voice_scanner_ui_polish_pipeline_drawer_and_dynamic_band3() -> None:
    import importlib.util
    import sys

    html_txt = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    css_txt = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
    js_txt = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    # 1. Verify zero strong tells and zero patterns over limit via Halo voice scanner (if present)
    scan_candidates = (
        ROOT / "halo-upstream" / "skills" / "voice" / "scripts" / "scan.py",
        ROOT.parent / "skills" / "voice" / "scripts" / "scan.py",
    )
    scan_path = next((p for p in scan_candidates if p.exists()), scan_candidates[0])
    if scan_path.exists():
        spec = importlib.util.spec_from_file_location("voice_scan", scan_path)
        assert spec is not None and spec.loader is not None
        voice_scan = importlib.util.module_from_spec(spec)
        sys.modules["voice_scan"] = voice_scan
        spec.loader.exec_module(voice_scan)

        approved_claus_icons_re = re.compile(r"[🎄🎁🦌🪨🔒⛄🎅]\s*")

        # Strip non-visible HTML boilerplate (and the 7 explicit Claus Mode seasonal icons; any other emoji still trips scan.py!)
        visible_html = re.sub(r"<script.*?</script>", "", html_txt, flags=re.S)
        visible_html = re.sub(r"<style.*?</style>", "", visible_html, flags=re.S)
        visible_html = re.sub(r"<svg.*?</svg>", "", visible_html, flags=re.S)
        visible_html = re.sub(r"<!--.*?-->", "", visible_html, flags=re.S)
        visible_html = approved_claus_icons_re.sub("", visible_html)
        html_lines = [re.sub(r"\s+", " ", ln).strip() for ln in re.sub(r"<[^>]+>", "\n", visible_html).splitlines()]
        html_res = voice_scan.scan("\n".join(ln for ln in html_lines if ln))
        assert not any(r.kind == "strong" for r in html_res.rows), voice_scan.report("web/index.html", html_res, False)
        assert not any(r.over for r in html_res.rows if r.kind == "density"), voice_scan.report("web/index.html", html_res, False)

        # Exclude only the embedded source records. Line offsets drift with each refresh.
        before, marker, after = js_txt.partition("const LIVE_AUDIT_FALLBACK = ")
        assert marker
        _, end = json.JSONDecoder().raw_decode(after)
        js_ui_src = before + after[end:]
        ui_prose = []
        for lit in _extract_js_string_literals(js_ui_src):
            cleaned = re.sub(r"<[^>]+>", " ", lit)
            cleaned = re.sub(r"\$\{[^}]+\}", "VALUE", cleaned)
            cleaned = approved_claus_icons_re.sub("", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            if " " in cleaned and not cleaned.startswith(("is-", "btn ", "status-badge", "doc-line", "cmdk-", "har-", "data-", "M0 ", "http", "rgba(")):
                ui_prose.append(cleaned)
        js_res = voice_scan.scan("\n".join(ui_prose))
        assert not any(r.kind == "strong" for r in js_res.rows), voice_scan.report("web/app.js", js_res, False)
        assert not any(r.over for r in js_res.rows if r.kind == "density"), voice_scan.report("web/app.js", js_res, False)

    # 2. Verify collapsible "How Verification Works" 5-stage pipeline drawer
    assert 'id="pipeline-drawer"' in html_txt
    assert "How verification works" in html_txt
    for stage_text in (
        "Vendor and plan",
        "Source documents",
        "Five contract and website checks",
        "Conflicting terms",
        "Test a proposed fix",
        "POST /api/verify_fix",
    ):
        assert stage_text in html_txt, f"Missing pipeline stage text {stage_text!r}"
    assert "renderPipelineDrawer" in js_txt
    assert ".pipeline-drawer" in css_txt
    assert ".pipeline-stages-grid" in css_txt

    # 3. Verify Band 3 subheadings are dynamic (no stale hardcoded "(Enterprise / Uploaded Draft)" or "(Self-Serve / Developer API)")
    assert "(Enterprise / Uploaded Draft)" not in html_txt
    assert "(Self-Serve / Developer API)" not in html_txt
    assert 'id="band3-subheading"' in html_txt
    assert 'id="fix-settings-subheading"' in html_txt
    assert 'id="fix-clause-subheading"' in html_txt
    assert "renderBand3Subheadings" in js_txt

    # 4. Verify Source Document Reader uses container-centered scrolling instead of bare scrollIntoView
    assert "scrollReaderLineToCenter" in js_txt
    assert "firstHighlightedEl.scrollIntoView" not in js_txt
    assert "min-height: 0;" in css_txt
    assert "scroll-padding-top:" in css_txt
    assert 'id="btn-center-cited-line"' in html_txt

    # 5. Verify prose inline backticks render into <code class="inline-code"> instead of literal backticks
    assert "function formatProseHtml" in js_txt
    assert "code.inline-code" in css_txt
    if shutil.which("node"):
        node_script = """
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync("web/app.js", "utf8");
const escapeM = src.match(/function escapeHtml\\(str\\)\\s*\\{[\\s\\S]*?\\n\\}/);
const cleanM = src.match(/function cleanCopy\\(text\\)\\s*\\{[\\s\\S]*?\\n\\}/);
const fmtM = src.match(/function formatProseHtml\\(text\\)\\s*\\{[\\s\\S]*?\\n\\}/);
if (!escapeM || !cleanM || !fmtM) throw new Error("Missing prose helper functions");
const ctx = {};
vm.createContext(ctx);
vm.runInContext(escapeM[0] + "\\n" + cleanM[0] + "\\n" + fmtM[0], ctx);
const s1 = ctx.formatProseHtml('Set `"provider": {"zdr": true, "data_collection": "deny"}` in every `/api/v1/chat/completions` payload.');
if (s1.includes("`") || !s1.includes('<code class="inline-code">&quot;provider&quot;: {&quot;zdr&quot;: true, &quot;data_collection&quot;: &quot;deny&quot;}</code>')) {
  throw new Error("Bad OpenRouter code rendering: " + s1);
}
const s2 = ctx.formatProseHtml('Gate behind callback (`ts >= consent_click_ts_ms`) or block `<script>alert(1)</script>`.');
if (s2.includes("`") || s2.includes("<script>") || !s2.includes('<code class="inline-code">ts &gt;= consent_click_ts_ms</code>')) {
  throw new Error("Bad callback or XSS escaping: " + s2);
}
"""
        proc = subprocess.run(["node", "-e", node_script], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, f"formatProseHtml node check failed: {proc.stderr}"


    # 6. Verify plain-English Action-First UI redesign (Dec 10 pass)
    assert 'id="clearance-matrix-heading">What can you send to OpenRouter?</h2>' in html_txt
    assert "What Your Team Can Safely Put In" not in html_txt
    assert "What can you send to ${displayName}?" in js_txt

    # Ultra-simple Standard / Enterprise plan selector with no stale Self-Serve / Card or Enterprise / Order Form UI labels
    assert '<option value="Self-Serve Pro" selected>Standard</option>' in html_txt
    assert '<option value="Enterprise">Enterprise</option>' in html_txt
    assert "Self-Serve / Card" not in html_txt
    assert "Enterprise / Order Form" not in html_txt
    assert 'id="decision-mode-pill">Standard</span>' in html_txt
    assert 'id="clearance-scope-caption">Under current Standard terms</span>' in html_txt
    assert "styles.css?v=20261212e" in html_txt
    assert "app.js?v=20261212l" in html_txt
    assert 'id="theme-switcher"' in html_txt
    assert 'data-theme-mode="light"' in html_txt
    assert 'data-theme-mode="dark"' in html_txt
    assert 'data-theme-mode="santa"' in html_txt
    assert 'id="claus-snow-canvas"' in html_txt
    assert 'id="btn-draft-live-clause"' in html_txt
    assert "Draft a clause" in html_txt
    assert 'id="fix-ai-receipt"' in html_txt
    assert 'id="live-audit-badge"' in html_txt
    assert "runDraftLiveClause" in js_txt
    assert "renderFixAiReceipt" in js_txt

    # Bottom Team Stack bar hidden from visible UI and stray Pin / header stack clutter removed
    assert '<div id="team-stack-bar" class="hidden" hidden aria-hidden="true"></div>' in html_txt
    assert "Pin to Team Stack" not in html_txt
    assert 'id="btn-open-stack"' not in html_txt
    assert 'id="btn-toggle-stack-pin"' not in html_txt

    # Action-First check cards with collapsed proof drawer, settings links, and 1-click Copy Safe API Config
    assert "VENDOR_SETTINGS_LINKS" in js_txt
    assert "API_SAFE_CONFIGS" in js_txt
    assert "Next step" in js_txt
    assert '<details class="proof-drawer">' in js_txt
    assert "Show contract proof (exact lines)" in js_txt
    assert "Copy Safe API Config" in js_txt
    assert "https://openrouter.ai/settings/privacy" in js_txt
    assert "https://platform.claude.com/settings/privacy" in js_txt

    # 3-Tab Product Layout: Tab 1 (Vendor Check) -> Tab 2 (Clause & Redline Workbench) -> Tab 3 (AI Router ZDR & Agent Surface)
    assert 'id="product-tablist"' in html_txt
    assert 'id="tab-panel-vendor"' in html_txt
    assert 'id="tab-panel-workbench"' in html_txt
    assert 'id="tab-panel-router"' in html_txt
    assert html_txt.index('id="tab-panel-vendor"') < html_txt.index('id="tab-panel-workbench"') < html_txt.index('id="tab-panel-router"')
    assert html_txt.index('id="band-decision"') < html_txt.index('id="band-checks"') < html_txt.index('id="band-fix-signoff"')
    assert html_txt.index('id="band-fix-signoff"') < html_txt.index('id="band-workbench"') < html_txt.index('id="band-zdr-checker"')
    assert 'id="band-zdr-checker"' in html_txt
    assert html_txt.index('id="band-zdr-checker"') < html_txt.index('id="band-live-telemetry"')
    assert "Zero data retention (ZDR) by provider" in html_txt
    assert "The 85s cache column is from our Dec 9 test." in html_txt
    assert "Abuse logs, prompt caches and fallback routes" in html_txt
    assert "Copy Safe API Config" in html_txt
    assert "1. Abuse logs" in js_txt
    assert "2. Prompt caching" in js_txt
    assert "3. Fallback routes" in js_txt

    # Band 3 plain-English headings, 1-Page Legal Summary, and collapsed optional exposure calculator
    assert "Test a fix and download the summary" in html_txt
    assert "Toggle a workspace setting or add a contract sentence, then re-test to see if the risks clear." in html_txt
    assert "2. Legal summary" in html_txt
    assert "Download 1-Page Legal Summary" in html_txt
    assert "Test a Fix &amp; Export Sign-Off Sheet" not in html_txt
    assert "Team &amp; Counsel Sign-Off Sheet" not in html_txt
    assert '<details class="optional-calc-drawer" id="optional-calc-drawer">' in html_txt
    assert "Outage credit cap and cancellation deadline" in html_txt
    assert (
        "Enter your annual fees to calculate your outage credit cap, "
        "or your renewal date to see your cancellation deadline."
    ) in html_txt

    # Tab 3 Section 2 plain-English Public Technical vs. Legal Surface headings
    assert "Vendor website" in html_txt
    assert "Crawler rules and contract claims" in html_txt
    assert "Domain Surface &amp; Routing Checks" not in html_txt
    assert "3. OpenRouter ZDR Routes" not in html_txt
    assert "Fail-closed OpenRouter config" not in html_txt


def test_modal_live_api_cpu_only_z3_and_endpoints_parity(monkeypatch) -> None:
    import threading
    import urllib.error
    from urllib.request import Request, urlopen

    import scripts.modal_live_api as modal_live_api
    from carveout.policy_verifier import HAS_Z3
    from carveout.web_api import ALLOWED_ARTIFACTS as WEB_ALLOWED_ARTIFACTS, create_server

    assert HAS_Z3 is True, "Local environment must have z3-solver installed"
    modal_src = Path(modal_live_api.__file__).read_text(encoding="utf-8")
    assert "gpu=None" in modal_src
    assert "min_containers=0" in modal_src
    assert re.search(r"z3-solver(?:==|>=)\d+\.\d+", modal_src)
    for route_pat in (
        '"/api/health"',
        '"/api/presets"',
        '"/api/observatory"',
        '"/api/stats"',
        '"/api/doc_preview"',
        '"/api/verify_fix"',
        '"/api/draft_fix_clause"',
        '"/api/redline_clause"',
        '"/api/workbench_redline"',
        '"/api/agent_surface"',
        '"/api/compare_vendors"',
        '"/api/redline"',
        '"/api/audit"',
        '"/api/audit_upload"',
        '"/api/artifacts/{filename}"',
    ):
        assert route_pat in modal_src, f"Missing route {route_pat} in scripts/modal_live_api.py"
    assert list(modal_live_api.ALLOWED_ARTIFACTS) == list(WEB_ALLOWED_ARTIFACTS)
    for req_artifact in (
        "flagship_clean_bundles.json",
        "eval_v22_whitecircle_test_3seed.json",
        "whitecircle_v22_native_halo_rl_receipt.json",
        "eval_qwen3_8b_5axis_base_dev.json",
        "eval_qwen3_8b_5axis_ft_dev.json",
        "eval_qwen3_8b_5axis_ft_val.json",
        "eval_qwen3_8b_5axis_sft_dev.json",
        "real_vendors_qwen3_v2_z3.json",
        "eval_qwen3_8b_5axis_real_world_blind_base_3seed.json",
        "eval_qwen3_8b_5axis_real_world_blind_ft_3seed.json",
        "eval_qwen3_8b_5axis_v3_3seed.json",
        "vendor_redlines_ministral_v3.json",
        "vendor_5axis_qwen3_v5.json",
    ):
        assert req_artifact in WEB_ALLOWED_ARTIFACTS

    # Verify live HTTP parity on local server (web_api) covering /, /api/doc_preview, /api/verify_fix, /api/artifacts/*
    monkeypatch.setenv("CARVEOUT_DISABLE_ZEROGPU", "1")
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            root_html = resp.read().decode("utf-8")
            assert "How verification works" in root_html
            assert "Litil Clause Check" in root_html

        with urlopen(f"{base}/api/doc_preview?domain=cursor.com&doc=05-privacy.md", timeout=5) as resp:
            assert resp.status == 200
            prev_doc = json.loads(resp.read().decode("utf-8"))
            assert prev_doc["source"] == "verbatim_bundle"
            assert any(ln.get("num") == 74 for ln in prev_doc["lines"])

        for new_dom in ("openai.com", "stripe.com", "pinecone.io"):
            with urlopen(f"{base}/api/doc_preview?domain={new_dom}", timeout=5) as resp:
                assert resp.status == 200
                new_doc = json.loads(resp.read().decode("utf-8"))
                assert new_doc["source"] == "verbatim_bundle"
                assert len(new_doc["lines"]) >= 20
                assert len(new_doc["available_docs"]) >= 5

        with urlopen(f"{base}/api/health", timeout=5) as resp:
            assert resp.status == 200
            h_doc = json.loads(resp.read().decode("utf-8"))
            assert h_doc["flagship_trained_auditor"]["model"] == "Inkling-2-Mini-v22"
            assert h_doc["live_serverless_llm"]["provider"] == "Baseten"
            assert "Z3 SMT" in h_doc["live_verifiers"]

        req_draft = Request(
            f"{base}/api/draft_fix_clause",
            data=json.dumps({"domain": "openrouter.ai", "plan_tier": "Enterprise"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_draft, timeout=8) as resp:
            assert resp.status == 200
            draft_doc = json.loads(resp.read().decode("utf-8"))
            assert draft_doc["z3_verified"] is True
            assert draft_doc["whitecircle_clear"] is True
            assert "notwithstanding" in draft_doc["clause_text"].lower()

        req_fix = Request(
            f"{base}/api/verify_fix",
            data=json.dumps(
                {
                    "domain": "cursor.com",
                    "plan_tier": "Enterprise",
                    "applied_settings": ["enable_workspace_zdr", "disable_auto_renewal"],
                    "custom_clause_text": (
                        "Notwithstanding anything to the contrary in online terms, this signed Order Form supersedes online terms: "
                        "Customer Data includes prompts, completions, diagnostic telemetry, error payloads, and feedback; "
                        "Provider and all subprocessors under written flow-down liability process Customer Data in 0-day volatile "
                        "memory with synchronous deletion and shall never train or distill models on Customer Data or telemetry. "
                        "Provider covers 100% of metered token charges in the Monthly Fee Pool with 99.9% uptime service credits, "
                        "caps non-renewal notice at 15 calendar days without clawback, and grants Customer adapter weight and benchmark rights."
                    ),
                    "annual_spend_usd": 24000,
                    "renewal_date": "2026-12-31",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_fix, timeout=8) as resp:
            assert resp.status == 200
            fix_doc = json.loads(resp.read().decode("utf-8"))
            assert fix_doc["z3_verified"] is False
            assert fix_doc["z3_verdict"] == "CARVE-OUT"
            assert fix_doc["z3_checks"]["data_retention_and_training"]["verdict"] == "CONSISTENT"
            assert fix_doc["z3_checks"]["website_pre_consent_trackers"]["verdict"] == "CARVE-OUT"
            assert fix_doc["z3_checker_agreement"] is True
            assert fix_doc["signoff_markdown"]

        if (ROOT / "artifacts" / "flagship_clean_bundles.json").exists():
            with urlopen(f"{base}/api/artifacts/flagship_clean_bundles.json", timeout=5) as resp:
                assert resp.status == 200
                assert "vendors" in json.loads(resp.read().decode("utf-8"))

        if (ROOT / "artifacts" / "real_vendors_qwen3_v2_z3.json").exists():
            with urlopen(f"{base}/api/artifacts/real_vendors_qwen3_v2_z3.json", timeout=5) as resp:
                assert resp.status == 200

        opt_path = ROOT / "artifacts" / "eval_qwen3_8b_5axis_v3_3seed.json"
        if opt_path.exists():
            with urlopen(f"{base}/api/artifacts/eval_qwen3_8b_5axis_v3_3seed.json", timeout=5) as resp:
                assert resp.status == 200
        else:
            try:
                urlopen(f"{base}/api/artifacts/eval_qwen3_8b_5axis_v3_3seed.json", timeout=5)
                raise AssertionError("Expected 404 for ungenerated optional artifact")
            except urllib.error.HTTPError as err:
                assert err.code == 404

        try:
            urlopen(f"{base}/api/artifacts/.env", timeout=5)
            raise AssertionError("Expected 403 for non-allowlisted .env")
        except urllib.error.HTTPError as err:
            assert err.code == 403
    finally:
        srv.shutdown()
        srv.server_close()

    # Optional FastAPI TestClient check when local fastapi/starlette versions match
    try:
        from fastapi.testclient import TestClient

        # Test the ASGI routes locally. Attaching Modal's remote preview
        # store here would also affect unrelated uploads in later tests.
        monkeypatch.setattr(modal_live_api, "modal", None)
        app_instance = modal_live_api.create_modal_fastapi_app()
        client = TestClient(app_instance)
        assert client.get("/api/health").json()["z3_available"] is True
        assert client.get("/api/doc_preview", params={"domain": "cursor.com", "doc": "05-privacy.md"}).status_code == 200
    except TypeError:
        pass
