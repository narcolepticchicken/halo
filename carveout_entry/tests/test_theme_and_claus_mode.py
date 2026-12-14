"""End-to-end unit, WCAG contrast, and headless Playwright tests for Light, Dark, and Claus Mode."""

from __future__ import annotations

import os
from pathlib import Path
import re
import threading
from typing import Any

import pytest

for _k in (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "XAI_API_KEY",
    "FIRECRAWL_API_KEY",
    "BASETEN_API_KEY",
    "WHITECIRCLE_API_KEY",
):
    os.environ[_k] = ""

from carveout import live_auditor, web_api

ROOT = Path(__file__).resolve().parent.parent


def _srgb_luminance(hex_color: str) -> float:
    h = hex_color.strip().lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = sorted((_srgb_luminance(fg), _srgb_luminance(bg)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def test_wcag_aa_contrast_and_santa_clause_backend_verifiers() -> None:
    html_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js_txt = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    # 1. Verify all 3 themes exist and meet WCAG AA >= 4.5:1 normal text contrast
    assert 'html[data-theme="dark"]' in html_txt
    assert 'html[data-theme="claus"]' in html_txt
    for label, fg, bg in (
        ("light ink/paper", "#111311", "#FAF8F2"),
        ("light white/signal", "#FFFFFF", "#C43615"),
        ("dark ink/paper", "#ECE9E0", "#111311"),
        ("dark muted/card", "#A39E93", "#1E221E"),
        ("dark faint/stone", "#9E998E", "#181B18"),
        ("dark obsidian/vermilion-btn", "#111311", "#FF5A36"),
        ("dark green/green-bg", "#7EE2A8", "#12281C"),
        ("dark amber/amber-bg", "#F6C467", "#2A200E"),
        ("dark red/red-bg", "#FF9587", "#2D1614"),
        ("claus pine/parchment", "#10281C", "#FBF6EC"),
        ("claus muted/parchment", "#2C4336", "#FBF6EC"),
        ("claus faint/stone", "#43594C", "#F2E9D8"),
        ("claus white/cranberry", "#FFFFFF", "#9E1B1B"),
        ("claus parchment/pine-masthead", "#FBF6EC", "#10281C"),
        ("claus evergreen/green-bg", "#1B4D32", "#E8F3EC"),
        ("claus amber/amber-bg", "#754600", "#FCF2DC"),
        ("claus cranberry/red-bg", "#9E1B1B", "#FCEEEE"),
    ):
        ratio = _contrast_ratio(fg, bg)
        assert ratio >= 4.5, f"WCAG AA contrast failed on {label}: {ratio:.2f}:1 ({fg} on {bg})"

    # 2. Extract SANTA_CLAUSE_AGREEMENT from web/app.js and run it through both real backend engines
    m = re.search(r"const SANTA_CLAUSE_AGREEMENT = \[([\s\S]*?)\]\.join", js_txt)
    assert m is not None, "Missing SANTA_CLAUSE_AGREEMENT in web/app.js"
    lines: list[str] = []
    for raw_ln in m.group(1).splitlines():
        s = raw_ln.strip().rstrip(",")
        if not s:
            continue
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            q = s[0]
            inner = s[1:-1].replace(f"\\{q}", q)
            lines.append(inner)
    santa_text = "\n".join(lines)
    assert "Section 1.2." in santa_text and "Section 2.1." in santa_text and "Section 9.4." in santa_text

    aud = web_api.handle_audit_upload_payload(
        {
            "raw_text": santa_text,
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "the-santa-clause-msa.md",
        }
    )["audit"]
    conflict_ids = {c["id"] for c in aud.get("detected_conflicts") or []}
    assert "definition_service_data_carveout" in conflict_ids
    assert "precedence_trap" in conflict_ids
    assert aud["axes"][0]["grade"] == "D"
    assert aud["axes"][0]["witness"]["max_retention_days"] == 365

    import base64

    wb = web_api.handle_workbench_redline_payload(
        {
            "filename": "the-santa-clause-msa.md",
            "content_base64": base64.b64encode(santa_text.encode("utf-8")).decode("ascii"),
            "posture": "strict_zdr",
        }
    )
    assert wb["gates"]["all_passed"] is True
    assert wb["z3_verdict"] == "CONSISTENT"
    assert len(wb.get("detected_clauses") or []) >= 2


def test_playwright_three_way_theme_switcher_snowfall_and_claus_easter_eggs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pw_mod = pytest.importorskip("playwright.sync_api")
    monkeypatch.setattr(live_auditor, "is_live_baseten_enabled", lambda: False)
    monkeypatch.setenv("CARVEOUT_DISABLE_ZEROGPU", "1")
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "")

    import socket

    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("Browser integration requires permission to bind localhost")

    srv = web_api.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"

    screenshot_dir_env = os.environ.get("LITIL_THEME_SCREENSHOT_DIR", "").strip()
    shot_dir = Path(screenshot_dir_env) if screenshot_dir_env else None
    if shot_dir is not None:
        shot_dir.mkdir(parents=True, exist_ok=True)

    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        with pw_mod.sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(channel="chrome", headless=True)
            except Exception:
                browser = pw.chromium.launch(headless=True)
            try:
                ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
                page = ctx.new_page()
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                # 1. Default Light Mode on fresh load
                page.goto(base_url, wait_until="networkidle")
                page.wait_for_function("() => document.getElementById('api-mode-badge')?.textContent?.includes('vendors indexed')")
                assert page.locator("html").get_attribute("data-theme") == "light"
                assert page.title() == "Litil Clause Check"
                assert page.locator("#brand-wordmark").inner_text().strip() == "Litil Clause Check"
                assert page.locator("#claus-snow-canvas").evaluate("el => el.classList.contains('hidden')") is True
                assert page.locator("#wb-santa-row").evaluate("el => el.classList.contains('hidden')") is True
                light_bg = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
                assert light_bg == "rgb(250, 248, 242)"
                if shot_dir is not None:
                    page.screenshot(path=str(shot_dir / "theme_light.png"), full_page=False)

                # 2. Switch to Dark Mode (`Light -> Dark`) and verify persistence + obsidian palette
                page.locator("[data-theme-mode='dark']").click()
                assert page.locator("html").get_attribute("data-theme") == "dark"
                assert page.evaluate("() => localStorage.getItem('litil_theme')") == "dark"
                assert page.locator("#brand-wordmark").inner_text().strip() == "Litil Clause Check"
                assert page.locator("#claus-snow-canvas").evaluate("el => el.classList.contains('hidden')") is True
                dark_bg = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
                assert dark_bg == "rgb(17, 19, 17)"
                if shot_dir is not None:
                    page.screenshot(path=str(shot_dir / "theme_dark.png"), full_page=False)

                # 3. Switch to Claus Mode (`Dark -> Claus`), verify snowfall, Naughty/Nice badges & Santa preset
                page.locator("[data-theme-mode='santa']").click()
                assert page.locator("html").get_attribute("data-theme") == "santa"
                assert page.evaluate("() => localStorage.getItem('litil_theme')") == "santa"
                assert page.title() == "Litil Claus Check"
                assert page.locator("#brand-wordmark").inner_text().strip() == "Litil Claus Check"
                assert "He sees your trackers firing" in page.locator("#brand-subtitle").inner_text()
                assert page.locator("#claus-snow-canvas").evaluate("el => !el.classList.contains('hidden') && el.width > 0") is True
                assert page.locator("#btn-jump-signoff").inner_text().strip() == "Naughty-or-Nice Scroll"
                assert "Let's ask Z3." in page.locator("#fix-heading").inner_text()
                verdict_txt = page.locator("#decision-verdict-label").inner_text()
                assert any(tok in verdict_txt for tok in ("Nice List", "Elf Config", "Naughty List", "Santa's Workshop"))
                assert "Which trackers pinged before my click?" in page.locator("#five-checks-list").inner_text()
                if shot_dir is not None:
                    page.screenshot(path=str(shot_dir / "theme_claus.png"), full_page=False)

                # Verify Tab 03 ZDR heading in Claus Mode
                page.locator("#tab-btn-router").click()
                assert "Zero-retention AI routes" in page.locator("#zdr-checker-heading").inner_text()

                # Verify Tab 02 "Test 'The Santa Clause'" end-to-end + Z3 Lump of Coal regression + Out-of-scope
                page.locator("#tab-btn-workbench").click()
                assert "check it twice" in page.locator("#workbench-heading").inner_text()
                assert page.locator("#wb-santa-row").is_visible()
                page.locator("#btn-wb-santa-clause").click()
                page.wait_for_function(
                    "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('All 4 checks passed')"
                )
                assert "Nice List" in page.locator("#workbench-diagnosis-box .verdict-banner").inner_text()

                # Inject benchmark restriction -> Z3 Lump of Coal block!
                # Note: clicking #btn-wb-inject-gag already triggers runWorkbenchRedline(mutated) directly.
                page.locator("#btn-wb-toggle-edit").click()
                page.locator("#workbench-edit-textarea").wait_for(state="visible")
                page.locator("#btn-wb-inject-gag").click()
                page.wait_for_function(
                    "() => document.querySelector('#workbench-diagnosis-box .santa-wax-seal')?.textContent?.includes('COAL BLOCKED')"
                )
                assert page.locator("#btn-wb-copy-clean").is_disabled()
                assert "COAL BLOCKED · Z3" in page.locator("#workbench-diagnosis-box").inner_text()

                # Out-of-scope Delaware governing law -> Outside North Pole Jurisdiction
                page.locator("#workbench-clause-input").fill(
                    "The Parties agree that the law of Delaware governs this Agreement."
                )
                page.locator("#btn-run-workbench").click()
                page.wait_for_function(
                    "() => document.querySelector('#workbench-diagnosis-box .verdict-banner')?.textContent?.includes('Outside North Pole Jurisdiction')"
                )

                # Reduced motion pauses/hides snowfall canvas automatically
                page.emulate_media(reduced_motion="reduce")
                page.wait_for_function("() => document.getElementById('claus-snow-canvas')?.classList.contains('hidden')")
                page.emulate_media(reduced_motion="no-preference")
                page.wait_for_function("() => !document.getElementById('claus-snow-canvas')?.classList.contains('hidden')")

                # 4. Switch back `Claus -> Light`: snowfall torn down & 100% serious copy restored
                page.locator("#tab-btn-vendor").click()
                page.locator("[data-theme-mode='light']").click()
                assert page.locator("html").get_attribute("data-theme") == "light"
                assert page.title() == "Litil Clause Check"
                assert page.locator("#brand-wordmark").inner_text().strip() == "Litil Clause Check"
                assert page.locator("#btn-jump-signoff").inner_text().strip() == "Legal summary"
                assert page.locator("#claus-snow-canvas").evaluate("el => el.classList.contains('hidden')") is True
                assert "Nice List" not in page.locator("#decision-verdict-label").inner_text()
                assert "Naughty List" not in page.locator("#decision-verdict-label").inner_text()

                # 5. Direct URL query `?theme=claus` and mobile `390x844` zero-overflow check across all 3 themes
                ctx.close()
                m_ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
                m_page = m_ctx.new_page()
                m_page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                m_page.on("pageerror", lambda err: page_errors.append(str(err)))
                for q_mode in ("light", "dark", "santa"):
                    m_page.goto(f"{base_url}/?theme={q_mode}", wait_until="networkidle")
                    assert m_page.locator("html").get_attribute("data-theme") == q_mode
                    sw = m_page.evaluate("() => document.documentElement.scrollWidth")
                    assert sw <= 390, f"Mobile horizontal overflow ({sw}px > 390px) in theme={q_mode}"
                m_ctx.close()
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3.0)

    assert console_errors == [], f"Browser console errors: {console_errors}"
    assert page_errors == [], f"Browser page errors: {page_errors}"
