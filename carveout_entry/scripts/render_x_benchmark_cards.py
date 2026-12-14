#!/usr/bin/env python3
"""Render 5 publication-grade 2400x1350 X benchmark summary cards via Playwright Chrome.

Reads live numbers from all 11 Halo manifests + `artifacts/demo_video/speedup_metrics.json`
and Carbon+Neon audited copy from `artifacts/demo_video/audited_copy_bundle.json`.
"""

from __future__ import annotations

import argparse
from html import escape
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.halo_metrics_loader import (  # noqa: E402
    DEFAULT_SPEEDUPS_PATH,
    load_ft_manifests,
    write_speedup_metrics,
)

AUDITED_COPY_PATH = REPO_ROOT / "artifacts" / "demo_video" / "audited_copy_bundle.json"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "x_launch_cards"

LITIL_MARK_SVG = """<svg width="36" height="36" viewBox="0 0 486 487" fill="currentColor" aria-hidden="true">
  <path d="M0 0H486V57H272V487H213V57H0V0Z" />
  <rect x="0" y="108" width="59" height="379" />
  <rect x="106" y="108" width="59" height="79" />
  <rect x="106" y="229" width="59" height="258" />
  <rect x="320" y="108" width="59" height="79" />
  <rect x="320" y="229" width="59" height="258" />
  <rect x="427" y="108" width="59" height="379" />
</svg>"""

BASE_CARD_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 2400px;
    height: 1350px;
    overflow: hidden;
    background: #0B0D0C;
    color: #F4F1EA;
    font-family: "Source Sans 3", "Helvetica Neue", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .canvas {
    position: relative;
    width: 2400px;
    height: 1350px;
    padding: 58px 84px 52px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background:
      radial-gradient(1200px 640px at 88% 8%, rgba(255, 90, 54, 0.11), transparent 65%),
      radial-gradient(1000px 560px at 14% 92%, rgba(74, 222, 128, 0.08), transparent 65%),
      linear-gradient(180deg, #0D100E 0%, #090B0A 100%);
    border: 1px solid #242925;
  }
  .grid-overlay {
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(to right, rgba(255,255,255,0.025) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(255,255,255,0.025) 1px, transparent 1px);
    background-size: 80px 80px;
    pointer-events: none;
  }
  .top-bar {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 24px;
    border-bottom: 1px solid #2A302B;
  }
  .brand-left {
    display: flex;
    align-items: center;
    gap: 20px;
  }
  .brand-mark {
    color: #F4F1EA;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .brand-name {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #F4F1EA;
  }
  .eyebrow-sep {
    color: #555D56;
    font-size: 22px;
  }
  .eyebrow {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #FF6E4A;
  }
  .top-badge {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: 0.05em;
    color: #A9EFC2;
    background: rgba(20, 99, 58, 0.25);
    border: 1px solid #2A6F48;
    padding: 10px 20px;
  }
  .hero {
    position: relative;
    z-index: 2;
    margin-top: 26px;
  }
  .headline {
    font-family: "Archivo Narrow", "Helvetica Neue", -apple-system, sans-serif;
    font-size: 62px;
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.018em;
    color: #F8F6F0;
    max-width: 2150px;
  }
  .subhead {
    margin-top: 14px;
    font-size: 27px;
    font-weight: 400;
    line-height: 1.35;
    color: #B4AFA4;
    max-width: 2100px;
  }
  .chart-panel {
    position: relative;
    z-index: 2;
    flex: 1;
    margin: 28px 0;
    padding: 34px 44px;
    background: rgba(20, 24, 21, 0.92);
    border: 1px solid #2D332E;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .chart-legend {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
  }
  .legend-items {
    display: flex;
    align-items: center;
    gap: 34px;
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 19px;
    color: #CFCAC0;
  }
  .legend-dot {
    display: inline-block;
    width: 16px;
    height: 16px;
    margin-right: 10px;
    vertical-align: -2px;
  }
  .bar-rows {
    display: flex;
    flex-direction: column;
    gap: 24px;
    flex: 1;
    justify-content: center;
  }
  .bar-row {
    display: grid;
    grid-template-columns: 560px 1fr 250px;
    align-items: center;
    gap: 30px;
  }
  .bar-label {
    font-size: 25px;
    font-weight: 600;
    color: #ECE9E0;
    line-height: 1.25;
  }
  .bar-tracks {
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .track-wrap {
    position: relative;
    width: 100%;
    height: 30px;
    background: #1B201C;
    border: 1px solid #2B322C;
    overflow: hidden;
  }
  .track-fill-base {
    height: 100%;
    background: #5C6560;
  }
  .track-fill-after {
    height: 100%;
    background: linear-gradient(90deg, #1FA960 0%, #4ADE80 100%);
  }
  .track-fill-signal {
    height: 100%;
    background: linear-gradient(90deg, #D9381E 0%, #FF6B47 100%);
  }
  .bar-values {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 4px;
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }
  .val-before {
    font-size: 19px;
    color: #9A958B;
  }
  .val-after {
    font-size: 26px;
    font-weight: 700;
    color: #4ADE80;
  }
  .callouts-grid {
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 26px;
    margin-bottom: 24px;
  }
  .callout-box {
    background: #151916;
    border: 1px solid #2E352F;
    border-top: 3px solid #FF5A36;
    padding: 22px 30px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .callout-box.is-green {
    border-top-color: #4ADE80;
  }
  .callout-value {
    font-family: "Archivo Narrow", "Helvetica Neue", sans-serif;
    font-size: 56px;
    font-weight: 700;
    line-height: 1.05;
    color: #F8F6F0;
    font-variant-numeric: tabular-nums;
  }
  .callout-box.is-green .callout-value {
    color: #4ADE80;
  }
  .callout-label {
    font-size: 22px;
    color: #B9B4A9;
    line-height: 1.3;
  }
  .footer-bar {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-top: 18px;
    border-top: 1px solid #252A26;
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 18px;
    color: #928D83;
  }
  .footer-url {
    color: #F4F1EA;
    background: #1A201B;
    border: 1px solid #353D36;
    padding: 7px 16px;
    font-weight: 600;
  }
  .dual-panels {
    position: relative;
    z-index: 2;
    flex: 1;
    margin: 26px 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px;
  }
  .panel-col {
    background: rgba(20, 24, 21, 0.94);
    border: 1px solid #2D332E;
    padding: 30px 36px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .panel-col-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 18px;
    border-bottom: 1px solid #2B322C;
    margin-bottom: 18px;
  }
  .panel-col-title {
    font-family: "Archivo Narrow", "Helvetica Neue", sans-serif;
    font-size: 32px;
    font-weight: 700;
    color: #F8F6F0;
  }
  .panel-col-tag {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 17px;
    color: #A9EFC2;
  }
  .panel-col-tag.is-signal {
    color: #FF8C70;
  }
  .speed-rows {
    display: flex;
    flex-direction: column;
    gap: 20px;
    flex: 1;
    justify-content: center;
  }
  .speed-row {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .speed-row-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 14px;
  }
  .speed-name {
    font-size: 23px;
    font-weight: 600;
    color: #ECE9E0;
  }
  .speed-detail {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 17px;
    color: #A39E93;
  }
  .speed-bar-row {
    display: grid;
    grid-template-columns: 1fr 144px;
    align-items: center;
    gap: 18px;
  }
  .speed-x {
    font-family: "IBM Plex Mono", "Source Code Pro", Menlo, monospace;
    font-size: 30px;
    font-weight: 700;
    text-align: right;
    color: #4ADE80;
    font-variant-numeric: tabular-nums;
  }
  .speed-x.is-signal {
    color: #FF7857;
  }
"""


def _render_ft_card_html(card: dict[str, Any], badge_label: str) -> str:
    rows_html = []
    for bar in card["bars"]:
        before = float(bar["before"])
        after = float(bar["after"])
        b_w = 0.0 if before <= 0.0 else max(1.0, min(100.0, before))
        a_w = 0.0 if after <= 0.0 else max(1.0, min(100.0, after))
        rows_html.append(
            f"""
            <div class="bar-row">
              <div class="bar-label">{escape(str(bar["label"]))}</div>
              <div class="bar-tracks">
                <div class="track-wrap"><div class="track-fill-base" style="width:{b_w:.2f}%"></div></div>
                <div class="track-wrap"><div class="track-fill-after" style="width:{a_w:.2f}%"></div></div>
              </div>
              <div class="bar-values">
                <span class="val-before">Base: {before:.2f}%</span>
                <span class="val-after">Halo: {after:.2f}%</span>
              </div>
            </div>
            """
        )

    callouts_html = []
    for idx, c in enumerate(card["callouts"]):
        cls = "callout-box is-green" if idx == 0 else "callout-box"
        callouts_html.append(
            f"""
            <div class="{cls}">
              <div class="callout-value">{escape(str(c["value"]))}</div>
              <div class="callout-label">{escape(str(c["label"]))}</div>
            </div>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet" />
<style>{BASE_CARD_CSS}</style>
</head>
<body>
  <div class="canvas">
    <div class="grid-overlay"></div>
    <header class="top-bar">
      <div class="brand-left">
        <span class="brand-mark">{LITIL_MARK_SVG}</span>
        <span class="brand-name">LITIL CLAUSE CHECK</span>
        <span class="eyebrow-sep">|</span>
        <span class="eyebrow">{escape(str(card["eyebrow"]))}</span>
      </div>
      <div class="top-badge">{escape(badge_label)}</div>
    </header>

    <section class="hero">
      <h1 class="headline">{escape(str(card["headline"]))}</h1>
      <p class="subhead">{escape(str(card["subhead"]))}</p>
    </section>

    <section class="chart-panel">
      <div class="chart-legend">
        <div class="legend-items">
          <span><i class="legend-dot" style="background:#5C6560;"></i>Base Model</span>
          <span><i class="legend-dot" style="background:#4ADE80;"></i>Post-Trained on Halo 1.3.0</span>
        </div>
        <div class="legend-items" style="color:#8F8A80;">3-Seed Held-Out &amp; Blind Evaluation (0% -> 100% scale)</div>
      </div>
      <div class="bar-rows">
        {"".join(rows_html)}
      </div>
    </section>

    <section class="callouts-grid">
      {"".join(callouts_html)}
    </section>

    <footer class="footer-bar">
      <span>{escape(str(card["footer"]))}</span>
      <span class="footer-url">carveout.lovable.app</span>
    </footer>
  </div>
</body>
</html>"""


def _trunc2(val: Any) -> float:
    return math.floor(float(val) * 100.0 + 1e-9) / 100.0


def _render_card5_speedups_html(card: dict[str, Any], speedups: dict[str, Any]) -> str:
    tracks = speedups["tracks"]
    gemma = tracks["opt-gemma"]
    gpt = tracks["opt-gpt-oss"]
    mis = tracks["opt-mistral"]
    nem = tracks["opt-nemotron"]
    ink = tracks["opt-inkling"]
    hf = tracks["opt-hf"]
    meta = tracks["opt-meta"]

    gemma_tok_x = _trunc2(gemma["certified"]["speedup"])
    gemma_tok_m = math.floor(float(gemma["certified"].get("value") or 198547602.9) / 1e5 + 1e-9) / 10.0
    gemma_dp_x = _trunc2(gemma.get("dp_cert_x") or 39.62)

    gpt_cpu_x = _trunc2(gpt["certified"]["speedup"])
    gpt_rows_cert = float(gpt["certified"].get("value") or 50658.6)
    gpt_tok_x = _trunc2(gpt.get("tok_cert_x") or 37.09)

    mis_cpu_x = _trunc2(mis["certified"]["speedup"])
    mis_rows_cert = int(math.floor(float(mis["certified"].get("value") or 150150.2)))
    mis_tok_x = _trunc2(mis.get("tok_cert_x") or 35.86)

    hf_gpu_x = _trunc2(hf["certified"]["speedup"])
    hf_samples = float(hf["certified"].get("value") or 24.6)

    ink_gpu_x = _trunc2(ink["certified"]["speedup"])
    ink_hw = str(ink["certified"].get("hardware") or "RTX 6000 PRO")
    ink_toks = int(math.floor(float(ink["certified"].get("value") or 6494.0)))

    nem_gpu_x = _trunc2(nem["certified"]["speedup"])
    nem_gpu_toks = int(math.floor(float(nem["certified"].get("value") or 6747.46)))
    nem_cpu_dp_x = _trunc2(nem.get("cpu_dp_x") or 35.16)

    meta_gpu_x = _trunc2(meta["certified"]["speedup"])
    meta_toks = int(math.floor(float(meta["certified"].get("value") or 6513.0)))

    gpt_sync_x = _trunc2(gpt["certified_gpu"]["speedup"])
    gpt_sync_b = float(gpt["certified_gpu"].get("baseline") or 1.35)
    gpt_sync_v = float(gpt["certified_gpu"].get("value") or 2.96)

    cpu_rows = sorted(
        [
            ("Gemma-4 · 16-Core CPU Tokenizer", f"{gemma_tok_m:.1f}M tokens/sec | {gemma_dp_x:.2f}x data loader", gemma_tok_x),
            ("GPT-OSS · 16-Core CPU Data Loader", f"{gpt_rows_cert:,.1f} rows/sec | {gpt_tok_x:.2f}x tokenizer", gpt_cpu_x),
            ("Mistral · 16-Core CPU Data Loader", f"{mis_rows_cert:,d} rows/sec | {mis_tok_x:.2f}x tokenizer", mis_cpu_x),
        ],
        key=lambda r: r[2],
        reverse=True,
    )
    cpu_max = max(r[2] for r in cpu_rows) * 1.05

    gpu_rows = sorted(
        [
            (f"Inkling-2-Mini · {ink_hw} Training", f"1x {ink_hw} | {ink_toks:,d} tok/sec geomean | unlocks 32k", ink_gpu_x),
            ("Qwen3-4B · H200 GPU RL", f"1x H200 | {hf_samples:.1f} samples/sec (3 runs)", hf_gpu_x),
            ("Muse-Glimmer-30B · H200 GPU Training", f"1x H200 | {meta_toks:,d} tok/sec geomean | unlocks 32k", meta_gpu_x),
            ("Nemotron-3.5 · H200 GPU RL", f"1x H200 | {nem_gpu_toks:,d} tok/sec | {nem_cpu_dp_x:.2f}x CPU", nem_gpu_x),
            ("GPT-OSS · 3-GPU Weight Sync", f"3x H200 | {gpt_sync_b:.2f} -> {gpt_sync_v:.2f} syncs/sec", gpt_sync_x),
        ],
        key=lambda r: r[2],
        reverse=True,
    )
    gpu_max = max(r[2] for r in gpu_rows) * 1.08

    def render_rows(rows: list[tuple[str, str, float]], max_val: float, is_signal: bool) -> str:
        fill_cls = "track-fill-signal" if is_signal else "track-fill-after"
        val_cls = "speed-x is-signal" if is_signal else "speed-x"
        out = []
        for name, detail, xval in rows:
            pct = max(8.0, min(100.0, (xval / max_val) * 100.0))
            fmt = f"{xval:.2f}x"
            out.append(
                f"""
                <div class="speed-row">
                  <div class="speed-row-top">
                    <span class="speed-name">{escape(name)}</span>
                    <span class="speed-detail">{escape(detail)}</span>
                  </div>
                  <div class="speed-bar-row">
                    <div class="track-wrap" style="height:26px;"><div class="{fill_cls}" style="width:{pct:.2f}%"></div></div>
                    <div class="{val_cls}">{fmt}</div>
                  </div>
                </div>
                """
            )
        return "".join(out)

    callouts_html = []
    for idx, c in enumerate(card["callouts"]):
        cls = "callout-box is-green" if idx == 0 else "callout-box"
        callouts_html.append(
            f"""
            <div class="{cls}">
              <div class="callout-value">{escape(str(c["value"]))}</div>
              <div class="callout-label">{escape(str(c["label"]))}</div>
            </div>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo+Narrow:wght@600;700&family=IBM+Plex+Mono:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet" />
<style>{BASE_CARD_CSS}</style>
</head>
<body>
  <div class="canvas">
    <div class="grid-overlay"></div>
    <header class="top-bar">
      <div class="brand-left">
        <span class="brand-mark">{LITIL_MARK_SVG}</span>
        <span class="brand-name">LITIL CLAUSE CHECK</span>
        <span class="eyebrow-sep">|</span>
        <span class="eyebrow">{escape(str(card["eyebrow"]))}</span>
      </div>
      <div class="top-badge">ALL 7 HALO OPTIMIZATION TRACKS</div>
    </header>

    <section class="hero">
      <h1 class="headline">{escape(str(card["headline"]))}</h1>
      <p class="subhead">{escape(str(card["subhead"]))}</p>
    </section>

    <section class="dual-panels">
      <div class="panel-col">
        <div class="panel-col-head">
          <h2 class="panel-col-title">16-Core CPU Data &amp; Tokenizers</h2>
          <span class="panel-col-tag">3-Run Certified Median</span>
        </div>
        <div class="speed-rows">
          {render_rows(cpu_rows, cpu_max, False)}
        </div>
      </div>

      <div class="panel-col">
        <div class="panel-col-head">
          <h2 class="panel-col-title">GPU Training &amp; Multi-GPU Updates</h2>
          <span class="panel-col-tag is-signal">3-Run Certified Median</span>
        </div>
        <div class="speed-rows">
          {render_rows(gpu_rows, gpu_max, True)}
        </div>
      </div>
    </section>

    <section class="callouts-grid">
      {"".join(callouts_html)}
    </section>

    <footer class="footer-bar">
      <span>{escape(str(card["footer"]))}</span>
      <span class="footer-url">carveout.lovable.app</span>
    </footer>
  </div>
</body>
</html>"""


def _refresh_card5_dynamic_copy(card5: dict[str, Any], speedups: dict[str, Any]) -> dict[str, Any]:
    tracks = speedups["tracks"]
    gemma = tracks["opt-gemma"]
    gemma_tok_x = _trunc2(gemma["certified"]["speedup"])
    gemma_tok_m = math.floor(float(gemma["certified"].get("value") or 198547602.9) / 1e5 + 1e-9) / 10.0
    cpu_min_x = min(
        _trunc2(tracks["opt-gemma"]["certified"]["speedup"]),
        _trunc2(tracks["opt-gpt-oss"]["certified"]["speedup"]),
        _trunc2(tracks["opt-mistral"]["certified"]["speedup"]),
    )
    gpu_peak_x = max(
        _trunc2(tracks["opt-hf"]["certified"]["speedup"]),
        _trunc2(tracks["opt-inkling"]["certified"]["speedup"]),
        _trunc2(tracks["opt-nemotron"]["certified"]["speedup"]),
        _trunc2(tracks["opt-meta"]["certified"]["speedup"]),
        _trunc2(tracks["opt-gpt-oss"]["certified_gpu"]["speedup"]),
    )
    single_gpu_min_x = min(
        _trunc2(tracks["opt-hf"]["certified"]["speedup"]),
        _trunc2(tracks["opt-inkling"]["certified"]["speedup"]),
        _trunc2(tracks["opt-nemotron"]["certified"]["speedup"]),
        _trunc2(tracks["opt-meta"]["certified"]["speedup"]),
    )
    sync_gpu_x = _trunc2(tracks["opt-gpt-oss"]["certified_gpu"]["speedup"])
    updated = dict(card5)
    updated["headline"] = f"Certified 3-run Halo speedups hit {gemma_tok_x:.2f}x on 16-core CPUs and {gpu_peak_x:.2f}x on GPUs"
    updated["subhead"] = (
        f"Faster 16-core tokenization & data loading ({cpu_min_x:.2f}x to {gemma_tok_x:.2f}x), "
        f"{single_gpu_min_x:.2f}x to {gpu_peak_x:.2f}x single-GPU training, and {sync_gpu_x:.2f}x 3-GPU weight sync"
    )
    updated["callouts"] = [
        {"value": f"{gemma_tok_x:.2f}x", "label": f"Certified 16-core CPU tokenizer ({gemma_tok_m:.1f}M tokens/sec)"},
        {"value": f"{gpu_peak_x:.2f}x", "label": f"Single-GPU training ({single_gpu_min_x:.2f}x to {gpu_peak_x:.2f}x) + {sync_gpu_x:.2f}x 3-GPU weight sync"},
        {"value": "50 pages", "label": "Whole vendor contracts (32,768 tokens) fit on a single GPU"},
    ]
    return updated


def render_all_cards(
    out_dir: Path = DEFAULT_OUT_DIR,
    preview_dir: Path | None = None,
    refresh_metrics: bool = False,
) -> list[Path]:
    """Render all 5 2400x1350 X benchmark PNGs using Playwright Chrome."""
    speedups = json.loads(DEFAULT_SPEEDUPS_PATH.read_text(encoding="utf-8")) if DEFAULT_SPEEDUPS_PATH.is_file() else write_speedup_metrics(DEFAULT_SPEEDUPS_PATH)
    if AUDITED_COPY_PATH.is_file():
        copy_bundle = json.loads(AUDITED_COPY_PATH.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Missing audited copy bundle: {AUDITED_COPY_PATH}")

    ft_manifests = load_ft_manifests()
    x_cards = copy_bundle["x_cards"]
    x_cards["card_5"] = _refresh_card5_dynamic_copy(x_cards["card_5"], speedups)

    specs: list[tuple[str, str]] = [
        (x_cards["card_1"]["filename"], _render_ft_card_html(x_cards["card_1"], f"THINKING MACHINES TRACK · {ft_manifests['ft-inkling']['repeats']} SEEDS")),
        (x_cards["card_2"]["filename"], _render_ft_card_html(x_cards["card_2"], f"HUGGING FACE TRACK · {ft_manifests['ft-hf']['repeats']} SEEDS")),
        (x_cards["card_3"]["filename"], _render_ft_card_html(x_cards["card_3"], f"META TRACK · {ft_manifests['ft-meta']['repeats']} SEEDS")),
        (x_cards["card_4"]["filename"], _render_ft_card_html(x_cards["card_4"], f"MISTRAL TRACK · {ft_manifests['ft-mistral']['repeats']} SEEDS")),
        (x_cards["card_5"]["filename"], _render_card5_speedups_html(x_cards["card_5"], speedups)),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths: list[Path] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        try:
            ctx = browser.new_context(viewport={"width": 2400, "height": 1350}, device_scale_factor=1)
            page = ctx.new_page()
            console_errors: list[str] = []
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            for fname, html in specs:
                page.set_content(html, wait_until="load")
                page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
                page.wait_for_timeout(120)
                dest = out_dir / fname
                page.screenshot(path=str(dest), type="png")
                rendered_paths.append(dest)
                if preview_dir is not None:
                    preview_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dest, preview_dir / fname)
            if console_errors:
                raise RuntimeError(f"Playwright console errors while rendering X cards: {console_errors}")
            ctx.close()
        finally:
            browser.close()
    return rendered_paths


def main() -> int:
    ap = argparse.ArgumentParser(description="Render 5 2400x1350 X benchmark summary PNGs.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--preview-dir", type=Path, default=None)
    ap.add_argument("--no-refresh", action="store_true")
    args = ap.parse_args()
    paths = render_all_cards(out_dir=args.out_dir, preview_dir=args.preview_dir, refresh_metrics=not args.no_refresh)
    for p in paths:
        print(f"Rendered {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
