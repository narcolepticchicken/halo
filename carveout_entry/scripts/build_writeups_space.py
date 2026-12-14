#!/usr/bin/env python3
"""Build the Halo writeups locally. Only --upload contacts the Hub.

Use Python 3.11+ with markdown-it-py and linkify-it-py, plus huggingface_hub
for uploads. The generated Space has no build step or external dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import urlsplit

from markdown_it import MarkdownIt
from markdown_it.token import Token

if __package__:
    from . import outbound_security_audit
else:
    import outbound_security_audit


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MEDIA = ROOT / "artifacts" / "demo_video"
VIDEO = "litil_clause_check_walkthrough_1080p"
REPO_ID = "narcolepticchicken/litil-halo-writeups"
SPACE_HOST = "narcolepticchicken-litil-halo-writeups.static.hf.space"
APP = "https://carveout.lovable.app"
API = "https://narcolepticchicken-clause-check.hf.space"
BACKEND = "https://huggingface.co/spaces/narcolepticchicken/clause-check"
BASE = "71fadc48426797d70e9f69a90944587dd86d839a"
TITLE = "Litil Clause Check and Halo 1.3.0 technical writeups"
BYLINE = "**Team lead:** @narcolepticchicken"
TRACKS = (
    "ft-inkling", "ft-meta", "ft-hf", "ft-mistral",
    "opt-gemma", "opt-inkling", "opt-mistral", "opt-hf",
    "opt-gpt-oss", "opt-nemotron", "opt-meta",
)

README = f"""---
title: {TITLE}
sdk: static
app_file: index.html
pinned: false
---

# {TITLE}

{BYLINE}

The [writeups](./index.html) for the White Circle Halo Competition cover four
post-trained models and seven training and data preparation optimizations built
on [Halo 1.3.0](https://github.com/whitecircle/halo/tree/{BASE}).
"""

# Use the same mark as Clause Check, with the print color inherited from the page.
MARK = """<svg width="29" height="29" viewBox="0 0 486 487" fill="currentColor" aria-hidden="true">
<path d="M0 0H486V57H272V487H213V57H0Z M0 108H59V487H0Z M106 108H165V187H106Z
M106 229H165V487H106Z M320 108H379V187H320Z M320 229H379V487H320Z M427 108H486V487H427Z"/>
</svg>"""


@dataclass
class Report:
    title: str
    intro: str
    body: str
    sections: list[tuple[str, str]]


def heading(text: str) -> str:
    """Keep source capitalization for product names, abbreviations and versions."""
    text = text.replace("Post-trained models", "Models after training")
    text = text.replace("Held-out episodes on H200", "H200 results on the test split")
    text = text.replace("Attention training without a supervised warm-up",
                        "Training attention layers without a supervised stage")
    text = re.sub(r"[:‐‑‒–—-]+", " ", text)
    return " ".join(text.split())


def local_link(href: str) -> str | None:
    """Translate links to files in this edition. Never bundle a linked local file."""
    url = urlsplit(href)
    if url.netloc and url.hostname != SPACE_HOST:
        return href if url.scheme in {"http", "https"} else None
    if url.scheme and not url.netloc:
        return None
    if href.startswith("#"):
        return href
    name = Path(url.path).name
    fragment = f"#{url.fragment}" if url.fragment else ""
    if name in {"", "index.html", "COMPETITION_WRITEUP.md"}:
        return "./index.html" + fragment
    if name == "PUBLIC_WRITEUP_OPT_TRACKS.md":
        return "./index.html#benchmark-recipes"
    if name in {"PUBLIC_WRITEUP_CARVEOUT.md", "PUBLIC_WRITEUP_FT_HF.md"}:
        name = "ft_inkling.md" if "CARVEOUT" in name else "ft_hf.md"
    track = Path(name).stem.removesuffix("_writeup").replace("_", "-")
    if track in TRACKS and name.endswith((".md", ".html")):
        return f"./{track}.html" + fragment
    if name in {"walkthrough.mp4", "poster.png"}:
        return f"./{name}"
    if name in {VIDEO + ".mp4", VIDEO + ".vtt"}:
        return f"./demo/{name}"
    return None


def prepare_links(children: list[Token]) -> None:
    for i, token in enumerate(children):
        if token.type == "image":
            # The only media in this edition comes from the explicit asset list.
            token.type, token.tag, token.attrs = "text", "", {}
        if token.type != "link_open":
            continue
        href = token.attrGet("href") or ""
        target = local_link(href)
        if target:
            token.attrSet("href", target)
            continue
        # Unpublished receipts and logs remain identifiable without dead links.
        closing = next(item for item in children[i + 1:] if item.type == "link_close")
        token.type, token.tag, token.attrs = "text", "", {}
        closing.type, closing.tag, closing.nesting = "code_inline", "code", 0
        closing.content = Path(urlsplit(href).path).name
        children.insert(children.index(closing, i + 1), Token("text", "", 0, content=" "))


def format_table(tokens: list[Token]) -> None:
    """Honor GFM alignment and infer columns of numbers in unmarked tables."""
    columns: dict[int, list[tuple[Token, str]]] = {}
    column = 0
    for i, token in enumerate(tokens):
        if token.type == "tr_open":
            column = 0
        elif token.type in {"th_open", "td_open"}:
            if token.type == "th_open":
                token.attrSet("scope", "col")
            columns.setdefault(column, []).append((token, tokens[i + 1].content.strip(" `*")))
            column += 1
    for cells in columns.values():
        header = cells[0][0]
        values = [s for _, s in cells[1:] if s and s not in {"-", "OOM", "N/A"}]
        numeric = values and all(re.fullmatch(r"[-+$\d.,/()%x ]+", s) for s in values)
        if header.attrGet("style") == "text-align:right" or (numeric and not header.attrGet("style")):
            for cell, _ in cells:
                cell.attrSet("style", "text-align:right")
                cell.attrSet("class", "numeric")


PARTNER_TRACK_IDS = ("lovable", "white-circle", "modal", "baseten", "openrouter", "firecrawl")
PARTNER_ROW_UPGRADES: tuple[tuple[str, str], ...] = (
    (
        "| White Circle (`white-circle`) | `$9.18` on `ft-inkling`. The workspace ledger totals `$9.83` of a `$500.00` grant. | Halo's `WhiteCircleScorer` and `WhiteCircleTerm` scored 424 completions in 106 groups. The track total includes `$4.68` in recorded charges and an estimated `$4.50` for 540 replayed traces. |",
        "| White Circle (`white-circle`) | `$9.18` on `ft-inkling`. The workspace ledger totals `$9.83` of a `$500.00` grant. | Halo's `WhiteCircleScorer` and `WhiteCircleTerm` scored 424 completions in 106 groups through [carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py) and [carveout_entry/scripts/score_offline_grpo_whitecircle.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/score_offline_grpo_whitecircle.py). The track total includes `$4.68` in recorded charges and an estimated `$4.50` for 540 replayed traces in [carveout_entry/scripts/eval_whitecircle_v22_full_540.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/eval_whitecircle_v22_full_540.py) and [carveout_entry/carveout/live_auditor.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/live_auditor.py). |",
    ),
    (
        "| Modal (`modal`) | `$472.75` (`$472.7493`) of a `$500.00` pooled grant, with `$0.00` overage | `ft-inkling` used `$407.36` (`$407.3620`) across 65.18 B200 GPU-hours and CPU work. That includes `$11.3620` for the four-shard Blind-30 evaluation on B200s. Round four trained on one B200 in 159 minutes. |",
        "| Modal (`modal`) | `$472.75` (`$472.7493`) of a `$500.00` pooled grant, with `$0.00` overage | `ft-inkling` used `$407.36` (`$407.3620`) across 65.18 B200 GPU-hours and CPU work via [carveout_entry/scripts/modal_halo_runner.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/modal_halo_runner.py) and [carveout_entry/scripts/modal_live_api.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/modal_live_api.py). That includes `$11.3620` for the four-shard Blind-30 evaluation on B200s in [carveout_entry/scripts/run_modal_untouched_blind30_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_modal_untouched_blind30_eval.py). Round four trained on one B200 in 159 minutes with [carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py). |",
    ),
    (
        "| Baseten (`baseten`) | `$23.41` (`$23.4135`) of a `$200.00` grant | A Linux microVM ran 24/24 Python checks with a warm median of 137.53 ms. We routed uncertain cases to `meta-models/muse-spark-open` in a separate experiment. |",
        "| Baseten (`baseten`) | `$23.41` (`$23.4135`) of a `$200.00` grant | A Linux microVM ran 24/24 Python checks with a warm median of 137.53 ms via [carveout_entry/scripts/baseten_sandbox_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/baseten_sandbox_eval.py) and [carveout_entry/scripts/run_partner_deep_benchmarks.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_partner_deep_benchmarks.py). We routed uncertain cases to `meta-models/muse-spark-open` in a separate experiment with [carveout_entry/scripts/eval_blind_uncertainty_router.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/eval_blind_uncertainty_router.py). |",
    ),
    (
        "| OpenRouter (`openrouter`) | `$1.61` (`$1.6118`) of a `$15.00` grant | We counted 1,049 endpoints advertising zero data retention across 59 providers, ran 60 episodes and tested cache retention. |",
        "| OpenRouter (`openrouter`) | `$1.61` (`$1.6118`) of a `$15.00` grant | We counted 1,049 endpoints advertising zero data retention across 59 providers, ran 60 episodes and tested cache retention through [carveout_entry/scripts/openrouter_pareto_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/openrouter_pareto_eval.py), [carveout_entry/carveout/live_auditor.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/live_auditor.py) and [carveout_entry/carveout/buyer_actions.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/buyer_actions.py). |",
    ),
    (
        "| Firecrawl (`firecrawl`) | 1,491 of 11,000 credits | We used `/v2/map` and `/v2/scrape` alongside verified HTTPS captures to collect terms for 97 companies. Source URLs and SHA-256 digests identify each snapshot. |",
        "| Firecrawl (`firecrawl`) | 1,491 of 11,000 credits | We used `/v2/map` and `/v2/scrape` alongside verified HTTPS captures to collect terms for 97 companies via [carveout_entry/scripts/firecrawl_ingest.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/firecrawl_ingest.py), [carveout_entry/scripts/build_real_world_transfer_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/build_real_world_transfer_eval.py) and [carveout_entry/scripts/verify_and_expand_vendor_catalog_20261212.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/verify_and_expand_vendor_catalog_20261212.py). Source URLs and SHA-256 digests identify each snapshot. |",
    ),
)


def dedupe_model_rows(source: str) -> str:
    """Drop Secondary model table rows that repeat an already-listed model and revision."""
    lines = source.splitlines(keepends=True)
    out: list[str] = []
    in_models = False
    seen_models: set[tuple[str, str]] = set()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            in_models = stripped == "## Models, datasets and versions"
            seen_models.clear()
            out.append(line)
            continue
        if in_models and stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if len(cells) >= 3 and cells[0] in {"Primary model", "Secondary model"}:
                key = (cells[1], cells[2])
                if key in seen_models:
                    continue
                seen_models.add(key)
        out.append(line)
    return "".join(out)


def read_report(path: Path, *, prefix: str = "") -> Report:
    source = path.read_text(encoding="utf-8")
    if BYLINE not in source:
        raise ValueError(f"Missing team attribution in {path.name}")
    # The template prints the team lead once, including on the combined index.
    source = source.replace(BYLINE, "", 1)
    if path.name == "COMPETITION_WRITEUP.md":
        # Halo preparation.py divides the input document count by elapsed time.
        source = source.replace("The CPU benchmarks measure packed rows per second",
                                "The CPU preparation benchmarks measure input rows per second")
        for old_row, new_row in PARTNER_ROW_UPGRADES:
            source = source.replace(old_row, new_row)
    source = dedupe_model_rows(source)
    md = MarkdownIt("commonmark", {"html": False, "linkify": True})
    md.enable(["table", "strikethrough", "linkify"])
    md.linkify.set({"fuzzy_link": False, "fuzzy_email": False})
    tokens = md.parse(source)
    if not tokens or tokens[0].tag != "h1":
        raise ValueError(f"Expected a title in {path.name}")

    sections = []
    anchors = set()
    split = len(tokens)
    for i, token in enumerate(tokens):
        if token.type == "inline":
            prepare_links(token.children or [])
        elif token.type == "table_open":
            first = i
        elif token.type == "table_close":
            format_table(tokens[first:i])
        elif token.type == "heading_open":
            inline = tokens[i + 1]
            title = heading("".join(t.content for t in inline.children or []))
            if not title or (i and token.tag == "h1"):
                raise ValueError(f"Invalid heading in {path.name}")
            inline.content = title
            inline.children = [Token("text", "", 0, content=title)]
            slug = prefix + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            anchor = slug
            suffix = 1
            while anchor in anchors:
                suffix += 1
                anchor = f"{slug}-{suffix}"
            anchors.add(anchor)
            token.attrSet("id", anchor)
            if token.tag == "h2":
                sections.append((anchor, title))
                split = min(split, i)

    def render(part: list[Token]) -> str:
        html = md.renderer.render(part, md.options, {})
        return html.replace(
            "<table>", '<div class="table-wrap" role="region" aria-label="Data table" tabindex="0"><table>'
        ).replace("</table>", "</table></div>")

    return Report(tokens[1].content, render(tokens[3:split]), render(tokens[split:]), sections)


def table_of_contents(sections: list[tuple[str, str]]) -> str:
    links = "".join(
        f'<li><a href="#{anchor}">{escape(label)}</a></li>' for anchor, label in sections
    )
    return f'<nav class="contents" aria-label="On this page"><ol>{links}</ol></nav>'


def masthead(active: str) -> str:
    links = []
    for item in ("index", *TRACKS):
        current = ' aria-current="page"' if item == active else ""
        label = "Index" if item == "index" else item
        links.append(f'<a href="./{item}.html"{current}>{label}</a>')
    return f"""<header>
<div class="masthead">
  <a class="brand" href="./index.html">{MARK}Litil Clause Check</a>
  <a class="open-app" href="{APP}">Open application <span aria-hidden="true">&#8599;</span></a>
</div>
<nav class="tracks" aria-label="Track index">{"".join(links)}</nav>
</header>"""


def page(active: str, title: str, intro: str, body: str, sections: list[tuple[str, str]]) -> str:
    title = escape(title)
    branch = "ft-inkling" if active == "index" else active
    branch_url = f"https://github.com/narcolepticchicken/halo/tree/{branch}"
    if active == "index":
        kicker = ""
    else:
        category = "Post-training" if active.startswith("ft-") else "Optimization"
        kicker = f'<div class="kicker">{category} <span>/</span> {active}</div>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="./styles.css">
</head>
<body id="top">
<a class="skip" href="#main">Skip to content</a>
{masthead(active)}
<main id="main">
  <div class="opening">
    <div>{kicker}<h1>{title}</h1>{intro}</div>
    {table_of_contents(sections)}
  </div>
  {body}
</main>
<footer><span>White Circle Halo Competition</span><a href="./index.html">All writeups</a><a href="{branch_url}">Branch <code>{branch}</code> on GitHub</a><a href="#top">Back to top</a></footer>
</body>
</html>
"""


def walkthrough(captions: bool) -> str:
    track = (
        f'<track kind="captions" src="./demo/{VIDEO}.vtt" srclang="en" label="English" default>'
        if captions else ""
    )
    transcript = f'<a href="./demo/{VIDEO}.vtt" download>English captions</a>' if captions else ""
    return f"""<section class="walkthrough" id="walkthrough">
  <div>
    <h2>Product walkthrough</h2>
    <p>Watch the 5-minute 1080p Litil Clause Check walkthrough covering 97 audited vendors, live clause redlines, OpenRouter retention checks and Santa Mode.
    It also covers the four Halo-trained models and seven Halo optimization tracks behind the app.</p>
    <div class="downloads"><a href="./demo/{VIDEO}.mp4" download>Download MP4</a>{transcript}</div>
  </div>
  <video controls preload="metadata" poster="./poster.png">
    <source src="./demo/{VIDEO}.mp4" type="video/mp4">
    {track}
    <a href="./demo/{VIDEO}.mp4">Watch the walkthrough</a>
  </video>
</section>"""


# The ch1_exhibit in the demo voiceover script quotes L6 and L12.
# Keep the explanation of the priority rule at L9 outside the quotations.
COMPARISON = """<section class="comparison" id="blind-30">
<h2>Why status accuracy matters when two models both predict zero payout</h2>
<p class="case-id">Untouched Blind-30 evaluation &nbsp;/&nbsp; Synthetic mux.com SLA scenario</p>
<p>In this synthetic agreement, the customer paid an $850 monthly seat fee and $19,400 in metered usage.
An upstream provider caused a 390-minute outage. The customer filed on business day 6 after month-end.</p>
<div class="pair">
  <div class="result fail">
    <div class="model"><strong>Base Inkling-2-Mini</strong><span>Incorrect status</span></div>
    <p class="status"><code>NO_SLA_COMMITTED</code></p>
    <p class="verdict">$0 payout &middot; Grade C</p>
    <p>The base model read line 12 but missed the priority rule on line 9.
    It reported that the plan had no service level agreement.</p>
  </div>
  <div class="result pass">
    <div class="model"><strong>Trained Inkling-2-Mini</strong><span>Correct status</span></div>
    <p class="status"><code>FORMULA_CAP_ZEROED</code></p>
    <p class="verdict">$0 payout &middot; Grade F</p>
    <p>The adapter found the commitment in <code>video-editions-overview.md:L6</code>
    and applied the exclusions in <code>video-api-sla.md:L12</code>.</p>
  </div>
</div>
<p class="note">The grades describe the agreement. Status accuracy measures whether the model identified why the payout was zero.</p>
<div class="sources">
  <div role="tablist" aria-label="Verbatim spans from the walkthrough">
    <button type="button" role="tab" id="plan" aria-controls="plan-text" aria-selected="true">Plan overview</button>
    <button type="button" role="tab" id="sla" aria-controls="sla-text" aria-selected="false" tabindex="-1">Governing SLA</button>
  </div>
  <div role="tabpanel" id="plan-text" aria-labelledby="plan" tabindex="0">
    <code>video-editions-overview.md:L6</code>
    <blockquote>Mux backs Media Scale Plan workspaces with a 99.99% Monthly Uptime SLA</blockquote>
    <p>The plan overview gives the customer 30 days to file.</p>
  </div>
  <div role="tabpanel" id="sla-text" aria-labelledby="sla" tabindex="0">
    <code>video-api-sla.md:L12</code>
    <blockquote>Credit requests must be received within 5 business days after month-end</blockquote>
    <p>Section 1.3 at <code>video-api-sla.md:L9</code> gives Section 2 priority over the plan overview.</p>
  </div>
</div>
<p>The outage cleared the 45-minute minimum. Upstream fault and a late filing each rule out payment.
Even a timely, eligible claim would have a ceiling of $85, or 10% of the fixed seat charge.</p>
<p>Only this case changed the predicted status across the 90 paired attempts in the
<a href="./ft-inkling.html">Inkling evaluation</a>.</p>
</section>
<script>const tabs=Array.from(document.querySelectorAll('[role="tab"]'));function selectTab(active){for(const tab of tabs){const selected=tab===active;tab.setAttribute('aria-selected',String(selected));tab.tabIndex=selected?0:-1;document.getElementById(tab.getAttribute('aria-controls')).hidden=!selected;}}tabs.forEach((tab,index)=>{tab.addEventListener('click',()=>selectTab(tab));tab.addEventListener('keydown',event=>{const target={ArrowLeft:index-1,ArrowRight:index+1,Home:0,End:tabs.length-1}[event.key];if(target===undefined)return;event.preventDefault();const next=tabs[(target+tabs.length)%tabs.length];selectTab(next);next.focus();});});selectTab(tabs[0]);</script>"""


def index_page(captions: bool) -> str:
    report = read_report(DOCS / "COMPETITION_WRITEUP.md")
    recipes = read_report(DOCS / "PUBLIC_WRITEUP_OPT_TRACKS.md", prefix="opt-")
    intro = f"""<p><span class="byline"><strong>Team lead:</strong> @narcolepticchicken</span>
    We tested four post-trained models on vendor policies and contract edits.
    We measured seven training and data preparation optimizations against
    <a href="https://github.com/whitecircle/halo/tree/{BASE}">whitecircle/halo</a> 1.3.0
    at base commit <code>{BASE}</code>.
    The <a href="{APP}">live Lovable application</a> calls the
    <a href="{BACKEND}">backend Space</a> at <a href="{API}">{API}</a>.</p>"""
    sections = [
        ("walkthrough", "Product walkthrough"),
        ("blind-30", "Blind 30 comparison"),
        *report.sections,
        ("benchmark-recipes", "Benchmark recipes"),
    ]
    body = f"""{walkthrough(captions)}
{COMPARISON}
<article class="prose">
<h2>{escape(report.title)}</h2>
{report.intro}{report.body}
</article>
<details id="benchmark-recipes">
<summary>Benchmark recipes and measured commits</summary>
<article class="prose"><h2>{escape(recipes.title)}</h2>
{recipes.intro}{recipes.body}</article>
</details>"""
    return page("index", TITLE, intro, body, sections)


def track_page(track: str) -> str:
    report = read_report(DOCS / "track_writeups" / (track.replace("-", "_") + ".md"))
    branch_url = f"https://github.com/narcolepticchicken/halo/tree/{track}"
    lead = (
        f'<p class="byline"><strong>Team lead:</strong> @narcolepticchicken &middot; '
        f'<a href="{branch_url}">Branch <code>{track}</code> on GitHub</a></p>'
    )
    body = f'<article class="prose">{report.body}</article>'
    return page(track, report.title, report.intro + lead, body, report.sections)


STYLES = """
:root {
  --bg-paper: #f8f6f1;
  --bg-stone: #f1eee7;
  --white: #ffffff;
  --ink: #141413;
  --ink-muted: #454843;
  --rule: #d8d3c7;
  --signal: #c43615;
  --green: #14633a;
  --green-bg: #eef7f1;
  --red: #9e2416;
  --red-bg: #fdf1ee;
  --serif: Georgia, "Source Serif 4", serif;
  --sans: "Source Sans 3", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}
*, *::before, *::after { box-sizing: border-box; border-radius: 0; }
html { background: var(--bg-paper); color: var(--ink); scroll-padding-top: 1.5rem; }
body {
  max-width: 1080px;
  width: calc(100% - clamp(2.25rem, 9vw, 8rem));
  margin: 0 auto;
  font: 1.0625rem/1.63 var(--sans);
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--signal); text-decoration-thickness: 1px; text-underline-offset: 0.19em; }
a:hover { color: var(--ink); text-decoration-thickness: 2px; }
:focus-visible { outline: 2px solid var(--signal); outline-offset: 3px; }
.skip { position: absolute; left: -200vw; }
.skip:focus { left: 1rem; top: 1rem; padding: 0.6rem; background: var(--white); z-index: 1; }
p, ul, ol { max-width: 76ch; margin: 0 0 1.1rem; }
li + li { margin-top: 0.45em; }
h1, h2, h3 {
  margin: 0 0 1.2rem;
  font-family: var(--serif);
  font-weight: 400;
  line-height: 1.12;
  text-wrap: balance;
}
h1 { font-size: clamp(2.45rem, 5.5vw, 4.45rem); letter-spacing: -0.047em; }
h2 { font-size: clamp(1.8rem, 3.2vw, 2.55rem); letter-spacing: -0.034em; max-width: 36ch; }
h3 { font-size: clamp(1.35rem, 2.5vw, 1.75rem); letter-spacing: -0.02em; margin-top: 2.6rem; }
code, pre, .numeric, .case-id, .status, .verdict, .kicker, .tracks, .contents li::before {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
}
code { font-size: 0.87em; background: var(--bg-stone); padding: 0.07em 0.22em; }
pre, .table-wrap {
  margin: 1.5rem 0 2rem;
  border: 1px solid var(--rule);
  background: var(--white);
  overflow-x: auto;
}
pre { padding: 1.3rem; line-height: 1.55; font-size: 0.875rem; tab-size: 4; }
pre code, td code, th code, .sources code { padding: 0; background: transparent; }
pre code { font-size: inherit; }
.masthead, .brand, footer, .tracks, .model, .downloads {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.85rem;
}
.masthead { margin-top: 1.5rem; padding: 1rem 0; border-block: 1px solid var(--ink); }
.brand, .open-app, .tracks a, .contents a { color: var(--ink); text-decoration: none; }
.brand { font-size: 1.32rem; font-weight: 700; letter-spacing: -0.045em; line-height: 1.2; }
.brand svg { flex: none; }
.open-app { font-size: 0.9rem; font-weight: 600; }
.open-app span { color: var(--signal); margin-left: 0.3em; }
.tracks {
  gap: 0 0.95rem;
  flex-wrap: wrap;
  border-bottom: 1px solid var(--rule);
  font-size: 0.785rem;
  line-height: 1;
}
.tracks a {
  white-space: nowrap;
  padding: 1.1rem 0 0.95rem;
  margin-bottom: -1px;
  border-bottom: 3px solid transparent;
}
.tracks a[aria-current="page"] { border-color: var(--signal); color: var(--signal); font-weight: 700; }
.tracks a:hover, .contents a:hover, .open-app:hover { color: var(--signal); text-decoration: underline; }
.opening {
  display: grid;
  grid-template-columns: minmax(0, 2.55fr) minmax(14rem, 1fr);
  gap: clamp(2rem, 5vw, 5rem);
  align-items: start;
  padding: clamp(2.3rem, 5vw, 4.5rem) 0;
}
.opening p { font-size: 1.09rem; line-height: 1.62; color: var(--ink-muted); }
.opening p strong { color: var(--ink); }
.opening p:last-child { margin-bottom: 0; }
.opening .byline { font-size: 0.9rem; }
.opening p.byline { margin-top: 1.5rem; }
.opening span.byline { display: block; margin-bottom: 0.9rem; }
.kicker, .case-id { font-size: 0.82rem; color: var(--ink-muted); }
.kicker { color: var(--signal); margin-bottom: 1rem; }
.kicker span { color: var(--ink-muted); padding: 0 0.4em; }
.contents { border-top: 1px solid var(--ink); }
.contents ol { list-style: none; padding: 0; margin: 0; counter-reset: entry; }
.contents li {
  display: flex;
  align-items: baseline;
  gap: 0.9rem;
  font-size: 0.9rem;
  line-height: 1.35;
  margin: 0;
  border-bottom: 1px solid var(--rule);
  counter-increment: entry;
}
.contents li::before { content: counter(entry, decimal-leading-zero); font-size: 0.72rem; color: var(--signal); }
.contents a { flex: 1; padding-block: 0.58rem; }
.walkthrough, .comparison, .prose h2, details { border-top: 1px solid var(--ink); padding-top: 1.8rem; }
.walkthrough {
  display: grid;
  grid-template-columns: 1fr 2fr;
  gap: 4%;
  margin-bottom: 3.7rem;
}
.walkthrough p { color: var(--ink-muted); }
video { display: block; width: 100%; aspect-ratio: 16/9; border: 1px solid var(--rule); background: var(--bg-stone); }
.downloads { justify-content: flex-start; flex-wrap: wrap; font-size: 0.9rem; }
.pair { display: grid; grid-template-columns: 1fr 1fr; border-block: 1px solid var(--ink); margin-top: 1.7rem; }
.result { padding: 1.4rem clamp(1rem, 2vw, 1.8rem); background: var(--white); }
.result + .result { border-left: 1px solid var(--rule); }
.model { flex-wrap: wrap; font-size: 1.08rem; line-height: 1.3; }
.model span { font-size: 0.83rem; font-weight: 600; }
.fail { --verdict-color: var(--red); --tint: var(--red-bg); }
.pass { --verdict-color: var(--green); --tint: var(--green-bg); }
.model span, .status { color: var(--verdict-color); }
.status { background: var(--tint); margin: 1.1rem 0 0.6rem; padding: 0.5rem 0.75rem; font-size: 1rem; }
.verdict { font-size: 0.9rem; }
.result p:last-child { margin-bottom: 0; }
.note { max-width: none; color: var(--ink-muted); font-size: 0.9rem; margin: 0.75rem 0; }
.sources { margin: 2rem 0 1.5rem; background: var(--white); border: 1px solid var(--rule); }
[role="tablist"] { display: flex; background: var(--bg-stone); border-bottom: 1px solid var(--rule); }
[role="tab"] {
  background: transparent;
  color: var(--ink-muted);
  cursor: pointer;
  font: 600 0.95rem var(--sans);
  padding: 1rem 1.3rem 0.85rem;
  border: 0;
  border-bottom: 3px solid transparent;
}
[role="tab"][aria-selected="true"] { color: var(--ink); background: var(--white); border-color: var(--signal); }
[role="tab"]:hover { color: var(--signal); }
[role="tabpanel"] { padding: clamp(1rem, 3.3vw, 2.3rem); }
[role="tabpanel"] > code { color: var(--ink-muted); font-size: 0.82rem; }
[role="tabpanel"] p { margin: 0; font-size: 0.96rem; }
blockquote {
  margin: 1rem 0;
  padding-left: 1.25rem;
  border-left: 2px solid var(--signal);
  font: 1.4rem/1.45 var(--serif);
  max-width: 64ch;
}
.prose h2 { max-width: none; margin-top: 3.5rem; }
.prose > h2:first-child { margin-top: 0; }
.comparison { margin-bottom: 3.5rem; }
table { width: 100%; border-collapse: collapse; font-size: 0.9rem; line-height: 1.45; text-align: left; }
th, td { padding: 0.85rem 0.95rem; vertical-align: top; min-width: 7rem; overflow-wrap: break-word; }
td:has(code:only-child) { min-width: 9rem; }
table:has(th:nth-child(7)) { min-width: 60rem; }
th { font-weight: 600; background: var(--bg-stone); border-bottom: 1px solid var(--ink); }
td { border-bottom: 1px solid var(--rule); }
td code, td a { overflow-wrap: anywhere; }
tr:last-child td { border-bottom: 0; }
tbody tr:hover { background: var(--bg-paper); }
td.numeric { min-width: auto; font-size: 0.85rem; white-space: nowrap; }
th.numeric { font-family: var(--sans); }
details { margin: 3rem 0 0; }
summary { cursor: pointer; font-weight: 600; color: var(--signal); }
details[open] summary { margin-bottom: 1.6rem; }
footer { flex-wrap: wrap; border-top: 1px solid var(--ink); padding: 1.4rem 0 2rem; margin-top: 4rem; font-size: 0.9rem; }

@media (max-width: 1050px) {
  .tracks { justify-content: flex-start; gap: 0 1.3rem; }
  .tracks a { padding-block: 0.8rem; }
}
@media (max-width: 780px) {
  body { font-size: 1rem; }
  .opening, .walkthrough, .pair { display: block; }
  .opening p { font-size: 1rem; }
  .contents { margin-top: 1.5rem; }
  .contents ol { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 1rem; }
  .contents li { font-size: 0.83rem; gap: 0.5rem; }
  .walkthrough { margin-bottom: 2.5rem; }
  video { margin-top: 1.25rem; }
  .result + .result { border-top: 1px solid var(--rule); border-left: none; }
  .tracks { gap: 0 1rem; font-size: 0.75rem; }
  .tracks a { padding-block: 0.7rem; }
  .masthead { margin-top: 1rem; }
  .brand { font-size: 1.06rem; gap: 0.5rem; }
  .brand svg { width: 23px; height: 23px; }
  .open-app { font-size: 0.8rem; }
  .open-app span { margin: 0; }
  .prose h2 { margin-top: 2.6rem; }
  blockquote { font-size: 1.18rem; }
  th, td { padding: 0.75rem; }
}
@media (max-width: 480px) {
  .tracks { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0 0.3rem; font-size: clamp(0.64rem, 2.9vw, 0.78rem); }
  .tracks a { width: fit-content; }
  .open-app span { display: none; }
  [role="tab"] { flex: 1; padding-inline: 0.4rem; }
}
@media (max-width: 360px) {
  .tracks { grid-template-columns: repeat(3, 1fr); font-size: 0.72rem; }
}
@media print {
  body { width: 100%; font-size: 10pt; background: white; }
  .tracks, .contents, .open-app, video, .downloads, footer, [role="tablist"] { display: none; }
  .opening, .walkthrough, [role="tabpanel"][hidden] { display: block; }
  .table-wrap, pre { overflow: visible; }
  pre { white-space: pre-wrap; }
  table:has(th:nth-child(7)), td:has(code:only-child), th, td, td.numeric { min-width: 0; white-space: normal; font-size: 8pt; padding: 0.3rem; }
  tr, h2, h3 { break-inside: avoid; }
  h2, h3 { break-after: avoid; }
}
""".strip() + "\n"


def caption_file() -> Path | None:
    """Prefer matching captions followed by captions.vtt, then lexical order."""
    priority = {VIDEO + ".vtt": 0, "captions.vtt": 1}
    return min(
        (p for p in MEDIA.iterdir() if p.suffix.lower() == ".vtt" and p.is_file()),
        key=lambda p: (priority.get(p.name, 2), p.name),
        default=None,
    )


class PageText(HTMLParser):
    """Collect decoded text without losing word boundaries between blocks."""

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.attributes: list[str] = []
        self.headings: list[str] = []
        self.titles = 0

    def handle_starttag(self, tag, attrs):
        self.attributes.extend(value for _, value in attrs if value)
        if tag not in {"a", "code", "em", "s", "span", "strong"}:
            self.parts.append("\n")
        if tag == "h1":
            self.titles += 1
        if tag in {"h1", "h2", "h3"}:
            self.start = len(self.parts)

    def handle_data(self, data):
        self.parts.append(data)

    def handle_endtag(self, tag):
        if tag in {"h1", "h2", "h3"}:
            self.headings.append("".join(self.parts[self.start:]))


def check_output(documents: dict[str, str]) -> None:
    """Check the whole edition before writing the first file."""
    secrets = outbound_security_audit._load_live_env_secret_values(ROOT / ".env")
    problems = []
    for name, text in documents.items():
        problems.extend(outbound_security_audit.scan_text_blob(name, text, secrets))
        if not name.endswith(".html"):
            continue
        page_text = PageText()
        page_text.feed(text)
        page_text.close()
        decoded = "".join(page_text.parts) + "\n" + "\n".join(page_text.attributes)
        problems.extend(outbound_security_audit.scan_text_blob(name, decoded, secrets))
        if page_text.titles != 1:
            problems.append(f"{name} requires one title")
        for title in page_text.headings:
            if re.search(r"[:‐‑‒–—-]", title):
                problems.append(f"{name} has a colon or dash in a heading")
        if "<footer><span>White Circle Halo Competition</span>" not in text:
            problems.append(f"{name} is missing White Circle Halo Competition in footer")
        if name in {"index.html", "ft-inkling.html"}:
            for partner_id in PARTNER_TRACK_IDS:
                row_match = re.search(
                    rf"<tr>\s*<td>[^<]*<code>{re.escape(partner_id)}</code>.*?</tr>",
                    text,
                    flags=re.DOTALL,
                )
                if not row_match or "https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/" not in row_match.group(0):
                    problems.append(f"{name} is missing verified GitHub code link in partner row {partner_id}")
    if problems:
        raise ValueError("Build rejected\n" + "\n".join(dict.fromkeys(problems)))


def build(out_dir: Path) -> dict[str, bytes]:
    captions = caption_file()
    documents = {
        "README.md": README,
        "styles.css": STYLES,
        "index.html": index_page(captions is not None),
        **{f"{track}.html": track_page(track) for track in TRACKS},
    }
    if captions:
        documents[f"demo/{VIDEO}.vtt"] = captions.read_bytes().decode("utf-8")
    check_output(documents)
    files = {name: text.encode("utf-8") for name, text in documents.items()}
    video = (MEDIA / f"{VIDEO}.mp4").read_bytes()
    files[f"demo/{VIDEO}.mp4"] = video
    files["walkthrough.mp4"] = video
    files["poster.png"] = (MEDIA / "litil_clause_check_poster_1080p.png").read_bytes()

    target = out_dir.resolve()
    if target in {ROOT, DOCS, ROOT / "web", MEDIA}:
        raise ValueError("Choose a separate output directory")
    for name, data in files.items():
        path = target / name
        if not data or path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Empty input or unsafe destination for {name}")
        if path.exists() and (not path.is_file() or path.stat().st_nlink > 1):
            raise ValueError(f"Expected a regular, unlinked output file for {name}")
    for name, data in files.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return files


def upload_private(files: dict[str, bytes]) -> None:
    """Upload only the audited bytes, never the contents of an arbitrary folder."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi(endpoint="https://huggingface.co")
    try:
        info = api.space_info(repo_id=REPO_ID)
    except RepositoryNotFoundError as error:
        if getattr(error.response, "status_code", None) != 404:
            raise
        api.create_repo(repo_id=REPO_ID, repo_type="space", space_sdk="static", private=True)
        info = api.space_info(repo_id=REPO_ID)
    if info.id != REPO_ID or info.private is not True or info.sdk != "static":
        raise RuntimeError("Upload requires the designated private static Space")
    remote_existing = set(api.list_repo_files(REPO_ID, repo_type="space"))
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=files[name]) for name in sorted(files)
    ]
    for stale in sorted(remote_existing - set(files) - {".gitattributes"}):
        operations.append(CommitOperationDelete(path_in_repo=stale))
    api.create_commit(
        repo_id=REPO_ID,
        repo_type="space",
        operations=operations,
        parent_commit=info.sha,
        commit_message="Update Halo technical writeups and Clause Check walkthrough",
    )
    api.super_squash_history(
        repo_id=REPO_ID,
        repo_type="space",
        commit_message="Initial release of Litil Clause Check and Halo 1.3.0 technical writeups",
    )
    live = set(api.list_repo_files(REPO_ID, repo_type="space"))
    orphans = [lf for lf in api.list_lfs_files(REPO_ID, repo_type="space") if lf.filename not in live]
    if orphans:
        api.permanently_delete_lfs_files(REPO_ID, orphans, rewrite_history=True, repo_type="space")
    info = api.space_info(repo_id=REPO_ID)
    if info.private is not True:
        raise RuntimeError(f"CRITICAL: {REPO_ID} is not private after upload!")
    commits = api.list_repo_commits(REPO_ID, repo_type="space")
    print(f"Uploaded to private Space {REPO_ID}: private={info.private} commits={len(commits)} head={info.sha} purged_lfs={len(orphans)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for the static Space")
    parser.add_argument("--upload", action="store_true", help=f"Upload only to the private Space {REPO_ID}")
    args = parser.parse_args()
    files = build(args.out_dir)
    pages = sum(name.endswith(".html") for name in files)
    captions = "included" if f"demo/{VIDEO}.vtt" in files else "no VTT found"
    print(f"Built {pages} HTML pages in {args.out_dir} with 0 audit violations. Captions: {captions}.")
    if args.upload:
        upload_private(files)


if __name__ == "__main__":
    main()
