#!/usr/bin/env python3
"""Rewrite the 7-track optimization tables from the certified submission.yaml on each private branch.

Reads `competition/submission.yaml` with read-only `git --no-optional-locks show <ref>:...` so it never
touches the worktrees, then replaces the table rows in the README, the competition writeup, the Lovable
build prompt and the local workbench page.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_DOWN
import json
from pathlib import Path
import re
import subprocess

import yaml

ROOT = Path(__file__).resolve().parent.parent
LITIL_SRC = ROOT.parent
WRITEUP_BASE = "https://narcolepticchicken-litil-halo-writeups.static.hf.space"

# (track, worktree, git ref, workload label)
TRACKS: list[tuple[str, str, str, str]] = [
    ("opt-gemma", "halo-opt-gemma", "origin/opt-gemma", "Tokenization, text-tokens/s"),
    ("opt-gpt-oss", "halo-opt-gpt-oss", "origin/opt-gpt-oss", "Data processing, rows/s"),
    ("opt-mistral", "halo-opt-mistral", "origin/opt-mistral", "Data processing, rows/s"),
    ("opt-inkling", "halo-opt-inkling", "origin/opt-inkling", "Supervised fine-tuning, tokens/s/GPU"),
    ("opt-hf", "halo-opt-hf", "origin/opt-hf", "Reinforcement training, samples/s/GPU"),
    ("opt-meta", "halo-opt-meta", "origin/opt-meta", "Supervised fine-tuning, tokens/s/GPU"),
    ("opt-nemotron", "halo-opt-nemotron", "origin/opt-nemotron", "Reinforcement training, tokens/s/GPU"),
]


def _git_show(worktree: str, ref: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(LITIL_SRC / worktree), "show", f"{ref}:{rel_path}"],
        text=True,
    )


def _manifest(worktree: str, ref: str) -> dict:
    return yaml.safe_load(_git_show(worktree, ref, "competition/submission.yaml"))


def _artifacts(worktree: str, ref: str, m: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for rel in m.get("artifacts") or []:
        if isinstance(rel, str) and rel.endswith(".json") and "recordings/" not in rel:
            try:
                out[rel] = json.loads(_git_show(worktree, ref, rel))
            except subprocess.CalledProcessError:
                pass
    return out


def _trunc(val: float, digits: int = 4) -> str:
    q = Decimal("10") ** (-digits)
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_DOWN))


def _num(v: float) -> str:
    if v >= 100:
        if abs(round(v, 2) - round(v, 1)) > 1e-6:
            return f"{v:,.2f}"
        return f"{v:,.1f}"
    return f"{v:g}"


def _certified_gain(r: dict, artifacts: dict[str, dict]) -> str:
    """Use the compare.py verdict gain recorded in `conditions` or primary receipt without rounding up."""
    cond = str(r.get("conditions") or "")
    m = re.search(r"gain\s+([0-9]+\.[0-9]+)", cond)
    if m:
        return m.group(1)
    m2 = re.search(r"([0-9]+\.[0-9]+)x\s+\(\+[0-9]+\.[0-9]+%\)", cond)
    if m2:
        return m2.group(1)
    for doc in artifacts.values():
        if isinstance(doc.get("verdict"), dict) and doc["verdict"].get("gain"):
            return _trunc(float(doc["verdict"]["gain"]), 4)
    return _trunc(float(r["value"]) / float(r["baseline"]), 4)


def _other(track: str, m: dict, artifacts: dict[str, dict]) -> str:
    pts = (m.get("result") or {}).get("points") or []
    if track == "opt-gemma":
        dp = artifacts.get("competition/gemma4_data_processing_result.json") or {}
        if dp.get("points") and (dp.get("verdict") or {}).get("gain"):
            p0 = dp["points"][0]
            return (
                f"Whole pinned text sample; data processing rose from {round(float(p0['base_rate']), 1):,.1f} to "
                f"{round(float(p0['head_rate']), 1):,.1f} rows/s at {_trunc(float(dp['verdict']['gain']), 4)}x."
            )
        return "Whole pinned text sample."
    if track == "opt-gpt-oss":
        tok = artifacts.get("competition/gpt_oss_tokenization_result.json") or {}
        ws = artifacts.get("competition/gpt_oss_weight_sync_result.json") or {}
        parts = []
        if (tok.get("verdict") or {}).get("gain"):
            parts.append(f"Tokenization reached {_trunc(float(tok['verdict']['gain']), 4)}x on 16 CPUs")
        if ws.get("points") and (ws.get("verdict") or {}).get("gain"):
            wp0 = ws["points"][0]
            parts.append(
                f"on 3x H200, weight sync rose from {float(wp0['base_rate']):.2f} to {float(wp0['head_rate']):.2f} syncs/s "
                f"at {_trunc(float(ws['verdict']['gain']), 4)}x"
            )
        return "; ".join(parts) + "." if parts else "Whole pinned text sample."
    if track == "opt-mistral":
        tok = artifacts.get("competition/mistral_small_4_tokenization_result.json") or {}
        gb = artifacts.get("competition/ministral_grpo_benchmark.json") or {}
        parts = []
        if (tok.get("verdict") or {}).get("gain"):
            parts.append(f"Tokenization reached {_trunc(float(tok['verdict']['gain']), 4)}x on 16 CPUs")
        e2e = gb.get("end_to_end_offline_grpo") or {}
        b16 = (e2e.get("batch_16") or {}).get("window_6_to_15") or {}
        b8 = (e2e.get("batch_8") or {}).get("window_6_to_15") or {}
        b1 = (e2e.get("batch_1") or {}).get("window_6_to_15") or {}
        if b16 and b8 and b1:
            geo = _trunc((float(b16["tokens_speedup"]) * float(b8["tokens_speedup"]) * float(b1["tokens_speedup"])) ** (1.0 / 3.0), 4)
            parts.append(f"Ministral-3-8B training reached a {geo}x geometric mean on 1x H200")
        return "; ".join(parts) + "." if parts else "Whole pinned text sample."
    if track == "opt-hf" and len(pts) == 2:
        a, b = pts
        q = artifacts.get("competition/qwen3_4b_offline_grpo_result.json") or {}
        qpts = q.get("points") or []
        sp_a = _trunc(float(qpts[0]["speedup"]), 4) if len(qpts) >= 2 else _trunc(float(a["value"]) / float(a["baseline"]), 4)
        sp_b = _trunc(float(qpts[1]["speedup"]), 4) if len(qpts) >= 2 else _trunc(float(b["value"]) / float(b["baseline"]), 4)
        return (
            f"{a['baseline']:g} to {a['value']:g} at `6144x1` for {sp_a}x and "
            f"{b['baseline']:g} to {b['value']:g} at `6144x8` for {sp_b}x."
        )
    if track == "opt-inkling":
        sec = artifacts.get("competition/inkling2_data_processing_result.json") or {}
        sg = _trunc(float(sec["verdict"]["gain"]), 4) if (sec.get("verdict") or {}).get("gain") else ""
        tail = f", plus {sg}x on 16 CPUs" if sg else ""
        return f"Geometric mean across 7 paired shapes from 1k to 8k tokens; unlocked 16k and 32k shapes{tail}."
    if track == "opt-meta":
        sec = artifacts.get("competition/muse_spark_data_processing_result.json") or {}
        sg = _trunc(float(sec["verdict"]["gain"]), 4) if (sec.get("verdict") or {}).get("gain") else ""
        tail = f", plus {sg}x on 16 CPUs" if sg else ""
        return f"Geometric mean across 9 paired shapes from 1k to 16k tokens; unlocked `32768x1` at 5,035.6 tokens/s/GPU{tail}."
    if track == "opt-nemotron":
        tok = artifacts.get("competition/nemotron_3_5_lightning_tokenization_cpu16_result.json") or {}
        dp = artifacts.get("competition/nemotron_3_5_lightning_data_processing_cpu16_result.json") or {}
        if (tok.get("verdict") or {}).get("gain") and (dp.get("verdict") or {}).get("gain"):
            return (
                f"Measured at `6144x2`; 16-CPU tokenization reached {_trunc(float(tok['verdict']['gain']), 4)}x and "
                f"data processing reached {_trunc(float(dp['verdict']['gain']), 4)}x."
            )
        return "Measured at `6144x2`."
    return "Whole pinned text sample."


def build_rows() -> list[dict]:
    rows = []
    for track, wt, ref, workload in TRACKS:
        m = _manifest(wt, ref)
        r = m["result"]
        arts = _artifacts(wt, ref, m)
        run = m.get("run") or {}
        hw_raw = str(run.get("hardware") or "").strip()
        hw = f"{run.get('gpus', 1)}x {hw_raw}" if hw_raw else "16 CPUs"
        sp_str = _certified_gain(r, arts)
        rows.append(
            {
                "track": track,
                "model": (m.get("extra") or {}).get("model", ""),
                "hw": hw,
                "workload": workload,
                "base": float(r["baseline"]),
                "value": float(r["value"]),
                "speedup": float(sp_str),
                "speedup_str": sp_str,
                "other": _other(track, m, arts),
            }
        )
    rows.sort(key=lambda x: x["speedup"], reverse=True)
    return rows


def md_row(r: dict, with_other: bool = True) -> str:
    cells = [
        f"[{r['track']}]({WRITEUP_BASE}/{r['track']}.html)",
        f"`{r['model']}`",
        r["hw"],
        r["workload"],
        _num(r["base"]),
        _num(r["value"]),
        f"{r['speedup_str']}x",
    ]
    if with_other:
        cells.append(r["other"])
    return "| " + " | ".join(cells) + " |"


def html_rows(rows: list[dict]) -> str:
    out = []
    for i, r in enumerate(rows, 1):
        unit = r["workload"].split(", ", 1)[-1]
        out.append(
            "                <tr>\n"
            f"                  <td><strong>{i}. {r['model'].split('/')[-1]} {r['workload'].split(',')[0].lower()} on {r['hw']}</strong></td>\n"
            f"                  <td class=\"mono-text\">{_num(r['base'])} {unit}</td>\n"
            f"                  <td class=\"mono-text\">{_num(r['value'])} {unit}</td>\n"
            f"                  <td class=\"mono-text\"><strong>{r['speedup_str']}x</strong></td>\n"
            "                </tr>"
        )
    return "\n".join(out)


def replace_md_table_rows(text: str, rows: list[dict], with_other: bool) -> str:
    lines = text.splitlines()
    by_track = {r["track"]: r for r in rows}
    out = []
    emitted_block = False
    for ln in lines:
        m = re.match(r"^\| \[(opt-[a-z-]+)\]\(", ln)
        if m and m.group(1) in by_track:
            if not emitted_block:
                for r in rows:
                    out.append(md_row(r, with_other=with_other))
                emitted_block = True
        else:
            emitted_block = False
            out.append(ln)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rows = build_rows()
    for r in rows:
        print(md_row(r))
    if args.dry_run:
        return 0

    for rel in ("README.md", "docs/COMPETITION_WRITEUP.md", "docs/LOVABLE_FINAL_PROMPT_AND_GITHUB_SYNC.md"):
        p = ROOT / rel
        p.write_text(replace_md_table_rows(p.read_text(encoding="utf-8"), rows, with_other=True), encoding="utf-8")
        print(f"updated {rel}")

    idx = ROOT / "web" / "index.html"
    t = idx.read_text(encoding="utf-8")
    new_t, n = re.subn(
        r'(<table class="clearance-table" id="halo-speedups-table">.*?<tbody>\n)(.*?)(\n\s*</tbody>)',
        lambda m: m.group(1) + html_rows(rows) + m.group(3),
        t,
        count=1,
        flags=re.DOTALL,
    )
    if n != 1:
        raise SystemExit("halo-speedups-table not found in web/index.html")
    idx.write_text(new_t, encoding="utf-8")
    print("updated web/index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
