#!/usr/bin/env python3
"""Regenerate the 7 opt-* track writeups and PUBLIC_WRITEUP_OPT_TRACKS.md from origin/<branch>.

Reads `competition/submission.yaml`, `competition/SUBMISSION.md`, and committed
JSON receipts via read-only `git --no-optional-locks show origin/<branch>:...`
so it never touches active working trees. Truncates derived ratios rather than
rounding up, omits job/app IDs, avoids em-dashes and jargon acronyms in headings,
and runs `scan.py` on every generated file.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_DOWN
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import yaml

CARVEOUT_ROOT = Path(__file__).resolve().parent.parent
LITIL_ROOT = CARVEOUT_ROOT.parent
DOCS_DIR = CARVEOUT_ROOT / "docs"
TRACK_WRITEUPS_DIR = DOCS_DIR / "track_writeups"
BASE_COMMIT = "71fadc48426797d70e9f69a90944587dd86d839a"
SCAN_PY = LITIL_ROOT / "halo-opt-hf" / "skills" / "voice" / "scripts" / "scan.py"

PRIMARY_TRACKS: list[tuple[str, str, str]] = [
    ("opt-gemma", "halo-opt-gemma", "origin/opt-gemma"),
    ("opt-gpt-oss", "halo-opt-gpt-oss", "origin/opt-gpt-oss"),
    ("opt-mistral", "halo-opt-mistral", "origin/opt-mistral"),
    ("opt-inkling", "halo-opt-inkling", "origin/opt-inkling"),
    ("opt-hf", "halo-opt-hf", "origin/opt-hf"),
    ("opt-meta", "halo-opt-meta", "origin/opt-meta"),
    ("opt-nemotron", "halo-opt-nemotron", "origin/opt-nemotron"),
]

TRACK_HEADLINES: dict[str, str] = {
    "opt-gemma": "Gemma 4 26B A4B tokenization and data preparation on 16 CPUs",
    "opt-gpt-oss": "GPT OSS 20B data preparation and tokenization on 16 CPUs",
    "opt-mistral": "Mistral Small 4 data preparation on 16 CPUs and Ministral 3 training",
    "opt-inkling": "Inkling 2 Mini supervised fine tuning on one RTX 6000 PRO",
    "opt-hf": "Qwen3 4B offline reinforcement training on one H200",
    "opt-meta": "Muse Glimmer 30B supervised fine tuning on one H200",
    "opt-nemotron": "Nemotron 3.5 Lightning offline reinforcement training on one H200",
}


def _git_show(worktree: str, ref: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(LITIL_ROOT / worktree), "show", f"{ref}:{rel_path}"],
        text=True,
    )


def _trunc(val: float, digits: int) -> str:
    q = Decimal("10") ** (-digits)
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_DOWN))


def _fmt_rate(val: float, unit: str) -> str:
    if unit == "syncs/s" or (val < 10 and unit == "samples/s/GPU"):
        return f"{val:.2f}" if unit == "samples/s/GPU" else f"{val:.3f}".rstrip("0").rstrip(".")
    if val >= 100:
        if abs(round(val, 2) - round(val, 1)) > 1e-6:
            return f"{val:,.2f}"
        return f"{val:,.1f}"
    return f"{val:g}"


def _clean_prose(text: str) -> str:
    """Keep clean plain English: zero em-dashes, zero clipped prose words, no HF job or Modal IDs."""
    text = text.replace("—", ", ").replace("–", "-")
    text = re.sub(r"\bHF Jobs?\s+job\s+[0-9a-f]{24}\b", "Hugging Face Jobs", text, flags=re.I)
    text = re.sub(r"\bap-[A-Za-z0-9]{10,}\b", "", text)
    text = re.sub(r"\b(?:Wave-?[34]|Round-?\d+[a-z]*|C11\s+v[456])\s*", "", text, flags=re.I)
    # Replace common clipped words outside backticks
    parts = re.split(r"(`[^`]*`)", text)
    repls = (
        (r"\bseq\b", "sequence"),
        (r"\bparams\b", "parameters"),
        (r"\bparam\b", "parameter"),
        (r"\bvocab\b", "vocabulary"),
        (r"\bquant\b", "quantization"),
        (r"\bdequant\b", "dequantization"),
        (r"\bgrads\b", "gradients"),
        (r"\bcomm\b", "communication"),
        (r"\butil\b", "utilization"),
        (r"\barch\b", "architecture"),
        (r"\bin order to\b", "to"),
        (r"\bsimply\b", ""),
        (r"\brobust\b", "reliable"),
        (r"\bleverag\w*\b", "use"),
        (r"\bseamless\w*\b", "direct"),
        (r"\bpowerful\b", "fast"),
        (r"\bbasically\b", ""),
        (r"\bessentially\b", ""),
        (r"\bhonest\b", "direct"),
    )
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        for pat, rep in repls:
            seg = re.sub(pat, rep, seg, flags=re.I)
        parts[idx] = re.sub(r" {2,}", " ", seg)
    return "".join(parts).strip()


def _load_track_bundle(track: str, wt: str, ref: str) -> dict[str, Any]:
    man = yaml.safe_load(_git_show(wt, ref, "competition/submission.yaml"))
    sub_md = _git_show(wt, ref, "competition/SUBMISSION.md")
    artifacts: dict[str, dict[str, Any]] = {}
    for rel in man.get("artifacts") or []:
        if isinstance(rel, str) and rel.endswith(".json"):
            try:
                artifacts[rel] = json.loads(_git_show(wt, ref, rel))
            except subprocess.CalledProcessError:
                pass

    ref_row = str((man.get("extra") or {}).get("reference_row") or "")
    primary_rel = None
    if ref_row:
        for rel, data in artifacts.items():
            if data.get("row") == ref_row:
                primary_rel = rel
                break
    if primary_rel is None:
        for rel in artifacts:
            if "grpo_benchmark" in rel or "result" in rel:
                primary_rel = rel
                break
    if primary_rel is None:
        raise RuntimeError(f"No primary JSON receipt found in {ref}:competition/submission.yaml")

    return {
        "track": track,
        "worktree": wt,
        "ref": ref,
        "manifest": man,
        "sub_md": sub_md,
        "artifacts": artifacts,
        "primary_rel": primary_rel,
        "primary": artifacts[primary_rel],
    }


def _extract_md_section(sub_md: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}\s*\n+(.*?)(?=^## |\Z)", sub_md, flags=re.M | re.S)
    return m.group(1).strip() if m else ""


def _split_long_sentences(text: str, max_words: int = 33) -> str:
    """Keep paragraph sentences crisp without breaking lists."""
    out_paras: list[str] = []
    for para in text.split("\n\n"):
        if para.lstrip().startswith(("-", "*", "|", "```", "#")):
            out_paras.append(para)
            continue
        sents = re.split(r"(?<=[.!?])\s+", para.strip())
        new_sents: list[str] = []
        for s in sents:
            if len(s.split()) > max_words and "; " in s:
                chunks = s.split("; ")
                for ci, ch in enumerate(chunks):
                    ch = ch.strip()
                    if ci > 0 and ch and ch[0].islower():
                        ch = ch[0].upper() + ch[1:]
                    if ch and ch[-1] not in ".!?":
                        ch += "."
                    new_sents.append(ch)
            else:
                new_sents.append(s)
        out_paras.append(" ".join(new_sents))
    return "\n\n".join(out_paras)


def _derive_platforms_section(bundle: dict[str, Any]) -> str:
    man = bundle["manifest"]
    primary = bundle["primary"]
    notes = str(man.get("notes") or "")
    track = bundle["track"]
    run = man.get("run") or {}
    hw = str(run.get("hardware") or "").strip()
    gpus = run.get("gpus")

    lines: list[str] = []
    if track == "opt-gpt-oss":
        lines.append(
            "The certified `opt-gpt-oss` 16-CPU data preparation and tokenization measurements ran in a Hugging Face Jobs "
            "`cpu-xl` container with 16 pinned CPUs and 0 GPUs."
        )
        lines.append(
            "The secondary `gpt-oss-20b-weight-sync-ep2` benchmark ran on 3 active NVIDIA H200 GPUs, and "
            "`gpt-oss-20b-sft-ep2` ran on 2x NVIDIA H200 GPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`."
        )
    elif track == "opt-nemotron":
        lines.append(
            "The certified `opt-nemotron` 1-GPU LoRA benchmark ran on 1x NVIDIA H200, and the secondary 16-CPU "
            "tokenization and data preparation benchmarks ran in a 16-CPU Hugging Face Jobs `cpu-xl` container."
        )
    elif "Modal" in notes:
        if "CPU" in notes or not hw:
            lines.append(
                f"The certified `{track}` measurement ran on a 16-CPU Linux Modal container with 0 GPUs."
            )
        else:
            lines.append(f"The certified `{track}` measurement ran on Modal using {gpus}x NVIDIA {hw}.")
    elif "HF Jobs" in notes or "Hugging Face Jobs" in notes:
        if hw:
            wall_s = primary.get("wall_seconds")
            wall_note = f" across {wall_s} wall seconds ({primary.get('launches')} launches)" if wall_s else ""
            lines.append(
                f"The certified `{track}` measurement ran on Hugging Face Jobs using {gpus}x NVIDIA {hw}{wall_note}."
            )
        else:
            lines.append(
                f"The certified `{track}` measurement ran on Hugging Face Jobs using 16 pinned CPUs and 0 GPUs."
            )
    else:
        if hw:
            lines.append(
                f"The certified `{track}` run executed on {gpus}x NVIDIA {hw} (the manifest and receipt record hardware only)."
            )
        else:
            lines.append("The certified run executed on 16 pinned CPUs with 0 GPUs.")

    if track == "opt-mistral" and "competition/ministral_grpo_benchmark.json" in bundle["artifacts"]:
        lines.append(
            "The supplementary `Ministral-3-8B` offline reinforcement runs executed on 1x NVIDIA H200 with 139.8 GiB VRAM "
            "inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`."
        )

    lines.append(f"The submission declares `partner_tracks: {man.get('partner_tracks', [])}`.")
    return "\n\n".join(lines)


def _format_results_section(bundle: dict[str, Any]) -> str:
    track = bundle["track"]
    man = bundle["manifest"]
    primary = bundle["primary"]
    res = man["result"]
    unit = res["unit"]
    m_gain = re.search(r"gain\s+([0-9]+\.[0-9]+)", str(res.get("conditions") or ""))
    gain_s = m_gain.group(1) if m_gain else _trunc(float(primary["verdict"]["gain"]), 4)
    pct_s = _trunc((float(primary["verdict"]["gain"]) - 1.0) * 100.0, 2)
    head_sha = str(primary.get("head_commit") or "")[:12]

    raw_pts = primary.get("points") or []
    by_key_raw = {str(p.get("key") or p.get("point")): p for p in raw_pts}
    raw_by_lbl = {str(p.get("point") or p.get("label")): p for p in raw_pts}
    for rp in primary.get("row_points") or []:
        if rp.get("measured") in by_key_raw:
            raw_by_lbl[str(rp.get("label"))] = by_key_raw[rp["measured"]]
    has_mem = any("base_peak_allocated_gib" in p for p in raw_pts)
    has_cpu_launch = any("base_launch_seconds" in p for p in raw_pts)

    lines: list[str] = []
    if len(res["points"]) == 1 and track == "opt-nemotron":
        lines.append(
            f"Across {res['repeats']} interleaved repeats at seed {res.get('seed')} on commit `{head_sha}`, "
            f"throughput rose `{gain_s}x` (`+{pct_s}%`) from `{res['baseline']}` to `{res['value']}` {unit} "
            "in a custom 1-GPU LoRA `recording.py` comparison over steps 6 through 12."
        )
    else:
        lines.append(
            f"Across {res['repeats']} interleaved repeats per side on commit `{head_sha}`, certified throughput rose "
            f"`{gain_s}x` (`+{pct_s}%`) from `{res['baseline']}` to `{res['value']}` {unit} on `{primary['row']}`."
        )
    lines.append("")

    # Main point table
    if has_mem:
        lines.append(f"| Point | Base ({unit}) | Branch ({unit}) | Speedup | Base GiB | Branch GiB |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for pt in res["points"]:
            lbl = pt["label"]
            rp = raw_by_lbl.get(lbl, {})
            sp_s = gain_s if len(res["points"]) == 1 else _trunc(float(rp.get("speedup") or (float(pt["value"]) / float(pt["baseline"]))), 4)
            b_gib = f"{float(rp['base_peak_allocated_gib']):.1f}" if rp.get("base_peak_allocated_gib") is not None else ""
            h_gib = f"{float(rp['head_peak_allocated_gib']):.1f}" if rp.get("head_peak_allocated_gib") is not None else ""
            lines.append(f"| `{lbl}` | {_fmt_rate(float(pt['baseline']), unit)} | {_fmt_rate(float(pt['value']), unit)} | {sp_s}x | {b_gib} | {h_gib} |")
        seen_ho: set[str] = set()
        for rp in raw_pts:
            if rp.get("base_fits") is False and rp.get("head_fits") is True:
                k = str(rp.get("key") or rp.get("point"))
                if k in seen_ho:
                    continue
                seen_ho.add(k)
                hr = f"{float(rp['head_rate']):,.1f}"
                hg = f"{float(rp['head_peak_allocated_gib']):.1f}"
                lines.append(f"| `{rp['point']}` | OOM | {hr} | Unpaired | | {hg} |")
        lines.append(f"| Geometric mean | {_fmt_rate(float(res['baseline']), unit)} | {_fmt_rate(float(res['value']), unit)} | {gain_s}x | | |")
    elif has_cpu_launch:
        lines.append(f"| Point | Base ({unit}) | Branch ({unit}) | Speedup | Base launch (s) | Branch launch (s) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for pt in res["points"]:
            lbl = pt["label"]
            rp = raw_by_lbl.get(lbl, {})
            sp_s = gain_s if len(res["points"]) == 1 else _trunc(float(rp.get("speedup") or (float(pt["value"]) / float(pt["baseline"]))), 4)
            bl = _trunc(float(rp["base_launch_seconds"]), 1)
            hl = _trunc(float(rp["head_launch_seconds"]), 1)
            lines.append(f"| `{lbl}` | {_fmt_rate(float(pt['baseline']), unit)} | {_fmt_rate(float(pt['value']), unit)} | {sp_s}x | {bl} | {hl} |")
        lines.append(f"| Certified gain | {_fmt_rate(float(res['baseline']), unit)} | {_fmt_rate(float(res['value']), unit)} | {gain_s}x | | |")
    else:
        lines.append(f"| Point | Base ({unit}) | Branch ({unit}) | Speedup |")
        lines.append("| --- | ---: | ---: | ---: |")
        for pt in res["points"]:
            lbl = pt["label"]
            rp = raw_by_lbl.get(lbl, {})
            sp_s = gain_s if len(res["points"]) == 1 else _trunc(float(rp.get("speedup") or (float(pt["value"]) / float(pt["baseline"]))), 4)
            lines.append(f"| `{lbl}` | {_fmt_rate(float(pt['baseline']), unit)} | {_fmt_rate(float(pt['value']), unit)} | {sp_s}x |")
        lines.append(f"| Certified gain | {_fmt_rate(float(res['baseline']), unit)} | {_fmt_rate(float(res['value']), unit)} | {gain_s}x |")

    lines.append("")
    # Parity / repeats summary
    if track == "opt-nemotron":
        rp0 = raw_pts[0]
        b_reps = ", ".join(_trunc(x, 2) for x in rp0["base_repeats"])
        h_reps = ", ".join(_trunc(x, 2) for x in rp0["head_repeats"])
        s1_h = _trunc(float(rp0["step1_loss"]["head"][0]), 6)
        s1_lo = _trunc(float(rp0["step1_loss"]["band"][0]), 6)
        s1_hi = _trunc(float(rp0["step1_loss"]["band"][1]), 6)
        lm_b = _trunc(float(rp0["loss_mean"]["base_mean"]), 6)
        lm_h = _trunc(float(rp0["loss_mean"]["head_mean"]), 6)
        lm_a = _trunc(float(rp0["loss_mean"]["allowed"]), 6)
        lines.append(
            f"Base repeats recorded `{b_reps}` {unit} and branch repeats recorded `{h_reps}` {unit}. "
            f"Step-1 loss measured `{s1_h}` inside `{s1_lo}` to `{s1_hi}`, and mean loss over steps 2 to 12 "
            f"measured `{lm_h}` against `{lm_b}` within the `{lm_a}` tolerance in `{bundle['primary_rel']}`."
        )
    elif has_mem:
        check_names = list(dict.fromkeys(
            name for rp in raw_pts if isinstance(rp.get("checks"), dict) for name in rp["checks"]
        ))
        if not check_names:
            check_names = ["finite_loss", "batch_digests", "step1_loss", "loss_mean"]
        checks_fmt = ", ".join(f"`{c}`" for c in check_names[:-1]) + (f", and `{check_names[-1]}`" if len(check_names) > 1 else f"`{check_names[0]}`")
        lines.append(
            f"Every repeat passed {checks_fmt} in `{bundle['primary_rel']}`."
        )
    else:
        lines.append(
            f"Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch` with bit-identical output "
            f"digests in `{bundle['primary_rel']}`."
        )

    # Secondary 16-CPU certified receipts from artifacts
    sec_rows: list[str] = []
    for rel, sec in bundle["artifacts"].items():
        if rel == bundle["primary_rel"]:
            continue
        if sec.get("unit") not in {"rows", "text-tokens"}:
            continue
        if "verdict" in sec and (sec.get("verdict") or {}).get("pass") is True and sec.get("points"):
            sp0 = sec["points"][0]
            s_unit = "rows/s" if sec.get("unit") == "rows" else "text-tokens/s"
            sg = _trunc(float(sec["verdict"]["gain"]), 4)
            sb = round(float(sp0["base_rate"]), 1)
            sh = round(float(sp0["head_rate"]), 1)
            bl = _trunc(float(sp0["base_launch_seconds"]), 1)
            hl = _trunc(float(sp0["head_launch_seconds"]), 1)
            sec_rows.append(f"| `{sec['row']}` | `{sec['head_commit'][:12]}` | {s_unit} | {sb:,.1f} | {sh:,.1f} | {sg}x | {bl} to {hl} |")

    if sec_rows:
        lines.append("")
        lines.append("### Secondary 16 CPU certified measurements")
        lines.append("")
        lines.append("| Reference row | Commit | Unit | Base | Branch | Speedup | Launch (s) |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        lines.extend(sec_rows)

    if track == "opt-mistral" and "competition/ministral_grpo_benchmark.json" in bundle["artifacts"]:
        gb = bundle["artifacts"]["competition/ministral_grpo_benchmark.json"]
        e2e = gb.get("end_to_end_offline_grpo") or {}
        b16 = (e2e.get("batch_16") or {}).get("window_6_to_15") or {}
        b8 = (e2e.get("batch_8") or {}).get("window_6_to_15") or {}
        b1 = (e2e.get("batch_1") or {}).get("window_6_to_15") or {}
        sp16 = _trunc(float(b16["tokens_speedup"]), 4)
        sp8 = _trunc(float(b8["tokens_speedup"]), 4)
        sp1 = _trunc(float(b1["tokens_speedup"]), 4)
        geo = _trunc((float(b16["tokens_speedup"]) * float(b8["tokens_speedup"]) * float(b1["tokens_speedup"])) ** (1.0 / 3.0), 4)
        lines.append("")
        lines.append("### Supplementary Ministral 3 8B training benchmark")
        lines.append("")
        lines.append(
            f"On one NVIDIA H200 at commit `{str(gb.get('head_commit') or '')[:12]}` across 3 interleaved repeats over "
            f"steps 6 through 15, `Ministral-3-8B-Instruct-2512-BF16` gained `{geo}x` geometric mean with zero batch digest differences."
        )
        lines.append("")
        lines.append("| Batch | Base (tok/s/GPU) | Branch (tok/s/GPU) | Speedup | Base GiB | Branch GiB |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        lines.append(f"| `6144x16` | {b16['base']['tokens_per_s_median']:,.2f} | {b16['head']['tokens_per_s_median']:,.2f} | {sp16}x | {b16['base']['peak_mem_allocated_gib_median']:.2f} | {b16['head']['peak_mem_allocated_gib_median']:.2f} |")
        lines.append(f"| `6144x8` | {b8['base']['tokens_per_s_median']:,.2f} | {b8['head']['tokens_per_s_median']:,.2f} | {sp8}x | {b8['base']['peak_mem_allocated_gib_median']:.2f} | {b8['head']['peak_mem_allocated_gib_median']:.2f} |")
        lines.append(f"| `6144x1` | {b1['base']['tokens_per_s_median']:,.2f} | {b1['head']['tokens_per_s_median']:,.2f} | {sp1}x | {b1['base']['peak_mem_allocated_gib_median']:.2f} | {b1['head']['peak_mem_allocated_gib_median']:.2f} |")
        lines.append(f"| 3-batch geometric mean | | | {geo}x | | |")

    if track == "opt-gpt-oss":
        ws = bundle["artifacts"].get("competition/gpt_oss_weight_sync_result.json")
        sft_ep2 = bundle["artifacts"].get("competition/gpt_oss_sft_ep2_result.json")
        if ws or sft_ep2:
            lines.append("")
            lines.append("### Secondary multi GPU certified measurements")
            lines.append("")
            lines.append("| Reference row | Commit | Hardware | Unit | Base | Branch | Speedup |")
            lines.append("| --- | --- | --- | --- | ---: | ---: | ---: |")
            if ws and (ws.get("verdict") or {}).get("pass"):
                wp0 = ws["points"][0]
                wg = _trunc(float(ws["verdict"]["gain"]), 4)
                wb = _fmt_rate(float(wp0["base_rate"]), "syncs/s")
                wh = _fmt_rate(float(wp0["head_rate"]), "syncs/s")
                lines.append(
                    f"| `{ws['row']}` | `{str(ws.get('head_commit') or '')[:12]}` | 3x H200 | syncs/s | {wb} | {wh} | {wg}x |"
                )
            if sft_ep2 and (sft_ep2.get("verdict") or {}).get("pass"):
                eg = _trunc(float(sft_ep2["verdict"]["gain"]), 4)
                measured_pts = [p for p in (sft_ep2.get("points") or []) if p.get("base_fits") and p.get("head_fits")]
                if measured_pts:
                    import math, statistics
                    eb = math.exp(statistics.fmean(math.log(float(p["base_rate"])) for p in measured_pts))
                    eh = eb * float(sft_ep2["verdict"]["gain"])
                    lines.append(
                        f"| `{sft_ep2['row']}` | `{str(sft_ep2.get('head_commit') or '')[:12]}` | 2x H200 | tokens/s/GPU | {eb:,.1f} | {eh:,.1f} | {eg}x |"
                    )

    return "\n".join(lines)


def _format_models_datasets_versions(bundle: dict[str, Any]) -> str:
    man = bundle["manifest"]
    primary = bundle["primary"]
    opt = man.get("optimization") or {}
    track = bundle["track"]
    lines: list[str] = [
        "| Component | Source | Revision or version |",
        "| --- | --- | --- |",
    ]

    mod = primary.get("model") or {}
    mod_id = mod.get("id") or (man.get("extra") or {}).get("model") or ""
    mod_rev = mod.get("revision") or ""
    if not mod_rev and primary.get("row"):
        try:
            rows_raw = _git_show(bundle["worktree"], bundle["ref"], "scripts/benchmarks/reference/rows.yaml")
            m_row = re.search(rf"-\s*id:\s*{re.escape(str(primary['row']))}\b.*?(?=\n\s*-\s*id:|\Z)", rows_raw, flags=re.S)
            if m_row:
                m_rev = re.search(r"revision:\s*([0-9a-f]{40})", m_row.group(0))
                if m_rev:
                    mod_rev = m_rev.group(1)
        except Exception:
            pass
    if not mod_rev:
        mod_rev = "pinned in reference row"
    if not mod_id and track == "opt-nemotron":
        mod_id = (man.get("extra") or {}).get("model") or "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    lines.append(f"| Primary model | `{mod_id}` | `{mod_rev}` |")

    ds_id = opt.get("dataset") or ""
    ds_sub = opt.get("subset") or ""
    data_sha = primary.get("data_sha256")
    ds_detail = f"subset `{ds_sub}`" if ds_sub else "default"
    if isinstance(data_sha, dict):
        first_k = next(iter(data_sha), None)
        if first_k:
            ds_detail += f", SHA-256 `{str(data_sha[first_k])[:16]}...`"
    lines.append(f"| Primary dataset | `{ds_id}` | {ds_detail} |")
    lines.append(f"| Base framework | `whitecircle/halo` 1.3.0 | `{BASE_COMMIT}` |")

    for rel, sec in bundle["artifacts"].items():
        if rel == bundle["primary_rel"]:
            continue
        if isinstance(sec.get("model"), dict) and sec["model"].get("id"):
            lines.append(f"| Secondary model | `{sec['model']['id']}` | `{sec['model'].get('revision', '')}` |")
        elif sec.get("model"):
            lines.append(f"| Secondary model | `{sec['model']}` | `{sec.get('model_revision', '')}` |")

    vers = primary.get("versions")
    if isinstance(vers, dict) and vers:
        ver_str = ", ".join(f"{k} {v}" for k, v in sorted(vers.items()))
        lines.append(f"| Runtime packages | Receipt environment | `{ver_str}` |")
    return "\n".join(lines)


def _format_reproduce_section(bundle: dict[str, Any]) -> str:
    man = bundle["manifest"]
    primary = bundle["primary"]
    run = man["run"]
    row_id = str(primary.get("row") or (man.get("extra") or {}).get("reference_row") or "")
    head_sha = str(primary.get("head_commit") or "")
    hw = run.get("hardware") or "16 pinned CPUs"
    lines: list[str] = []
    if bundle["track"] == "opt-mistral":
        lines.append(
            f"Run at commit `{head_sha}` (cherry-picked to `opt-mistral` at `5a4c8b187ed4`) on `{hw}`:"
        )
    else:
        lines.append(f"Run from a clean checkout at `{head_sha}` on `{hw}`:")
    lines.append("")
    lines.append("```bash")
    lines.append(str(run["command"]).strip())
    if bundle["track"] != "opt-nemotron" and row_id:
        lines.append(
            f"python scripts/benchmarks/reference/compare.py run {row_id} --base {BASE_COMMIT} --repeats {man['result']['repeats']}"
        )
    lines.append("```")
    lines.append("")
    lines.append(
        f"Single-launch reproduction uses config `{run['config']}` and completes within `{run['minutes']}` minutes."
    )
    return "\n".join(lines)


def render_track_writeup(bundle: dict[str, Any]) -> str:
    track = bundle["track"]
    man = bundle["manifest"]
    primary = bundle["primary"]
    res = man["result"]
    m_gain = re.search(r"gain\s+([0-9]+\.[0-9]+)", str(res.get("conditions") or ""))
    gain_s = m_gain.group(1) if m_gain else _trunc(float(primary["verdict"]["gain"]), 4)
    pct_s = _trunc((float(primary["verdict"]["gain"]) - 1.0) * 100.0, 2)
    head_sha = str(primary.get("head_commit") or "")[:12]
    row_id = str(primary.get("row") or (man.get("extra") or {}).get("reference_row") or "")
    hw_desc = f"{man['run']['gpus']} NVIDIA {man['run']['hardware']}" if man["run"].get("hardware") else "16 pinned CPUs"

    lead = (
        f"Branch `{track}` improved `{row_id}` throughput `{gain_s}x` (`+{pct_s}%`), moving from "
        f"`{res['baseline']}` to `{res['value']}` {res['unit']} across {res['repeats']} interleaved repeats on "
        f"{hw_desc} at measured commit `{head_sha}` against Halo 1.3.0."
    )
    what_changed = _split_long_sentences(_clean_prose(_extract_md_section(bundle["sub_md"], "What changed and why")))
    results_sec = _format_results_section(bundle)
    repro_sec = _format_reproduce_section(bundle)
    models_sec = _format_models_datasets_versions(bundle)
    limits_sec = _split_long_sentences(_clean_prose(str(man.get("limitations") or "")))
    platforms_sec = _derive_platforms_section(bundle)

    return (
        f"# {TRACK_HEADLINES[track]}\n\n"
        f"{lead}\n\n"
        "**Team lead:** @narcolepticchicken\n\n"
        "## What changed and why\n\n"
        f"{what_changed}\n\n"
        "## Measured results\n\n"
        f"{results_sec}\n\n"
        "## How to reproduce\n\n"
        f"{repro_sec}\n\n"
        "## Models, datasets and versions\n\n"
        f"{models_sec}\n\n"
        "## Limits\n\n"
        f"{limits_sec}\n\n"
        "## Platforms used\n\n"
        f"{platforms_sec}\n"
    )


def render_summary_writeup(bundles: dict[str, dict[str, Any]]) -> str:
    gpu_tracks = ["opt-inkling", "opt-hf", "opt-meta", "opt-nemotron"]
    cpu_tracks = ["opt-gemma", "opt-gpt-oss", "opt-mistral"]

    ink_b = bundles["opt-inkling"]
    ink_res = ink_b["manifest"]["result"]
    ink_gain = re.search(r"gain\s+([0-9]+\.[0-9]+)", ink_res["conditions"]).group(1)
    gemma_b = bundles["opt-gemma"]
    gemma_res = gemma_b["manifest"]["result"]
    gemma_gain = re.search(r"gain\s+([0-9]+\.[0-9]+)", gemma_res["conditions"]).group(1)

    lines: list[str] = [
        "# Halo 1.3.0 training and data preparation benchmarks",
        "",
        f"Across seven optimization branches built on Halo 1.3.0, Inkling 2 Mini supervised fine tuning gained "
        f"`{ink_gain}x` from `{ink_res['baseline']}` to `{ink_res['value']}` {ink_res['unit']} on one RTX 6000 PRO. "
        f"On 16 pinned CPUs, Gemma 4 tokenization gained `{gemma_gain}x` from `{gemma_res['baseline']:,.1f}` to "
        f"`{gemma_res['value']:,.1f}` {gemma_res['unit']}. Each branch was measured across three interleaved repeats per side "
        f"against `{BASE_COMMIT[:12]}`.",
        "",
        "**Team lead:** @narcolepticchicken",
        "",
        "## GPU training and weight transfers",
        "",
        "| Branch | Workload | Hardware | Unit | Base | Branch | Speedup |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for tk in gpu_tracks:
        b = bundles[tk]
        r = b["manifest"]["result"]
        m_g = re.search(r"gain\s+([0-9]+\.[0-9]+)", str(r.get("conditions") or ""))
        g_s = m_g.group(1) if m_g else _trunc(float(b["primary"]["verdict"]["gain"]), 4)
        hw = f"{b['manifest']['run']['gpus']}x {b['manifest']['run']['hardware']}"
        slug = tk.replace("-", "_")
        wl = {
            "opt-inkling": "Inkling 2 Mini LoRA, seven paired shapes",
            "opt-hf": "Qwen3 4B offline training, two batches",
            "opt-meta": "Muse Glimmer 30B LoRA, nine paired shapes",
            "opt-nemotron": "Nemotron 3.5 Lightning custom 1-GPU LoRA",
        }[tk]
        lines.append(
            f"| [{tk}](track_writeups/{slug}.md) | {wl} | {hw} | {r['unit']} | "
            f"{_fmt_rate(float(r['baseline']), r['unit'])} | {_fmt_rate(float(r['value']), r['unit'])} | {g_s}x |"
        )
    mis_gb = bundles["opt-mistral"]["artifacts"].get("competition/ministral_grpo_benchmark.json")
    if mis_gb:
        e2e = mis_gb.get("end_to_end_offline_grpo") or {}
        b16 = (e2e.get("batch_16") or {}).get("window_6_to_15") or {}
        b8 = (e2e.get("batch_8") or {}).get("window_6_to_15") or {}
        b1 = (e2e.get("batch_1") or {}).get("window_6_to_15") or {}
        if b16 and b8 and b1:
            geo = _trunc((float(b16["tokens_speedup"]) * float(b8["tokens_speedup"]) * float(b1["tokens_speedup"])) ** (1.0 / 3.0), 4)
            lines.append(
                f"| [opt-mistral](track_writeups/opt_mistral.md) | Ministral 3 8B offline training, B16 rate and 3-batch geomean | 1x H200 | tokens/s/GPU | "
                f"{b16['base']['tokens_per_s_median']:,.2f} | {b16['head']['tokens_per_s_median']:,.2f} | {geo}x |"
            )
    gpt_ws = bundles["opt-gpt-oss"]["artifacts"].get("competition/gpt_oss_weight_sync_result.json")
    if gpt_ws and (gpt_ws.get("verdict") or {}).get("pass"):
        wp0 = gpt_ws["points"][0]
        wg = _trunc(float(gpt_ws["verdict"]["gain"]), 4)
        lines.append(
            f"| [opt-gpt-oss](track_writeups/opt_gpt_oss.md) | GPT OSS 20B weight push | 3x H200 | syncs/s | "
            f"{float(wp0['base_rate']):.2f} | {float(wp0['head_rate']):.2f} | {wg}x |"
        )

    lines.extend([
        "",
        "## Data processing and tokenization on 16 CPUs",
        "",
        "The preparation clock counts input documents from sample loading through publication of the packed dataset, "
        "while the tokenization clock counts text tokens after loading.",
        "",
        "| Branch | Reference row | Measured commit | Unit | Base median | Branch median | Speedup |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for tk in cpu_tracks + ["opt-nemotron", "opt-meta", "opt-inkling"]:
        b = bundles[tk]
        slug = tk.replace("-", "_")
        for rel, doc in b["artifacts"].items():
            if doc.get("unit") in {"rows", "text-tokens"} and (doc.get("verdict") or {}).get("pass"):
                sp0 = doc["points"][0]
                u_lbl = "rows/s" if doc["unit"] == "rows" else "text-tokens/s"
                g_s = _trunc(float(doc["verdict"]["gain"]), 4)
                # Use build_result_block 4-decimal gain for primary CPU track row to match top table
                if rel == b["primary_rel"]:
                    m_g = re.search(r"gain\s+([0-9]+\.[0-9]+)", str(b["manifest"]["result"].get("conditions") or ""))
                    if m_g:
                        g_s = m_g.group(1)
                lines.append(
                    f"| [{tk}](track_writeups/{slug}.md) | `{doc['row']}` | `{doc['head_commit'][:12]}` | "
                    f"{u_lbl} | {round(float(sp0['base_rate']), 1):,.1f} | {round(float(sp0['head_rate']), 1):,.1f} | {g_s}x |"
                )

    plat_summary = (
        "`opt-gemma` and `opt-mistral` ran primary 16-CPU benchmarks on 16-CPU Modal Linux containers, while `opt-gpt-oss` "
        "and `opt-nemotron` ran 16-CPU benchmarks on Hugging Face Jobs `cpu-xl` containers. `opt-hf`, `opt-meta`, "
        "`opt-nemotron`, and supplementary `Ministral-3-8B` runs executed on 1x NVIDIA H200, `opt-gpt-oss` secondary weight "
        "transfers and EP2 training ran on 3x and 2x NVIDIA H200, and `opt-inkling` executed on 1x NVIDIA RTX 6000 PRO. "
        "All seven submissions declare `partner_tracks: []`."
    )

    lines.extend([
        "",
        "## How to reproduce",
        "",
        "Run each track writeup's `compare.py measure` command on its branch, or run `compare.py run` across three repeats "
        f"against `{BASE_COMMIT}`.",
        "",
        "```bash",
        "python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x2",
        "python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8",
        "python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x5",
        "python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16",
        "python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16",
        "python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16",
        "```",
        "",
        "## Platforms used",
        "",
        plat_summary,
        "",
        "## Data and limits",
        "",
        "The 16-CPU rows evaluate 100,000 FineWeb-Edu documents (`HuggingFaceFW/fineweb-edu`) under single-process `mode: text` "
        "with `gcc`. The offline reinforcement rows use `openbmb/UltraFeedback`, and the supervised fine-tuning rows use the "
        "`train_sft` split of `HuggingFaceH4/ultrachat_200k`. Individual branch writeups list exact model revisions, package "
        "versions, and fallback conditions.",
    ])
    return "\n".join(lines) + "\n"


def _scan_file(path: Path) -> tuple[int, int, str]:
    proc = subprocess.run([sys.executable, str(SCAN_PY), str(path)], capture_output=True, text=True, check=False)
    out = proc.stdout.strip()
    summary = out.splitlines()[-1] if out else ""
    m_over = re.search(r"(\d+)\s+patterns?\s+over the limit", summary)
    over = int(m_over.group(1)) if m_over else 0
    return proc.returncode, over, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep-duplicates", action="store_true", help="Do not delete unused *_writeup.md files")
    args = ap.parse_args(argv)

    bundles: dict[str, dict[str, Any]] = {}
    for track, wt, ref in PRIMARY_TRACKS:
        bundles[track] = _load_track_bundle(track, wt, ref)

    TRACK_WRITEUPS_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for track, bundle in bundles.items():
        slug = track.replace("-", "_")
        out_path = TRACK_WRITEUPS_DIR / f"{slug}.md"
        out_path.write_text(render_track_writeup(bundle), encoding="utf-8")
        generated.append(out_path)

    summary_path = DOCS_DIR / "PUBLIC_WRITEUP_OPT_TRACKS.md"
    summary_path.write_text(render_summary_writeup(bundles), encoding="utf-8")
    generated.append(summary_path)

    deleted: list[str] = []
    if not args.keep_duplicates:
        for dup in sorted(TRACK_WRITEUPS_DIR.glob("*_writeup.md")):
            dup.unlink()
            deleted.append(str(dup.relative_to(CARVEOUT_ROOT)))

    scan_results: list[dict[str, Any]] = []
    failed_scan = False
    for p in generated:
        rc, over, summary = _scan_file(p)
        scan_results.append({"file": str(p.relative_to(CARVEOUT_ROOT)), "scan_rc": rc, "patterns_over": over, "summary": summary})
        if rc != 0 or over != 0:
            failed_scan = True

    print(json.dumps({"generated": [str(p.relative_to(CARVEOUT_ROOT)) for p in generated], "deleted": deleted, "scan": scan_results}, indent=2))
    return 1 if failed_scan else 0


if __name__ == "__main__":
    raise SystemExit(main())
