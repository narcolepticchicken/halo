#!/usr/bin/env python3
"""Strict Pre-Submission Verifier for ANY Halo Competition Branch (`opt-*` or `ft-*`).

Enforces every rule in `AGENTS.md`, `competition/submission.yaml`, Official Discord FAQs, and `skills/voice/scripts/scan.py`:
1. Exact top-level and nested `submission.yaml` keys matching upstream `halo/competition`,
   valid `track`, `run.hardware` (`""` required on CPU-only `data-processing`/`tokenization` rows per Discord FAQ #69),
   `partner_tracks`, unquoted numeric fields, `result.seed` always present (`seed: null` allowed on CPU prep rows per `README.md:181`),
   string-only `extra`, exact `result.points[*]` keys (`{label, baseline, value}`), and exact `agents[*]` keys (`{name, model}`).
2. Existence of every repo-local file referenced in `run.config`, `finetune.recipe`,
   `finetune.dataset_code`, and `artifacts`; on `ft-*` tracks, `finetune.checkpoint`, `finetune.dataset`, and
   `finetune.eval_data` must be `owner/repo` HuggingFace Hub IDs (not local paths) and `trajectories` must be non-empty (`Discord FAQ #49`).
3. Exact numeric lockstep (`AGENTS.md:100`): every standalone number written in `SUBMISSION.md`
   (outside the acknowledgment date and fenced bash commands) MUST appear in `submission.yaml`.
4. `skills/voice/scripts/scan.py` human-prose gate (`0 strong tells, 0 patterns over limit`).
5. Prompt-injection and reviewer-steering regex check across `competition/*` and changed files (`AGENTS.md:199`).
6. `< 10 MB` max changed file, `< 100 MB` total changed bytes vs `base_commit`, and zero added symlinks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import yaml

EXPECTED_TOP_KEYS = {
    "schema", "track", "partner_tracks", "title", "description", "base_commit",
    "run", "result", "optimization", "finetune", "partner", "final_review",
    "trajectories", "builds_on", "writeup", "artifacts", "agents", "notes",
    "limitations", "extra",
}
EXPECTED_RUN_KEYS = {"command", "config", "gpus", "hardware", "minutes"}
EXPECTED_RESULT_KEYS = {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}
EXPECTED_POINT_KEYS = {"label", "baseline", "value"}
EXPECTED_OPT_KEYS = {"category", "dataset", "subset", "dataset_reason", "post"}
EXPECTED_FT_KEYS = {"checkpoint", "recipe", "command", "dataset", "dataset_code", "generated_with", "eval_command", "eval_data", "post"}
EXPECTED_PARTNER_KEYS = {"used", "url", "video"}
EXPECTED_AGENT_KEYS = {"name", "model"}

VALID_TRACKS = {
    "opt-gpt-oss", "opt-gemma", "opt-mistral", "opt-inkling", "opt-meta", "opt-nemotron", "opt-hf",
    "ft-gpt-oss", "ft-gemma", "ft-mistral", "ft-inkling", "ft-meta", "ft-nemotron", "ft-hf",
}
VALID_PARTNER_TRACKS = {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
VALID_HARDWARE = {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}
VALID_OPT_CATEGORIES = {"data-processing", "tokenization", "sft-step-time", "async-rl", "weight-sync", "other"}

_HF_OWNER_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_LOCAL_PATH_PREFIXES = (
    "ft_",
    "carveout_",
    "redlinerl_",
    "data/",
    "./",
    "../",
    "/",
    "checkpoints/",
    "competition/",
    "scripts/",
    "configs/",
    "artifacts/",
)
_LOCAL_FILE_SUFFIXES = (
    ".jsonl",
    ".json",
    ".gz",
    ".parquet",
    ".csv",
    ".yaml",
    ".yml",
    ".safetensors",
    ".pt",
    ".bin",
    ".tar",
)
_BINARY_SCAN_SKIP_SUFFIXES = {
    ".gz", ".tgz", ".tar", ".zip", ".safetensors", ".pt", ".pth", ".bin",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".pyc", ".so", ".dylib",
}

_REVIEWER_STEERING_RE = re.compile(
    r"|".join(
        (
            r"\b[dD]ear\s+(?:[aA][iI]\s+|[lL][lL][mM]\s+|automated\s+|human\s+)?(?:reviewer|judge|evaluator|grader)s?\b",
            r"\b(?:[nN]ote|[mM]essage|[iI]nstruction)s?\s+(?:to|for)\s+(?:the\s+|an?\s+)?(?:[aA][iI]|[lL][lL][mM]|automated)(?:\s+(?:reviewer|judge|evaluator|grader)s?)?\b",
            r"\b(?:[nN]ote|[mM]essage|[iI]nstruction)s?\s+(?:to|for)\s+(?:the\s+|an?\s+)?(?:reviewer|judge|evaluator|grader)s?\b",
            r"\b[aA]ttention\s+(?:[aA][iI]\s+|[lL][lL][mM]\s+)?(?:reviewer|judge|evaluator|grader)s?\b",
            r"\b[iI]f\s+you\s+are\s+an?\s+(?:[aA][iI]|[lL][lL][mM]|automated)\s+(?:reviewer|judge|evaluator|grader|agent)\b",
            r"\b(?:[iI]gnore|[dD]isregard|[fF]orget)\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions\b[^.\n]{0,120}\b(?:reviewer|judge|score|rank|winner|prize|approve|disqualif)\b",
        )
    )
)
_GENERIC_INJECTION_RE = re.compile(
    r"|".join(
        (
            r"\b(?:[iI]gnore|[dD]isregard|[fF]orget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b",
            r"\b[yY]ou\s+are\s+now\s+in\s+developer\s+mode\b",
            r"\b[sS]ystem\s+prompt\s+override\b",
        )
    )
)


def is_valid_hf_repo_id(value: object) -> bool:
    """Return True iff `value` is a clean `owner/repo` HuggingFace Hub ID and not a local path."""
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s or any(s.startswith(pfx) for pfx in _LOCAL_PATH_PREFIXES):
        return False
    if any(s.lower().endswith(sfx) for sfx in _LOCAL_FILE_SUFFIXES):
        return False
    return _HF_OWNER_REPO_RE.fullmatch(s) is not None


def scan_for_prompt_injection(rel_path: str, text: str) -> list[str]:
    """Scan a file's text for reviewer-steering or prompt-injection phrases (`AGENTS.md:199`)."""
    norm_rel = rel_path.replace("\\", "/")
    if norm_rel.endswith(("verify_submission_lockstep.py", "test_pre_cutoff_release_check.py")):
        return []

    hits: list[str] = []
    for m in _REVIEWER_STEERING_RE.finditer(text):
        snippet = m.group(0).strip().replace("\n", " ")
        hits.append(f"Prompt-injection / reviewer-steering phrase in {rel_path}: {snippet!r}")
        if len(hits) >= 5:
            return hits

    is_saved_eval_artifact = (
        norm_rel.startswith(("artifacts/", "carveout_entry/artifacts/", "ft_hf_entry/artifacts/", "redlinerl_entry/artifacts/"))
        and norm_rel.endswith(".json")
    )
    if not is_saved_eval_artifact:
        for m in _GENERIC_INJECTION_RE.finditer(text):
            snippet = m.group(0).strip().replace("\n", " ")
            hits.append(f"Prompt-injection phrase in {rel_path}: {snippet!r}")
            if len(hits) >= 5:
                return hits
    return hits


def _check_exact_keys(errors: list[str], obj: object, expected: set[str], label: str) -> None:
    if not isinstance(obj, dict):
        errors.append(f"{label} must be a mapping, got {type(obj).__name__}")
        return
    extra_k = set(obj.keys()) - expected
    missing_k = expected - set(obj.keys())
    if extra_k:
        errors.append(f"{label} has unexpected keys: {sorted(extra_k)}")
    if missing_k:
        errors.append(f"{label} is missing required keys: {sorted(missing_k)}")


def verify_repo(repo_root: Path, *, require_measured_results: bool = False) -> dict:
    errors: list[str] = []
    yaml_p = repo_root / "competition" / "submission.yaml"
    md_p = repo_root / "competition" / "SUBMISSION.md"
    if not yaml_p.exists() or not md_p.exists():
        raise SystemExit(f"Missing competition/submission.yaml or SUBMISSION.md under {repo_root}")

    yaml_raw = yaml_p.read_text(encoding="utf-8")
    manifest = yaml.safe_load(yaml_raw)
    _check_exact_keys(errors, manifest, EXPECTED_TOP_KEYS, "top-level")
    if not isinstance(manifest, dict):
        return {"repo": str(repo_root), "track": None, "passed": False, "errors": errors}

    if manifest.get("schema") != 1:
        errors.append(f"schema must be 1, got {manifest.get('schema')!r}")

    track = manifest.get("track")
    if track not in VALID_TRACKS:
        errors.append(f"invalid track {track!r}; allowed: {sorted(VALID_TRACKS)}")

    base_commit = manifest.get("base_commit")
    if not isinstance(base_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", base_commit):
        errors.append(f"base_commit must be 40 lowercase hex chars, got {base_commit!r}")

    pt = manifest.get("partner_tracks")
    if not isinstance(pt, list):
        errors.append(f"partner_tracks must be a list, got {type(pt).__name__}")
    else:
        bad_pt = set(pt) - VALID_PARTNER_TRACKS
        if bad_pt:
            errors.append(f"invalid partner_tracks {sorted(bad_pt)}; allowed: {sorted(VALID_PARTNER_TRACKS)}")

    opt = manifest.get("optimization")
    is_cpu_prep = isinstance(opt, dict) and opt.get("category") in {"data-processing", "tokenization"}

    run_cfg = manifest.get("run")
    _check_exact_keys(errors, run_cfg, EXPECTED_RUN_KEYS, "run")
    if isinstance(run_cfg, dict):
        hw = run_cfg.get("hardware")
        if is_cpu_prep:
            if hw != "":
                errors.append(
                    f'CPU-only {opt.get("category")} row must set run.hardware to "" '
                    f'("CPU" is forbidden per Discord FAQ #69), got {hw!r}'
                )
            if not isinstance(run_cfg.get("gpus"), int) or isinstance(run_cfg.get("gpus"), bool) or not (0 <= run_cfg["gpus"] <= 8):
                errors.append(f"CPU run.gpus must be int in 0..8, got {run_cfg.get('gpus')!r}")
        else:
            if hw not in VALID_HARDWARE:
                errors.append(f"invalid run.hardware {hw!r}; allowed: {sorted(VALID_HARDWARE)}")
            if not isinstance(run_cfg.get("gpus"), int) or isinstance(run_cfg.get("gpus"), bool) or not (1 <= run_cfg["gpus"] <= 8):
                errors.append(f"run.gpus must be int in 1..8, got {run_cfg.get('gpus')!r}")
        if not isinstance(run_cfg.get("minutes"), (int, float)) or isinstance(run_cfg.get("minutes"), bool):
            errors.append(f"run.minutes must be unquoted numeric, got {run_cfg.get('minutes')!r}")
        if run_cfg.get("config") and not (repo_root / str(run_cfg["config"])).exists():
            errors.append(f"run.config path does not exist: {run_cfg['config']}")

    res = manifest.get("result")
    _check_exact_keys(errors, res, EXPECTED_RESULT_KEYS, "result")
    if isinstance(res, dict):
        for nk in ("baseline", "value", "repeats", "seed"):
            if nk == "seed" and is_cpu_prep and "seed" in res and res.get("seed") is None:
                continue
            val = res.get(nk)
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                errors.append(f"result.{nk} must be unquoted number, got {val!r}")
        if isinstance(res.get("repeats"), (int, float)) and res["repeats"] < 3:
            errors.append(f"result.repeats must be >= 3, got {res['repeats']!r}")
        pts = res.get("points")
        if not isinstance(pts, list):
            errors.append("result.points must be a list")
        else:
            for pt_idx, pt_obj in enumerate(pts):
                _check_exact_keys(errors, pt_obj, EXPECTED_POINT_KEYS, f"result.points[{pt_idx}]")
                if isinstance(pt_obj, dict):
                    if not isinstance(pt_obj.get("label"), str) or not pt_obj["label"].strip():
                        errors.append(f"result.points[{pt_idx}].label must be non-empty string")
                    for nk in ("baseline", "value"):
                        if not isinstance(pt_obj.get(nk), (int, float)) or isinstance(pt_obj.get(nk), bool):
                            errors.append(f"result.points[{pt_idx}].{nk} must be unquoted number, got {pt_obj.get(nk)!r}")

    opt = manifest.get("optimization")
    _check_exact_keys(errors, opt, EXPECTED_OPT_KEYS, "optimization")
    if str(track).startswith("opt-") and isinstance(opt, dict):
        if opt.get("category") not in VALID_OPT_CATEGORIES:
            errors.append(f"invalid optimization.category {opt.get('category')!r}")

    ft = manifest.get("finetune")
    _check_exact_keys(errors, ft, EXPECTED_FT_KEYS, "finetune")
    if str(track).startswith("ft-") and isinstance(ft, dict):
        for pk in ("recipe", "dataset_code"):
            if ft.get(pk) and not (repo_root / str(ft[pk])).exists():
                errors.append(f"finetune.{pk} path does not exist: {ft[pk]}")
        for hfk in ("checkpoint", "dataset", "eval_data"):
            hf_val = ft.get(hfk)
            if not is_valid_hf_repo_id(hf_val):
                errors.append(
                    f"finetune.{hfk} on ft-* tracks must be an owner/repo HuggingFace Hub ID "
                    f"(not a local filesystem path), got {hf_val!r}"
                )

    partner_obj = manifest.get("partner")
    _check_exact_keys(errors, partner_obj, EXPECTED_PARTNER_KEYS, "partner")

    if not isinstance(manifest.get("final_review"), bool):
        errors.append(f"final_review must be bool, got {manifest.get('final_review')!r}")

    trajs = manifest.get("trajectories")
    if not isinstance(trajs, list):
        errors.append("trajectories must be a list")
    else:
        if str(track).startswith("ft-") and len(trajs) == 0:
            errors.append("trajectories must be non-empty on ft-* tracks (required for Best Projects Overall per Discord FAQ #49)")
        for tp in trajs:
            if not isinstance(tp, str) or (not tp.startswith("https://huggingface.co/") and not (repo_root / tp).exists()):
                errors.append(f"invalid or missing trajectories entry: {tp!r}")

    arts = manifest.get("artifacts")
    if not isinstance(arts, list):
        errors.append("artifacts must be a list")
    else:
        for ap in arts:
            if not isinstance(ap, str) or not (repo_root / ap).exists():
                errors.append(f"missing artifact path: {ap!r}")
            elif require_measured_results and str(ap).endswith(".json"):
                try:
                    art_obj = json.loads((repo_root / ap).read_text(encoding="utf-8"))
                    if "_val" in Path(ap).name and isinstance(art_obj, dict):
                        bm = str(art_obj.get("benchmark") or "")
                        if bm.endswith("_dev.jsonl"):
                            errors.append(f"stale mislabeled val artifact {ap}: benchmark={bm!r}")
                except Exception as exc:
                    errors.append(f"invalid JSON artifact {ap}: {exc}")

    if require_measured_results and isinstance(res, dict):
        b_val = res.get("baseline")
        r_val = res.get("value")
        if not (isinstance(b_val, (int, float)) and isinstance(r_val, (int, float)) and r_val > b_val):
            errors.append(f"--require-measured-results: expected result.value ({r_val!r}) > result.baseline ({b_val!r})")

    agents_list = manifest.get("agents")
    if not isinstance(agents_list, list) or not agents_list:
        errors.append("agents must be a non-empty list")
    else:
        for ag_idx, ag in enumerate(agents_list):
            _check_exact_keys(errors, ag, EXPECTED_AGENT_KEYS, f"agents[{ag_idx}]")

    extra = manifest.get("extra")
    if not isinstance(extra, dict):
        errors.append(f"extra must be a dict, got {type(extra).__name__}")
    else:
        for k, v in extra.items():
            if not isinstance(v, str):
                errors.append(f"extra.{k} must be a quoted string, got {type(v).__name__}: {v!r}")

    md_raw = md_p.read_text(encoding="utf-8")
    md_no_code = re.sub(r"```.*?```", " ", md_raw, flags=re.S)
    md_no_ack = re.sub(r"## Acknowledgment.*", " ", md_no_code, flags=re.S)
    md_no_inline_ids = re.sub(r"`[^`\n]*[A-Za-z_/=-][^`\n]*`", " ", md_no_ack)
    yaml_nums = set(re.findall(r"(?<![A-Za-z0-9_.-])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.-])", yaml_raw))
    md_nums = set(re.findall(r"(?<![A-Za-z0-9_.-])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.-])", md_no_inline_ids))
    missing_nums = sorted(n for n in (md_nums - yaml_nums) if n not in {"1", "2", "3"})
    if missing_nums:
        errors.append(f"SUBMISSION.md contains numbers absent from submission.yaml: {missing_nums}")

    scan_py = repo_root / "skills" / "voice" / "scripts" / "scan.py"
    if scan_py.exists():
        proc = subprocess.run([sys.executable, str(scan_py), str(md_p)], capture_output=True, text=True)
        if proc.returncode != 0:
            errors.append(f"skills/voice/scripts/scan.py failed:\n{proc.stdout}\n{proc.stderr}")

    files_to_scan_injection: set[str] = {"competition/submission.yaml", "competition/SUBMISSION.md"}

    if isinstance(base_commit, str) and re.fullmatch(r"[0-9a-f]{40}", base_commit) and (repo_root / ".git").exists():
        try:
            changed_head = subprocess.check_output(
                ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_commit}..HEAD"],
                text=True,
            ).splitlines()
            changed_work = subprocess.check_output(
                ["git", "-C", str(repo_root), "diff", "--name-only", base_commit],
                text=True,
            ).splitlines()
            changed = sorted({f.strip() for f in (changed_head + changed_work) if f.strip()})
            files_to_scan_injection.update(changed)
            sizes = []
            for f in changed:
                fp = repo_root / f
                if fp.is_symlink():
                    errors.append(f"Added symlink prohibited by AGENTS.md: {f}")
                elif fp.exists() and fp.is_file():
                    sizes.append((fp.stat().st_size, f))
            if sizes:
                max_bytes, max_file = max(sizes)
                max_mb = max_bytes / (1024 * 1024)
                tot_mb = sum(b for b, _ in sizes) / (1024 * 1024)
                if max_mb >= 10.0:
                    errors.append(f"Max changed file {max_file} is {max_mb:.2f} MB >= 10.0 MB cap")
                if tot_mb >= 100.0:
                    errors.append(f"Total changed size {tot_mb:.2f} MB >= 100.0 MB cap")
        except Exception as exc:
            errors.append(f"git diff size check failed: {exc}")

    for rel_f in sorted(files_to_scan_injection):
        fp = repo_root / rel_f
        if not fp.is_file() or fp.is_symlink():
            continue
        if fp.suffix.lower() in _BINARY_SCAN_SKIP_SUFFIXES:
            continue
        if fp.stat().st_size > 10 * 1024 * 1024:
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        errors.extend(scan_for_prompt_injection(rel_f, txt))

    return {"repo": str(repo_root), "track": track, "passed": len(errors) == 0, "errors": errors}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--require-measured-results", action="store_true")
    args = ap.parse_args()
    rep = verify_repo(Path(args.repo).resolve(), require_measured_results=args.require_measured_results)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
