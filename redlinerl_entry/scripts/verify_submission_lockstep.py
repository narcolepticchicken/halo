#!/usr/bin/env python3
"""Strict Pre-Submission Verifier for Halo Competition Branch `ft-meta`.

Checks:
1. Exact top-level and nested `competition/submission.yaml` schema keys against Halo's template.
2. Existence of all referenced repo-local paths (`run.config`, `finetune.recipe`, `finetune.dataset_code`, `artifacts`).
3. Numeric lockstep: every standalone number in `competition/SUBMISSION.md` prose
   appears in `competition/submission.yaml` (when `result.baseline` / `result.value` are populated).
4. `skills/voice/scripts/scan.py` human-prose gate (`0 strong tells, 0 patterns over limit`).
5. `< 10 MB` max single changed file, `< 100 MB` total changed size vs `base_commit`, and zero added symlinks.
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
EXPECTED_FT_KEYS = {
    "checkpoint", "recipe", "command", "dataset", "dataset_code",
    "generated_with", "eval_command", "eval_data", "post",
}
EXPECTED_PARTNER_KEYS = {"used", "url", "video"}
EXPECTED_AGENT_KEYS = {"name", "model"}

VALID_TRACKS = {
    "opt-gpt-oss", "opt-gemma", "opt-mistral", "opt-inkling", "opt-meta", "opt-nemotron", "opt-hf",
    "ft-gpt-oss", "ft-gemma", "ft-mistral", "ft-inkling", "ft-meta", "ft-nemotron", "ft-hf",
}
VALID_HARDWARE = {"", "H100", "H200", "B200", "B300", "RTX 6000 PRO"}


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


def verify_repo(repo_root: Path, *, require_measured_results: bool = False) -> dict[str, object]:
    errors: list[str] = []
    yaml_p = repo_root / "competition" / "submission.yaml"
    md_p = repo_root / "competition" / "SUBMISSION.md"
    if not yaml_p.exists() or not md_p.exists():
        raise SystemExit(f"Missing competition/submission.yaml or SUBMISSION.md under {repo_root}")

    yaml_raw = yaml_p.read_text(encoding="utf-8")
    manifest = yaml.safe_load(yaml_raw)
    _check_exact_keys(errors, manifest, EXPECTED_TOP_KEYS, "top-level")
    if not isinstance(manifest, dict):
        return {"repo": str(repo_root), "passed": False, "errors": errors}

    if manifest.get("schema") != 1:
        errors.append(f"schema must be 1, got {manifest.get('schema')!r}")
    track = manifest.get("track")
    if track not in VALID_TRACKS:
        errors.append(f"invalid track {track!r}")

    base_commit = manifest.get("base_commit")
    if not isinstance(base_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", base_commit):
        errors.append(f"base_commit must be 40 lowercase hex chars, got {base_commit!r}")

    run_cfg = manifest.get("run")
    _check_exact_keys(errors, run_cfg, EXPECTED_RUN_KEYS, "run")
    if isinstance(run_cfg, dict):
        hw = run_cfg.get("hardware")
        if hw not in VALID_HARDWARE or (require_measured_results and not hw):
            errors.append(f"invalid run.hardware {hw!r}")
        if not isinstance(run_cfg.get("minutes"), (int, float)) or isinstance(run_cfg.get("minutes"), bool):
            errors.append(f"run.minutes must be unquoted numeric, got {run_cfg.get('minutes')!r}")
        if run_cfg.get("config") and not (repo_root / str(run_cfg["config"])).exists():
            errors.append(f"run.config path does not exist: {run_cfg['config']}")

    res = manifest.get("result")
    _check_exact_keys(errors, res, EXPECTED_RESULT_KEYS, "result")
    if isinstance(res, dict):
        if require_measured_results:
            for nk in ("baseline", "value", "repeats", "seed"):
                val = res.get(nk)
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    errors.append(f"result.{nk} must be unquoted number, got {val!r}")
        pts = res.get("points")
        if not isinstance(pts, list):
            errors.append("result.points must be a list")
        else:
            for pt_idx, pt_obj in enumerate(pts):
                _check_exact_keys(errors, pt_obj, EXPECTED_POINT_KEYS, f"result.points[{pt_idx}]")

    _check_exact_keys(errors, manifest.get("optimization"), EXPECTED_OPT_KEYS, "optimization")
    ft = manifest.get("finetune")
    _check_exact_keys(errors, ft, EXPECTED_FT_KEYS, "finetune")
    if isinstance(ft, dict):
        for pk in ("recipe", "dataset_code"):
            if ft.get(pk) and not (repo_root / str(ft[pk])).exists():
                errors.append(f"finetune.{pk} path does not exist: {ft[pk]}")
        for hk in ("checkpoint", "dataset", "eval_data"):
            hv = str(ft.get(hk) or "")
            if hv and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", hv) and not (repo_root / hv).exists():
                errors.append(f"finetune.{hk} must be an HF Hub owner/repo ID or existing local path: {hv}")

    _check_exact_keys(errors, manifest.get("partner"), EXPECTED_PARTNER_KEYS, "partner")

    arts = manifest.get("artifacts")
    if not isinstance(arts, list):
        errors.append("artifacts must be a list")
    else:
        for ap in arts:
            if not isinstance(ap, str) or not (repo_root / ap).exists():
                errors.append(f"missing artifact path: {ap!r}")

    agents_list = manifest.get("agents")
    if not isinstance(agents_list, list) or not agents_list:
        errors.append("agents must be a non-empty list")
    else:
        for idx, ag in enumerate(agents_list):
            _check_exact_keys(errors, ag, EXPECTED_AGENT_KEYS, f"agents[{idx}]")

    extra = manifest.get("extra")
    if not isinstance(extra, dict):
        errors.append("extra must be a dict")
    else:
        for k, v in extra.items():
            if not isinstance(v, str):
                errors.append(f"extra.{k} must be a quoted string, got {v!r}")

    # Numeric lockstep check
    md_raw = md_p.read_text(encoding="utf-8")
    md_no_code = re.sub(r"```.*?```", " ", md_raw, flags=re.S)
    md_no_ack = re.sub(r"## Acknowledgment.*", " ", md_no_code, flags=re.S)
    md_no_inline_ids = re.sub(r"`[^`\n]*[A-Za-z_/=-][^`\n]*`", " ", md_no_ack)
    yaml_nums = set(re.findall(r"(?<![A-Za-z0-9_.-])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.-])", yaml_raw))
    md_nums = set(re.findall(r"(?<![A-Za-z0-9_.-])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.-])", md_no_inline_ids))
    missing_nums = sorted(n for n in (md_nums - yaml_nums) if n not in {"1", "2", "3"})
    if missing_nums:
        errors.append(f"SUBMISSION.md contains numbers absent from submission.yaml: {missing_nums}")

    # Voice scanner check
    scan_py = repo_root / "skills" / "voice" / "scripts" / "scan.py"
    if scan_py.exists():
        proc = subprocess.run([sys.executable, str(scan_py), str(md_p)], capture_output=True, text=True)
        if proc.returncode != 0:
            errors.append(f"skills/voice/scripts/scan.py failed:\n{proc.stdout}\n{proc.stderr}")

    # File size & symlink check against base_commit
    if isinstance(base_commit, str) and (repo_root / ".git").exists():
        changed = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
        ).splitlines()
        tracked_diff = subprocess.check_output(
            ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_commit}"],
            text=True,
        ).splitlines()
        candidates = set(tracked_diff)
        for line in changed:
            if len(line) > 3:
                candidates.add(line[3:].strip())
        sizes: list[tuple[int, str]] = []
        for rel in sorted(candidates):
            fp = repo_root / rel
            if fp.is_symlink():
                errors.append(f"Added symlink prohibited by competition submission rules: {rel}")
            elif fp.exists() and fp.is_file():
                sizes.append((fp.stat().st_size, rel))
        if sizes:
            max_bytes, max_file = max(sizes)
            max_mb = max_bytes / (1024 * 1024)
            tot_mb = sum(b for b, _ in sizes) / (1024 * 1024)
            if max_mb >= 10.0:
                errors.append(f"Max changed file {max_file} is {max_mb:.2f} MB >= 10.0 MB cap")
            if tot_mb >= 100.0:
                errors.append(f"Total changed size {tot_mb:.2f} MB >= 100.0 MB cap")

    return {"repo": str(repo_root), "track": track, "passed": len(errors) == 0, "errors": errors}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--require-measured-results", action="store_true")
    args = ap.parse_args()
    rep = verify_repo(Path(args.repo).resolve(), require_measured_results=args.require_measured_results)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
