#!/usr/bin/env python3
"""Strict 5-Branch Judge-Rerun & Competition Rules Auditor (`audit_all_5_branches.py`).

Deterministically audits all 5 competition worktrees (`ft-inkling`, `opt-nemotron`,
`opt-inkling`, `opt-meta-dataproc`, `ft-mistral`, plus optional backup
worktrees such as `opt-meta`) against every rule in Halo's `AGENTS.md`:

1. Exact `competition/submission.yaml` schema, types, local file existence, `run.command`
   interpreter check, zero `pyproject.toml` / `uv.lock` / reference-kit mutations.
2. Strict `competition/SUBMISSION.md` <-> `competition/submission.yaml` numeric lockstep.
3. `skills/voice/scripts/scan.py` (`0` strong tells, `0` patterns over limit) + `<= 650` words (1 page).
4. Git history & tree limits across `base_commit..HEAD`:
   - `< 10.0 MB` max blob anywhere in `base_commit..HEAD` history or working tree,
   - `< 100.0 MB` cumulative unique blobs introduced in `base_commit..HEAD` history,
   - `0` added symlinks (`120000`), `0` submodules (`160000` / `.gitmodules`), `0` nested `.git`.
5. `outbound_security_audit.py` (`0` violations across working tree + `trajectories.tar.gz`).
6. Cross-branch invariants: `5` distinct `track` values and `0` duplicate `partner_tracks`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.outbound_security_audit import audit_directory  # noqa: E402
from scripts.verify_submission_lockstep import verify_repo  # noqa: E402


PRIMARY_WORKTREE_NAMES: tuple[str, ...] = (
    "ft-inkling",
    "opt-nemotron",
    "opt-inkling",
    "opt-meta-dataproc",
    "ft-mistral",
)

OPTIONAL_PRIMARY_WORKTREE_NAMES: tuple[str, ...] = (
    "ft-meta",
    "opt-mistral",
)

AUXILIARY_WORKTREE_NAMES: tuple[str, ...] = ("opt-meta", "opt-nemotron-alt")

MAX_WORD_COUNT = 650


def count_submission_words(md_text: str) -> int:
    """Count words in SUBMISSION.md (including code/lists, matching 1-page compact budget)."""
    tokens = re.findall(r"\S+", md_text)
    return len(tokens)


def check_voice_scanner(repo_root: Path, md_path: Path) -> dict[str, Any]:
    scan_py = repo_root / "skills" / "voice" / "scripts" / "scan.py"
    if not scan_py.exists():
        scan_py = ROOT / "halo-upstream" / "skills" / "voice" / "scripts" / "scan.py"
    if not scan_py.exists():
        return {"passed": False, "error": "skills/voice/scripts/scan.py not found", "stdout": ""}
    proc = subprocess.run([sys.executable, str(scan_py), str(md_path)], capture_output=True, text=True)
    out = (proc.stdout + "\n" + proc.stderr).strip()
    strong_m = re.search(r"(\d+)\s+strong tells?", out)
    over_m = re.search(r"(\d+)\s+patterns?\s+over\s+limit", out)
    strong_tells = int(strong_m.group(1)) if strong_m else (0 if proc.returncode == 0 else -1)
    patterns_over = int(over_m.group(1)) if over_m else (0 if proc.returncode == 0 else -1)
    passed = proc.returncode == 0 and strong_tells == 0 and patterns_over == 0
    return {
        "passed": passed,
        "returncode": proc.returncode,
        "strong_tells": strong_tells,
        "patterns_over_limit": patterns_over,
        "summary": out.splitlines()[-1] if out.splitlines() else "clean",
    }


def check_git_history_and_modes(
    repo_root: Path,
    base_commit: str,
    declared_branch: str | None = None,
) -> dict[str, Any]:
    """Audit all blobs, symlinks, submodules, and forbidden kit/lock edits across `base_commit..target_ref`."""
    errors: list[str] = []
    warnings: list[str] = []

    head_sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()
    branch_name = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()

    target_ref = "HEAD"
    if declared_branch and declared_branch != branch_name:
        ref_proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", f"refs/heads/{declared_branch}"],
            capture_output=True,
            text=True,
        )
        if ref_proc.returncode == 0:
            tree_diff = subprocess.run(
                ["git", "-C", str(repo_root), "diff", "--quiet", f"refs/heads/{declared_branch}", "HEAD"],
                capture_output=True,
            )
            if tree_diff.returncode == 0:
                target_ref = f"refs/heads/{declared_branch}"
                branch_name = f"{branch_name} (auditing clean branch {declared_branch})"
            else:
                errors.append(
                    f"Declared branch `{declared_branch}` tree differs from checked-out `{branch_name}` "
                    f"(rebuild single-commit `{declared_branch}` off `{base_commit[:12]}` via git commit-tree)"
                )

    # Check if base_commit is an ancestor of target_ref
    anc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", base_commit, target_ref],
        capture_output=True,
    )
    if anc.returncode != 0:
        errors.append(f"base_commit {base_commit[:12]} is NOT an ancestor of {target_ref} ({head_sha[:12]})")

    # 1. Enumerate every unique NEW blob introduced in commit history `base_commit..target_ref`
    base_tree_proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", base_commit],
        capture_output=True,
        text=True,
        check=False,
    )
    base_blob_oids = {
        ln.split()[2] for ln in base_tree_proc.stdout.splitlines() if len(ln.split()) >= 3
    }

    rev_proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-list", "--objects", f"{base_commit}..{target_ref}"],
        capture_output=True,
        text=True,
        check=False,
    )
    obj_lines = [ln for ln in rev_proc.stdout.splitlines() if ln.strip()]
    path_by_oid: dict[str, str] = {}
    oids: list[str] = []
    for ln in obj_lines:
        parts = ln.split(" ", 1)
        oid = parts[0]
        if oid not in base_blob_oids and oid not in path_by_oid:
            path_by_oid[oid] = parts[1] if len(parts) > 1 else ""
            oids.append(oid)

    batch_proc = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "--batch-check=%(objecttype) %(objectsize) %(objectname)"],
        input="\n".join(oids) + ("\n" if oids else ""),
        capture_output=True,
        text=True,
        check=False,
    )
    blob_sizes: list[tuple[int, str, str]] = []
    for ln in batch_proc.stdout.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[0] == "blob":
            sz = int(parts[1])
            oid = parts[2]
            blob_sizes.append((sz, oid, path_by_oid.get(oid, "")))

    max_blob_bytes, max_blob_oid, max_blob_path = max(blob_sizes, default=(0, "", ""))
    total_history_bytes = sum(sz for sz, _, _ in blob_sizes)
    max_blob_mb = round(max_blob_bytes / (1024 * 1024), 4)
    total_history_mb = round(total_history_bytes / (1024 * 1024), 4)

    if max_blob_mb >= 10.0:
        errors.append(
            f"History blob {max_blob_path or max_blob_oid[:12]} is {max_blob_mb:.2f} MB >= 10.0 MB limit"
        )
    if total_history_mb >= 100.0:
        errors.append(f"Cumulative history blobs {total_history_mb:.2f} MB >= 100.0 MB limit")

    # 2. Check diff modes (`120000` symlinks, `160000` submodules) & forbidden file edits vs `base_commit`
    raw_diff = subprocess.check_output(
        ["git", "-C", str(repo_root), "diff", "--raw", "--no-renames", f"{base_commit}..{target_ref}"],
        text=True,
    ).splitlines()
    symlinks_added: list[str] = []
    submodules_added: list[str] = []
    changed_paths: list[str] = []
    for dline in raw_diff:
        if not dline.startswith(":"):
            continue
        meta, fpath = dline.split("\t", 1)
        cols = meta.split()
        new_mode = cols[1] if len(cols) >= 2 else ""
        status = cols[4] if len(cols) >= 5 else ""
        changed_paths.append(fpath)
        if status != "D" and new_mode == "120000":
            symlinks_added.append(fpath)
        if status != "D" and (new_mode == "160000" or fpath == ".gitmodules"):
            submodules_added.append(fpath)

    if symlinks_added:
        errors.append(f"Added symlinks prohibited by AGENTS.md: {symlinks_added}")
    if submodules_added:
        errors.append(f"Added git submodules prohibited by AGENTS.md: {submodules_added}")

    final_tree_bytes = sum(
        (repo_root / p).stat().st_size
        for p in changed_paths
        if (repo_root / p).exists() and (repo_root / p).is_file() and not (repo_root / p).is_symlink()
    )
    final_tree_mb = round(final_tree_bytes / (1024 * 1024), 4)

    # Check nested `.git` directories inside working tree (excluding root `.git` file/dir)
    for sub_git in repo_root.rglob(".git"):
        if sub_git.resolve() == (repo_root / ".git").resolve():
            continue
        errors.append(f"Vendored nested .git found at {sub_git.relative_to(repo_root)}")

    # Check uncommitted dirty tracked files
    dirty = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain"], text=True
    ).splitlines()
    if dirty:
        warnings.append(f"Uncommitted working-tree changes ({len(dirty)} entries): {dirty[:5]}")

    # Check AGENTS.md §93: changes to pyproject.toml or uv.lock are not installed during judge rerun
    lock_edits = [p for p in changed_paths if p in {"pyproject.toml", "uv.lock"}]
    if lock_edits:
        errors.append(f"Modified {lock_edits} vs base_commit (AGENTS.md §93: not installed in judge rerun)")

    return {
        "passed": len(errors) == 0,
        "branch": branch_name,
        "head_sha": head_sha,
        "unique_history_blobs_count": len(blob_sizes),
        "max_history_blob_mb": max_blob_mb,
        "max_history_blob_path": max_blob_path,
        "cumulative_history_blobs_mb": total_history_mb,
        "final_working_tree_changed_mb": final_tree_mb,
        "symlinks_added": len(symlinks_added),
        "submodules_added": len(submodules_added),
        "errors": errors,
        "warnings": warnings,
        "changed_paths": changed_paths,
    }


def check_rerun_and_branch_alignment(repo_root: Path, manifest: dict[str, Any], md_text: str, changed_paths: list[str]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    track = str(manifest.get("track") or "")
    run_cmd = str((manifest.get("run") or {}).get("command") or "").strip()

    # Interpreter check (`AGENTS.md:91`: scripts must be invoked via an explicit interpreter, never bare `./x.sh` or `dir/x.py`)
    masked_cmd = re.sub(r'"[^"]*"|\'[^\']*\'', '"ARG"', run_cmd)
    segments = [seg.strip() for seg in re.split(r"&&|;", masked_cmd) if seg.strip()]
    allowed_cmds = {"bash", "sh", "python", "python3", "torchrun", "halo", "uv", "mkdir", "cd", "export", "test", "["}
    has_exec_step = False
    for seg in segments:
        tokens = seg.split()
        cmd_tok = next((t for t in tokens if "=" not in t), "")
        if cmd_tok in {"bash", "sh", "python", "python3", "torchrun", "halo", "uv"}:
            has_exec_step = True
        if cmd_tok not in allowed_cmds or cmd_tok.endswith((".sh", ".py")) or cmd_tok.startswith("./"):
            errors.append(
                f"run.command segment invokes {cmd_tok!r} without an explicit interpreter (AGENTS.md §91): {seg!r}"
            )
    if not has_exec_step:
        errors.append(f"run.command lacks an explicit python/bash/torchrun/halo step: {run_cmd!r}")

    # Reference kit immutability on `opt-*` tracks (`AGENTS.md:128`)
    if track.startswith("opt-"):
        kit_edits = [
            p
            for p in changed_paths
            if p.startswith("scripts/benchmarks/reference/") or p.endswith("rows.yaml")
        ]
        if kit_edits:
            errors.append(f"opt-* track modified reference benchmark kit files (AGENTS.md §128): {kit_edits}")

    # Check declared target branch in SUBMISSION.md vs local git ref
    m_br = re.search(r"Branch of the public fork that holds the final code:\s*`([^`]+)`", md_text)
    declared_branch = m_br.group(1).strip() if m_br else None
    cur_branch = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    head_sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()

    if declared_branch:
        ref_proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", f"refs/heads/{declared_branch}"],
            capture_output=True,
            text=True,
        )
        if ref_proc.returncode == 0:
            decl_sha = ref_proc.stdout.strip()
            if decl_sha != head_sha:
                tree_diff = subprocess.run(
                    ["git", "-C", str(repo_root), "diff", "--quiet", f"refs/heads/{declared_branch}", "HEAD"],
                    capture_output=True,
                )
                if tree_diff.returncode != 0:
                    warnings.append(
                        f"Declared branch `{declared_branch}` ({decl_sha[:8]}) tree differs from `{cur_branch}` ({head_sha[:8]}); rebuild single-commit `{declared_branch}` off base_commit"
                    )
        elif cur_branch != declared_branch:
            warnings.append(
                f"Checked-out branch is `{cur_branch}` while SUBMISSION.md declares `{declared_branch}`"
            )

    if manifest.get("final_review") is not True:
        warnings.append("final_review is currently false (must be set to true on public fork before deadline)")

    return {
        "passed": len(errors) == 0,
        "declared_public_branch": declared_branch,
        "checked_out_branch": cur_branch,
        "run_command": run_cmd,
        "errors": errors,
        "warnings": warnings,
    }


def audit_single_worktree(repo_root: Path, env_path: Path) -> dict[str, Any]:
    import yaml

    if not repo_root.exists():
        return {"worktree": repo_root.name, "exists": False, "passed": False, "errors": ["Worktree directory missing"]}

    lockstep_rep = verify_repo(repo_root)
    yaml_p = repo_root / "competition" / "submission.yaml"
    md_p = repo_root / "competition" / "SUBMISSION.md"
    manifest = yaml.safe_load(yaml_p.read_text(encoding="utf-8"))
    md_text = md_p.read_text(encoding="utf-8")

    word_count = count_submission_words(md_text)
    word_ok = word_count <= MAX_WORD_COUNT
    voice_rep = check_voice_scanner(repo_root, md_p)
    m_br = re.search(r"Branch of the public fork that holds the final code:\s*`([^`]+)`", md_text)
    decl_br = m_br.group(1).strip() if m_br else None
    git_rep = check_git_history_and_modes(repo_root, str(manifest.get("base_commit") or ""), declared_branch=decl_br)
    rerun_rep = check_rerun_and_branch_alignment(repo_root, manifest, md_text, git_rep["changed_paths"])
    sec_rep = audit_directory(repo_root, env_path=env_path)

    all_errors: list[str] = []
    all_errors.extend(lockstep_rep.get("errors", []))
    if not word_ok:
        all_errors.append(f"SUBMISSION.md word count {word_count} exceeds {MAX_WORD_COUNT}-word 1-page limit")
    if not voice_rep["passed"]:
        all_errors.append(f"Voice scan failed: {voice_rep}")
    all_errors.extend(git_rep["errors"])
    all_errors.extend(rerun_rep["errors"])
    if not sec_rep["passed"]:
        all_errors.extend(sec_rep["violations"][:15])

    return {
        "worktree": repo_root.name,
        "branch": git_rep["branch"],
        "declared_public_branch": rerun_rep["declared_public_branch"],
        "head_sha": git_rep["head_sha"][:12],
        "track": manifest.get("track"),
        "opt_category": (manifest.get("optimization") or {}).get("category") or None,
        "partner_tracks": manifest.get("partner_tracks") or [],
        "passed": len(all_errors) == 0,
        "gates": {
            "yaml_schema_and_numeric_lockstep": lockstep_rep["passed"],
            "voice_scan_clean": voice_rep["passed"],
            "word_count_le_650": word_ok,
            "submission_word_count": word_count,
            "history_blobs_under_10mb_and_100mb": git_rep["passed"],
            "max_history_blob_mb": git_rep["max_history_blob_mb"],
            "cumulative_history_blobs_mb": git_rep["cumulative_history_blobs_mb"],
            "final_working_tree_changed_mb": git_rep["final_working_tree_changed_mb"],
            "symlinks_and_submodules_zero": (git_rep["symlinks_added"] == 0 and git_rep["submodules_added"] == 0),
            "outbound_security_zero_violations": sec_rep["passed"],
            "security_files_scanned": sec_rep["files_scanned"],
            "security_tar_members_scanned": sec_rep["tar_members_scanned"],
            "rerun_interpreter_and_kit_clean": rerun_rep["passed"],
        },
        "warnings": [*git_rep["warnings"], *rerun_rep["warnings"]],
        "errors": all_errors,
    }


def run_full_5_branch_audit(parent_dir: Path, include_aux: bool = True) -> dict[str, Any]:
    import yaml

    env_path = ROOT / ".env"
    active_primary_names = list(PRIMARY_WORKTREE_NAMES)
    extra_aux_names = list(AUXILIARY_WORKTREE_NAMES)
    for opt_name in OPTIONAL_PRIMARY_WORKTREE_NAMES:
        cand = parent_dir / opt_name / "competition" / "submission.yaml"
        if cand.exists():
            mf = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            if (mf.get("result") or {}).get("value") is not None:
                active_primary_names.append(opt_name)
            else:
                extra_aux_names.append(opt_name)

    primary_results = [audit_single_worktree(parent_dir / name, env_path) for name in active_primary_names]
    aux_results = (
        [audit_single_worktree(parent_dir / name, env_path) for name in extra_aux_names if (parent_dir / name).exists()]
        if include_aux
        else []
    )

    # Cross-branch uniqueness checks across the 5 primary competition worktrees:
    track_counts = Counter(r["track"] for r in primary_results if r.get("track"))
    duplicate_tracks = sorted(k for k, cnt in track_counts.items() if cnt > 1)

    pt_owners: dict[str, list[str]] = {}
    for r in primary_results:
        for pt in r.get("partner_tracks", []):
            pt_owners.setdefault(pt, []).append(r["worktree"])
    duplicate_partner_tracks = {pt: owners for pt, owners in sorted(pt_owners.items()) if len(owners) > 1}

    portfolio_passed = (
        all(r["passed"] for r in primary_results)
        and len(duplicate_tracks) == 0
        and len(duplicate_partner_tracks) == 0
    )

    return {
        "schema_version": "1.0",
        "portfolio_passed": portfolio_passed,
        "primary_branches_checked": len(primary_results),
        "primary_branches_passed": sum(1 for r in primary_results if r["passed"]),
        "cross_branch_invariants": {
            "distinct_tracks": sorted(track_counts.keys()),
            "duplicate_tracks": duplicate_tracks,
            "partner_track_allocation": pt_owners,
            "duplicate_partner_tracks": duplicate_partner_tracks,
            "zero_duplicate_tracks": len(duplicate_tracks) == 0,
            "zero_duplicate_partner_tracks": len(duplicate_partner_tracks) == 0,
        },
        "primary_worktrees": primary_results,
        "auxiliary_backup_worktrees": aux_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit all 5 Halo competition worktrees for schema, lockstep, voice, blob history, and security.")
    ap.add_argument("--parent-dir", type=Path, default=ROOT.parent)
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "five_branch_audit_report.json",
    )
    args = ap.parse_args()

    report = run_full_5_branch_audit(args.parent_dir.resolve(), include_aux=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== STRICT 5-BRANCH COMPETITION AUDIT MATRIX ===")
    hdr = f"{'WORKTREE':<24} {'TRACK':<14} {'SCHEMA/LOCK':<12} {'VOICE/WORDS':<14} {'BLOBS(MAX/SUM)':<18} {'SEC(TAR)':<12} {'STATUS':<8}"
    print(hdr)
    print("-" * len(hdr))
    for r in report["primary_worktrees"]:
        g = r["gates"]
        sl = "PASS" if g["yaml_schema_and_numeric_lockstep"] else "FAIL"
        vw = f"{'PASS' if (g['voice_scan_clean'] and g['word_count_le_650']) else 'FAIL'}({g['submission_word_count']}w)"
        bl = f"{g['max_history_blob_mb']:.2f}/{g['cumulative_history_blobs_mb']:.2f}MB"
        sc = f"{'PASS' if g['outbound_security_zero_violations'] else 'FAIL'}({g['security_tar_members_scanned']})"
        st = "PASS" if r["passed"] else "FAIL"
        print(f"{r['worktree']:<24} {str(r['track']):<14} {sl:<12} {vw:<14} {bl:<18} {sc:<12} {st:<8}")
        for err in r["errors"]:
            print(f"  [ERROR] {err}")
        for w in r["warnings"]:
            print(f"  [WARN]  {w}")

    if report["auxiliary_backup_worktrees"]:
        print("\n--- Auxiliary Backup Worktrees ---")
        for r in report["auxiliary_backup_worktrees"]:
            g = r["gates"]
            print(
                f"{r['worktree']:<24} {str(r['track']):<14} cat={r['opt_category']} "
                f"words={g['submission_word_count']} blobs={g['max_history_blob_mb']:.2f}/{g['cumulative_history_blobs_mb']:.2f}MB "
                f"sec={'PASS' if g['outbound_security_zero_violations'] else 'FAIL'} -> {'PASS' if r['passed'] else 'FAIL'}"
            )
            for err in r["errors"]:
                print(f"  [AUX ERROR] {err}")

    inv = report["cross_branch_invariants"]
    print(
        f"\nCross-Branch Invariants: distinct_tracks={len(inv['distinct_tracks'])} "
        f"dup_tracks={inv['duplicate_tracks']} dup_partner_tracks={inv['duplicate_partner_tracks']} "
        f"OVERALL={'PASS' if report['portfolio_passed'] else 'FAIL'}"
    )
    return 0 if report["portfolio_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
