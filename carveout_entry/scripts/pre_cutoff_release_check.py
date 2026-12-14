#!/usr/bin/env python3
"""Pre-Cutoff Release Gate & Dec-13 Public Flip Controller (`pre_cutoff_release_check.py`).

Safety invariants:
1. Defaults strictly to read-only `--dry-run`. Never modifies HF visibility or files
   unless `--make-public-for-final-submission` is explicitly passed AND all checks pass.
2. Verifies `outbound_security_audit.py` passes with `0` violations across `carveout`
   and every audited worktree (including tar members in `competition/trajectories.tar.gz`).
3. Verifies all active CARVEOUT and RedlineRL Hugging Face model, dataset, and Space
   repositories under `narcolepticchicken` exist, contain required files and `README.md` cards,
   exclude scratch files (`pilot_20`, `.env`), and remain `private == True` pre-cutoff.
4. Enforces `0` bytes diff in `scripts/benchmarks/reference/`, max file size `< 10.0 MB`,
   working diff `< 100.0 MB`, unique `base_commit..HEAD` git history blobs `< 100.0 MB`,
   `verify_submission_lockstep.py` (`errors == []`, `repeats >= 3`) on certified branches,
   draft schema + size + security hygiene under `--allow-draft`, voice `scan.py`
   (`0 strong tells, 0 patterns over the limit`), `final_review: false` pre-cutoff,
   and `--ready-for-final-flip` dry-run checklist reporting without mutating files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from huggingface_hub import HfApi, get_token
import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.outbound_security_audit import audit_directory  # noqa: E402
from scripts.verify_submission_lockstep import (  # noqa: E402
    EXPECTED_AGENT_KEYS,
    EXPECTED_FT_KEYS,
    EXPECTED_OPT_KEYS,
    EXPECTED_PARTNER_KEYS,
    EXPECTED_RESULT_KEYS,
    EXPECTED_RUN_KEYS,
    EXPECTED_TOP_KEYS,
    VALID_TRACKS,
    is_valid_hf_repo_id,
    verify_repo,
)

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_DIFF_BYTES = 100 * 1024 * 1024
MAX_HISTORY_BLOB_BYTES = 100 * 1024 * 1024
MIN_CERTIFIED_REPEATS = 3
DEFAULT_SCAN_SCRIPT = ROOT.parent / "skills" / "voice" / "scripts" / "scan.py"
DEFAULT_WAVE1_BASE_COMMIT = "71fadc48426797d70e9f69a90944587dd86d839a"
REFERENCE_DIR_REL = "scripts/benchmarks/reference/"

PUBLIC_WRITEUPS: tuple[str, ...] = (
    "docs/PUBLIC_WRITEUP_CARVEOUT.md",
    "docs/PUBLIC_WRITEUP_FT_HF.md",
    "docs/PUBLIC_WRITEUP_OPT_TRACKS.md",
    "docs/COMPETITION_WRITEUP.md",
)

DEFAULT_CERTIFIED_WORKTREES: tuple[str, ...] = (
    "opt-gemma",
    "opt-meta",
    "opt-gpt-oss",
    "opt-inkling",
    "opt-mistral",
    "opt-hf",
    "opt-nemotron",
    "ft-inkling",
    "ft-hf",
    "ft-mistral",
    "ft-meta",
)

DEFAULT_DRAFT_WORKTREES: tuple[str, ...] = (
    "overall-pr",
    "opt-meta-gpu",
    "opt-meta-dataproc",
    "opt-inkling-gpu",
    "opt-gpt-oss-gpu",
    "opt-gemma-gpu",
    "opt-hf-v2",
    "opt-nemotron-v4",
    "autoresearch-gpu-mistral",
    "autoresearch-cpu",
)

STAGED_HF_REPOS: tuple[dict[str, Any], ...] = (
    {
        "repo_id": "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3",
        "repo_type": "model",
        "track": "ft-inkling",
        "required_files": (
            "adapter_model.safetensors",
            "adapter_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "selected_recipe.json",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-clause-audit-inkling-2-mini",
        "repo_type": "model",
        "track": "ft-inkling",
        "required_files": (
            "adapter_model.safetensors",
            "adapter_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "selected_recipe.json",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-clause-verifier-qwen3-8b",
        "repo_type": "model",
        "track": "ft-hf",
        "required_files": (
            "adapter_model.safetensors",
            "adapter_config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "sft_v6_trainer_state.json",
            "grpo_v6_trainer_state.json",
            "eval_qwen3_v6_combine_summary.json",
            "whitecircle_qwen3_v6_rl_receipt.json",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-clause-redliner-muse-glimmer-30b",
        "repo_type": "model",
        "track": "ft-meta",
        "required_files": (
            "adapter_model.safetensors",
            "adapter_config.json",
            "chat_template.jinja",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "sft_trainer_state.json",
            "grpo_trainer_state.json",
            "qr_svd_combine_receipt.json",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-clause-redliner-ministral-8b",
        "repo_type": "model",
        "track": "ft-mistral",
        "required_files": (
            "adapter_model.safetensors",
            "adapter_config.json",
            "chat_template.jinja",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "sft_trainer_state.json",
            "trainer_state.json",
            "qr_svd_logit_parity.json",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-clause-audit-data",
        "repo_type": "dataset",
        "track": "ft-inkling",
        "required_files": (
            "train.jsonl",
            "val.jsonl",
            "test.jsonl",
            "untouched_blind30_transfer/eval.jsonl",
            "v22_whitecircle_multiturn_sampled_grpo.jsonl.gz",
            "flagship_clean_bundles.json",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-clause-verifier-data",
        "repo_type": "dataset",
        "track": "ft-hf",
        "required_files": (
            "halo_5axis_qwen3_v6/manifest.json",
            "halo_5axis_qwen3_v6/sft_train.jsonl",
            "halo_5axis_qwen3_v6/offline_grpo_train.jsonl",
            "real_world_blind_5axis.jsonl",
            "policy_boxes_5axis_val.jsonl",
            "public_vendor_url_pointers.json",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-clause-redliner-muse-data",
        "repo_type": "dataset",
        "track": "ft-meta",
        "required_files": (
            "redlinerl_bench/train.jsonl",
            "redlinerl_bench/val.jsonl",
            "redlinerl_bench/test.jsonl",
            "halo_offline_grpo/redlinerl_muse_glimmer_dapo.jsonl",
            "halo_sft/redlinerl_muse_glimmer_v2_sft_train.jsonl",
            "halo_offline_grpo/redlinerl_muse_glimmer_v2_dapo.jsonl",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-clause-redliner-ministral-data",
        "repo_type": "dataset",
        "track": "ft-mistral",
        "required_files": (
            "redlinerl_bench/train.jsonl",
            "redlinerl_bench/val.jsonl",
            "redlinerl_bench/test.jsonl",
            "halo_sft/redlinerl_ministral3_v4_sft_train.jsonl",
            "halo_offline_grpo/redlinerl_ministral3_v4_dapo.jsonl",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-ministral3-redliner-api",
        "repo_type": "space",
        "track": "ft-mistral",
        "required_files": (
            "app.py",
            "requirements.txt",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-qwen3-auditor-api",
        "repo_type": "space",
        "track": "ft-hf",
        "required_files": (
            "app.py",
            "policy_verifier.py",
            "requirements.txt",
            "README.md",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/clause-check",
        "repo_type": "space",
        "track": "ft-inkling",
        "required_files": (
            "Dockerfile",
            "README.md",
            "carveout/web_api.py",
            "web/index.html",
            "web/app.js",
            "web/styles.css",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
    {
        "repo_id": "narcolepticchicken/litil-halo-writeups",
        "repo_type": "space",
        "track": "ft-inkling",
        "required_files": (
            "README.md",
            "styles.css",
            "index.html",
            "ft-inkling.html",
            "ft-hf.html",
            "ft-meta.html",
            "ft-mistral.html",
            "opt-gemma.html",
            "opt-inkling.html",
            "opt-meta.html",
            "opt-gpt-oss.html",
            "opt-mistral.html",
            "opt-hf.html",
            "opt-nemotron.html",
            "walkthrough.mp4",
            "demo/litil_clause_check_walkthrough_1080p.mp4",
            "demo/litil_clause_check_walkthrough_1080p.vtt",
            "poster.png",
        ),
        "forbidden_substrings": ("pilot_20", ".env"),
    },
)

OPTIONAL_STAGED_HF_REPOS: tuple[dict[str, Any], ...] = ()

DEC_13_CUTOFF_STEPS: tuple[str, ...] = (
    "1. Flip staged Hugging Face model, dataset & Space repos public: `python3 scripts/pre_cutoff_release_check.py --make-public-for-final-submission`.",
    "2. Put the public Hugging Face Space or Lovable writeup URL in `writeup:`, and put the public X post URL in `finetune.post` (mandatory for `ft-*`) or `optimization.post` (optional for `opt-*`) in `competition/submission.yaml`.",
    "3. Set `final_review: true` in `competition/submission.yaml` and re-run `scripts/verify_submission_lockstep.py`, `skills/voice/scripts/scan.py`, and `scripts/pre_cutoff_release_check.py --strict-worktrees --allow-final-review`.",
    "4. Push each clean branch (`< 100.0 MB` git history, `< 10.0 MB` max file, `0` symlinks, `0` reference diffs) to the public fork of `whitecircle/halo` before the Dec 13 cutoff.",
)

_VOICE_SUMMARY_RE = re.compile(
    r"(\d+)\s+strong tells?,\s+(\d+)\s+patterns? over the limit"
)
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _load_dotenv_if_present(root: Path) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for env_file in (root / ".env", root.parent / ".env"):
        if env_file.is_file():
            load_dotenv(env_file, override=False)


def _locate_submission_yaml(target_root: Path) -> Path | None:
    candidates = (
        target_root / "competition" / "submission.yaml",
        target_root / "competition_overlay" / "competition" / "submission.yaml",
        target_root.parent / "competition" / "submission.yaml",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _resolve_scan_script(worktree: Path | None, scan_script: Path | None) -> Path | None:
    if scan_script is not None:
        return scan_script if scan_script.is_file() else None
    candidates: list[Path] = []
    if worktree is not None:
        candidates.extend(
            (
                worktree / "skills" / "voice" / "scripts" / "scan.py",
                worktree.parent / "skills" / "voice" / "scripts" / "scan.py",
            )
        )
    candidates.extend(
        (
            ROOT / "skills" / "voice" / "scripts" / "scan.py",
            ROOT.parent / "skills" / "voice" / "scripts" / "scan.py",
            DEFAULT_SCAN_SCRIPT,
        )
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def parse_voice_scan_output(stdout: str) -> tuple[int | None, int | None, str]:
    """Extract `(strong_tells, patterns_over_limit, summary_line)` from `scan.py` output."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    summary = lines[-1] if lines else ""
    for line in reversed(lines):
        match = _VOICE_SUMMARY_RE.search(line)
        if match:
            return int(match.group(1)), int(match.group(2)), line
    return None, None, summary


def _resolve_voice_python_executable() -> str:
    """Return a Python >= 3.10 interpreter for `scan.py` (`zip(..., strict=True)`)."""
    if sys.version_info >= (3, 10):
        return sys.executable
    candidates = [
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
        shutil.which("python3.13") or "",
        shutil.which("python3.12") or "",
        shutil.which("python3.11") or "",
        shutil.which("python3.10") or "",
        shutil.which("python3") or "",
    ]
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen or not Path(cand).is_file():
            continue
        seen.add(cand)
        chk = subprocess.run(
            [cand, "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"],
            capture_output=True,
            text=True,
        )
        if chk.returncode == 0:
            return cand
    return sys.executable


def run_voice_scan(doc_path: Path, *, scan_script: Path | None = None) -> dict[str, Any]:
    """Run `scan.py` on a Markdown file and enforce `0` strong tells and `0` over limit."""
    resolved = _resolve_scan_script(doc_path.parent.parent, scan_script)
    if not doc_path.is_file():
        return {
            "path": str(doc_path),
            "exists": False,
            "strong_tells": None,
            "patterns_over_limit": None,
            "passed": False,
            "summary": "missing file",
        }
    if resolved is None:
        return {
            "path": str(doc_path),
            "exists": True,
            "strong_tells": None,
            "patterns_over_limit": None,
            "passed": False,
            "summary": "scan.py not found",
        }
    proc = subprocess.run(
        [_resolve_voice_python_executable(), str(resolved), str(doc_path)],
        capture_output=True,
        text=True,
    )
    strong, over, summary = parse_voice_scan_output(proc.stdout)
    passed = (
        proc.returncode == 0
        and strong is not None
        and over is not None
        and strong == 0
        and over == 0
    )
    return {
        "path": str(doc_path),
        "exists": True,
        "returncode": proc.returncode,
        "strong_tells": strong,
        "patterns_over_limit": over,
        "passed": passed,
        "summary": summary or proc.stderr.strip(),
    }


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
    )


def _stream_git_diff_bytes(repo_root: Path, *diff_args: str) -> int:
    proc = subprocess.Popen(
        ["git", "-C", str(repo_root), "diff", "--binary", *diff_args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    total = 0
    while True:
        chunk = proc.stdout.read(65536)
        if not chunk:
            break
        total += len(chunk)
    _, stderr = proc.communicate()
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"git diff failed ({proc.returncode}): {stderr.decode(errors='replace')}")
    return total


def _resolve_base_commit(
    repo_root: Path,
    declared_base: str | None,
    *,
    allow_draft: bool = False,
) -> tuple[str | None, str | None]:
    candidate = (declared_base or "").strip()
    if candidate and _HEX40_RE.match(candidate):
        chk = _run_git(repo_root, "cat-file", "-e", f"{candidate}^{{commit}}")
        if chk.returncode == 0:
            return candidate, None
        return None, f"declared base_commit {candidate} is missing from git object database"

    if not allow_draft:
        return None, f"base_commit must be 40 lowercase hex chars, got {declared_base!r}"

    for fallback in (DEFAULT_WAVE1_BASE_COMMIT,):
        chk = _run_git(repo_root, "cat-file", "-e", f"{fallback}^{{commit}}")
        if chk.returncode == 0:
            return fallback, f"blank draft base_commit resolved to {fallback[:8]}"

    mb = _run_git(repo_root, "merge-base", "HEAD", "origin/main")
    if mb.returncode == 0 and mb.stdout.strip():
        return mb.stdout.strip(), f"blank draft base_commit resolved via origin/main ({mb.stdout.strip()[:8]})"

    parent = _run_git(repo_root, "rev-parse", "HEAD~1")
    if parent.returncode == 0 and parent.stdout.strip():
        return parent.stdout.strip(), f"blank draft base_commit resolved to HEAD~1 ({parent.stdout.strip()[:8]})"

    head = _run_git(repo_root, "rev-parse", "HEAD")
    return (head.stdout.strip() if head.returncode == 0 else None), "no base_commit found; compared against HEAD"


def _compute_history_unique_blob_bytes(
    repo_root: Path, base_commit: str
) -> tuple[int, list[dict[str, Any]]]:
    revs = _run_git(repo_root, "rev-list", "--objects", f"{base_commit}..HEAD")
    if revs.returncode != 0:
        raise RuntimeError(f"git rev-list failed: {revs.stderr.strip()}")
    sha_to_path: dict[str, str] = {}
    for line in revs.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(" ", 1)
        sha = parts[0]
        rel = parts[1] if len(parts) > 1 else ""
        sha_to_path.setdefault(sha, rel)
    if not sha_to_path:
        return 0, []

    batch = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "--batch-check=%(objecttype) %(objectsize) %(objectname)"],
        input="".join(f"{sha}\n" for sha in sha_to_path),
        capture_output=True,
        text=True,
    )
    if batch.returncode != 0:
        raise RuntimeError(f"git cat-file failed: {batch.stderr.strip()}")

    total_bytes = 0
    blob_entries: list[dict[str, Any]] = []
    for line in batch.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "blob":
            size = int(parts[1])
            sha = parts[2]
            total_bytes += size
            blob_entries.append({"path": sha_to_path.get(sha, ""), "sha": sha[:12], "bytes": size})
    blob_entries.sort(key=lambda item: item["bytes"], reverse=True)
    return total_bytes, blob_entries[:5]


def audit_git_tree_and_sizes(
    repo_root: Path,
    base_commit: str | None,
    *,
    allow_draft: bool = False,
) -> dict[str, Any]:
    """Audit reference dir diff, per-file <10 MB, working diff <100 MB, and history blobs <100 MB."""
    errors: list[str] = []
    warnings: list[str] = []
    resolved_base, base_note = _resolve_base_commit(repo_root, base_commit, allow_draft=allow_draft)
    if resolved_base is None:
        return {
            "base_commit": base_commit,
            "resolved_base_commit": None,
            "reference_diff_bytes": None,
            "max_file_bytes": None,
            "oversized_files": [],
            "symlinks": [],
            "working_diff_bytes": None,
            "history_unique_blob_bytes": None,
            "largest_history_blobs": [],
            "passed": False,
            "errors": [base_note or "could not resolve base_commit"],
            "warnings": warnings,
        }
    if base_note:
        warnings.append(base_note)

    tracked = _run_git(repo_root, "ls-files").stdout.splitlines()
    untracked = _run_git(repo_root, "ls-files", "--others", "--exclude-standard").stdout.splitlines()
    all_rel_paths = sorted(set(p for p in tracked + untracked if p))

    untracked_ref_bytes = 0
    for rel in untracked:
        if rel.startswith(REFERENCE_DIR_REL):
            fp = repo_root / rel
            if fp.is_file():
                untracked_ref_bytes += fp.stat().st_size

    ref_diff_bytes = _stream_git_diff_bytes(repo_root, resolved_base, "--", REFERENCE_DIR_REL) + untracked_ref_bytes
    if ref_diff_bytes != 0:
        errors.append(
            f"{REFERENCE_DIR_REL} has {ref_diff_bytes} byte(s) diff vs {resolved_base[:8]} (must be 0)."
        )

    changed_or_added = {
        ln.strip()
        for ln in _run_git(repo_root, "diff", "--name-only", resolved_base).stdout.splitlines()
        if ln.strip()
    }
    untracked_set = set(untracked)
    branch_symlinks: list[str] = []
    upstream_symlinks: list[str] = []

    max_file_bytes = 0
    oversized_files: list[dict[str, Any]] = []
    untracked_bytes = 0
    for rel in all_rel_paths:
        fp = repo_root / rel
        if fp.is_symlink():
            if rel in changed_or_added or rel in untracked_set or rel.startswith("competition/"):
                branch_symlinks.append(rel)
            else:
                upstream_symlinks.append(rel)
            continue
        if not fp.is_file():
            continue
        sz = fp.stat().st_size
        if sz > max_file_bytes:
            max_file_bytes = sz
        if sz >= MAX_FILE_BYTES:
            oversized_files.append({"path": rel, "bytes": sz})
        if rel in untracked_set:
            untracked_bytes += sz

    if branch_symlinks:
        errors.append(f"Found {len(branch_symlinks)} branch/competition symlink(s): {branch_symlinks[:5]}")
    if oversized_files:
        errors.append(
            f"Found {len(oversized_files)} file(s) >= 10.0 MB ({MAX_FILE_BYTES} B): {oversized_files[:5]}"
        )

    working_diff_bytes = _stream_git_diff_bytes(repo_root, resolved_base) + untracked_bytes
    if working_diff_bytes >= MAX_DIFF_BYTES:
        errors.append(
            f"Working tree diff vs {resolved_base[:8]} is {working_diff_bytes / (1024 * 1024):.2f} MB >= 100.0 MB."
        )

    history_blob_bytes, top_blobs = _compute_history_unique_blob_bytes(repo_root, resolved_base)
    if history_blob_bytes >= MAX_HISTORY_BLOB_BYTES:
        top_desc = ", ".join(f"{b['path']} ({b['bytes'] / (1024 * 1024):.2f} MB)" for b in top_blobs[:3])
        errors.append(
            f"Git history unique blobs across {resolved_base[:8]}..HEAD total "
            f"{history_blob_bytes / (1024 * 1024):.2f} MB >= 100.0 MB (largest: {top_desc})."
        )

    return {
        "base_commit": base_commit,
        "resolved_base_commit": resolved_base,
        "reference_diff_bytes": ref_diff_bytes,
        "max_file_bytes": max_file_bytes,
        "oversized_files": oversized_files,
        "symlinks": branch_symlinks,
        "upstream_symlinks": upstream_symlinks,
        "working_diff_bytes": working_diff_bytes,
        "history_unique_blob_bytes": history_blob_bytes,
        "history_unique_blob_mb": round(history_blob_bytes / (1024 * 1024), 2),
        "largest_history_blobs": top_blobs,
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


def audit_worktree_outbound_security(
    repo_root: Path,
    base_commit: str | None,
    *,
    full_outbound_scan: bool = False,
) -> dict[str, Any]:
    """Run outbound security audit on `competition/` (incl. tarballs) + changed/untracked files."""
    env_file = repo_root / ".env"
    env_path = env_file if env_file.is_file() else None
    if full_outbound_scan:
        return audit_directory(repo_root, env_path=env_path)

    total_files = 0
    total_tar_members = 0
    all_violations: list[dict[str, Any]] = []
    guarded = 0

    comp_dir = repo_root / "competition"
    if comp_dir.is_dir():
        comp_rep = audit_directory(comp_dir, env_path=env_path)
        total_files += int(comp_rep.get("files_scanned", 0))
        total_tar_members += int(comp_rep.get("tar_members_scanned", 0))
        guarded = max(guarded, int(comp_rep.get("live_env_secrets_guarded", 0)))
        all_violations.extend(comp_rep.get("violations", []))

    changed: set[str] = set()
    if base_commit:
        diff_names = _run_git(repo_root, "diff", "--name-only", base_commit)
        if diff_names.returncode == 0:
            changed.update(ln.strip() for ln in diff_names.stdout.splitlines() if ln.strip())
    changed.update(
        ln.strip()
        for ln in _run_git(repo_root, "ls-files", "--others", "--exclude-standard").stdout.splitlines()
        if ln.strip()
    )
    outside_comp = sorted(rel for rel in changed if not rel.startswith("competition/"))
    if outside_comp:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            copied = 0
            for rel in outside_comp:
                src = repo_root / rel
                if src.is_file() and not src.is_symlink():
                    dst = tmp_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    copied += 1
            if copied:
                delta_rep = audit_directory(tmp_root, env_path=env_path)
                total_files += int(delta_rep.get("files_scanned", 0))
                total_tar_members += int(delta_rep.get("tar_members_scanned", 0))
                guarded = max(guarded, int(delta_rep.get("live_env_secrets_guarded", 0)))
                all_violations.extend(delta_rep.get("violations", []))

    return {
        "target_root": repo_root.name,
        "files_scanned": total_files,
        "tar_members_scanned": total_tar_members,
        "live_env_secrets_guarded": guarded,
        "violation_count": len(all_violations),
        "violations": all_violations,
        "passed": len(all_violations) == 0,
    }


def validate_draft_manifest(manifest: Any) -> tuple[list[str], list[str]]:
    """Validate YAML structure for pending-GPU draft branches without requiring filled metrics."""
    errors: list[str] = []
    notes: list[str] = []
    if not isinstance(manifest, dict):
        return ["submission.yaml must parse to a YAML mapping"], notes

    missing_top = sorted(EXPECTED_TOP_KEYS - set(manifest.keys()))
    extra_top = sorted(set(manifest.keys()) - EXPECTED_TOP_KEYS)
    if missing_top or extra_top:
        errors.append(f"submission.yaml top keys mismatch missing={missing_top} extra={extra_top}")

    track = manifest.get("track")
    if track == "":
        notes.append("draft template track is currently empty")
    elif track not in VALID_TRACKS:
        errors.append(f"invalid draft track {track!r}")

    base = manifest.get("base_commit")
    if base == "":
        notes.append("draft template base_commit is currently empty")
    elif not isinstance(base, str) or not _HEX40_RE.match(base):
        errors.append(f"base_commit must be 40 lowercase hex chars or empty in draft, got {base!r}")

    if manifest.get("schema") != 1:
        errors.append(f"schema must be 1, got {manifest.get('schema')!r}")

    for section, expected in (
        ("run", EXPECTED_RUN_KEYS),
        ("result", EXPECTED_RESULT_KEYS),
        ("optimization", EXPECTED_OPT_KEYS),
        ("finetune", EXPECTED_FT_KEYS),
        ("partner", EXPECTED_PARTNER_KEYS),
    ):
        val = manifest.get(section)
        if not isinstance(val, dict):
            errors.append(f"manifest.{section} must be a mapping")
            continue
        miss = sorted(expected - set(val.keys()))
        ext = sorted(set(val.keys()) - expected)
        if miss or ext:
            errors.append(f"manifest.{section} keys mismatch missing={miss} extra={ext}")

    agents = manifest.get("agents")
    if not isinstance(agents, list):
        errors.append("manifest.agents must be a list")
    else:
        for idx, ag in enumerate(agents):
            if not isinstance(ag, dict) or set(ag.keys()) != EXPECTED_AGENT_KEYS:
                errors.append(f"manifest.agents[{idx}] must have keys {sorted(EXPECTED_AGENT_KEYS)}")

    res = manifest.get("result") or {}
    if isinstance(res, dict):
        if res.get("baseline") is None or res.get("value") is None:
            notes.append("pending GPU/CPU benchmark baseline/value metrics (currently null)")
        if (res.get("repeats") or 0) < MIN_CERTIFIED_REPEATS:
            notes.append(f"result.repeats is {res.get('repeats')!r} (needs >= {MIN_CERTIFIED_REPEATS} on final certification)")
    return errors, notes


def audit_worktree(
    repo_root: Path,
    *,
    allow_draft: bool = False,
    make_public: bool = False,
    allow_final_review: bool = False,
    scan_script: Path | None = None,
    full_outbound_scan: bool = False,
) -> dict[str, Any]:
    """Run all certification or draft release checks on one `whitecircle/halo` worktree."""
    errors: list[str] = []
    warnings: list[str] = []
    man_path = repo_root / "competition" / "submission.yaml"
    sub_path = repo_root / "competition" / "SUBMISSION.md"

    if not man_path.is_file():
        return {
            "worktree": repo_root.name,
            "path": str(repo_root),
            "allow_draft": allow_draft,
            "status": "needs_cleanup",
            "passed": False,
            "errors": [f"Missing {man_path}"],
            "warnings": [],
        }

    manifest = yaml.safe_load(man_path.read_text(encoding="utf-8"))
    track = manifest.get("track") if isinstance(manifest, dict) else None
    declared_base = manifest.get("base_commit") if isinstance(manifest, dict) else None
    final_review = manifest.get("final_review") if isinstance(manifest, dict) else None
    writeup = manifest.get("writeup") if isinstance(manifest, dict) else None

    if not (make_public or allow_final_review) and final_review is not False:
        errors.append(f"final_review must be False pre-cutoff, got {final_review!r}")

    repeats = None
    lockstep_errors: list[str] = []
    if isinstance(manifest, dict) and isinstance(manifest.get("result"), dict):
        repeats = manifest["result"].get("repeats")

    if allow_draft:
        draft_errs, draft_notes = validate_draft_manifest(manifest)
        errors.extend(draft_errs)
        warnings.extend(draft_notes)
    else:
        try:
            lock_rep = verify_repo(repo_root)
            lockstep_errors = list(lock_rep.get("errors", []))
        except SystemExit as exc:
            lockstep_errors = [str(exc)]
        errors.extend(lockstep_errors)
        if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < MIN_CERTIFIED_REPEATS:
            errors.append(f"result.repeats must be >= {MIN_CERTIFIED_REPEATS}, got {repeats!r}")

    git_audit = audit_git_tree_and_sizes(repo_root, declared_base, allow_draft=allow_draft)
    errors.extend(git_audit["errors"])
    warnings.extend(git_audit["warnings"])

    voice = run_voice_scan(sub_path, scan_script=_resolve_scan_script(repo_root, scan_script))
    if not voice["exists"]:
        errors.append(f"Missing {sub_path}")
    elif voice["strong_tells"] is None or voice["strong_tells"] > 0:
        errors.append(f"SUBMISSION.md voice scan failed: {voice['summary']}")
    elif (voice["patterns_over_limit"] or 0) > 0:
        msg = f"SUBMISSION.md has {voice['patterns_over_limit']} pattern(s) over limit: {voice['summary']}"
        if allow_draft:
            warnings.append(msg)
        else:
            errors.append(msg)

    sec = audit_worktree_outbound_security(
        repo_root,
        git_audit.get("resolved_base_commit"),
        full_outbound_scan=full_outbound_scan,
    )
    if not sec.get("passed"):
        errors.append(
            f"outbound_security_audit failed with {sec.get('violation_count')} violation(s): "
            f"{sec.get('violations', [])[:5]}"
        )

    passed = len(errors) == 0
    if not passed:
        status = "needs_cleanup"
    elif allow_draft:
        status = "draft_pending_gpu"
    else:
        status = "certified_ready"

    return {
        "worktree": repo_root.name,
        "path": str(repo_root),
        "track": track,
        "allow_draft": allow_draft,
        "status": status,
        "passed": passed,
        "final_review": final_review,
        "writeup": writeup or "",
        "repeats": repeats,
        "lockstep_errors": lockstep_errors,
        "reference_diff_bytes": git_audit["reference_diff_bytes"],
        "max_file_bytes": git_audit["max_file_bytes"],
        "working_diff_bytes": git_audit["working_diff_bytes"],
        "history_unique_blob_mb": git_audit.get("history_unique_blob_mb"),
        "largest_history_blobs": git_audit.get("largest_history_blobs", []),
        "voice_scan": voice,
        "outbound_security": {
            "passed": bool(sec.get("passed")),
            "files_scanned": int(sec.get("files_scanned", 0)),
            "tar_members_scanned": int(sec.get("tar_members_scanned", 0)),
            "violation_count": int(sec.get("violation_count", 0)),
        },
        "errors": errors,
        "warnings": warnings,
    }


def audit_public_writeups(
    target_root: Path,
    *,
    scan_script: Path | None = None,
    require_all: bool = False,
    strict_track_writeups: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify public writeup docs under `docs/PUBLIC_WRITEUP_*.md` and `docs/track_writeups/*.md` pass `scan.py` cleanly."""
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for rel in PUBLIC_WRITEUPS:
        fp = target_root / rel
        if not fp.is_file() and not require_all:
            continue
        rep = run_voice_scan(fp, scan_script=scan_script)
        results.append(rep)
        if not rep["passed"]:
            errors.append(f"{rel} failed voice scan: {rep['summary']}")
    track_writeups_dir = target_root / "docs" / "track_writeups"
    if track_writeups_dir.is_dir():
        for fp in sorted(track_writeups_dir.glob("*.md")):
            rel = str(fp.relative_to(target_root))
            rep = run_voice_scan(fp, scan_script=scan_script)
            results.append(rep)
            if strict_track_writeups and not rep["passed"]:
                errors.append(f"{rel} failed voice scan: {rep['summary']}")
    return results, errors


def build_ready_for_final_flip_checklist(
    repo_reports: list[dict[str, Any]],
    worktree_reports: list[dict[str, Any]],
    public_writeups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Produce a non-mutating Dec-13 final flip readiness checklist."""
    still_private_hf = [r["repo_id"] for r in repo_reports if r.get("private") is True]
    missing_writeups = [w["path"] for w in public_writeups if not w.get("passed")]

    per_worktree: list[dict[str, Any]] = []
    for wt in worktree_reports:
        remaining: list[str] = []
        if wt.get("errors"):
            remaining.extend(wt["errors"])
        if wt.get("final_review") is not True:
            remaining.append("set final_review: true in competition/submission.yaml")
        if not str(wt.get("writeup") or "").strip():
            remaining.append("populate writeup: URL in competition/submission.yaml")
        per_worktree.append(
            {
                "worktree": wt["worktree"],
                "status": wt["status"],
                "remaining_before_flip": remaining,
            }
        )

    return {
        "mutated": False,
        "hf_repos_still_private": still_private_hf,
        "hf_flip_command": "python3 scripts/pre_cutoff_release_check.py --make-public-for-final-submission",
        "public_writeups_failing_scan": missing_writeups,
        "worktrees": per_worktree,
    }


def _discover_default_worktrees(target_root: Path) -> list[tuple[Path, bool]]:
    parent = target_root.parent
    discovered: list[tuple[Path, bool]] = []
    for name in DEFAULT_CERTIFIED_WORKTREES:
        cand = parent / name
        if cand.is_dir():
            discovered.append((cand, False))
    for name in DEFAULT_DRAFT_WORKTREES:
        cand = parent / name
        if cand.is_dir():
            discovered.append((cand, True))
    return discovered


def discover_all_campaign_worktrees(target_root: Path) -> list[tuple[Path, bool]]:
    """Discover all active campaign opt-*, ft-*, ft-inkling, and autoresearch-* siblings."""
    parent = target_root.parent
    discovered = _discover_default_worktrees(target_root)
    seen = {p.resolve() for p, _ in discovered}
    certified_set = set(DEFAULT_CERTIFIED_WORKTREES)
    for cand in sorted(parent.iterdir()) if parent.is_dir() else []:
        if not cand.is_dir():
            continue
        name = cand.name
        if not (
            name.startswith("opt-")
            or name.startswith("ft-")
            or name.startswith("autoresearch-")
            or name == "ft-inkling"
        ):
            continue
        rcand = cand.resolve()
        if rcand in seen:
            continue
        seen.add(rcand)
        discovered.append((cand, name not in certified_set))
    return discovered


def _check_single_hf_spec(
    api: HfApi,
    spec: dict[str, Any],
    *,
    make_public: bool,
    errors: list[str],
) -> dict[str, Any]:
    repo_id = str(spec["repo_id"])
    repo_type = str(spec["repo_type"])
    required_files = tuple(spec["required_files"])
    forbidden_subs = tuple(spec["forbidden_substrings"])

    try:
        if repo_type == "dataset":
            info = api.dataset_info(repo_id)
        elif repo_type == "space":
            info = api.space_info(repo_id)
        else:
            info = api.model_info(repo_id)
    except Exception as exc:
        errors.append(f"HF {repo_type} repo {repo_id} unreachable or missing: {type(exc).__name__}: {exc}")
        return {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "track": spec["track"],
            "exists": False,
            "private": None,
            "missing_files": list(required_files),
            "forbidden_files": [],
        }

    remote_files = sorted(s.rfilename for s in (info.siblings or []))
    missing = [fn for fn in required_files if fn not in remote_files]
    forbidden_hits = [
        fn for fn in remote_files if any(sub in fn.lower() for sub in forbidden_subs)
    ]
    if missing:
        errors.append(f"{repo_id} ({repo_type}) is missing required files: {missing}")
    if forbidden_hits:
        errors.append(f"{repo_id} ({repo_type}) contains forbidden files: {forbidden_hits}")

    is_private = bool(info.private)
    if not make_public and not is_private:
        errors.append(f"{repo_id} ({repo_type}) is PUBLIC during pre-cutoff dry-run (expected private=True)!")

    return {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "track": spec["track"],
        "exists": True,
        "private": is_private,
        "file_count": len(remote_files),
        "files": remote_files,
        "missing_files": missing,
        "forbidden_files": forbidden_hits,
    }


def _check_hf_repos(
    api: HfApi,
    *,
    make_public: bool,
    errors: list[str],
    specs: tuple[dict[str, Any], ...] = STAGED_HF_REPOS,
) -> list[dict[str, Any]]:
    return [
        _check_single_hf_spec(api, spec, make_public=make_public, errors=errors)
        for spec in specs
    ]


def _discover_extra_worktree_hf_specs(
    wt_targets: list[tuple[Path, bool]],
    known_keys: set[tuple[str, str]],
) -> list[tuple[Path, dict[str, Any]]]:
    """Find any extra `narcolepticchicken/*` HF model/dataset repos referenced in audited `ft-*` worktrees."""
    extra: list[tuple[Path, dict[str, Any]]] = []
    seen = set(known_keys)
    for wt_path, wt_is_draft in wt_targets:
        if wt_is_draft:
            continue
        man_p = wt_path / "competition" / "submission.yaml"
        if not man_p.is_file():
            continue
        try:
            man = yaml.safe_load(man_p.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        if not isinstance(man, dict):
            continue
        track = str(man.get("track") or "")
        if not track.startswith("ft-"):
            continue
        ft = man.get("finetune") or {}
        if not isinstance(ft, dict):
            continue
        field_specs = (
            ("checkpoint", "model", ("adapter_model.safetensors", "adapter_config.json", "README.md")),
            ("dataset", "dataset", ("README.md",)),
            ("eval_data", "dataset", ("README.md",)),
        )
        for fk, rtype, req_files in field_specs:
            val = ft.get(fk)
            if is_valid_hf_repo_id(val) and str(val).startswith("narcolepticchicken/"):
                key = (str(val), rtype)
                if key not in seen:
                    seen.add(key)
                    extra.append(
                        (
                            wt_path,
                            {
                                "repo_id": str(val),
                                "repo_type": rtype,
                                "track": track,
                                "required_files": req_files,
                                "forbidden_substrings": ("pilot_20", ".env"),
                            },
                        )
                    )
    return extra


def _verify_worktree_writeup_space_urls(
    api: HfApi,
    wt_targets: list[tuple[Path, bool]],
    wt_by_path: dict[Path, dict[str, Any]],
) -> None:
    """Verify `*.hf.space` `writeup:` URLs match `api.space_info(...).host` and return HTTP 200."""
    hf_tok = (
        getattr(api, "token", None)
        or get_token()
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    )
    if not isinstance(hf_tok, str):
        hf_tok = ""
    space_info_cache: dict[str, Any] = {}
    subdomain_re = re.compile(r"^https://([a-z0-9-]+?)(?:\.static)?\.hf\.space(?:/.*)?$", re.IGNORECASE)

    for wt_path, wt_is_draft in wt_targets:
        if wt_is_draft or wt_path not in wt_by_path:
            continue
        man_p = wt_path / "competition" / "submission.yaml"
        if not man_p.is_file():
            continue
        try:
            man = yaml.safe_load(man_p.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        if not isinstance(man, dict):
            continue
        writeup_url = str(man.get("writeup") or "").strip()
        if not writeup_url:
            continue
        wt_obj = wt_by_path[wt_path]
        wt_errs: list[str] = []

        m = subdomain_re.match(writeup_url)
        if m and m.group(1).lower().startswith("narcolepticchicken-"):
            space_slug = m.group(1)[len("narcolepticchicken-") :]
            repo_id = f"narcolepticchicken/{space_slug}"
            try:
                if repo_id not in space_info_cache:
                    space_info_cache[repo_id] = api.space_info(repo_id)
                sinfo = space_info_cache[repo_id]
                expected_host = str(getattr(sinfo, "host", "") or "").rstrip("/")
                if expected_host and not (
                    writeup_url == expected_host or writeup_url.startswith(expected_host + "/")
                ):
                    wt_errs.append(
                        f"writeup URL {writeup_url!r} host mismatch for Space {repo_id} "
                        f"(sdk={getattr(sinfo, 'sdk', None)!r}): expected prefix {expected_host!r}"
                    )
            except Exception as exc:
                wt_errs.append(f"writeup Space {repo_id} lookup failed: {type(exc).__name__}: {exc}")

        if ".hf.space" in writeup_url or "huggingface.co/spaces/" in writeup_url:
            headers = {"User-Agent": "litil-pre-cutoff-release-check/1.0"}
            if hf_tok:
                headers["Authorization"] = f"Bearer {hf_tok}"
            try:
                resp = requests.get(writeup_url, headers=headers, timeout=15)
                wt_obj["writeup_http_status"] = int(resp.status_code)
                if resp.status_code != 200:
                    wt_errs.append(
                        f"writeup URL {writeup_url!r} returned HTTP {resp.status_code} (expected 200)"
                    )
            except Exception as exc:
                wt_obj["writeup_http_status"] = None
                wt_errs.append(f"writeup URL {writeup_url!r} GET failed: {type(exc).__name__}: {exc}")

        partner_cfg = man.get("partner") if isinstance(man.get("partner"), dict) else {}
        partner_video = str(partner_cfg.get("video") or "").strip()
        if partner_video and (".hf.space" in partner_video or "huggingface.co/spaces/" in partner_video):
            mv = subdomain_re.match(partner_video)
            if mv and mv.group(1).lower().startswith("narcolepticchicken-"):
                v_slug = mv.group(1)[len("narcolepticchicken-") :]
                v_repo_id = f"narcolepticchicken/{v_slug}"
                try:
                    if v_repo_id not in space_info_cache:
                        space_info_cache[v_repo_id] = api.space_info(v_repo_id)
                    vsinfo = space_info_cache[v_repo_id]
                    v_host = str(getattr(vsinfo, "host", "") or "").rstrip("/")
                    if v_host and not (partner_video == v_host or partner_video.startswith(v_host + "/")):
                        wt_errs.append(
                            f"partner.video URL {partner_video!r} host mismatch for Space {v_repo_id}: expected prefix {v_host!r}"
                        )
                except Exception as exc:
                    wt_errs.append(f"partner.video Space {v_repo_id} lookup failed: {type(exc).__name__}: {exc}")
            v_headers = {"User-Agent": "litil-pre-cutoff-release-check/1.0", "Range": "bytes=0-1023"}
            if hf_tok:
                v_headers["Authorization"] = f"Bearer {hf_tok}"
            try:
                v_resp = requests.get(partner_video, headers=v_headers, timeout=15)
                wt_obj["partner_video_http_status"] = int(v_resp.status_code)
                if v_resp.status_code not in (200, 206):
                    wt_errs.append(
                        f"partner.video URL {partner_video!r} returned HTTP {v_resp.status_code} (expected 200 or 206)"
                    )
            except Exception as exc:
                wt_obj["partner_video_http_status"] = None
                wt_errs.append(f"partner.video URL {partner_video!r} GET failed: {type(exc).__name__}: {exc}")

        if wt_errs:
            wt_obj["errors"].extend(wt_errs)
            wt_obj["passed"] = False
            wt_obj["status"] = "needs_cleanup"


def _set_hf_repo_visibility(api: Any, *, repo_id: str, repo_type: str, private: bool) -> None:
    """Update repo visibility using `update_repo_settings` (`huggingface_hub >= 1.0`) or `update_repo_visibility`."""
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=repo_id, repo_type=repo_type, private=private)
    elif hasattr(api, "update_repo_visibility"):
        api.update_repo_visibility(repo_id=repo_id, repo_type=repo_type, private=private)
    else:
        raise AttributeError(f"{type(api).__name__} lacks update_repo_settings / update_repo_visibility")


def run_pre_cutoff_check(
    *,
    target_root: Path = ROOT,
    make_public: bool = False,
    allow_final_review: bool = False,
    hf_api: HfApi | None = None,
    include_worktrees: bool = False,
    worktrees: list[tuple[Path, bool]] | None = None,
    strict_worktrees: bool = False,
    ready_for_final_flip: bool = False,
    scan_script: Path | None = None,
    full_outbound_scan: bool = False,
) -> dict[str, Any]:
    """Audit outbound security, staged HF repos, writeups, manifests, and worktrees."""
    _load_dotenv_if_present(target_root)
    api = hf_api or HfApi()
    errors: list[str] = []

    sec_report = audit_directory(target_root)
    if not sec_report.get("passed"):
        errors.append(
            f"outbound_security_audit failed with {sec_report.get('violation_count')} violation(s): "
            f"{sec_report.get('violations', [])[:5]}"
        )

    sub_yaml_path = _locate_submission_yaml(target_root)
    final_review_val: Any = None
    if sub_yaml_path is not None:
        manifest = yaml.safe_load(sub_yaml_path.read_text(encoding="utf-8")) or {}
        final_review_val = manifest.get("final_review")
        if not (make_public or allow_final_review) and final_review_val is not False:
            errors.append(
                f"{sub_yaml_path.name} has final_review={final_review_val!r}; expected False during pre-cutoff staging."
            )

    writeup_reports, writeup_errors = audit_public_writeups(
        target_root,
        scan_script=scan_script,
        require_all=(target_root / "docs").is_dir() and all((target_root / p).exists() for p in PUBLIC_WRITEUPS),
        strict_track_writeups=bool(strict_worktrees or make_public),
    )
    errors.extend(writeup_errors)

    repo_reports = _check_hf_repos(api, make_public=make_public, errors=errors)

    wt_targets: list[tuple[Path, bool]] = []
    if worktrees is not None:
        wt_targets = worktrees
    elif include_worktrees:
        wt_targets = _discover_default_worktrees(target_root)

    wt_reports: list[dict[str, Any]] = []
    wt_by_path: dict[Path, dict[str, Any]] = {}
    for wt_path, wt_is_draft in wt_targets:
        rep = audit_worktree(
            wt_path,
            allow_draft=wt_is_draft,
            make_public=make_public,
            allow_final_review=allow_final_review,
            scan_script=scan_script,
            full_outbound_scan=full_outbound_scan,
        )
        wt_reports.append(rep)
        wt_by_path[wt_path] = rep

    all_flip_specs: list[dict[str, Any]] = list(STAGED_HF_REPOS)
    optional_repo_reports: list[dict[str, Any]] = []
    if type(api).__name__ == "HfApi":
        for opt_spec in OPTIONAL_STAGED_HF_REPOS:
            opt_repo_id = str(opt_spec["repo_id"])
            opt_repo_type = str(opt_spec["repo_type"])
            try:
                if opt_repo_type == "dataset":
                    api.dataset_info(opt_repo_id)
                elif opt_repo_type == "space":
                    api.space_info(opt_repo_id)
                else:
                    api.model_info(opt_repo_id)
            except Exception as exc:
                if "RepositoryNotFoundError" in type(exc).__name__ or "404" in str(exc):
                    optional_repo_reports.append(
                        {
                            "repo_id": opt_repo_id,
                            "repo_type": opt_repo_type,
                            "track": opt_spec["track"],
                            "exists": False,
                            "optional": True,
                            "private": None,
                        }
                    )
                    continue
            opt_errs: list[str] = []
            opt_rep = _check_single_hf_spec(api, opt_spec, make_public=make_public, errors=opt_errs)
            opt_rep["optional"] = True
            is_in_flight = bool(opt_rep.get("missing_files"))
            opt_rep["in_flight"] = is_in_flight
            for err_msg in opt_errs:
                if "missing required files" in err_msg and is_in_flight:
                    continue
                errors.append(err_msg)
            optional_repo_reports.append(opt_rep)
            if not is_in_flight:
                repo_reports.append(opt_rep)
                all_flip_specs.append(opt_spec)

    if wt_targets and type(api).__name__ == "HfApi":
        known_keys = {(str(s["repo_id"]), str(s["repo_type"])) for s in all_flip_specs}
        for wt_path, extra_spec in _discover_extra_worktree_hf_specs(wt_targets, known_keys):
            wt_hf_errs: list[str] = []
            extra_rep = _check_single_hf_spec(api, extra_spec, make_public=make_public, errors=wt_hf_errs)
            repo_reports.append(extra_rep)
            all_flip_specs.append(extra_spec)
            if wt_hf_errs and wt_path in wt_by_path:
                wt_obj = wt_by_path[wt_path]
                wt_obj["errors"].extend(wt_hf_errs)
                wt_obj["passed"] = False
                wt_obj["status"] = "needs_cleanup"
        _verify_worktree_writeup_space_urls(api, wt_targets, wt_by_path)

    worktrees_passed: bool | None = None
    if wt_reports:
        worktrees_passed = all(w["passed"] for w in wt_reports)
        if strict_worktrees and not worktrees_passed:
            for w in wt_reports:
                if not w["passed"]:
                    errors.extend(f"[{w['worktree']}] {err}" for err in w["errors"])

    core_passed = len(errors) == 0
    if make_public:
        if not core_passed or (wt_reports and not worktrees_passed):
            errors.append("Aborted public visibility flip because pre-flight checks reported errors.")
        else:
            for idx, spec in enumerate(all_flip_specs):
                repo_id = str(spec["repo_id"])
                repo_type = str(spec["repo_type"])
                _set_hf_repo_visibility(api, repo_id=repo_id, repo_type=repo_type, private=False)
                if repo_type == "dataset":
                    refreshed = api.dataset_info(repo_id)
                elif repo_type == "space":
                    refreshed = api.space_info(repo_id)
                else:
                    refreshed = api.model_info(repo_id)
                repo_reports[idx]["private"] = bool(refreshed.private)
                if refreshed.private:
                    errors.append(f"Failed to flip {repo_id} ({repo_type}) to public visibility.")

    checklist = (
        build_ready_for_final_flip_checklist(repo_reports, wt_reports, writeup_reports)
        if ready_for_final_flip
        else None
    )

    return {
        "mode": (
            "make_public_for_final_submission"
            if make_public
            else ("ready_for_final_flip_dry_run" if ready_for_final_flip else "dry_run")
        ),
        "passed": len(errors) == 0,
        "core_passed": core_passed,
        "outbound_security_passed": bool(sec_report.get("passed")),
        "outbound_files_scanned": int(sec_report.get("files_scanned", 0)),
        "final_review": final_review_val,
        "public_writeups": writeup_reports,
        "staged_hf_repos": repo_reports,
        "optional_hf_repos": optional_repo_reports,
        "worktrees": wt_reports,
        "worktrees_passed": worktrees_passed,
        "ready_for_final_flip_checklist": checklist,
        "dec_13_cutoff_steps": list(DEC_13_CUTOFF_STEPS),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify pre-cutoff HF staging, outbound security, voice quality, git bounds, and worktree manifests."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Read-only pre-cutoff verification (default; never flips any repo public).",
    )
    parser.add_argument(
        "--make-public-for-final-submission",
        action="store_true",
        default=False,
        help="Explicit Dec-13 cutoff switch to flip staged HF model and dataset repos public.",
    )
    parser.add_argument(
        "--ready-for-final-flip",
        action="store_true",
        default=False,
        help="Dry-run checklist reporting what remains before final Dec-13 flip without mutating files.",
    )
    parser.add_argument(
        "--worktree",
        action="append",
        type=Path,
        default=None,
        help="Specific halo worktree path(s) to audit (repeatable). Defaults to discovering certified + draft halo-* siblings.",
    )
    parser.add_argument(
        "--no-worktrees",
        action="store_true",
        default=False,
        help="Skip auditing sibling halo-* worktrees.",
    )
    parser.add_argument(
        "--allow-draft",
        action="store_true",
        default=False,
        help="Treat explicitly passed --worktree path(s) as pending-GPU draft branches.",
    )
    parser.add_argument(
        "--strict-worktrees",
        action="store_true",
        default=False,
        help="Fail exit status if ANY audited worktree fails (default audit mode reports per-worktree status without blocking on pending Step 4 branches).",
    )
    parser.add_argument(
        "--full-outbound-scan",
        action="store_true",
        default=False,
        help="Scan all unchanged upstream files inside each halo worktree instead of competition/ + changed/untracked files.",
    )
    parser.add_argument(
        "--allow-final-review",
        action="store_true",
        default=False,
        help="Permit final_review: true in competition/submission.yaml during final Dec-13 pre-push verification.",
    )
    parser.add_argument(
        "--all-campaign",
        action="store_true",
        default=False,
        help="Discover and audit all active opt-*, ft-*, ft-inkling, and autoresearch-* sibling worktrees.",
    )
    parser.add_argument("--scan-script", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)

    explicit_worktrees: list[tuple[Path, bool]] | None = None
    include_worktrees = not args.no_worktrees
    strict_worktrees = bool(args.strict_worktrees or args.make_public_for_final_submission)
    if args.worktree:
        explicit_worktrees = [(wt.resolve(), bool(args.allow_draft)) for wt in args.worktree]
        include_worktrees = True
        strict_worktrees = True
    elif args.all_campaign:
        explicit_worktrees = discover_all_campaign_worktrees(args.root.resolve())
        include_worktrees = True

    report = run_pre_cutoff_check(
        target_root=args.root.resolve(),
        make_public=bool(args.make_public_for_final_submission),
        allow_final_review=bool(args.allow_final_review),
        include_worktrees=include_worktrees,
        worktrees=explicit_worktrees,
        strict_worktrees=strict_worktrees,
        ready_for_final_flip=bool(args.ready_for_final_flip),
        scan_script=args.scan_script.resolve() if args.scan_script else None,
        full_outbound_scan=bool(args.full_outbound_scan),
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
