#!/usr/bin/env python3
"""Upload the audited Clause Check backend to the private Hugging Face Space and collapse its history.

The file list mirrors what the Space already serves (Dockerfile, README, carveout/, web/, the allowlisted
artifacts and the walkthrough media), so nothing outside that allowlist leaves the machine. Every text file
is scanned with `outbound_security_audit.scan_text_blob` before upload. The Space stays private.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.outbound_security_audit import _load_live_env_secret_values, scan_text_blob  # noqa: E402

REPO_ID = "narcolepticchicken/clause-check"
DROP = {
    "artifacts/five_branch_audit_report.json",
    "artifacts/demo_video/litil_clause_check_walkthrough_1080p.webm",
    "artifacts/demo_video/litil_clause_check_founder_walkthrough_1080p_master.mp4",
}
EXCLUDED_SUBSTRINGS = ("autoresearch_wave3_hil", "_master.mp4", "_master.webm")
BINARY_SUFFIXES = {".png", ".mp4", ".webm", ".jpg", ".jpeg", ".gz"}


def plan(api) -> tuple[dict[str, Path], list[str]]:
    remote = api.list_repo_files(REPO_ID, repo_type="space")
    adds: dict[str, Path] = {}
    deletes: list[str] = []
    for rel in remote:
        if rel == ".gitattributes":
            continue
        local = ROOT / rel
        if rel in DROP or any(sub in rel for sub in EXCLUDED_SUBSTRINGS):
            deletes.append(rel)
            continue
        if not local.is_file():
            # Space-only files (Dockerfile, scripts/__init__.py) have no local copy; leave them untouched.
            continue
        adds[rel] = local
    for sub in ("carveout",):
        for p in (ROOT / sub).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if "__pycache__" not in rel:
                adds.setdefault(rel, p)
    return adds, deletes


SPACE_README_FRONTMATTER = """---
title: Litil Clause Check
sdk: docker
app_port: 7860
pinned: false
---

"""

SPACE_WRITEUPS_BASE = "https://narcolepticchicken-litil-halo-writeups.static.hf.space"
SPACE_DOC_LINK_MAP: dict[str, str] = {
    "docs/track_writeups/ft_inkling.md": f"{SPACE_WRITEUPS_BASE}/ft-inkling.html",
    "docs/PUBLIC_WRITEUP_CARVEOUT.md": f"{SPACE_WRITEUPS_BASE}/ft-inkling.html",
    "docs/PUBLIC_WRITEUP_FT_HF.md": f"{SPACE_WRITEUPS_BASE}/ft-hf.html",
    "docs/PUBLIC_WRITEUP_OPT_TRACKS.md": f"{SPACE_WRITEUPS_BASE}/index.html#benchmark-recipes",
}
_RELATIVE_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?!https?://|mailto:|#)([^)]+)\)")


def _space_readme_bytes(local_readme: Path) -> bytes:
    txt = local_readme.read_text(encoding="utf-8")
    for rel_target, pub_url in SPACE_DOC_LINK_MAP.items():
        txt = txt.replace(f"]({rel_target})", f"]({pub_url})")
    if "Built for the White Circle Halo Competition" not in txt:
        txt = txt.replace(
            "**Team lead:** @narcolepticchicken\n\n",
            "**Team lead:** @narcolepticchicken\n\nBuilt for the White Circle Halo Competition. ",
            1,
        )
    if "Built for the White Circle Halo Competition" not in txt:
        raise ValueError("Space README.md is missing 'Built for the White Circle Halo Competition'")
    bad_links = _RELATIVE_MD_LINK_RE.findall(txt)
    if bad_links:
        raise ValueError(f"Space README.md contains relative links that break on HF Space card: {bad_links}")
    if not txt.startswith("---\n"):
        txt = SPACE_README_FRONTMATTER + txt
    return txt.encode("utf-8")


def scan(adds: dict[str, Path]) -> list[str]:
    secrets = _load_live_env_secret_values(ROOT / ".env")
    viols: list[str] = []
    for rel, p in sorted(adds.items()):
        if p.suffix.lower() in BINARY_SUFFIXES:
            continue
        blob = (
            _space_readme_bytes(p).decode("utf-8")
            if rel == "README.md"
            else p.read_text(encoding="utf-8", errors="replace")
        )
        viols.extend(scan_text_blob(rel, blob, secrets))
    return viols


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--dump-readme", type=Path, help="Optional local path to inspect generated Space README.md")
    args = ap.parse_args()

    if args.dump_readme is not None:
        args.dump_readme.parent.mkdir(parents=True, exist_ok=True)
        args.dump_readme.write_bytes(_space_readme_bytes(ROOT / "README.md"))

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()
    info = api.space_info(REPO_ID)
    if info.private is not True:
        raise SystemExit(f"{REPO_ID} is not private; refusing to upload")
    adds, deletes = plan(api)
    viols = scan(adds)
    print(f"{len(adds)} files to upload, {len(deletes)} to delete: {deletes}")
    if viols:
        print("\n".join(viols[:40]))
        raise SystemExit(f"{len(viols)} outbound security violations; fix before upload")
    print("outbound security scan: 0 violations")
    if not args.upload:
        return 0

    ops = [
        CommitOperationAdd(
            path_in_repo=r,
            path_or_fileobj=_space_readme_bytes(p) if r == "README.md" else str(p),
        )
        for r, p in sorted(adds.items())
    ]
    ops += [CommitOperationDelete(path_in_repo=r) for r in deletes]
    api.create_commit(
        repo_id=REPO_ID,
        repo_type="space",
        operations=ops,
        parent_commit=info.sha,
        commit_message="Update Litil Clause Check backend",
    )
    api.super_squash_history(
        repo_id=REPO_ID,
        repo_type="space",
        commit_message="Initial release of Litil Clause Check for White Circle Halo Competition",
    )
    live = set(api.list_repo_files(REPO_ID, repo_type="space"))
    orphans = []
    for lf in api.list_lfs_files(REPO_ID, repo_type="space"):
        if lf.filename not in live:
            orphans.append(lf)
    if orphans:
        api.permanently_delete_lfs_files(REPO_ID, orphans, rewrite_history=True, repo_type="space")
    info = api.space_info(REPO_ID)
    commits = api.list_repo_commits(REPO_ID, repo_type="space")
    print(f"private={info.private} commits={len(commits)} head={info.sha} purged_lfs={len(orphans)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
