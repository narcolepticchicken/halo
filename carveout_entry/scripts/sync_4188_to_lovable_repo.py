#!/usr/bin/env python3
"""Stage or sync the Litil Clause Check `:4188` web UI as a minimal Vite static frontend repository.

Supports two modes:
  1. Local directory staging and Vite build verification:
       python3 scripts/sync_4188_to_lovable_repo.py --local-dir /tmp/lovable_4188_test
  2. Remote GitHub repository sync for Lovable two-way GitHub integration:
       python3 scripts/sync_4188_to_lovable_repo.py --repo narcolepticchicken/<lovable-repo>

Every generated file is scanned with `outbound_security_audit.scan_text_blob` before any file is written
or committed, and `npm run build` (`vite build` -> `dist/`) is verified with zero errors.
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.outbound_security_audit import _load_live_env_secret_values, scan_text_blob  # noqa: E402

WEB_DIR = ROOT / "web"
ALLOWED_GITHUB_OWNER = "narcolepticchicken"
FORBIDDEN_TARGET_REPOS = frozenset(
    {
        "narcolepticchicken/halo",
        "narcolepticchicken/halo-private",
    }
)

WRITEUPS_STATIC_BASE = "https://narcolepticchicken-litil-halo-writeups.static.hf.space"
REMOTE_MP4_URL = f"{WRITEUPS_STATIC_BASE}/demo/litil_clause_check_walkthrough_1080p.mp4"
REMOTE_VTT_URL = f"{WRITEUPS_STATIC_BASE}/demo/litil_clause_check_walkthrough_1080p.vtt"
REMOTE_POSTER_URL = f"{WRITEUPS_STATIC_BASE}/poster.png"
REMOTE_WRITEUPS_URL = f"{WRITEUPS_STATIC_BASE}/index.html"

GIT_IDENTITY_ENV = {
    "GIT_AUTHOR_NAME": "narcolepticchicken",
    "GIT_AUTHOR_EMAIL": "narcolepticchicken@users.noreply.github.com",
    "GIT_COMMITTER_NAME": "narcolepticchicken",
    "GIT_COMMITTER_EMAIL": "narcolepticchicken@users.noreply.github.com",
}

WALKTHROUGH_DRAWER_HTML = f"""      <!-- COLLAPSIBLE PRODUCT WALKTHROUGH VIDEO DRAWER -->
      <details class="pipeline-drawer" id="walkthrough">
        <summary class="pipeline-drawer-summary" id="walkthrough-drawer-summary">
          <span class="pipeline-summary-left">
            <span class="pipeline-toggle-glyph" aria-hidden="true">+</span>
            <span class="pipeline-summary-title">Product walkthrough</span>
            <span class="pipeline-summary-meta">Narrated 1080p walkthrough with English captions.</span>
          </span>
          <span class="pipeline-summary-action">Watch video</span>
        </summary>
        <div class="pipeline-drawer-body">
          <video
            id="walkthrough-video"
            controls
            preload="metadata"
            crossorigin="anonymous"
            poster="{REMOTE_POSTER_URL}"
            style="display:block;width:100%;aspect-ratio:16/9;background:#111311;border:1px solid var(--rule-strong);"
          >
            <source src="{REMOTE_MP4_URL}" type="video/mp4" />
            <track kind="captions" srclang="en" label="English" src="{REMOTE_VTT_URL}" default />
          </video>
          <p class="retest-meta" style="margin:10px 0 0;">
            <a href="{REMOTE_MP4_URL}" target="_blank" rel="noopener noreferrer">Open MP4</a>
            &middot;
            <a href="{REMOTE_VTT_URL}" target="_blank" rel="noopener noreferrer">English captions (.vtt)</a>
            &middot;
            <a href="{REMOTE_WRITEUPS_URL}" target="_blank" rel="noopener noreferrer">Technical writeups</a>
          </p>
        </div>
      </details>"""

VITE_CONFIG_JS = """import { defineConfig } from "vite";

export default defineConfig({
  server: {
    host: "::",
    port: 8080,
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
"""

GITIGNORE_TXT = """node_modules/
dist/
.DS_Store
*.local
.env
.env.*
"""

FRONTEND_README_MD = f"""# Litil Clause Check Frontend

**Team lead:** @narcolepticchicken

Static Vite frontend for [Litil Clause Check](https://carveout.lovable.app), paired with the hosted Clause Check API backend and the [technical writeups]({REMOTE_WRITEUPS_URL}).

## Local development and production build

```bash
npm install
npm run dev
npm run build
```
"""

STALE_TEMPLATE_PATHS = (
    "src",
    "public",
    "tsconfig.json",
    "tsconfig.app.json",
    "tsconfig.node.json",
    "vite.config.ts",
    "tailwind.config.ts",
    "tailwind.config.js",
    "postcss.config.js",
    "postcss.config.cjs",
    "components.json",
    "eslint.config.js",
    "bun.lockb",
    "bun.lock",
)


def build_standalone_index_html(raw_html: str) -> str:
    """Adapt `web/index.html` for standalone Vite bundling and cross-origin walkthrough playback."""
    html, n_css = re.subn(
        r'<link\s+rel="stylesheet"\s+href="styles\.css(?:\?[^"]*)?"\s*/?>',
        '<link rel="stylesheet" href="./styles.css" />',
        raw_html,
        count=1,
    )
    if n_css != 1:
        raise ValueError("Expected one styles.css stylesheet link in web/index.html")

    html, n_js = re.subn(
        r'<script\s+src="app\.js(?:\?[^"]*)?"\s*></script>',
        '<script type="module" src="./app.js"></script>',
        html,
        count=1,
    )
    if n_js != 1:
        raise ValueError("Expected one app.js script tag in web/index.html")

    # Rewrite any local `/demo/...` media paths to the hosted static Space URLs for cross-origin playback.
    html = re.sub(
        r'(?:(?:\.|https?://[^"\'\s]+)?/demo/)?litil_clause_check_walkthrough_1080p\.mp4',
        REMOTE_MP4_URL,
        html,
    )
    html = re.sub(
        r'(?:(?:\.|https?://[^"\'\s]+)?/demo/)?litil_clause_check_walkthrough_1080p\.vtt',
        REMOTE_VTT_URL,
        html,
    )
    html = re.sub(
        r'(?:(?:\.|https?://[^"\'\s]+)?/demo/)?litil_clause_check_poster_1080p\.png|(?:\./)?poster\.png',
        REMOTE_POSTER_URL,
        html,
    )

    if "<video" not in html:
        anchor_match = re.search(
            r'(<details\s+class="pipeline-drawer"\s+id="pipeline-drawer">.*?</details>)',
            html,
            flags=re.DOTALL,
        )
        if not anchor_match:
            raise ValueError("Could not locate #pipeline-drawer anchor in web/index.html")
        html = (
            html[: anchor_match.end()]
            + "\n\n"
            + WALKTHROUGH_DRAWER_HTML
            + html[anchor_match.end() :]
        )
    elif 'crossorigin="anonymous"' not in html:
        html = html.replace("<video ", '<video crossorigin="anonymous" ', 1)

    return html


def build_package_json() -> str:
    pkg = {
        "name": "litil-clause-check",
        "private": True,
        "version": "1.0.0",
        "type": "module",
        "scripts": {
            "dev": "vite",
            "build": "vite build",
            "build:dev": "vite build --mode development",
            "preview": "vite preview",
        },
        "devDependencies": {
            "vite": "^5.4.14",
        },
    }
    return json.dumps(pkg, indent=2) + "\n"


def assemble_vite_files() -> dict[str, str]:
    raw_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    raw_css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
    raw_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    files = {
        "index.html": build_standalone_index_html(raw_html),
        "styles.css": raw_css,
        "app.js": raw_js,
        "package.json": build_package_json(),
        "vite.config.js": VITE_CONFIG_JS,
        ".gitignore": GITIGNORE_TXT,
        "README.md": FRONTEND_README_MD,
    }

    live_secrets = _load_live_env_secret_values(ROOT / ".env")
    violations: list[str] = []
    for rel, text in sorted(files.items()):
        violations.extend(scan_text_blob(rel, text, live_secrets))
    if violations:
        raise RuntimeError(
            f"Outbound security scan failed with {len(violations)} violation(s):\n"
            + "\n".join(violations[:25])
        )
    return files


def _validate_target_dir(target_dir: Path) -> Path:
    resolved = target_dir.resolve()
    forbidden_dirs = {
        ROOT.resolve(),
        WEB_DIR.resolve(),
        Path.home().resolve(),
        Path("/").resolve(),
    }
    if resolved in forbidden_dirs or ROOT.resolve() in resolved.parents and resolved.parent == ROOT.resolve():
        raise ValueError(f"Refusing to overwrite protected directory: {resolved}")
    return resolved


def stage_files_into_directory(target_dir: Path, files: dict[str, str], *, clean_stale: bool = False) -> None:
    resolved = _validate_target_dir(target_dir)
    resolved.mkdir(parents=True, exist_ok=True)

    if clean_stale:
        for rel_stale in STALE_TEMPLATE_PATHS:
            candidate = resolved / rel_stale
            if candidate.is_symlink() or candidate.is_file():
                candidate.unlink()
            elif candidate.is_dir():
                shutil.rmtree(candidate)

    for rel, content in sorted(files.items()):
        out_path = resolved / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")


def verify_vite_build(target_dir: Path) -> dict[str, object]:
    npm_bin = shutil.which("npm")
    if not npm_bin:
        raise RuntimeError("npm is required to verify the Vite build pipeline")

    subprocess.run(
        [npm_bin, "install", "--no-audit", "--no-fund"],
        cwd=str(target_dir),
        check=True,
    )
    subprocess.run(
        [npm_bin, "run", "build"],
        cwd=str(target_dir),
        check=True,
    )

    dist_dir = target_dir / "dist"
    dist_index = dist_dir / "index.html"
    if not dist_index.is_file():
        raise RuntimeError(f"Vite build did not produce {dist_index}")

    built_html = dist_index.read_text(encoding="utf-8")
    for expected_url in (REMOTE_MP4_URL, REMOTE_VTT_URL, REMOTE_POSTER_URL):
        if expected_url not in built_html:
            raise RuntimeError(f"Built dist/index.html is missing expected media URL: {expected_url}")

    assets_dir = dist_dir / "assets"
    asset_files = sorted(p.name for p in assets_dir.glob("*")) if assets_dir.is_dir() else []
    if not any(name.endswith(".js") for name in asset_files) or not any(name.endswith(".css") for name in asset_files):
        raise RuntimeError(f"Expected bundled .js and .css assets in {assets_dir}, found: {asset_files}")

    return {
        "dist_index": str(dist_index),
        "asset_files": asset_files,
        "dist_bytes": sum(p.stat().st_size for p in dist_dir.rglob("*") if p.is_file()),
    }


def _validate_repo_slug(repo_slug: str) -> str:
    slug = repo_slug.strip().removesuffix(".git").strip("/")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", slug):
        raise ValueError(f"Expected owner/repo slug, got {repo_slug!r}")
    owner, _ = slug.split("/", 1)
    if owner != ALLOWED_GITHUB_OWNER:
        raise ValueError(f"Repository owner must be {ALLOWED_GITHUB_OWNER!r}, got {owner!r}")
    if slug.lower() in FORBIDDEN_TARGET_REPOS:
        raise ValueError(f"Refusing to sync standalone frontend into protected repository {slug!r}")
    return slug


def sync_to_github_repo(
    repo_slug: str,
    files: dict[str, str],
    *,
    branch: str | None = None,
    create_private: bool = False,
    skip_build: bool = False,
    dry_run: bool = False,
) -> dict[str, object]:
    slug = _validate_repo_slug(repo_slug)
    gh_bin = shutil.which("gh")
    if not gh_bin:
        raise RuntimeError("GitHub CLI (`gh`) is required for --repo sync")

    view_proc = subprocess.run(
        [gh_bin, "repo", "view", slug, "--json", "nameWithOwner,isPrivate,defaultBranchRef"],
        capture_output=True,
        text=True,
    )
    if view_proc.returncode != 0:
        if not create_private:
            raise RuntimeError(
                f"Repository {slug} was not found (pass --create-private to create a new private repo): "
                f"{view_proc.stderr.strip()}"
            )
        subprocess.run([gh_bin, "repo", "create", slug, "--private"], check=True)
        default_branch = branch or "main"
    else:
        meta = json.loads(view_proc.stdout)
        default_branch = branch or ((meta.get("defaultBranchRef") or {}).get("name")) or "main"

    git_env = {**os.environ, **GIT_IDENTITY_ENV}
    with tempfile.TemporaryDirectory(prefix="litil_lovable_sync_") as tmp:
        work = Path(tmp) / "repo"
        subprocess.run([gh_bin, "repo", "clone", slug, str(work)], check=True, env=git_env)

        has_commits = (
            subprocess.run(
                ["git", "-C", str(work), "rev-parse", "--verify", "HEAD"],
                capture_output=True,
            ).returncode
            == 0
        )
        if has_commits:
            subprocess.run(["git", "-C", str(work), "checkout", "-B", default_branch], check=True, env=git_env)
        else:
            subprocess.run(["git", "-C", str(work), "checkout", "--orphan", default_branch], check=True, env=git_env)

        stage_files_into_directory(work, files, clean_stale=True)
        build_receipt = None if skip_build else verify_vite_build(work)

        # Clean build artifacts before staging git tree
        for ephemeral in ("node_modules", "dist"):
            ep = work / ephemeral
            if ep.is_dir():
                shutil.rmtree(ep)

        subprocess.run(["git", "-C", str(work), "add", "-A"], check=True, env=git_env)
        status = subprocess.check_output(["git", "-C", str(work), "status", "--porcelain"], text=True).strip()
        pushed = False
        if status:
            subprocess.run(
                ["git", "-C", str(work), "commit", "-m", "Sync Litil Clause Check Vite frontend"],
                check=True,
                env=git_env,
            )
            if not dry_run:
                subprocess.run(
                    ["git", "-C", str(work), "push", "-u", "origin", default_branch],
                    check=True,
                    env=git_env,
                )
                pushed = True

        head_sha = subprocess.check_output(
            ["git", "-C", str(work), "rev-parse", "HEAD"],
            text=True,
        ).strip()

    return {
        "repo": slug,
        "branch": default_branch,
        "head_sha": head_sha,
        "changed": bool(status),
        "pushed": pushed,
        "dry_run": dry_run,
        "build": build_receipt,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--local-dir",
        type=Path,
        help="Local directory in which to stage and build-verify the Vite frontend",
    )
    target.add_argument(
        "--repo",
        type=str,
        help="GitHub repository slug (`narcolepticchicken/<repo>`) connected to Lovable",
    )
    parser.add_argument("--branch", type=str, default=None, help="Target branch name for --repo")
    parser.add_argument(
        "--create-private",
        action="store_true",
        help="Create `narcolepticchicken/<repo>` as a private GitHub repo if it does not exist",
    )
    parser.add_argument("--skip-build", action="store_true", help="Skip `npm install` + `npm run build` check")
    parser.add_argument("--dry-run", action="store_true", help="Clone, stage, and verify without pushing to origin")
    args = parser.parse_args()

    files = assemble_vite_files()

    if args.local_dir is not None:
        out_dir = _validate_target_dir(args.local_dir)
        stage_files_into_directory(out_dir, files, clean_stale=True)
        build_receipt = None if args.skip_build else verify_vite_build(out_dir)
        summary = {
            "mode": "local_dir",
            "local_dir": str(out_dir),
            "files_written": sorted(files.keys()),
            "outbound_security_violations": 0,
            "build": build_receipt,
        }
        print(json.dumps(summary, indent=2))
        return 0

    summary = sync_to_github_repo(
        args.repo,
        files,
        branch=args.branch,
        create_private=args.create_private,
        skip_build=args.skip_build,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
