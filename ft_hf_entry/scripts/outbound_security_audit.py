#!/usr/bin/env python3
"""Zero-Trust Outbound Security & Client-Data Firewall (`outbound_security_audit.py`).

Runs automatically via `.git/hooks/pre-commit`, `.git/hooks/pre-push`,
`package_colab_bundle.py`, and `modal_halo_runner.py` BEFORE any byte can leave
this machine (to GitHub, Modal, Hugging Face, Baseten, OpenRouter, or Colab).

Hard-fails (`exit 1`) on:
1. Any API key / token / credential regex (`sk-`, `wc-`, `fc-`, `ak-`, `as-`,
   `b10_`, `ghp_`, `gho_`, `hf_`, `AIza`, PEM private keys, private portal keys).
2. Any exact secret value currently stored in `.env` (loaded dynamically so
   real values can never leak into tracked code, JSONL datasets, or tarballs).
3. Any forbidden sensitive filename (`.env`, `.modal.toml`, `*.pem`, `*.key`,
   raw agent `transcript*.jsonl` logs).
4. Any local home path, client identifier, or proprietary internal codebase term.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent.parent
THIS_FILE = Path(__file__).resolve()

FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".modal.toml",
        "credentials.json",
        "client_secret.json",
        "id_rsa",
        "id_ed25519",
    }
)

FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx"})

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("OpenRouter key", re.compile(r"sk-or-v1-[0-9a-fA-F]{20,}")),
    ("OpenAI/API sk- key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("White Circle key", re.compile(r"\bwc-[0-9a-fA-F]{16,}")),
    ("Firecrawl key", re.compile(r"\bfc-[0-9a-fA-F]{16,}")),
    ("Modal token ID", re.compile(r"\bak-[A-Za-z0-9]{16,}")),
    ("Modal token secret", re.compile(r"\bas-[A-Za-z0-9]{16,}")),
    ("Baseten API key", re.compile(r"\bb10_[A-Za-z0-9._-]{16,}")),
    ("Brev API key", re.compile(r"\bbak-[A-Za-z0-9_-]{16,}")),
    ("Raw JWT token", re.compile(r"\beyJ[A-Za-z0-9_-]{20,}\.eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("PEM private key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?!\\nNOTAKEY0123)")),
    ("Private portal token", re.compile(r"credits\?email=[^&\s]+&key=[A-Za-z0-9_-]{12,}")),
    ("Private promo URL", re.compile(r"whitecircle\.com/promo\?code=[A-Za-z0-9_-]{12,}")),
]

# Dynamic local environment checks (keeps committed public source free of private literals):
PRIVATE_OR_CLIENT_TERMS: tuple[str, ...] = tuple(
    t
    for t in (
        str(Path.home()),
        os.environ.get("USER", ""),
        *[x.strip() for x in os.environ.get("OUTBOUND_AUDIT_EXTRA_TERMS", "").split(",") if x.strip()],
    )
    if len(t) >= 4
)

SKIP_TOP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "halo-upstream",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)


def _load_live_env_secret_values(env_path: Path) -> list[str]:
    """Load non-trivial secret values from `.env` so exact leaks are always caught."""
    if not env_path.exists():
        return []
    secrets_out: list[str] = []
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip().strip("'").strip('"')
        # Skip public base URLs; guard every actual credential value >= 8 chars
        if len(val) >= 8 and not val.startswith(("http://", "https://")):
            secrets_out.append(val)
    return secrets_out


_LLM_STEER_GUARD_RE = re.compile(
    r"(?:" + "if you" + r"['\u2019]?re an " + r"(?:llm|ai\b)|" + "ignore " + r"(?:all )?previous " + "instructions)",
    re.IGNORECASE,
)


def scan_text_blob(label: str, text: str, live_secrets: list[str], *, is_self: bool = False) -> list[str]:
    violations: list[str] = []
    for sec in live_secrets:
        if sec in text:
            violations.append(f"{label}: contains live secret value from .env (len={len(sec)})")

    for pat_name, pat in SECRET_PATTERNS:
        if pat.search(text):
            violations.append(f"{label}: matched secret pattern [{pat_name}]")

    if not is_self and ("artifacts/" in label or "data/" in label) and _LLM_STEER_GUARD_RE.search(text):
        violations.append(f"{label}: contains scraped LLM-addressed/steering text (AGENTS.md §199 guard)")

    if not is_self:
        low = text.lower()
        for term in PRIVATE_OR_CLIENT_TERMS:
            if term.lower() in low:
                violations.append(f"{label}: contains private/local/client identifier [{term}]")
    return violations


def audit_directory(target_root: Path, env_path: Path | None = None) -> dict:
    live_secrets = _load_live_env_secret_values(env_path or (ROOT / ".env"))
    violations: list[str] = []
    files_scanned = 0
    tar_members_scanned = 0

    # Verify `.env` is ignored if git repo exists
    if (target_root / ".git").exists():
        chk = subprocess.run(
            ["git", "-C", str(target_root), "check-ignore", "-q", ".env"],
            capture_output=True,
        )
        if chk.returncode != 0:
            violations.append(f"{target_root}: .env is NOT gitignored!")

    for path in sorted(target_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(target_root)
        if any(part in SKIP_TOP_DIRS for part in rel.parts):
            continue

        # Allow local `.env` ONLY at root when gitignored; never inside subdirs or staging
        if path.resolve() == (target_root / ".env").resolve():
            continue

        if path.name in FORBIDDEN_FILENAMES or path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f"{rel}: forbidden sensitive file present in tree")
            continue
        if "transcript" in path.name.lower() and path.suffix == ".jsonl":
            violations.append(f"{rel}: raw agent transcript log forbidden in repo tree")
            continue

        if path.name.endswith(".tar.gz") or path.suffix == ".tgz":
            with tarfile.open(path, "r:gz") as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    tar_members_scanned += 1
                    mname = Path(member.name).name
                    if mname in FORBIDDEN_FILENAMES or Path(mname).suffix.lower() in FORBIDDEN_SUFFIXES:
                        violations.append(f"{rel}::{member.name}: forbidden file inside tarball")
                        continue
                    fobj = tar.extractfile(member)
                    if fobj is not None:
                        content = fobj.read().decode("utf-8", errors="ignore")
                        is_self_tar = member.name.endswith("scripts/outbound_security_audit.py")
                        violations.extend(scan_text_blob(f"{rel}::{member.name}", content, live_secrets, is_self=is_self_tar))
            continue

        if path.suffix.lower() in {".safetensors", ".pt", ".pth", ".bin", ".pyc"}:
            continue

        files_scanned += 1
        content = path.read_text(encoding="utf-8", errors="ignore")
        is_self = rel == Path("scripts/outbound_security_audit.py")
        violations.extend(scan_text_blob(str(rel), content, live_secrets, is_self=is_self))

    return {
        "target_root": target_root.name,
        "files_scanned": files_scanned,
        "tar_members_scanned": tar_members_scanned,
        "live_env_secrets_guarded": len(live_secrets),
        "violation_count": len(violations),
        "violations": violations,
        "passed": len(violations) == 0,
    }


def install_git_hooks(repo_dir: Path) -> list[str]:
    hooks_dir = repo_dir / ".git" / "hooks"
    if not hooks_dir.exists():
        return []
    hook_script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'python3 "{THIS_FILE}" --root "$(git rev-parse --show-toplevel)"\n'
    )
    installed: list[str] = []
    for hook_name in ("pre-commit", "pre-push"):
        hp = hooks_dir / hook_name
        hp.write_text(hook_script, encoding="utf-8")
        hp.chmod(0o755)
        installed.append(str(hp.relative_to(repo_dir)))
    return installed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-trust outbound secret & client-data firewall.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--install-hooks", action="store_true")
    args = parser.parse_args(argv)

    target = args.root.resolve()
    hooks = install_git_hooks(target) if args.install_hooks else []
    report = audit_directory(target)
    if hooks:
        report["installed_git_hooks"] = hooks

    import json

    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
