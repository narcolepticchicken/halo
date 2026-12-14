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
import functools
import hashlib
import math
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

BINARY_SKIP_SUFFIXES: frozenset[str] = frozenset(
    {
        ".safetensors",
        ".pt",
        ".pth",
        ".bin",
        ".pyc",
        ".mp4",
        ".webm",
        ".mov",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".wav",
        ".mp3",
        ".ogg",
        ".woff",
        ".woff2",
        ".ttf",
        ".pkl",
        ".joblib",
        ".parquet",
        ".arrow",
        ".pdf",
        ".docx",
        ".zip",
        ".gz",
        ".lock",
    }
)

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("OpenRouter key", re.compile(r"sk-or-v1-[0-9a-fA-F]{20,}")),
    ("OpenAI/API sk- key", re.compile(r"\bsk-(?!proj-REDACTED)[A-Za-z0-9_-]{20,}")),
    ("White Circle key", re.compile(r"\bwc(?:us|eu)?-[0-9A-Za-z_-]{16,}")),
    ("Firecrawl key", re.compile(r"\bfc-[0-9a-fA-F]{16,}")),
    ("Modal token ID", re.compile(r"\bak-[A-Za-z0-9]{16,}")),
    ("Modal token secret", re.compile(r"\bas-[A-Za-z0-9]{16,}")),
    ("Baseten API key", re.compile(r"\bb10_[A-Za-z0-9._-]{16,}")),
    ("Brev API key", re.compile(r"\bbak-[A-Za-z0-9_-]{16,}")),
    ("Tavily API key", re.compile(r"\btvly-[A-Za-z0-9_-]{16,}")),
    ("Daytona API key", re.compile(r"\bdtn_[A-Za-z0-9_-]{16,}")),
    ("AWS access key ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{20,}")),
    ("Stripe live secret", re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{20,}")),
    ("Raw JWT token", re.compile(r"\beyJ[A-Za-z0-9_-]{20,}\.eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")),
    ("Hugging Face token", re.compile(r"\bhf_(?!REDACTED)[A-Za-z0-9]{20,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("PEM private key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?!\\nNOTAKEY0123)")),
    ("Private portal token", re.compile(r"credits\?email=[^&\s]+&key=[A-Za-z0-9_-]{12,}")),
    ("Private promo URL", re.compile(r"whitecircle\.com/promo\?code=[A-Za-z0-9_-]{12,}")),
    ("Personal Modal workspace handle", re.compile(r"\b[a-z]{5}-93522\b", re.IGNORECASE)),
]

_SECRET_PATTERN_TRIGGERS: list[tuple[str, re.Pattern[str], tuple[str, ...], bool]] = [
    ("OpenRouter key", SECRET_PATTERNS[0][1], ("sk-or-v1-",), False),
    ("OpenAI/API sk- key", SECRET_PATTERNS[1][1], ("sk-",), False),
    ("White Circle key", SECRET_PATTERNS[2][1], ("wc-", "wcus-", "wceu-"), False),
    ("Firecrawl key", SECRET_PATTERNS[3][1], ("fc-",), False),
    ("Modal token ID", SECRET_PATTERNS[4][1], ("ak-",), False),
    ("Modal token secret", SECRET_PATTERNS[5][1], ("as-",), False),
    ("Baseten API key", SECRET_PATTERNS[6][1], ("b10_",), False),
    ("Brev API key", SECRET_PATTERNS[7][1], ("bak-",), False),
    ("Tavily API key", SECRET_PATTERNS[8][1], ("tvly-",), False),
    ("Daytona API key", SECRET_PATTERNS[9][1], ("dtn_",), False),
    ("AWS access key ID", SECRET_PATTERNS[10][1], ("AKIA", "ASIA"), False),
    ("Slack token", SECRET_PATTERNS[11][1], ("xox",), False),
    ("Stripe live secret", SECRET_PATTERNS[12][1], ("_live_",), False),
    ("Raw JWT token", SECRET_PATTERNS[13][1], ("eyJ",), False),
    ("GitHub token", SECRET_PATTERNS[14][1], ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"), False),
    ("Hugging Face token", SECRET_PATTERNS[15][1], ("hf_",), False),
    ("Google API key", SECRET_PATTERNS[16][1], ("AIza",), False),
    ("PEM private key", SECRET_PATTERNS[17][1], ("PRIVATE KEY-----",), False),
    ("Private portal token", SECRET_PATTERNS[18][1], ("credits?email=",), False),
    ("Private promo URL", SECRET_PATTERNS[19][1], ("whitecircle.com/promo",), False),
    ("Personal Modal workspace handle", SECRET_PATTERNS[20][1], ("-93522",), True),
]

_TRAJECTORY_MACOS_USER_PATH_RE = re.compile(r"/Users/(?!you\b|operator\b)[A-Za-z0-9._-]+")
_TRAJECTORY_PII_OR_EMBARRASSING_RE = re.compile(
    r"(?i)(?:"
    + r"[a-z0-9._%+-]+@litil\.ai"
    + r"|\b(?:startup-programs|board-consent|yc-winter|famjam|bedtime\s+stories)\b"
    + r"|\b(?:darbybailey|abhibuilds|abhinandanbuilds|awesome-pro|2132169641959235968|avayaaggarwal|onepunchmonk|abhimanyurb2|_rhedwan|aymuosk|mannyv_sol|anicca_app|mimit3chai|bytebanyan|spacetimeviking|0xsoumyadeep|nexustrade_|alexgaoth|pavanmanishd|haxelthepenguine|mevlanayalcin|achen2089|gs252525|nopperab0|james-begin|mamadou-wane|microck|cyrne1-7208|adelzakirov|chafreaky|ahrazzle|parassharmaa|droptops|newjordan|ihansel|medyas|dhairya)\b"
    + r"|\b(?:lex" + r"ex|lex" + r"x|lex" + r"ics|lit" + r"ex|litt" + r"ex|lyt" + r"x|art" + r"ex|art" + r"x)\b"
    + r"|\b(?:zero-rival|0-competitor|guaranteed-podium)\b"
    + r"|pure\s+cash\s+bet|fork\s+recon"
    + r"|\b(?:fu" + r"ck\w*|sh" + r"it\w*|idi" + r"ot\w*|ret" + r"ard\w*|ret" + r"art\w*|wag" + r"wan)\b"
    + r"|session_234ea186"
    + r")"
)
_CREDENTIAL_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    (?:
        ["']?\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|bearer[_-]?token|client[_-]?secret|private[_-]?key|password|passwd)\b["']?
        \s*[:=]\s*["']?([A-Za-z0-9._~+/=-]{22,128})["']?
      |
        \bAuthorization\s*:\s*Bearer\s+([A-Za-z0-9._~+/=-]{22,160})
    )
    """
)
_CREDENTIAL_KEYWORDS = (
    "api_key",
    "api-key",
    "apikey",
    "secret_key",
    "secret-key",
    "secretkey",
    "access_token",
    "access-token",
    "accesstoken",
    "auth_token",
    "auth-token",
    "authtoken",
    "bearer_token",
    "bearer-token",
    "bearertoken",
    "client_secret",
    "client-secret",
    "clientsecret",
    "private_key",
    "private-key",
    "privatekey",
    "password",
    "passwd",
    "authorization",
)
_SAFE_TOKEN_PLACEHOLDERS = (
    "redacted",
    "placeholder",
    "your_",
    "your-",
    "example",
    "dummy",
    "test_",
    "test-",
    "mock_",
    "fake_",
    "none",
    "null",
    "env_",
    "token_here",
)
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(value)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_high_entropy_credential(candidate: str) -> bool:
    cand = candidate.strip().strip("\"'`,;)")
    if len(cand) < 22 or "/" in cand and cand.startswith(("http://", "https://", "file://", "./", "../", "/")):
        return False
    low = cand.lower()
    if any(p in low for p in _SAFE_TOKEN_PLACEHOLDERS):
        return False
    if cand.startswith(("$", "${", "<", "{{")):
        return False
    # Ignore pure 40-char git SHAs or 64-char SHA-256 digests and Python module/identifier paths.
    if _HEX_RE.fullmatch(cand) and len(cand) in {32, 40, 64}:
        return False
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", cand) and ("_" in cand or "." in cand) and not any(c.isdigit() for c in cand):
        return False
    char_classes = (
        any(c.islower() for c in cand),
        any(c.isupper() for c in cand),
        any(c.isdigit() for c in cand),
        any(c in "_-+/=.~" for c in cand),
    )
    if sum(char_classes) < 3:
        return False
    return _shannon_entropy(cand) >= 4.15

# Dynamic local environment checks + salted SHA-256 token digests so zero private/client literals appear in source:
_GUARD_SALT = "litil-outbound-guard-v1:"
_PRIVATE_TOKEN_SHA256: frozenset[str] = frozenset(
    {
        "0f30af2186416c85ab08b6ecd7c1653711f381513d0a98af8f446ea4e5d55269",
        "f2985e754920b3f21b9f3abee6c68f855c04e1d0dd6f23416cab0e45fb42c505",
        "2098735d95b8d5db673df156ae65aa6ff1c92a64efb957dd26f866aa4b1eff0f",
        "78b690741692e0e45f16e07f12baf1884c29e304cf6cbb75b39d75a8252d2c58",
        "d0c43d147bb698d7f518c6d5f0aaf8ab1b97d5b2e0aa6f4a0b65f3669094c838",
        "4afd3c9f2a76c0337a59f838e4c8fca5b3c50130942350f2743e6d0fba2efcdf",
        "af8641acca22b241941bafe42eb03482dfc946e28cbce91ace34fbc67cec69a5",
        "0369f3b6101d71a670d32019afb7440c7b661e0827abc5b0feb4bfc562e18226",
        "b187e1c373dedebdf59b0ae243366a8cd56d37dc9651039338e19525712be942",
    }
)
_WORD_OR_SUBTOKEN_RE = re.compile(r"[A-Za-z0-9_]{4,}")


@functools.lru_cache(maxsize=262144)
def _token_matches_private_digest(tok: str) -> bool:
    low = tok.lower()
    if hashlib.sha256((_GUARD_SALT + low).encode("utf-8")).hexdigest() in _PRIVATE_TOKEN_SHA256:
        return True
    if "_" in low:
        for part in low.split("_"):
            if len(part) >= 4 and hashlib.sha256((_GUARD_SALT + part).encode("utf-8")).hexdigest() in _PRIVATE_TOKEN_SHA256:
                return True
    return False


def redact_hashed_private_tokens(text: str) -> str:
    return _WORD_OR_SUBTOKEN_RE.sub(
        lambda m: "[REDACTED_LOCAL_ID]" if _token_matches_private_digest(m.group(0)) else m.group(0),
        text,
    )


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
        "checkpoints",
        "dist",
        "eval_harvest_20261210",
        "autoresearch_wave3_hil",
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

    low = text.lower()
    for pat_name, pat, triggers, use_low in _SECRET_PATTERN_TRIGGERS:
        hay = low if use_low else text
        if any(trig in hay for trig in triggers) and pat.search(text):
            violations.append(f"{label}: matched secret pattern [{pat_name}]")

    if not is_self and ("artifacts/" in label or "data/" in label) and ("ignore " in low or "if you" in low) and _LLM_STEER_GUARD_RE.search(text):
        violations.append(f"{label}: contains scraped LLM-addressed/steering text (AGENTS.md §199 guard)")

    if not is_self:
        if any(kw in low for kw in _CREDENTIAL_KEYWORDS):
            for m in _CREDENTIAL_ASSIGNMENT_RE.finditer(text):
                cand = m.group(1) or m.group(2) or ""
                if _is_high_entropy_credential(cand):
                    violations.append(
                        f"{label}: high-entropy credential assignment detected (len={len(cand)}, H={_shannon_entropy(cand):.2f})"
                    )
                    break
        is_traj_member = (
            "::trajectories/" in label
            or "trajectories.tar.gz::" in label
            or label.startswith("trajectories/")
            or label.endswith("trajectories.tar.gz")
        )
        if is_traj_member and _TRAJECTORY_MACOS_USER_PATH_RE.search(text):
            violations.append(f"{label}: unredacted /Users/<username>/ path inside trajectory archive")
        if is_traj_member and (
            _TRAJECTORY_PII_OR_EMBARRASSING_RE.search(text)
            or any(hashlib.sha256((_GUARD_SALT + w).encode("utf-8")).hexdigest() == 'a0b4b0ae57227cf168e007fc597d7f069434079e5991de42e888a3ce80093c10' for w in set(_WORD_OR_SUBTOKEN_RE.findall(low)))
        ):
            violations.append(f"{label}: personal name/email, unrelated local project, or raw chat profanity inside trajectory archive")

        for term in PRIVATE_OR_CLIENT_TERMS:
            if term.lower() in low:
                violations.append(f"{label}: contains private/local/client identifier [{term}]")
        for tok in set(_WORD_OR_SUBTOKEN_RE.findall(low)):
            if _token_matches_private_digest(tok):
                violations.append(f"{label}: contains hashed private/client identifier")
                break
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
                    msuffix = Path(mname).suffix.lower()
                    if mname in FORBIDDEN_FILENAMES or msuffix in FORBIDDEN_SUFFIXES:
                        violations.append(f"{rel}::{member.name}: forbidden file inside tarball")
                        continue
                    if msuffix in BINARY_SKIP_SUFFIXES:
                        continue
                    fobj = tar.extractfile(member)
                    if fobj is not None:
                        content = fobj.read().decode("utf-8", errors="ignore")
                        is_self_tar = member.name.endswith("scripts/outbound_security_audit.py") or member.name.endswith(
                            "tests/test_wave3_and_4_system.py"
                        )
                        violations.extend(scan_text_blob(f"{rel}::{member.name}", content, live_secrets, is_self=is_self_tar))
            continue

        if path.suffix.lower() in BINARY_SKIP_SUFFIXES:
            continue

        files_scanned += 1
        content = path.read_text(encoding="utf-8", errors="ignore")
        is_self = path.resolve() == THIS_FILE or rel.as_posix().endswith(
            ("scripts/outbound_security_audit.py", "tests/test_wave3_and_4_system.py")
        )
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
