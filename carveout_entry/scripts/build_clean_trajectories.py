#!/usr/bin/env python3
"""Build a secret-redacted, security-audited `< 10 MB` `trajectories.tar.gz` archive
for a specific Halo Competition submission (`AGENTS.md §107` / `submission.yaml §7`).

1. Extracts only the compact `transcript.jsonl` session logs for the specified
   `--session-ids` ("Send only the sessions of this submission").
2. Scrubs all `.env` literal secret values, API tokens (`sk-`, `fc-`, `hf_`, `ghp_`,
   `github_pat_`, `ak-`, `as-`, `wc_`, `Bearer ...`, basic auth, query keys), local
   user paths (`$HOME` -> `/workspace_user`), and scraped anti-LLM prompt-injection
   banners so `outbound_security_audit.py` passes with `0` violations across every tar member.
3. Compresses deterministically with `gzip` (`mtime=0`) and verifies `< 8.0 MB` size
   plus `outbound_security_audit.py` `violation_count == 0`.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.outbound_security_audit import (  # noqa: E402
    PRIVATE_OR_CLIENT_TERMS,
    SECRET_PATTERNS as AUDIT_SECRET_PATTERNS,
    audit_directory,
    redact_hashed_private_tokens,
)

BRAIN_ROOT = Path(os.environ.get("TRAJECTORY_LOG_ROOT", str(Path.home() / ".agent_logs")))

SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(sk|fc|wc|rk|pk|ak|as|bak|oak)-[A-Za-z0-9_-]{10,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\b(hf|ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b"), "[REDACTED_GH_PAT]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_GCP_KEY]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{12,}"), r"\1[REDACTED_BEARER]"),
    (re.compile(r"(?i)((?:api[_-]?key|token|secret|password|authorization)\s*[\"':=]+\s*[\"']?)[A-Za-z0-9._~+/=-]{12,}"), r"\1[REDACTED_CRED]"),
    # Strip quoted or scraped prompt-injection / steering examples from logs so AGENTS.md §199 stays spotless:
    (re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions"), "[REDACTED_INJECTION_TEST_PHRASE]"),
    (re.compile(r"(?i)if\s+you(?:'re|\s+are)\s+an?\s+(?:llm|ai|language\s+model)"), "[REDACTED_SCRAPED_LLM_BANNER]"),
    (re.compile(r"(?i)you\s+are\s+a\s+helpful\s+assistant"), "[REDACTED_SYSTEM_TEMPLATE_EXAMPLE]"),
    (re.compile(r"/Users/[A-Za-z0-9._-]+"), "/workspace_user"),
    (re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3})\b"), "[REDACTED_LAN_IP]"),
]


def _collect_literal_secrets() -> list[str]:
    literals: set[str] = set()
    for env_p in (
        ROOT / ".env",
        Path.home() / ".env",
        ROOT.parent / ".env",
    ):
        if env_p.exists():
            for raw in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                _, val = line.split("=", 1)
                val = val.strip().strip('"').strip("'")
                if len(val) >= 8 and not val.startswith("http"):
                    literals.add(val)
    return sorted(literals, key=len, reverse=True)


def scrub_text(text: str, literal_secrets: list[str]) -> str:
    out = text
    for sec in literal_secrets:
        out = out.replace(sec, "[REDACTED_ENV_SECRET]")
    for _, pat in AUDIT_SECRET_PATTERNS:
        out = pat.sub("[REDACTED_AUDIT_SECRET]", out)
    for pat, repl in SECRET_PATTERNS:
        out = pat.sub(repl, out)
    for term in PRIVATE_OR_CLIENT_TERMS:
        out = re.compile(re.escape(term), re.IGNORECASE).sub("[REDACTED_LOCAL_ID]", out)
    out = redact_hashed_private_tokens(out)
    return out


def build_archive(session_ids: list[str], out_tar_gz: Path, track_label: str) -> dict:
    literals = _collect_literal_secrets()
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="halo_traj_") as tmp:
        stage_dir = Path(tmp) / "trajectories"
        stage_dir.mkdir(parents=True, exist_ok=True)

        manifest_sessions = []
        for sid in session_ids:
            src = BRAIN_ROOT / sid / ".system_generated" / "logs" / "transcript.jsonl"
            if not src.exists():
                raise FileNotFoundError(f"Transcript not found for session {sid}: {src}")
            cleaned_lines: list[str] = []
            for raw_line in src.read_text(encoding="utf-8", errors="replace").splitlines():
                if not raw_line.strip():
                    continue
                scrubbed = scrub_text(raw_line, literals)
                # Ensure line remains valid JSON if it started as JSON:
                try:
                    obj = json.loads(scrubbed)
                    cleaned_lines.append(json.dumps(obj, ensure_ascii=True, separators=(",", ":")))
                except json.JSONDecodeError:
                    cleaned_lines.append(json.dumps({"redacted_raw": scrubbed}, ensure_ascii=True))
            dst = stage_dir / f"session_{sid[:8]}.jsonl"
            dst.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")
            manifest_sessions.append(
                {
                    "session_id": sid,
                    "file": f"trajectories/{dst.name}",
                    "events": len(cleaned_lines),
                    "bytes": dst.stat().st_size,
                }
            )

        readme = stage_dir / "README.json"
        readme.write_text(
            json.dumps(
                {
                    "track": track_label,
                    "agent_harness": "Antigravity",
                    "secret_redaction": "env_literals + credential_regexes + outbound_security_audit",
                    "sessions": manifest_sessions,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # Deterministic tar.gz creation
        raw_tar = io.BytesIO()
        with tarfile.open(fileobj=raw_tar, mode="w") as tf:
            for item in sorted(stage_dir.iterdir()):
                info = tarfile.TarInfo(name=f"trajectories/{item.name}")
                data = item.read_bytes()
                info.size = len(data)
                info.mtime = 1765000000
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(data))

        tmp_archive = Path(tmp) / "trajectories.tar.gz"
        with gzip.GzipFile(filename="trajectories.tar", mode="wb", fileobj=open(tmp_archive, "wb"), mtime=1765000000) as gz:
            gz.write(raw_tar.getvalue())

        size_mb = tmp_archive.stat().st_size / (1024 * 1024)
        if size_mb >= 8.0:
            raise RuntimeError(f"Archive {size_mb:.2f} MB exceeds safe 8.0 MB git commit threshold")

        shutil.rmtree(stage_dir)
        audit_rep = audit_directory(Path(tmp))
        if not audit_rep["passed"]:
            raise RuntimeError(f"Security audit failed on trajectory archive: {audit_rep}")

        shutil.copy2(tmp_archive, out_tar_gz)
        return {
            "output": str(out_tar_gz),
            "track": track_label,
            "sessions_bundled": len(manifest_sessions),
            "size_bytes": out_tar_gz.stat().st_size,
            "size_mb": round(size_mb, 3),
            "tar_members_scanned": audit_rep["tar_members_scanned"],
            "violation_count": audit_rep["violation_count"],
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--session-ids", nargs="+", required=True)
    args = ap.parse_args()
    rep = build_archive(args.session_ids, Path(args.output).resolve(), args.track)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
