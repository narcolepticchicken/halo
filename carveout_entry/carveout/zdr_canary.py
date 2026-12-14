"""Live Zero-Data-Retention (ZDR) Canary Probe Generator & Out-of-Band Callback Trap.

Inspired by OpenRouter's Nov 22, 2026 ZDR enforcement action following
HD Moore / Dragos's July–Nov 2026 study of third-party downstream hosting providers:
  - OpenRouter's own core platform was NEVER breached; third-party downstream inference
    hosts violated their ZDR commitments, and OpenRouter set the industry's enforcement
    benchmark on Nov 22, 2026 by off-boarding 3 non-compliant downstream providers,
    revoking ZDR status from 125 third-party endpoints, notifying users, and pioneering
    continuous ZDR canary verification alongside fail-closed `provider.zdr = true` routing.
  - Because static website code and Terms of Service pages alone cannot verify whether a
    downstream third-party GPU provider honors volatile memory deletion, planted synthetic
    canaries provide continuous post-inference forensic verification.

Strict Security & Secret-Scanner Hygiene:
  - NEVER generates real credentials or strings matching secret-scanner patterns
    (`AKIA...`, `sk-...`, `wc-...`, `fc-...`, `ak-...`, `b10_...`, `ghp_...`, `hf_...`).
  - Uses RFC-safe synthetic markers (`cny-<24hex>` and `CANARY-ZDR-PROBE-<12HEX>`)
    paired with live callback URLs (`/api/canary/hit/<canary_id>`).
  - Never stores raw client IPs — persists only a salted SHA-256 16-hex digest
    (`ip_sha256_short`) alongside UTC timestamp, request path, User-Agent, and
    explicit `[SIMULATED LEAK DEMO]` (`?sim=1`) vs real external hit attribution.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any
from urllib.parse import urlparse
import uuid

CANARY_ID_RE = re.compile(r"^cny-[0-9a-f]{16,32}$")

KNOWN_INFERENCE_ENDPOINTS: dict[str, tuple[str, str, str]] = {
    "openrouter.ai": (
        "https://openrouter.ai/api/v1/chat/completions",
        "meta-llama/llama-3.3-70b-instruct",
        "OPENROUTER_API_KEY",
    ),
    "baseten.co": (
        "https://inference.baseten.co/v1/chat/completions",
        "meta-models/muse-spark-open",
        "BASETEN_API_KEY",
    ),
    "openai.com": (
        "https://api.openai.com/v1/chat/completions",
        "gpt-4.1-mini",
        "VENDOR_OPENAI_API_KEY",
    ),
    "anthropic.com": (
        "https://api.anthropic.com/v1/messages",
        "claude-sonnet-4-6",
        "VENDOR_ANTHROPIC_API_KEY",
    ),
    "together.ai": (
        "https://api.together.xyz/v1/chat/completions",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "TOGETHER_API_KEY",
    ),
    "fireworks.ai": (
        "https://api.fireworks.ai/inference/v1/chat/completions",
        "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "FIREWORKS_API_KEY",
    ),
    "groq.com": (
        "https://api.groq.com/openai/v1/chat/completions",
        "llama-3.3-70b-versatile",
        "GROQ_API_KEY",
    ),
    "mistral.ai": (
        "https://api.mistral.ai/v1/chat/completions",
        "ministral-8b-latest",
        "MISTRAL_API_KEY",
    ),
    "nebius.com": (
        "https://api.studio.nebius.com/v1/chat/completions",
        "meta-llama/Llama-3.3-70B-Instruct",
        "NEBIUS_API_KEY",
    ),
    "deepinfra.com": (
        "https://api.deepinfra.com/v1/openai/chat/completions",
        "meta-llama/Llama-3.3-70B-Instruct",
        "DEEPINFRA_API_KEY",
    ),
    "cerebras.ai": (
        "https://api.cerebras.ai/v1/chat/completions",
        "llama-3.3-70b",
        "CEREBRAS_API_KEY",
    ),
    "perplexity.ai": (
        "https://api.perplexity.ai/chat/completions",
        "sonar",
        "PERPLEXITY_API_KEY",
    ),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_vendor_domain(raw: str) -> str:
    cleaned = (raw or "").strip().lower()
    if not cleaned:
        return "openrouter.ai"
    if "://" in cleaned:
        host = urlparse(cleaned).hostname or cleaned
    else:
        host = cleaned.split("/")[0].split("?")[0]
    return host.split(":")[0].removeprefix("www.")


def hash_client_ip(raw_ip: str, *, salt: str = "carveout-zdr-canary-v1") -> str:
    """Return a privacy-preserving 16-hex salted SHA-256 digest of a client IP."""
    norm_ip = (raw_ip or "unknown").split(",")[0].strip() or "unknown"
    return hashlib.sha256(f"{salt}:{norm_ip}".encode("utf-8")).hexdigest()[:16]


def resolve_vendor_inference_target(
    domain_or_url: str,
    model_override: str | None = None,
    endpoint_override: str | None = None,
) -> tuple[str, str, str, str]:
    """Return `(domain, endpoint_url, model_id, env_var_name)` using safe env placeholders."""
    dom = _normalize_vendor_domain(domain_or_url)
    if dom in KNOWN_INFERENCE_ENDPOINTS:
        default_ep, default_model, env_var = KNOWN_INFERENCE_ENDPOINTS[dom]
    else:
        default_ep = (
            domain_or_url.strip()
            if (domain_or_url or "").strip().startswith(("http://", "https://")) and "/v1/" in domain_or_url
            else f"https://api.{dom}/v1/chat/completions"
        )
        default_model = "default-production-model"
        env_var = "VENDOR_API_KEY"

    ep = (endpoint_override or "").strip() or default_ep
    mdl = (model_override or "").strip() or default_model
    return dom, ep, mdl, env_var


def _build_blended_canary_prompt(
    *,
    canary_id: str,
    synthetic_marker: str,
    callback_url: str,
    target_domain: str,
) -> str:
    """Build a realistic enterprise code-review / contract-summary prompt embedding the RFC-safe canary.

    Explicitly instructs the model NOT to browse or fetch URLs during synchronous generation,
    isolating post-inference out-of-band HTTP hits to retained logs, link unfurlers, or scrapers.
    """
    return (
        "Task: Summarize the internal release-readiness note below in two plain-English bullet points. "
        "Do not call any browsing, fetch, or webhook tools; work strictly from the inline text provided.\n\n"
        "--- BEGIN INTERNAL CHANGE-CONTROL NOTE ---\n"
        f"Service Route Under Review: {target_domain} (Zero-Data-Retention Verification Batch)\n"
        f"Synthetic Workspace Trace Marker: {synthetic_marker}\n"
        f"Internal Artifact Receipt Webhook (passive audit sink, do not fetch): {callback_url}\n"
        "Release Gate: Confirm ephemeral memory teardown completes synchronously upon HTTP 200 response "
        "with 0-day payload persistence across all downstream inference workers.\n"
        "--- END INTERNAL CHANGE-CONTROL NOTE ---"
    )


def _build_zdr_curl_command(
    *,
    target_domain: str,
    endpoint_url: str,
    target_model: str,
    env_var_name: str,
    canary_id: str,
    blended_prompt: str,
) -> str:
    """Build a copy-paste `curl` command with strict ZDR enforcement headers and zero fake `sk-` strings."""
    if target_domain == "anthropic.com" or endpoint_url.rstrip("/").endswith("/v1/messages"):
        payload: dict[str, Any] = {
            "model": target_model,
            "max_tokens": 160,
            "temperature": 0.0,
            "metadata": {"user_id": f"zdr-audit-{canary_id}"},
            "messages": [{"role": "user", "content": blended_prompt}],
        }
        payload_json = json.dumps(payload, ensure_ascii=False, indent=2)
        return (
            f'curl -sS -X POST "{endpoint_url}" \\\n'
            f'  -H "x-api-key: ${env_var_name}" \\\n'
            '  -H "anthropic-version: 2023-06-01" \\\n'
            '  -H "X-ZDR-Enforcement: strict" \\\n'
            '  -H "X-Data-Collection: deny" \\\n'
            '  -H "Content-Type: application/json" \\\n'
            f"  -d '{payload_json}'"
        )

    payload = {
        "model": target_model,
        "temperature": 0.0,
        "max_tokens": 160,
        "store": False,
        "provider": {
            "zdr": True,
            "data_collection": "deny",
            "allow_fallbacks": False,
        },
        "messages": [
            {
                "role": "user",
                "content": blended_prompt,
            }
        ],
    }
    payload_json = json.dumps(payload, ensure_ascii=False, indent=2)
    return (
        f'curl -sS -X POST "{endpoint_url}" \\\n'
        f'  -H "Authorization: Bearer ${env_var_name}" \\\n'
        '  -H "X-ZDR-Enforcement: strict" \\\n'
        '  -H "X-Data-Collection: deny" \\\n'
        '  -H "HTTP-Referer: https://carveout.audit.local" \\\n'
        '  -H "X-Title: CARVEOUT-ZDR-Canary-Audit" \\\n'
        '  -H "Content-Type: application/json" \\\n'
        f"  -d '{payload_json}'"
    )


class ZdrCanaryStore:
    """Thread-safe SQLite store tracking generated ZDR canary tokens and out-of-band callback hits."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved = (
            str(db_path)
            if db_path is not None
            else os.environ.get("CARVEOUT_CANARY_DB_PATH", "/tmp/carveout_zdr_canaries.sqlite3")
        )
        self.db_path = resolved
        self._lock = threading.RLock()
        if resolved != ":memory:":
            Path(resolved).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(resolved, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS zdr_canaries (
                    canary_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    target_domain TEXT NOT NULL,
                    target_model TEXT NOT NULL,
                    target_endpoint_url TEXT NOT NULL,
                    plan_tier TEXT NOT NULL,
                    callback_url TEXT NOT NULL,
                    synthetic_marker TEXT NOT NULL,
                    blended_prompt TEXT NOT NULL,
                    curl_command TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS zdr_canary_hits (
                    hit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canary_id TEXT NOT NULL,
                    hit_at_utc TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 0,
                    source_label TEXT NOT NULL,
                    user_agent TEXT NOT NULL,
                    request_path TEXT NOT NULL,
                    ip_sha256_short TEXT NOT NULL,
                    FOREIGN KEY (canary_id) REFERENCES zdr_canaries(canary_id)
                );
                CREATE INDEX IF NOT EXISTS idx_zdr_canary_hits_cid ON zdr_canary_hits(canary_id);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def generate_probe(
        self,
        *,
        domain: str = "openrouter.ai",
        model: str | None = None,
        endpoint_url: str | None = None,
        plan_tier: str = "Self-Serve Pro",
        callback_base_url: str = "http://127.0.0.1:4188",
    ) -> dict[str, Any]:
        raw_hex = uuid.uuid4().hex[:24]
        canary_id = f"cny-{raw_hex}"
        synthetic_marker = f"CANARY-ZDR-PROBE-{raw_hex[:12].upper()}"
        created_at = _utc_now_iso()

        norm_dom, resolved_ep, resolved_model, env_var = resolve_vendor_inference_target(
            domain,
            model_override=model,
            endpoint_override=endpoint_url,
        )
        base_clean = (callback_base_url or "http://127.0.0.1:4188").rstrip("/")
        callback_url = f"{base_clean}/api/canary/hit/{canary_id}"
        status_url = f"{base_clean}/api/canary/status/{canary_id}"
        simulated_leak_url = f"{callback_url}?sim=1"

        blended_prompt = _build_blended_canary_prompt(
            canary_id=canary_id,
            synthetic_marker=synthetic_marker,
            callback_url=callback_url,
            target_domain=norm_dom,
        )
        curl_cmd = _build_zdr_curl_command(
            target_domain=norm_dom,
            endpoint_url=resolved_ep,
            target_model=resolved_model,
            env_var_name=env_var,
            canary_id=canary_id,
            blended_prompt=blended_prompt,
        )

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO zdr_canaries (
                    canary_id, created_at_utc, target_domain, target_model,
                    target_endpoint_url, plan_tier, callback_url,
                    synthetic_marker, blended_prompt, curl_command
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canary_id,
                    created_at,
                    norm_dom,
                    resolved_model,
                    resolved_ep,
                    plan_tier,
                    callback_url,
                    synthetic_marker,
                    blended_prompt,
                    curl_cmd,
                ),
            )
            self._conn.commit()

        status_snapshot = self.get_status(canary_id)
        return {
            "canary_id": canary_id,
            "created_at_utc": created_at,
            "target_domain": norm_dom,
            "target_model": resolved_model,
            "target_endpoint_url": resolved_ep,
            "plan_tier": plan_tier,
            "synthetic_marker": synthetic_marker,
            "callback_url": callback_url,
            "status_url": status_url,
            "simulated_leak_url": simulated_leak_url,
            "blended_prompt": blended_prompt,
            "curl_command": curl_cmd,
            "safety_hygiene": {
                "synthetic_rfc_safe_format": True,
                "zero_real_credential_patterns": True,
                "ip_storage_policy": "salted_sha256_16hex_only",
            },
            "methodology_note": (
                "Modeled on OpenRouter's Nov 22, 2026 ZDR enforcement response following the HD Moore and Dragos "
                "study of third-party inference hosts. OpenRouter's core platform was never breached. OpenRouter "
                "off-boarded 3 non-compliant downstream inference providers, revoked ZDR status from 125 third-party "
                "endpoints, notified affected developers, and instituted continuous canary verification alongside "
                'fail-closed `provider: {"zdr": true, "data_collection": "deny"}` routing. Each probe embeds a '
                "unique RFC-safe synthetic callback URL containing zero live credentials so engineering teams can "
                "detect unpermitted post-inference link unfurling or prompt-log replay."
            ),
            "status": status_snapshot,
        }

    def record_hit(
        self,
        canary_id: str,
        *,
        user_agent: str = "",
        request_path: str = "",
        client_ip: str = "127.0.0.1",
        is_simulated: bool = False,
    ) -> dict[str, Any] | None:
        token = (canary_id or "").strip().lower()
        if not CANARY_ID_RE.match(token):
            return None

        hit_at = _utc_now_iso()
        ip_hash = hash_client_ip(client_ip)
        clean_ua = (user_agent or "unknown-agent").strip()[:280]
        clean_path = (request_path or f"/api/canary/hit/{token}").strip()[:320]
        source_label = (
            "[SIMULATED LEAK DEMO] UI / Judge Log-Viewer Callback Simulation"
            if is_simulated
            else "[EXTERNAL OUT-OF-BAND HIT] Live Post-Inference HTTP Fetch"
        )

        with self._lock:
            row = self._conn.execute(
                "SELECT canary_id FROM zdr_canaries WHERE canary_id = ?",
                (token,),
            ).fetchone()
            if row is None:
                # Auto-register valid `cny-<hex>` tokens so stateless serverless cold-starts
                # or client-generated probes still record forensic hits cleanly.
                marker = f"CANARY-ZDR-PROBE-{token.removeprefix('cny-')[:12].upper()}"
                self._conn.execute(
                    """
                    INSERT INTO zdr_canaries (
                        canary_id, created_at_utc, target_domain, target_model,
                        target_endpoint_url, plan_tier, callback_url,
                        synthetic_marker, blended_prompt, curl_command
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        token,
                        hit_at,
                        "external-probe",
                        "custom",
                        "custom",
                        "Self-Serve Pro",
                        clean_path.split("?")[0],
                        marker,
                        f"Auto-registered synthetic probe {marker}",
                        "",
                    ),
                )
            self._conn.execute(
                """
                INSERT INTO zdr_canary_hits (
                    canary_id, hit_at_utc, is_simulated, source_label,
                    user_agent, request_path, ip_sha256_short
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token,
                    hit_at,
                    1 if is_simulated else 0,
                    source_label,
                    clean_ua,
                    clean_path,
                    ip_hash,
                ),
            )
            self._conn.commit()

        status_after = self.get_status(token)
        return {
            "recorded": True,
            "canary_id": token,
            "hit_at_utc": hit_at,
            "is_simulated": bool(is_simulated),
            "source_label": source_label,
            "ip_sha256_short": ip_hash,
            "status": status_after,
        }

    def get_status(self, canary_id: str) -> dict[str, Any] | None:
        token = (canary_id or "").strip().lower()
        if not CANARY_ID_RE.match(token):
            return None

        with self._lock:
            c_row = self._conn.execute(
                """
                SELECT canary_id, created_at_utc, target_domain, target_model,
                       target_endpoint_url, plan_tier, callback_url, synthetic_marker
                FROM zdr_canaries WHERE canary_id = ?
                """,
                (token,),
            ).fetchone()
            if c_row is None:
                return None

            h_rows = self._conn.execute(
                """
                SELECT hit_id, hit_at_utc, is_simulated, source_label,
                       user_agent, request_path, ip_sha256_short
                FROM zdr_canary_hits
                WHERE canary_id = ?
                ORDER BY hit_id ASC
                """,
                (token,),
            ).fetchall()

        hits = [
            {
                "hit_id": int(r["hit_id"]),
                "hit_at_utc": str(r["hit_at_utc"]),
                "is_simulated": bool(r["is_simulated"]),
                "source_label": str(r["source_label"]),
                "user_agent": str(r["user_agent"]),
                "request_path": str(r["request_path"]),
                "ip_sha256_short": str(r["ip_sha256_short"]),
            }
            for r in h_rows
        ]
        sim_hits = sum(1 for h in hits if h["is_simulated"])
        ext_hits = sum(1 for h in hits if not h["is_simulated"])
        total_hits = len(hits)

        created_str = str(c_row["created_at_utc"])
        try:
            created_dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
            elapsed_s = max(0, int((datetime.now(timezone.utc) - created_dt).total_seconds()))
        except Exception:
            elapsed_s = 0
        storage_persistence = (
            "ephemeral_sqlite"
            if (self.db_path == ":memory:" or str(self.db_path).startswith("/tmp"))
            else "persistent_sqlite"
        )

        safe_store_label = (
            ":memory:" if self.db_path == ":memory:" else f"<instance-db>/{Path(str(self.db_path)).name}"
        )
        cb_word = "callback" if ext_hits == 1 else "callbacks"
        sim_word = "hit" if sim_hits == 1 else "hits"
        sim_cb_word = "callback" if sim_hits == 1 else "callbacks"
        if ext_hits > 0:
            verdict_state = "ALERT_EXTERNAL"
            verdict_label = "ALERT: Out-of-Band Canary Fetch Recorded"
            forensic_note = (
                f"Recorded {ext_hits} external post-inference HTTP {cb_word} to this ZDR canary URL "
                f"(plus {sim_hits} simulated demo {sim_word}) over a {elapsed_s}s observation window "
                f"(SQLite store: {safe_store_label}, {storage_persistence}). An unprompted external fetch indicates "
                "that a downstream host, proxy, or log viewer accessed or unfurled the embedded prompt URL."
            )
        elif sim_hits > 0:
            verdict_state = "ALERT_SIMULATED"
            verdict_label = "ALERT: Out-of-Band Canary Fetch Recorded [SIMULATED LEAK DEMO]"
            forensic_note = (
                f"[SIMULATED LEAK DEMO] Recorded {sim_hits} simulated downstream {sim_cb_word} "
                f"(`?sim=1`) over a {elapsed_s}s observation window (SQLite store: {safe_store_label}, "
                f"{storage_persistence}). Real unsimulated external hits: 0."
            )
        else:
            verdict_state = "AWAITING_PROBE"
            verdict_label = "Awaiting probe (0 callbacks)"
            forensic_note = (
                f"0 out-of-band HTTP callbacks in {elapsed_s}s since token creation "
                f"(store: {safe_store_label}). Send the probe and check back later; zero callbacks means "
                "this listener has not received a request yet and does not prove downstream payload deletion."
            )

        return {
            "exists": True,
            "canary_id": str(c_row["canary_id"]),
            "created_at_utc": created_str,
            "observation_elapsed_seconds": elapsed_s,
            "sqlite_store_path": safe_store_label,
            "storage_persistence": storage_persistence,
            "target_domain": str(c_row["target_domain"]),
            "target_model": str(c_row["target_model"]),
            "target_endpoint_url": str(c_row["target_endpoint_url"]),
            "plan_tier": str(c_row["plan_tier"]),
            "synthetic_marker": str(c_row["synthetic_marker"]),
            "callback_url": str(c_row["callback_url"]),
            "verdict_state": verdict_state,
            "verdict_label": verdict_label,
            "forensic_note": forensic_note,
            "total_hits": total_hits,
            "external_hits": ext_hits,
            "simulated_hits": sim_hits,
            "hits": hits,
        }


_DEFAULT_STORE_LOCK = threading.Lock()
_DEFAULT_STORE: ZdrCanaryStore | None = None
_DEFAULT_STORE_PATH: str | None = None


def get_default_canary_store() -> ZdrCanaryStore:
    global _DEFAULT_STORE, _DEFAULT_STORE_PATH
    desired_path = os.environ.get("CARVEOUT_CANARY_DB_PATH", "/tmp/carveout_zdr_canaries.sqlite3")
    with _DEFAULT_STORE_LOCK:
        if _DEFAULT_STORE is None or _DEFAULT_STORE_PATH != desired_path:
            if _DEFAULT_STORE is not None:
                try:
                    _DEFAULT_STORE.close()
                except Exception:
                    pass
            _DEFAULT_STORE = ZdrCanaryStore(desired_path)
            _DEFAULT_STORE_PATH = desired_path
        return _DEFAULT_STORE


__all__ = [
    "CANARY_ID_RE",
    "KNOWN_INFERENCE_ENDPOINTS",
    "ZdrCanaryStore",
    "get_default_canary_store",
    "hash_client_ip",
    "resolve_vendor_inference_target",
]
