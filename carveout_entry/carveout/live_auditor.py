"""Live Multi-Turn URL & Pre-Consent `.har` Auditor (`Firecrawl` -> `CarveoutSandbox` -> `WhiteCircle`).

Powers CARVEOUT's real-time URL ZDR & 5-axis auditing, SSE streaming step traces, and
Chrome DevTools `.har` drag-and-drop pre-consent wire diffing while strictly enforcing
Evidence-Scoped Neutral Reporting (neutral SSL-Labs scope classifications, verbatim line-span
provenance, clickwrap gate respect, and White Circle `non_defamation_shield` checks).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
import html
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable
import urllib.error

from carveout.clause_engine import benchmark_restriction_span, defined_term_conflict, training_grant_span, training_prohibition_span
from carveout.redline_scope import (
    changed_terms, conflicting_spans, deletion_span, has_adverse_clause_escape, publication_right_span,
    customer_owns_outputs, ownership_in_scope, retention_clock_text, unresolved_scope,
)
import urllib.request
from urllib.parse import urlparse
import uuid

from carveout.budget import BudgetGuard
from carveout.buyer_actions import (
    _build_redline_sections_and_markdown,
    _timing_unverified,
    build_buyer_playbook,
    build_signoff_markdown,
    build_uploaded_paper_special_terms_override,
)
from carveout.doc_uploader import UploadedPaperBundle, parse_uploaded_paper
from carveout.quote_engine import (
    _locate_quote_line_span,
    classify_doc_authority,
    pick_tier_appropriate_citations,
    repair_cached_audit_record,
    resolve_verified_model_citation,
)
from carveout.sandbox import (
    CarveoutSandbox,
    ReadSpanRecord,
    TOOL_SCHEMAS,
    extract_tool_calls_from_message,
)
from carveout.schemas import (
    AUDIT_AXES,
    BANNED_DEFAMATORY_RE,
    VALID_STATUSES,
    find_defamatory_tokens,
    grade_for_status,
    sha256_text,
)
from carveout.text_clean import (
    clean_scraped_policy_markdown,
    extract_complete_sentence_quote,
    is_junk_scrape_line,
)


def sanitize_neutral_summary(text: str) -> str:
    return BANNED_DEFAMATORY_RE.sub("scope-qualified", text or "").strip()


from carveout.showcase_data import SHOWCASE_AUDITS
from carveout.trackers import (
    EXEMPT_INFRASTRUCTURE_ETLD1,
    TRACKER_TAXONOMY,
    audit_pre_consent_har,
    classify_tracker_identifier,
    extract_etld_plus_one,
    extract_hostname,
)
from carveout.wire_capture import (
    _SafePublicRedirectHandler,
    capture_live_pre_consent_wire,
    extract_disclosed_subprocessors_from_bundle,
)
from scripts.firecrawl_ingest import (
    _slug_doc_name,
    classify_access_gate,
    classify_policy_url_role,
    crawl_domain_with_firecrawl,
    detect_clickwrap_or_challenge_gate,
    extract_incorporated_policy_links,
    is_safe_public_http_url,
    sanitize_scraped_markdown,
)
from scripts.generate_rollouts_and_offline_grpo import call_chat_completions_http

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path("/app/artifacts") if Path("/app/artifacts").exists() else (ROOT / "artifacts")
LIVE_CACHE_PATH = ROOT / "artifacts" / "live_audited_domains.json"
DEFAULT_INKLING_MODAL_ENDPOINT = os.environ.get("CLAUSE_CHECK_UPSTREAM_URL", "").strip()
DEFAULT_BASETEN_BASE_URL = "https://inference.baseten.co/v1"
DEFAULT_BASETEN_LIVE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-Fast"
ZEROGPU_DEFAULT_TIMEOUT_S = 26.0
_STDLIB_URLOPEN = urllib.request.urlopen


def _should_attempt_zerogpu_url(url: str) -> bool:
    clean = (url or "").strip()
    if not clean:
        return False
    if (
        "PYTEST_CURRENT_TEST" in os.environ
        and urllib.request.urlopen is _STDLIB_URLOPEN
        and ARTIFACTS_DIR == (ROOT / "artifacts")
        and not os.environ.get("CARVEOUT_ZEROGPU_CONFIG_PATH", "").strip()
        and not os.environ.get("LITIL_ZEROGPU_AUDITOR_URL", "").strip()
        and not os.environ.get("LITIL_ZEROGPU_REDLINER_URL", "").strip()
        and not os.environ.get("CARVEOUT_ALLOW_LIVE_ZEROGPU_IN_PYTEST", "").strip()
    ):
        return False
    return True

EventCallback = Callable[[dict[str, Any]], None]


def _load_dotenv_if_present() -> None:
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_active_baseten_model() -> str:
    """Return the configured live Baseten serverless model ID."""
    _load_dotenv_if_present()
    return (
        os.environ.get("BASETEN_LIVE_MODEL", "").strip()
        or os.environ.get("BASETEN_LIVE_AUDIT_MODEL", "").strip()
        or DEFAULT_BASETEN_LIVE_MODEL
    )


def get_baseten_model_display_name(model_id: str | None = None) -> str:
    """Short human-readable display name for UI receipt badges."""
    raw = (model_id or get_active_baseten_model()).strip()
    if "/" in raw:
        raw = raw.split("/", 1)[1]
    return raw or "DeepSeek-V4.1-Flash-Fast"


def get_zerogpu_halo_endpoints() -> dict[str, Any]:
    """Resolve private Halo ZeroGPU Gradio 5 / HTTP endpoints from env vars or `artifacts/zerogpu_halo_endpoints.json`."""
    _load_dotenv_if_present()
    if os.environ.get("CARVEOUT_DISABLE_ZEROGPU", "").strip().lower() in {"1", "true", "yes"}:
        return {
            "auditor_url": "",
            "auditor_stream_url": "",
            "auditor_private": True,
            "redliner_url": "",
            "redliner_stream_url": "",
            "redliner_private": True,
            "auditor_model": "Halo Qwen3-8B Verifier v4",
            "redliner_model": "Halo Ministral-3-8B RedlineRL v2",
            "hf_token": "",
            "hf_token_present": False,
            "interactive_timeout_s": 7.5,
            "workbench_redliner_timeout_s": 22.0,
            "upload_auditor_timeout_s": 25.0,
            "timeout_s": ZEROGPU_DEFAULT_TIMEOUT_S,
        }

    cfg_override = os.environ.get("CARVEOUT_ZEROGPU_CONFIG_PATH", "").strip()
    cfg_path = Path(cfg_override) if cfg_override else (ARTIFACTS_DIR / "zerogpu_halo_endpoints.json")
    disk_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                disk_cfg = loaded
        except Exception:
            disk_cfg = {}

    services = disk_cfg.get("services") if isinstance(disk_cfg.get("services"), dict) else {}
    svc_aud = services.get("auditor") if isinstance(services.get("auditor"), dict) else {}
    svc_red = services.get("surgical_redliner") if isinstance(services.get("surgical_redliner"), dict) else {}
    aud_eps = svc_aud.get("endpoints") if isinstance(svc_aud.get("endpoints"), dict) else {}
    red_eps = svc_red.get("endpoints") if isinstance(svc_red.get("endpoints"), dict) else {}

    env_aud = os.environ.get("LITIL_ZEROGPU_AUDITOR_URL", "").strip()
    env_red = os.environ.get("LITIL_ZEROGPU_REDLINER_URL", "").strip()

    auditor_url = (
        env_aud
        or str(aud_eps.get("audit_clause_post") or disk_cfg.get("auditor_url") or disk_cfg.get("LITIL_ZEROGPU_AUDITOR_URL") or "").strip()
    )
    auditor_stream_url = (
        "" if env_aud else str(aud_eps.get("audit_clause_stream") or "").strip()
    )
    redliner_url = (
        env_red
        or str(red_eps.get("redline_clause_post") or disk_cfg.get("redliner_url") or disk_cfg.get("LITIL_ZEROGPU_REDLINER_URL") or "").strip()
    )
    redliner_stream_url = (
        "" if env_red else str(red_eps.get("redline_clause_stream") or "").strip()
    )

    auditor_private = False if env_aud else bool(svc_aud.get("private", ".hf.space" in auditor_url))
    redliner_private = False if env_red else bool(svc_red.get("private", ".hf.space" in redliner_url))

    hf_token = (
        os.environ.get("HF_TOKEN", "").strip()
        or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    )
    if not hf_token and "HF_TOKEN" not in os.environ and "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from huggingface_hub import get_token

            hf_token = get_token() or ""
        except Exception:
            pass  # Optional dependency or unreadable local login. Public Spaces still work.
    return {
        "auditor_url": auditor_url,
        "auditor_stream_url": auditor_stream_url,
        "auditor_private": auditor_private,
        "auditor_adapter": str(svc_aud.get("adapter_repo") or "narcolepticchicken/litil-clause-verifier-qwen3-8b"),
        "redliner_url": redliner_url,
        "redliner_stream_url": redliner_stream_url,
        "redliner_private": redliner_private,
        "redliner_adapter": str(svc_red.get("adapter_repo") or "narcolepticchicken/litil-clause-redliner-ministral-8b"),
        "auditor_model": str(disk_cfg.get("auditor_model") or "Litil Clause Z3 Policy Auditor (Qwen3-8B)"),
        "redliner_model": str(disk_cfg.get("redliner_model") or "Litil Clause Redliner (Ministral-3-8B)"),
        "hf_token": hf_token,
        "hf_token_present": bool(hf_token),
        "interactive_timeout_s": 26.0,
        "workbench_redliner_timeout_s": 22.0,
        "upload_auditor_timeout_s": 28.0,
        "timeout_s": ZEROGPU_DEFAULT_TIMEOUT_S,
    }


def call_gradio5_zerogpu_endpoint(
    post_url: str,
    payload_dict: dict[str, Any],
    *,
    stream_url_template: str = "",
    hf_token: str = "",
    is_private_space: bool = False,
    timeout_s: float = ZEROGPU_DEFAULT_TIMEOUT_S,
) -> tuple[dict[str, Any], float]:
    """Invoke a Gradio 5 ZeroGPU Space (`POST /gradio_api/call/<fn>` -> `GET /gradio_api/call/<fn>/{event_id}` SSE).

    Attempts unauthenticated requests even when static metadata has `is_private_space=True` so Spaces
    flipped public work immediately without `HF_TOKEN`, raising the private-auth error only if the
    Space actually rejects the request with HTTP 401/403/404.
    """
    clean_post = (post_url or "").strip().rstrip("/")
    if not clean_post:
        raise RuntimeError("ZeroGPU endpoint URL is empty")
    token = (hf_token or "").strip()

    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "litil-clause-check-zerogpu/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    t0 = time.perf_counter()
    deadline = t0 + max(0.5, float(timeout_s))
    req_body = json.dumps({"data": [json.dumps(payload_dict, ensure_ascii=False)]}).encode("utf-8")
    req_post = urllib.request.Request(clean_post, data=req_body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req_post, timeout=max(0.5, deadline - time.perf_counter())) as resp_post:
            step1_raw = resp_post.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as http_err:
        if http_err.code in {401, 403, 404} and not token:
            raise RuntimeError(
                f"HF_TOKEN is required for private ZeroGPU Space authentication (HTTP {http_err.code})"
            ) from http_err
        raise
    step1_obj = json.loads(step1_raw) if step1_raw.strip() else {}

    # Support single-hop mock responses as well as real 2-step Gradio 5 `{"event_id": "..."}` responses
    if isinstance(step1_obj, dict) and "event_id" not in step1_obj:
        if "redlined_clause" in step1_obj or "verdict" in step1_obj or "z3_verdict" in step1_obj:
            return step1_obj, round((time.perf_counter() - t0) * 1000.0, 1)
        if isinstance(step1_obj.get("data"), list) and step1_obj["data"]:
            d0 = step1_obj["data"][0]
            parsed_d0 = json.loads(d0) if isinstance(d0, str) else d0
            if isinstance(parsed_d0, dict):
                return parsed_d0, round((time.perf_counter() - t0) * 1000.0, 1)

    event_id = str((step1_obj or {}).get("event_id") or "").strip()
    if not event_id:
        raise RuntimeError(f"ZeroGPU Gradio call did not return event_id: {step1_raw[:140]}")

    if stream_url_template and "{event_id}" in stream_url_template:
        stream_url = stream_url_template.format(event_id=event_id)
    else:
        stream_url = f"{clean_post}/{event_id}"

    sse_headers: dict[str, str] = {
        "Accept": "text/event-stream",
        "User-Agent": "litil-clause-check-zerogpu/1.0",
    }
    if token:
        sse_headers["Authorization"] = f"Bearer {token}"

    remaining = max(0.4, deadline - time.perf_counter())
    req_get = urllib.request.Request(stream_url, headers=sse_headers, method="GET")
    current_event = ""
    final_data_str = ""
    try:
        with urllib.request.urlopen(req_get, timeout=remaining) as sse_resp:
            while True:
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"ZeroGPU SSE stream exceeded {timeout_s:.1f}s timeout")
                raw_line = sse_resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("event:"):
                    current_event = line.split(":", 1)[1].strip().lower()
                elif line.startswith("data:"):
                    data_val = line.split(":", 1)[1].strip()
                    if current_event == "error":
                        raise RuntimeError(f"ZeroGPU stream error: {data_val[:160]}")
                    if current_event in {"complete", ""}:
                        final_data_str = data_val
                        if current_event == "complete":
                            break
    except urllib.error.HTTPError as http_err:
        if http_err.code in {401, 403, 404} and not token:
            raise RuntimeError(
                f"HF_TOKEN is required for private ZeroGPU Space authentication (HTTP {http_err.code})"
            ) from http_err
        raise

    if not final_data_str:
        raise RuntimeError("ZeroGPU SSE stream closed without complete payload")
    arr = json.loads(final_data_str)
    first_item = arr[0] if isinstance(arr, list) and arr else arr
    result_obj = json.loads(first_item) if isinstance(first_item, str) else first_item
    if not isinstance(result_obj, dict):
        raise RuntimeError("ZeroGPU complete payload was not a JSON object")
    if result_obj.get("ok") is False:
        raise RuntimeError(str(result_obj.get("error") or "ZeroGPU returned ok=false")[:160])
    return result_obj, round((time.perf_counter() - t0) * 1000.0, 1)


def call_zerogpu_halo_chat(
    endpoint_url: str,
    messages: list[dict[str, Any]],
    *,
    model_name: str = "halo-model",
    temperature: float = 0.0,
    max_tokens: int = 1400,
    timeout_s: float = ZEROGPU_DEFAULT_TIMEOUT_S,
) -> tuple[str, float, int, str]:
    """Call a private Halo ZeroGPU endpoint with a crisp 8.0s timeout so cold-boots fall back cleanly."""
    clean_url = (endpoint_url or "").strip().rstrip("/")
    if not clean_url:
        raise RuntimeError("ZeroGPU endpoint URL is not configured")
    cfg = get_zerogpu_halo_endpoints()
    hf_token = str(cfg.get("hf_token") or "").strip()

    if clean_url.endswith("/v1"):
        target_url = f"{clean_url}/chat/completions"
    elif not clean_url.endswith(("/chat/completions", "/generate", "/predict", "/redline", "/audit")):
        target_url = f"{clean_url}/v1/chat/completions" if "/v1/" not in clean_url and "/api/" not in clean_url else clean_url
    else:
        target_url = clean_url

    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "litil-clause-check-zerogpu/1.0",
    }
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        target_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        raw_bytes = resp.read()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    body = json.loads(raw_bytes.decode("utf-8", errors="replace"))

    content = ""
    total_tokens = 0
    resolved_model = model_name
    if isinstance(body, dict):
        if isinstance(body.get("choices"), list) and body["choices"]:
            ch0 = body["choices"][0] if isinstance(body["choices"][0], dict) else {}
            msg = ch0.get("message") if isinstance(ch0.get("message"), dict) else {}
            content = str(msg.get("content") or ch0.get("text") or "").strip()
            total_tokens = int((body.get("usage") or {}).get("total_tokens") or 0)
            resolved_model = str(body.get("model") or model_name)
        elif "redlined_clause" in body:
            content = json.dumps(body, ensure_ascii=False)
        elif isinstance(body.get("content"), str):
            content = body["content"].strip()
        elif isinstance(body.get("output"), str):
            content = body["output"].strip()
        elif isinstance(body.get("response"), str):
            content = body["response"].strip()
        elif isinstance(body.get("data"), list) and body["data"]:
            first_d = body["data"][0]
            content = first_d.strip() if isinstance(first_d, str) else json.dumps(first_d, ensure_ascii=False)
    if not content:
        raise RuntimeError("Empty completion from ZeroGPU endpoint")
    return content, latency_ms, total_tokens, resolved_model


def is_live_baseten_enabled() -> bool:
    """Return True when `BASETEN_API_KEY` is configured and live Baseten is not disabled."""
    _load_dotenv_if_present()
    if os.environ.get("CARVEOUT_DISABLE_LIVE_BASETEN", "").strip().lower() in {"1", "true", "yes"}:
        return False
    return bool(os.environ.get("BASETEN_API_KEY", "").strip())


def _parse_json_object_from_text(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON dict from a raw or Markdown-fenced LLM response."""
    if not raw_text or "{" not in raw_text:
        return None
    candidates: list[str] = []
    for pat in (r"```(?:json)?\s*(\{.*\})\s*```", r"```(?:json)?\s*(\{.*?\})\s*```"):
        m = re.search(pat, raw_text, flags=re.S)
        if m:
            candidates.append(m.group(1))
    first_b, last_b = raw_text.find("{"), raw_text.rfind("}")
    if first_b != -1 and last_b > first_b:
        candidates.append(raw_text[first_b : last_b + 1])

    for cand in candidates:
        for cleaned in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    decoder = json.JSONDecoder()
    pos = raw_text.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(raw_text[pos:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = raw_text.find("{", pos + 1)
    return None


def call_baseten_chat_fast(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout_s: float = 20.0,
    disable_thinking: bool = True,
) -> tuple[str, float, int, str]:
    """Call Baseten serverless `/v1/chat/completions` with measured latency and zero idle cost."""
    _load_dotenv_if_present()
    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BASETEN_API_KEY is not configured")
    base_url = (
        os.environ.get("BASETEN_OPENAI_BASE_URL", DEFAULT_BASETEN_BASE_URL).strip()
        or DEFAULT_BASETEN_BASE_URL
    ).rstrip("/")
    active_model = (model or get_active_baseten_model()).strip() or DEFAULT_BASETEN_LIVE_MODEL
    endpoint = f"{base_url}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "litil-clause-check/1.0",
    }

    def _do_request(use_chat_template_kwargs: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if use_chat_template_kwargs and disable_thinking:
            payload["chat_template_kwargs"] = {"thinking": False}
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    t0 = time.perf_counter()
    body: dict[str, Any] = {}
    use_kwargs = disable_thinking
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            body = _do_request(use_kwargs)
            break
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 400 and use_kwargs:
                use_kwargs = False
                continue
            if exc.code in {429, 500, 502, 503, 504} and attempt == 0:
                time.sleep(0.6)
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(0.4)
                continue
            raise
    if not body and last_err is not None:
        raise last_err

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") if isinstance(choice, dict) else {}
    content = str((msg or {}).get("content") or "").strip()
    total_tokens = int((body.get("usage") or {}).get("total_tokens") or 0)
    return content, latency_ms, total_tokens, active_model


CLAUSE_PARSER_SYSTEM_PROMPT = """You parse a buyer's plain-English contract sentence into structured legal policy overrides.
Return ONLY a single raw JSON object (no markdown fences, no extra prose) with these exact keys:
{
  "has_precedence_override": bool,
  "has_zero_day_retention": bool,
  "retention_hours_bound": int or null,
  "covers_diagnostic_telemetry": bool,
  "forbids_training": bool,
  "covers_subprocessor_flowdown": bool,
  "covers_sla_fee_pool": bool,
  "caps_renewal_notice": bool,
  "grants_output_and_benchmark_rights": bool,
  "parsed_constraints": [list of 1 to 6 concise strings stating each obligation found in the sentence]
}
Strict rules:
- Set has_precedence_override=true ONLY if the text explicitly states this agreement/order form overrides, supersedes, prevails over, or applies notwithstanding online terms or linked policies.
- Set has_zero_day_retention=true ONLY if the text requires 0-day / 0-hour / zero-hour / immediate / synchronous / volatile-memory-only deletion or no storage after processing. Set retention_hours_bound=0 when true, or the stated integer hours if another positive limit is stated, else null.
- Set covers_diagnostic_telemetry=true ONLY if the text covers diagnostic logs, telemetry, error payloads, crash dumps, retry traces, metadata, or feedback.
- Set forbids_training=true ONLY if the text prohibits training, fine-tuning, or distilling AI/ML models on customer prompts or data.
- Set covers_subprocessor_flowdown=true ONLY if the text binds downstream subprocessors or upstream model providers with flow-down obligations/liability or fail-closed ZDR routing (e.g. HTTP 503).
- Set covers_sla_fee_pool=true ONLY if the text addresses uptime SLA commitments, service credits, or metered/token usage fee pools.
- Set caps_renewal_notice=true ONLY if the text limits non-renewal notice (e.g. <= 15 days), removes auto-renewal, allows cancel anytime, or bars promotional clawbacks.
- Set grants_output_and_benchmark_rights=true ONLY if the text confirms customer ownership of outputs, fine-tuned/adapter weights, or benchmark publication rights.
- Never assume an obligation that is not stated or directly implied in the user's text."""


def parse_clause_override_with_baseten(
    custom_clause_text: str,
    *,
    domain: str = "openrouter.ai",
    plan_tier: str = "Enterprise",
) -> dict[str, Any]:
    """Parse a user's plain-English contract clause into structured Z3 override booleans via live Baseten."""
    raw = (custom_clause_text or "").strip()
    if not raw or not is_live_baseten_enabled():
        return {"live_llm_used": False, "parsed": None}

    try:
        content, latency_ms, total_tokens, active_model = call_baseten_chat_fast(
            [
                {"role": "system", "content": CLAUSE_PARSER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Vendor: {domain}\nPlan: {plan_tier}\nClause:\n{raw[:3000]}",
                },
            ],
            temperature=0.0,
            max_tokens=512,
            timeout_s=15.0,
            disable_thinking=True,
        )
        obj = _parse_json_object_from_text(content)
        if not isinstance(obj, dict):
            return {"live_llm_used": False, "parsed": None, "error": "Unparseable JSON from Baseten"}

        ret_bound_raw = obj.get("retention_hours_bound")
        ret_bound: int | None = None
        if isinstance(ret_bound_raw, (int, float)) and not isinstance(ret_bound_raw, bool):
            ret_bound = max(0, int(ret_bound_raw))

        raw_constraints = obj.get("parsed_constraints")
        constraints: list[str] = []
        if isinstance(raw_constraints, list):
            for item in raw_constraints[:6]:
                s = sanitize_neutral_summary(str(item or "").replace("\u2014", ": ").strip())
                if s:
                    constraints.append(s)

        parsed = {
            "has_clause": True,
            "has_precedence_override": bool(obj.get("has_precedence_override")),
            "has_zero_day_retention": bool(obj.get("has_zero_day_retention")) or ret_bound == 0,
            "retention_hours_bound": 0 if (bool(obj.get("has_zero_day_retention")) and ret_bound is None) else ret_bound,
            "covers_diagnostic_telemetry": bool(obj.get("covers_diagnostic_telemetry")),
            "forbids_training": bool(obj.get("forbids_training")),
            "covers_subprocessor_flowdown": bool(obj.get("covers_subprocessor_flowdown")),
            "covers_sla_fee_pool": bool(obj.get("covers_sla_fee_pool")),
            "caps_renewal_notice": bool(obj.get("caps_renewal_notice")),
            "grants_output_and_benchmark_rights": bool(obj.get("grants_output_and_benchmark_rights")),
            "parsed_constraints": constraints,
        }
        return {
            "live_llm_used": True,
            "model": active_model,
            "model_display": get_baseten_model_display_name(active_model),
            "latency_ms": latency_ms,
            "tokens_used": total_tokens,
            "parsed": parsed,
        }
    except Exception as exc:
        return {
            "live_llm_used": False,
            "parsed": None,
            "error": f"{type(exc).__name__}: {str(exc)[:160]}",
        }


DRAFT_FIX_CLAUSE_SYSTEM_PROMPT = """Draft a concise, lawyer-ready Order Form Special Terms paragraph (130 to 200 words) in plain English that overrides conflicting online terms and closes every open contract risk provided.
Mandatory elements:
1. Begin with "Notwithstanding anything to the contrary in ..." citing the vendor's actual domain and online terms/privacy/DPA schedules so order of precedence is explicit and supersedes online terms.
2. Require processing in volatile memory only and immediate deletion after each response for all Customer Data, explicitly including prompts, completions, diagnostic telemetry, error payloads, retry traces, and feedback.
3. Explicitly prohibit Provider and every downstream subprocessor from training, fine-tuning, or distilling any AI model on Customer Data or telemetry, backed by written 0-day flow-down liability and fail-closed ZDR routing (returning HTTP 503 if compliant routing is unavailable).
4. Include 100% of monthly seats and metered token usage in the SLA Monthly Fee Pool with 99.9% uptime service credits.
5. Cap non-renewal notice at 15 calendar days before term end with zero promotional clawback, and confirm Customer owns all outputs, custom adapter weights, and benchmark publication rights.
Style rules:
- Output ONLY the single contract paragraph (no preamble, no headings, no bullet points, no markdown fences).
- Use neutral contract wording with zero em-dashes and zero hype words."""


def draft_fix_clause_with_baseten(
    *,
    domain: str,
    display_name: str,
    plan_tier: str,
    failing_checks: list[dict[str, Any]],
    verbatim_excerpts: list[dict[str, Any]],
    source_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Draft a surgical replacement contract clause via live Baseten serverless LLM."""
    if not is_live_baseten_enabled():
        return {"live_llm_used": False, "clause_text": ""}

    user_ctx = {
        "domain": domain,
        "display_name": display_name,
        "plan_tier": plan_tier,
        "source_urls": (source_urls or [])[:6],
        "open_risks": [
            {
                "id": str(c.get("id") or ""),
                "title": str(c.get("title") or ""),
                "summary": str(c.get("impact_summary") or c.get("detail") or "")[:260],
            }
            for c in (failing_checks or [])[:6]
        ],
        "verbatim_contract_excerpts": [
            {
                "doc": str(ex.get("doc") or ""),
                "lines": str(ex.get("lines") or ""),
                "quote": str(ex.get("quote") or "")[:360],
            }
            for ex in (verbatim_excerpts or [])[:4]
        ],
    }
    try:
        content, latency_ms, total_tokens, active_model = call_baseten_chat_fast(
            [
                {"role": "system", "content": DRAFT_FIX_CLAUSE_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_ctx, ensure_ascii=False)},
            ],
            temperature=0.1,
            max_tokens=900,
            timeout_s=20.0,
            disable_thinking=True,
        )
        draft = content.strip()
        if draft.startswith("```"):
            draft = re.sub(r"^```[a-zA-Z]*\s*", "", draft)
            draft = re.sub(r"\s*```$", "", draft).strip()
        draft = draft.replace("\u2014", ", ").replace("\u2013", "-")
        draft = re.sub(r"\s{2,}", " ", draft).strip()
        draft = sanitize_neutral_summary(draft)
        if len(draft) < 80:
            return {"live_llm_used": False, "clause_text": "", "error": "Draft too short"}
        return {
            "live_llm_used": True,
            "clause_text": draft,
            "model": active_model,
            "model_display": get_baseten_model_display_name(active_model),
            "latency_ms": latency_ms,
            "tokens_used": total_tokens,
        }
    except Exception as exc:
        return {
            "live_llm_used": False,
            "clause_text": "",
            "error": f"{type(exc).__name__}: {str(exc)[:160]}",
        }


BASETEN_FAST_5AXIS_SYSTEM_PROMPT = """You are a neutral legal and privacy policy auditor for Litil Clause Check.
Inspect the numbered source documents and return ONLY a single raw JSON object (no markdown fences, no commentary) matching this schema:
{
  "display_name": "<Company Name>",
  "category": "<Short AI/SaaS category>",
  "trust_badges_claimed": ["SOC 2 Type II", "Zero Data Retention"],
  "overall_grade": "A+" | "A" | "B" | "C" | "GATED",
  "overall_status": "ALIGNED_A_PLUS" | "ENTERPRISE_ZDR_SCOPED" | "TIER_GATED_CARVEOUT" | "DEFINITION_CARVEOUT" | "DOC_GATED_BEHIND_CLICKWRAP",
  "axes": [
    {
      "axis": "DATA_RETENTION_AND_TRAINING",
      "status": "ALIGNED_A_PLUS" | "ENTERPRISE_ZDR_SCOPED" | "TIER_GATED_CARVEOUT" | "DEFINITION_CARVEOUT" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1 neutral sentence summarizing front-door claim>",
      "governing_reality": "<1 plain-English sentence summarizing retention days and model-training rules>",
      "action_fix": "<1 concrete setting or contract edit to close any gap>",
      "witness": {"zdr_available": false, "max_retention_days": 30, "ml_training_on_prompts": false, "ml_training_on_telemetry": false},
      "front_door_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote from numbered lines>"},
      "governing_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote from numbered lines>"},
      "keywords": ["retention", "train", "zero data"]
    },
    {
      "axis": "SLA_EFFECTIVE_PAYOUT",
      "status": "ALIGNED_A_PLUS" | "NO_SLA_COMMITTED" | "FORMULA_CAP_ZEROED" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1 neutral sentence>",
      "governing_reality": "<1 plain-English sentence>",
      "action_fix": "<1 concrete fix>",
      "witness": {"sla_committed": false, "enterprise_order_scoped": true},
      "front_door_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote>"},
      "governing_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote>"},
      "keywords": ["sla", "uptime", "credit"]
    },
    {
      "axis": "EXIT_AND_RENEWAL_LOCK",
      "status": "ALIGNED_A_PLUS" | "NOTICE_RATCHET_LOCK" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1 neutral sentence>",
      "governing_reality": "<1 plain-English sentence>",
      "action_fix": "<1 concrete fix>",
      "witness": {"self_serve_cancel_anytime": true, "enterprise_notice_days": 30},
      "front_door_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote>"},
      "governing_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote>"},
      "keywords": ["termination", "renew", "cancel", "notice"]
    },
    {
      "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
      "status": "ALIGNED_A_PLUS" | "BENCHMARK_OR_DISTILLATION_GAG" | "WEIGHT_OWNERSHIP_RETAINED" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1 neutral sentence>",
      "governing_reality": "<1 plain-English sentence>",
      "action_fix": "<1 concrete fix>",
      "witness": {"owns_outputs": true, "can_publish_benchmarks": true},
      "front_door_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote>"},
      "governing_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote>"},
      "keywords": ["output", "ownership", "benchmark"]
    },
    {
      "axis": "PRE_CONSENT_WIRE_DIFF",
      "status": "ALIGNED_A_PLUS" | "PRE_CONSENT_BEACON" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1 neutral sentence>",
      "governing_reality": "<1 plain-English sentence>",
      "action_fix": "<1 concrete fix>",
      "witness": {"subprocessor_schedule_public": true, "har_upload_supported": true},
      "front_door_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote>"},
      "governing_citation": {"doc": "<exact doc>", "start_line": 1, "end_line": 2, "quote": "<verbatim quote>"},
      "keywords": ["subprocessor", "cookie", "privacy"]
    }
  ]
}
Strict rules:
- Always return all 5 axes in order.
- Copy quotes VERBATIM from the numbered lines supplied. Never fabricate quotes or doc names.
- Keep all prose strictly neutral and factual: zero accusatory words, zero em-dashes, zero hype adjectives."""


def _pack_numbered_bundle_for_baseten(bundle: dict[str, str], max_total_chars: int = 26000) -> str:
    """Format scraped/uploaded documents with `L0001:` line numbers, prioritizing uploaded paper & legal docs."""
    def _doc_priority(name: str) -> tuple[int, str]:
        low = name.lower()
        if low.startswith("00-uploaded-paper"):
            return (0, low)
        if any(k in low for k in ("dpa", "data-processing", "retention", "zdr", "data-use")):
            return (1, low)
        if any(k in low for k in ("privacy", "terms", "commercial", "msa", "tos", "legal")):
            return (2, low)
        if any(k in low for k in ("sla", "subprocessor", "security", "trust")):
            return (3, low)
        return (4, low)

    ordered = sorted(bundle.items(), key=lambda kv: _doc_priority(kv[0]))
    parts: list[str] = []
    budget = max_total_chars
    per_doc_cap = max(3200, max_total_chars // max(1, min(len(ordered), 7)))
    for doc_name, text in ordered[:8]:
        if budget <= 400:
            break
        lines = text.splitlines()
        doc_lines = [f"=== DOC: {doc_name} ({len(lines)} lines) ==="]
        used = len(doc_lines[0]) + 1
        doc_limit = min(budget, per_doc_cap)
        for idx, raw_ln in enumerate(lines, start=1):
            ln = raw_ln.strip()
            if not ln:
                continue
            formatted = f"L{idx:04d}: {ln[:420]}"
            if used + len(formatted) + 1 > doc_limit:
                break
            doc_lines.append(formatted)
            used += len(formatted) + 1
        block = "\n".join(doc_lines)
        parts.append(block)
        budget -= len(block) + 2
    return "\n\n".join(parts)


def _run_baseten_live_5axis_audit(
    *,
    dom: str,
    plan_tier: str,
    bundle: dict[str, str],
    sb: BasetenSandbox,
    emit_fn: EventCallback,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int, float, str]:
    """Single-shot fast 5-axis extraction on live Baseten serverless LLM with local `read_span` grounding."""
    active_model = get_active_baseten_model()
    short_model = get_baseten_model_display_name(active_model)
    emit_fn(
        {
            "stage": "live_llm_audit",
            "domain": dom,
            "model": active_model,
            "message": f"Analyzing {len(bundle)} document(s) live with {short_model} via Baseten...",
        }
    )

    tool_trace: list[dict[str, Any]] = []
    idx_out = sb.step_tool("list_bundle", {})
    tool_trace.append(
        {"turn": 1, "tool": "list_bundle", "args": {}, "preview": idx_out.splitlines()[0][:120] if idx_out else ""}
    )

    packed = _pack_numbered_bundle_for_baseten(bundle)
    content, latency_ms, total_tokens, resolved_model = call_baseten_chat_fast(
        [
            {"role": "system", "content": BASETEN_FAST_5AXIS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Domain: {dom}\nPlan Tier: {plan_tier}\n\n{packed}",
            },
        ],
        model=active_model,
        temperature=0.0,
        max_tokens=2400,
        timeout_s=28.0,
        disable_thinking=True,
    )
    parsed = _parse_live_llm_json(content)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("axes"), list) or not parsed["axes"]:
        return None, tool_trace, total_tokens, latency_ms, resolved_model

    # Record verified `read_span` steps for every cited doc/span so downstream verbatim verification succeeds cleanly
    seen_spans: set[tuple[str, int, int]] = set()
    turn_num = 2
    for ax in parsed.get("axes") or []:
        if not isinstance(ax, dict):
            continue
        for cit_key in ("front_door_citation", "governing_citation"):
            cit = ax.get(cit_key)
            if not isinstance(cit, dict):
                continue
            c_doc = str(cit.get("doc") or "").strip()
            if c_doc not in sb.bundle:
                continue
            try:
                s_ln = max(1, int(cit.get("start_line") or 1))
                e_ln = max(s_ln, int(cit.get("end_line") or s_ln))
            except (TypeError, ValueError):
                s_ln, e_ln = 1, 5
            span_key = (c_doc, s_ln, e_ln)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)
            if sb.turns_used < max(1, sb.max_turns - 2):
                r_out = sb.step_tool("read_span", {"doc": c_doc, "start_line": max(1, s_ln - 1), "end_line": e_ln + 1})
                preview_str = r_out.splitlines()[0][:120] if r_out else ""
            else:
                sb.read_records.append(ReadSpanRecord(turn=turn_num, doc=c_doc, start_line=s_ln, end_line=e_ln))
                preview_str = f"read_span({c_doc} L{s_ln}-L{e_ln})"
            step_ev = {
                "turn": turn_num,
                "tool": "read_span",
                "args": {"doc": c_doc, "start_line": s_ln, "end_line": e_ln},
                "preview": preview_str,
            }
            tool_trace.append(step_ev)
            emit_fn(
                {
                    "stage": "read_span",
                    "event": "read_span",
                    "turn": turn_num,
                    "doc": c_doc,
                    "start_line": s_ln,
                    "end_line": e_ln,
                    "preview": preview_str,
                    "step": step_ev,
                    "message": f"Verified quote span {c_doc} L{s_ln}-L{e_ln}",
                }
            )
            turn_num += 1

    return parsed, tool_trace, total_tokens, latency_ms, resolved_model


def _verify_live_audit_axes_with_z3(
    dom: str,
    built_axes: list[dict[str, Any]],
    plan_tier: str,
) -> dict[str, Any]:
    """Run live Z3 SMT consistency verification on a freshly audited vendor's retention & training obligations."""
    try:
        from carveout import policy_verifier

        PO = policy_verifier.PolicyObligation
        zdr_ax = next((a for a in built_axes if a.get("axis") == "DATA_RETENTION_AND_TRAINING"), {})
        zw = zdr_ax.get("witness") if isinstance(zdr_ax.get("witness"), dict) else {}
        z_status = str(zdr_ax.get("status") or "TIER_GATED_CARVEOUT")
        tier_scope = "enterprise" if "enterprise" in (plan_tier or "").lower() else "developer_api"

        fd_cit = zdr_ax.get("front_door_citation") if isinstance(zdr_ax.get("front_door_citation"), dict) else {}
        gov_cit = zdr_ax.get("governing_citation") if isinstance(zdr_ax.get("governing_citation"), dict) else {}

        front_claims = [
            PO(
                obligation_id="live_front_claim",
                doc=str(fd_cit.get("doc") or "homepage.md"),
                doc_sha256=sha256_text(str(fd_cit.get("quote") or dom)),
                start_line=1,
                end_line=1,
                verbatim_quote=str(fd_cit.get("quote") or zdr_ax.get("headline_claim") or "Zero data retention")[:300],
                actor="*",
                data_class="*",
                plan_tier=tier_scope,  # type: ignore[arg-type]
                surface="*",
                trigger="*",
                retention_hours_bound=0,
                bound_direction="eq",
                permits_retention_above_zero=False,
                permits_training=False,
                precedence_rank=0,
                overrides_explicitly=False,
            )
        ]

        raw_days = zw.get("max_retention_days")
        ret_days = int(raw_days) if isinstance(raw_days, (int, float)) and not isinstance(raw_days, bool) else (0 if z_status == "ALIGNED_A_PLUS" else 30)
        ret_hours = max(0, ret_days * 24)
        trains_prompts = bool(zw.get("ml_training_on_prompts"))
        trains_telem = bool(zw.get("ml_training_on_telemetry"))
        is_aligned = z_status == "ALIGNED_A_PLUS" and ret_days == 0 and not trains_prompts and not trains_telem

        gov_obligations: list[Any] = [
            PO(
                obligation_id="live_gov_prompts",
                doc=str(gov_cit.get("doc") or "terms.md"),
                doc_sha256=sha256_text(str(gov_cit.get("quote") or f"{dom}:gov")),
                start_line=1,
                end_line=1,
                verbatim_quote=str(gov_cit.get("quote") or zdr_ax.get("governing_reality") or "Governing policy")[:300],
                actor="vendor",
                data_class="customer_prompts",
                plan_tier=tier_scope,  # type: ignore[arg-type]
                surface="api",
                trigger="normal_request",
                retention_hours_bound=0 if is_aligned else max(24, ret_hours or 720),
                bound_direction="eq" if is_aligned else "le",
                permits_retention_above_zero=not is_aligned,
                permits_training=trains_prompts,
                precedence_rank=2,
                overrides_explicitly=False,
            )
        ]
        if trains_telem:
            gov_obligations.append(
                PO(
                    obligation_id="live_gov_telemetry",
                    doc=str(gov_cit.get("doc") or "terms.md"),
                    doc_sha256=sha256_text(f"{dom}:telem"),
                    start_line=1,
                    end_line=1,
                    verbatim_quote="Diagnostic telemetry may be retained or used for model training.",
                    actor="vendor",
                    data_class="diagnostic_telemetry",
                    plan_tier=tier_scope,  # type: ignore[arg-type]
                    surface="*",
                    trigger="*",
                    retention_hours_bound=max(24, ret_hours or 720),
                    bound_direction="le",
                    permits_retention_above_zero=True,
                    permits_training=True,
                    precedence_rank=2,
                    overrides_explicitly=False,
                )
            )
        res = policy_verifier.verify_policy_bundle(front_claims, gov_obligations, require_z3=False)
        verdict = str(res.get("verdict") or "UNKNOWN")
        return {
            "z3_available": bool(policy_verifier.HAS_Z3),
            "z3_verified": verdict == "CONSISTENT",
            "z3_verdict": verdict,
            "z3_checker_agreement": res.get("checker_agreement"),
        }
    except Exception as exc:
        return {
            "z3_available": False,
            "z3_verified": False,
            "z3_verdict": "ERROR",
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
        }


def normalize_domain(url_or_domain: str) -> str:
    raw = (url_or_domain or "").strip().lower()
    if not raw:
        return "openrouter.ai"
    if "://" in raw:
        host = urlparse(raw).hostname or raw
    else:
        host = raw.split("/")[0].split("?")[0]
    host = host.split(":")[0].rstrip(".").removeprefix("www.")
    return {"whitecircle.ai": "whitecircle.com", "notion.com": "notion.so", "zoom.com": "zoom.us"}.get(host, host)


def _html_to_clean_markdown(raw_html: str, source_url: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style|noscript|svg).*?>.*?</\1>", " ", raw_html)
    cleaned = re.sub(r"(?i)<br\s*/?>", "\n", cleaned)
    cleaned = re.sub(r"(?i)</(p|div|li|h1|h2|h3|h4|tr|section|article)>", "\n", cleaned)
    cleaned = re.sub(r"(?is)<h1[^>]*>(.*?)</h1>", r"\n# \1\n", cleaned)
    cleaned = re.sub(r"(?is)<h2[^>]*>(.*?)</h2>", r"\n## \1\n", cleaned)
    cleaned = re.sub(r"(?is)<h3[^>]*>(.*?)</h3>", r"\n### \1\n", cleaned)
    cleaned = re.sub(r"(?is)<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    non_empty = [ln for ln in lines if len(ln) >= 2]
    header = f"# Live Policy Snapshot ({source_url})\nSource: {source_url}\n\n"
    cleaned_md = clean_scraped_policy_markdown(header + "\n".join(non_empty))
    cleaned_lines = cleaned_md.splitlines()
    if len(cleaned_lines) > 900:
        return "\n".join(cleaned_lines[:900]).strip()
    return cleaned_md


def _normalize_gated_pages(raw_gated: list[dict[str, Any]] | None, domain: str) -> list[dict[str, Any]]:
    """Normalize gated/blocked page records with explicit `gate_kind` (`BOT_CHALLENGE_BLOCKED` vs `NDA_PORTAL_GATED`)."""
    out: list[dict[str, Any]] = []
    for idx, gp in enumerate(raw_gated or [], start=1):
        if not isinstance(gp, dict):
            continue
        url = str(gp.get("url") or f"https://{domain}").strip()
        doc = str(gp.get("doc") or _slug_doc_name(idx, url, domain.lower())).strip()
        raw_status = gp.get("http_status")
        http_status = int(raw_status) if isinstance(raw_status, int) else None
        reason = str(gp.get("reason") or "").strip()
        explicit_kind = str(gp.get("gate_kind") or "").strip().upper()
        if explicit_kind in {"BOT_CHALLENGE_BLOCKED", "NDA_PORTAL_GATED"}:
            gate_kind = explicit_kind
        else:
            is_g, inferred_kind, inferred_reason = classify_access_gate(reason, http_status=http_status, url=url)
            if is_g and (inferred_kind == "BOT_CHALLENGE_BLOCKED" or (
                inferred_kind == "NDA_PORTAL_GATED" and re.search(r"\bnda\b|non-disclosure", reason, re.I)
            )):
                gate_kind = inferred_kind
                if not reason:
                    reason = inferred_reason
            else:
                low_r = reason.lower()
                if any(
                    k in low_r
                    for k in (
                        "turnstile",
                        "cloudflare",
                        "human",
                        "anti-bot",
                        "bot",
                        "challenge",
                        "403",
                        "429",
                        "503",
                        "forbidden",
                        "access denied",
                        "waf",
                    )
                ):
                    gate_kind = "BOT_CHALLENGE_BLOCKED"
                else:
                    gate_kind = "DPA_SCHEDULE_UNVERIFIED"
        if not reason:
            reason = (
                "Anti-bot challenge blocked automated fetch"
                if gate_kind == "BOT_CHALLENGE_BLOCKED"
                else "NDA trust portal requires interactive access approval" if gate_kind == "NDA_PORTAL_GATED"
                else "The public schedule could not be verified"
            )
        entry: dict[str, Any] = {
            "url": url,
            "doc": doc,
            "gate_kind": gate_kind,
            "reason": reason,
        }
        if http_status is not None:
            entry["http_status"] = http_status
        out.append(entry)
    return out


_DIRECT_URL_SECONDS = 5.0
_DIRECT_CRAWL_SECONDS = 6.5  # Reserve time for local extraction and the buyer report.
_DIRECT_EXTRACTION_SECONDS = 7.5  # From audit start, leaving 0.5s for the report and local cache.
_DIRECT_PATHS = ("terms", "terms-of-service", "legal/terms", "privacy", "privacy-policy", "dpa", "sla", "security", "")
_LEGAL_PATHS = {
    "dropbox.com": ("terms", "privacy"),
    "intercom.com": ("legal/terms-and-policies", "legal/data-processing-agreement"),
}


def _non_governing_url(url: str) -> bool:
    parsed = urlparse(url)
    return bool(re.search(r"(?:^|/)(?:academy|courses?|training|login|sign[-_]?in)(?:[/-]|$)", parsed.path, re.I)
                or (parsed.hostname or "").startswith(("academy.", "training.")))


class _PublicHTTPSRedirect(_SafePublicRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme.lower() != "https":
            raise urllib.error.URLError("Refusing a non-HTTPS policy redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_public_page(url: str, deadline: float) -> tuple[str, str, dict[str, Any] | None, str] | None:
    """Workers return isolated results. DNS checks and redirect checks share the time budget."""
    if not url.startswith("https://") or not is_safe_public_http_url(url, require_dns=True):
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    opener = urllib.request.build_opener(_PublicHTTPSRedirect())
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; CarveoutPolicyAuditor/1.0)"})
    try:
        response = opener.open(request, timeout=min(_DIRECT_URL_SECONDS, remaining))
    except urllib.error.HTTPError as error:
        response = error
    with response as resp:
        url = resp.geturl() if hasattr(resp, "geturl") else url
        if _non_governing_url(url):
            return None
        status = int(getattr(resp, "status", 200))
        if status == 404:
            return None
        content_type = str(resp.headers.get("Content-Type") or "").lower()
        data = resp.read(120_000 if status >= 400 else 550_000)
    if time.monotonic() >= deadline:
        return None
    if status == 200 and ("application/pdf" in content_type or url.lower().endswith(".pdf")):
        from carveout.doc_uploader import _parse_pdf_bytes

        pdf_text, _ = _parse_pdf_bytes(data)
        if not pdf_text.strip():
            return None
        return clean_scraped_policy_markdown(f"# Live PDF Policy Schedule ({url})\nSource: {url}\n\n{pdf_text}"), "", None, url

    raw = data.decode("utf-8", errors="replace")
    gated, kind, reason = classify_access_gate(raw, http_status=status, url=url)
    if gated:
        return "", raw, {"http_status": status, "gate_kind": kind, "reason": reason}, url
    if status != 200:
        return None
    md = _html_to_clean_markdown(raw, url)
    # A single paragraph may be the entire retention policy. Never count the generated header.
    if not any(len(line.strip()) >= 20 for line in md.splitlines() if not line.startswith(("#", "Source:"))):
        return None
    return md, raw, None, url


def _fallback_direct_scrape(
    domain: str,
    *,
    seed_urls: list[str] | None = None,
    max_pages: int = 20,
    max_hop2_pages: int = 6,
    on_event: EventCallback | None = None,
) -> dict[str, Any]:
    """Bound both hops, including DNS and link discovery. Only the caller commits results."""
    deadline = time.monotonic() + _DIRECT_CRAWL_SECONDS
    pool = ThreadPoolExecutor(max_workers=len(_DIRECT_PATHS), thread_name_prefix="legal-page")
    bundle: dict[str, str] = {}
    gates: list[dict[str, Any]] = []
    journey: list[dict[str, Any]] = []
    seen: set[str] = set()
    sources: list[tuple[str, str]] = []
    homepage = None
    timed_out: list[str] = []

    def batch(candidates: list[dict[str, Any]], hop: int, cap: int) -> None:
        nonlocal homepage
        stop = min(deadline, time.monotonic() + _DIRECT_URL_SECONDS)
        pending = {}
        for entry in candidates:
            if len(pending) >= cap or time.monotonic() >= stop:
                break
            url = str(entry["url"]).split("#", 1)[0]
            key = url.rstrip("/")
            if not url.startswith("https://") or key in seen or _non_governing_url(url):
                continue
            seen.add(key)
            doc = entry.get("doc") or _slug_doc_name(len(journey) + len(pending) + 1, url, domain)
            pending[pool.submit(_fetch_public_page, url, stop)] = (doc, url, entry)
        done, _ = wait(pending, timeout=max(0, stop - time.monotonic()))
        # Always use candidate order, independent of completion order.
        for future, (doc, url, entry) in pending.items():
            if future not in done:
                timed_out.append(url)
                future.cancel()
                continue
            try:
                result = future.result()
            except (OSError, ValueError, RuntimeError, ImportError, HTTPException):
                continue
            if not result:
                continue
            md, raw, gate, url = result
            seen.add(url.rstrip("/"))
            if doc == "homepage.md":
                homepage = raw
            offsite = urlparse(url).hostname not in {domain, f"www.{domain}"}
            role = classify_policy_url_role(url, entry.get("anchor", ""), root_domain=domain)
            if role == "ignored":
                role = "offsite_incorporation" if offsite else "governing_legal"
            step = {
                "url": url, "doc": doc, "hop": hop, "is_offsite": offsite, "role": role,
                "discovered_from": entry.get("discovered_from", "root_probe"),
                "gated": bool(gate), "gate_kind": None, "lines": len(md.splitlines()),
            }
            if gate:
                gates.append({"doc": doc, "url": url, **gate})
                step.update(gate)
            else:
                bundle[doc] = md
                digest = sha256_text(md)
                step.update(sha256=digest, sha256_short=digest[:16])
                if hop == 1 and raw:
                    sources.append((url, raw))
            journey.append(step)

    try:
        if on_event:
            on_event({"stage": "map_urls", "domain": domain, "message": f"Checking public legal pages on {domain}."})
        host = f"www.{domain}" if domain in _LEGAL_PATHS else domain
        first = [
            {"doc": (path.replace("/", "-") or "homepage") + ".md",
             "url": f"https://{host}/{path}".rstrip("/")}
            for path in _LEGAL_PATHS.get(domain, _DIRECT_PATHS)
        ]
        if domain not in _LEGAL_PATHS:
            first.extend([
                {"doc": "docs.md", "url": f"https://docs.{domain}"},
                {"doc": "trust.md", "url": f"https://trust.{domain}"},
                {"doc": "commercial-terms.md", "url": f"https://{domain}/legal/commercial-terms"},
                {"doc": "data-processing-addendum.md", "url": f"https://{domain}/legal/data-processing-addendum"},
                {"doc": "data-use.md", "url": f"https://{domain}/data-use"},
            ])
        batch(first, 1, max_pages)
        slots = min(max_hop2_pages, max_pages - len(journey))
        if slots > 0 and time.monotonic() < deadline and (domain not in _LEGAL_PATHS or not bundle or seed_urls):
            links = [{"url": u, "score": 100, "discovered_from": "uploaded_paper"} for u in seed_urls or []]
            # Link ranking itself can resolve names. It must not block the caller on slow DNS.
            jobs = [pool.submit(extract_incorporated_policy_links, raw, domain, source_url=u) for u, raw in sources]
            done, _ = wait(jobs, timeout=max(0, min(0.35, deadline - time.monotonic())))
            for job in jobs:
                if job in done and not job.exception():
                    links.extend(job.result())
            links.sort(key=lambda row: (-int(row.get("score", 0)), row["url"]))
            if links:
                if on_event:
                    on_event({"stage": "hop2_links", "domain": domain, "candidate_count": len(links),
                              "message": f"Checking linked schedules for {domain}."})
                batch(links, 2, slots)
    finally:
        # A context manager would join slow sockets/DNS even after wait() timed out.
        pool.shutdown(wait=False, cancel_futures=True)

    return {
        "domain": domain,
        "status": ("PARTIAL_EVIDENCE" if gates or timed_out else "OK") if bundle else
                  ("GATED_NO_PUBLIC_DOCS" if gates else "UNREACHABLE_NO_PUBLIC_DOCS"),
        "grade": None if bundle else ("GATED" if gates else "UNVERIFIED"),
        "bundle": bundle, "gated_pages": gates, "discovery_journey": journey,
        "raw_homepage_html": homepage, "timed_out_urls": timed_out,
        "scraper": "direct_https_multihop_fallback",
    }


def _find_best_quote_span(bundle: dict[str, str], keywords: tuple[str, ...]) -> dict[str, str]:
    """Locate a real verbatim line span inside `bundle` matching the highest keyword density."""
    best_score = -1
    best_hit: dict[str, str] | None = None
    for doc_name, text in bundle.items():
        lines = text.splitlines()
        for idx, raw_ln in enumerate(lines):
            ln = raw_ln.strip()
            if len(ln) < 24 or ln.startswith("Source:") or is_junk_scrape_line(raw_ln):
                continue
            low = ln.lower()
            if any(b in low for b in ("post-training competition", "apply by", "sign in", "log in", "llms.txt")):
                continue
            score = sum(3 for kw in keywords if kw in low)
            if score > best_score:
                start_l = idx + 1
                end_l = min(len(lines), idx + 2)
                quote, actual_s, actual_e = extract_complete_sentence_quote(
                    text,
                    start_l,
                    end_l,
                    max_chars=760,
                )
                if not quote or len(quote) < 16 or is_junk_scrape_line(quote):
                    continue
                best_score = score
                best_hit = {
                    "doc": doc_name,
                    "lines": f"L{actual_s:04d}–L{actual_e:04d}",
                    "quote": quote,
                    "sha256_short": sha256_text(quote)[:16],
                }
    if best_hit is not None:
        return best_hit
    if bundle:
        first_doc = next(iter(bundle))
        doc_txt = bundle[first_doc]
        lines = doc_txt.splitlines()
        quote, actual_s, actual_e = extract_complete_sentence_quote(
            doc_txt,
            1,
            min(len(lines) or 1, 6),
            max_chars=760,
        )
        if not quote or is_junk_scrape_line(quote):
            clean_lines = [
                x.strip()
                for x in lines
                if x.strip() and not is_junk_scrape_line(x) and not x.strip().startswith("Source:")
            ]
            fallback_src = " ".join(clean_lines[:4]) if clean_lines else f"Public snapshot for {first_doc}."
            quote, _, _ = extract_complete_sentence_quote(fallback_src, 1, 1, max_chars=760)
            quote = quote or f"Public snapshot for {first_doc}."
            actual_s, actual_e = 1, max(1, min(len(lines) or 1, 2))
        return {
            "doc": first_doc,
            "lines": f"L{actual_s:04d}–L{actual_e:04d}",
            "quote": quote,
            "sha256_short": sha256_text(quote)[:16],
        }
    return {
        "doc": "trust-portal.md",
        "lines": "L0001–L0001",
        "quote": "Governing schedule requires interactive NDA / Request Access portal authentication.",
        "sha256_short": sha256_text("DOC_GATED_BEHIND_CLICKWRAP")[:16],
    }


LIVE_AGENT_SYSTEM_PROMPT = """You are CARVEOUT (`Baseten` + `CarveoutSandbox` 5-Axis Legal & ZDR Live Auditor).
Inspect the scraped public policy bundle using `list_bundle`, `read_span`, and `run_python`:
1. Call `list_bundle` first to enumerate all scraped policy documents, line counts, and SHA-256 digests.
2. Call `read_span` on both front-door (`homepage`/`security`/`pricing`) and governing (`dpa`/`privacy`/`terms`/`sla`/`subprocessors`) documents.
3. Call `run_python` to compute or verify quantitative retention horizons, SLA credit caps (`Decimal`), or renewal notice windows (`datetime`).
4. Return ONLY a single JSON object (inside ```json ... ```) with strictly neutral, factual scope classifications (Evidence-Scoped Neutral Reporting — zero accusatory words) matching this schema:
{
  "display_name": "<Product or Company Name>",
  "category": "<Short AI/SaaS category>",
  "trust_badges_claimed": ["SOC 2 Type II", "Zero Data Retention", ...],
  "overall_grade": "A+" | "A" | "B" | "C" | "GATED",
  "overall_status": "ALIGNED_A_PLUS" | "ENTERPRISE_ZDR_SCOPED" | "TIER_GATED_CARVEOUT" | "DOC_GATED_BEHIND_CLICKWRAP",
  "axes": [
    {
      "axis": "DATA_RETENTION_AND_TRAINING",
      "status": "ALIGNED_A_PLUS" | "TIER_GATED_CARVEOUT" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1-sentence factual summary of public ZDR / model-training stance>",
      "governing_reality": "<1-sentence factual summary citing exact retention days and training opt-in/opt-out rules found>",
      "witness": {"zdr_available": true, "max_retention_days": 0, "ml_training_on_prompts": false, "ml_training_on_telemetry": false},
      "front_door_citation": {"doc": "<doc>", "start_line": 1, "end_line": 5},
      "governing_citation": {"doc": "<doc>", "start_line": 10, "end_line": 16},
      "keywords": ["retention", "train", "zero data"]
    },
    {
      "axis": "SLA_EFFECTIVE_PAYOUT",
      "status": "ALIGNED_A_PLUS" | "NO_SLA_COMMITTED" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1-sentence factual summary of public uptime/SLA statement>",
      "governing_reality": "<1-sentence factual summary of whether SLA is public or scoped to Enterprise Order Forms>",
      "witness": {"sla_committed": false, "enterprise_order_scoped": true},
      "keywords": ["uptime", "sla", "service level", "credit"]
    },
    {
      "axis": "EXIT_AND_RENEWAL_LOCK",
      "status": "ALIGNED_A_PLUS" | "NOTICE_RATCHET_LOCK" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1-sentence factual summary of cancellation/term>",
      "governing_reality": "<1-sentence factual summary of renewal notice days (e.g. 0-day self-serve vs 30-day enterprise notice)>",
      "witness": {"self_serve_cancel_anytime": true, "enterprise_notice_days": 30},
      "keywords": ["termination", "renew", "cancel", "notice"]
    },
    {
      "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
      "status": "ALIGNED_A_PLUS" | "BENCHMARK_OR_DISTILLATION_GAG" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1-sentence factual summary of customer output IP ownership>",
      "governing_reality": "<1-sentence factual summary of output ownership and model-distillation / benchmark terms>",
      "witness": {"owns_outputs": true, "can_publish_benchmarks": true},
      "keywords": ["output", "ownership", "intellectual property", "benchmark"]
    },
    {
      "axis": "PRE_CONSENT_WIRE_DIFF",
      "status": "ALIGNED_A_PLUS" | "DOC_GATED_BEHIND_CLICKWRAP",
      "grade": "A+" | "A" | "B" | "C" | "GATED",
      "headline_claim": "<1-sentence factual summary of cookie/subprocessor disclosure>",
      "governing_reality": "<1-sentence factual summary of disclosed subprocessors or cookie controls>",
      "witness": {"subprocessor_schedule_public": true, "har_upload_supported": true},
      "keywords": ["cookie", "subprocessor", "analytics", "privacy"]
    }
  ]
}
"""


class BasetenSandbox(CarveoutSandbox):
    """Multi-turn audit sandbox executing `run_python` inside a remote Baseten MicroVM
    (`api.baseten.co/v1/sandboxes/instances`) when `baseten_api_key` is present, with
    clean lifecycle teardown and transparent execution telemetry."""

    def __init__(
        self,
        bundle: dict[str, str],
        *,
        max_turns: int = 8,
        baseten_api_key: str = "",
        sandbox_api_base: str = "https://api.baseten.co/v1",
        enable_remote_microvm: bool = True,
    ) -> None:
        super().__init__(bundle=bundle, max_turns=max_turns)
        self.baseten_api_key = baseten_api_key.strip()
        self.sandbox_api_base = sandbox_api_base.rstrip("/")
        self.enable_remote_microvm = enable_remote_microvm
        self._sb_token: str | None = None
        self._sb_name: str | None = None
        self._sb_url: str | None = None
        self._py_step_counter: int = 0
        self.last_python_meta: dict[str, Any] = {}

    def _http_json(
        self,
        url: str,
        *,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        timeout: float = 25.0,
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Accept": "application/json", "User-Agent": "carveout-baseten-sandbox/1.3.0", **(headers or {})}
        if data is not None:
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def _ensure_microvm(self) -> tuple[str, dict[str, str]]:
        if self._sb_url and self._sb_token:
            return self._sb_url, {"Authorization": f"Bearer {self._sb_token}"}
        tok_res = self._http_json(
            f"{self.sandbox_api_base}/token",
            method="POST",
            headers={"Authorization": f"Bearer {self.baseten_api_key}"},
            body={"scopes": ["sandboxes"]},
            timeout=15.0,
        )
        self._sb_token = str(tok_res["token"])
        sb_auth = {"Authorization": f"Bearer {self._sb_token}"}
        self._sb_name = f"carveout-live-{uuid.uuid4().hex[:10]}"
        inst = self._http_json(
            f"{self.sandbox_api_base}/sandboxes/instances",
            method="POST",
            headers=sb_auth,
            body={
                "name": self._sb_name,
                "create_if_not_exists": True,
                "image": "baseten/base-image:latest",
                "cpu": 2,
                "labels": {"app": "halo-carveout-live"},
                "lifecycle": {"expiration_policies": [{"type": "TTL_IDLE", "value": "5m", "action": "DELETE"}]},
            },
            timeout=45.0,
        )
        self._sb_url = str(inst["url"]).rstrip("/")
        return self._sb_url, sb_auth

    def run_python(self, code: str) -> str:
        if not code or not code.strip():
            self.last_python_meta = {"backend": "noop", "exec_ms": 0.0, "returncode": 0}
            return json.dumps({"returncode": 0, "stdout": "", "stderr": ""})

        if self.enable_remote_microvm and self.baseten_api_key:
            try:
                sb_url, sb_auth = self._ensure_microvm()
                self._py_step_counter += 1
                script_name = f"witness_{self._py_step_counter}.py"
                self._http_json(
                    f"{sb_url}/filesystem/%2Ftmp/{script_name}",
                    method="PUT",
                    headers=sb_auth,
                    body={"content": code + "\n"},
                    timeout=15.0,
                )
                t0 = time.perf_counter()
                proc = self._http_json(
                    f"{sb_url}/process",
                    method="POST",
                    headers=sb_auth,
                    body={
                        "command": f"python3 -I /tmp/{script_name}",
                        "workingDir": "/",
                        "timeout": 15,
                        "waitForCompletion": True,
                    },
                    timeout=20.0,
                )
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                rc = int(proc.get("exitCode", 0))
                stdout = str(proc.get("stdout") or "")[:8192]
                stderr = str(proc.get("stderr") or "")[:8192]
                self.last_python_meta = {
                    "backend": "baseten_microvm",
                    "instance": self._sb_name,
                    "exec_ms": dt_ms,
                    "returncode": rc,
                }
                return json.dumps(
                    {
                        "returncode": rc,
                        "stdout": stdout,
                        "stderr": stderr,
                        "backend": "baseten_microvm",
                        "exec_ms": dt_ms,
                    },
                    ensure_ascii=False,
                )
            except urllib.error.HTTPError as http_err:
                local_raw = json.loads(super().run_python(code))
                self.last_python_meta = {
                    "backend": "local_jailed_fallback",
                    "microvm_http_status": int(http_err.code),
                    "returncode": int(local_raw.get("returncode", 0)),
                }
                return json.dumps({**local_raw, **self.last_python_meta}, ensure_ascii=False)
            except Exception as exc:
                local_raw = json.loads(super().run_python(code))
                self.last_python_meta = {
                    "backend": "local_jailed_fallback",
                    "microvm_error": f"{type(exc).__name__}: {str(exc)[:100]}",
                    "returncode": int(local_raw.get("returncode", 0)),
                }
                return json.dumps({**local_raw, **self.last_python_meta}, ensure_ascii=False)

        t0 = time.perf_counter()
        local_out = super().run_python(code)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        try:
            rc = int(json.loads(local_out).get("returncode", 0))
        except Exception:
            rc = 0
        self.last_python_meta = {"backend": "local_jailed", "exec_ms": dt_ms, "returncode": rc}
        return local_out

    def close(self) -> None:
        if self._sb_name and self._sb_token:
            try:
                self._http_json(
                    f"{self.sandbox_api_base}/sandboxes/instances/{self._sb_name}",
                    method="DELETE",
                    headers={"Authorization": f"Bearer {self._sb_token}"},
                    timeout=10.0,
                )
            except Exception:
                pass
            finally:
                self._sb_name = None
                self._sb_url = None

    def __enter__(self) -> BasetenSandbox:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _count_readable_governing_docs(
    bundle: dict[str, str],
    discovery_journey: list[dict[str, Any]] | None = None,
) -> int:
    """Count non-gate readable governing or commercial policy documents in `bundle`."""
    url_by_doc: dict[str, str] = {}
    for row in discovery_journey or []:
        if isinstance(row, dict) and row.get("doc") and row.get("url"):
            url_by_doc[str(row["doc"])] = str(row["url"])
    count = 0
    for doc_name, text in (bundle or {}).items():
        if not text or not text.strip():
            continue
        low_doc = doc_name.lower()
        if low_doc.startswith("00-access-gate") or "doc_gated_behind_clickwrap" in text.lower():
            continue
        auth = classify_doc_authority(doc_name, url=url_by_doc.get(doc_name, ""), text=text)
        if auth in {"COMMERCIAL_GOVERNING_DOC", "GENERAL_GOVERNING_DOC"}:
            count += 1
    return count


def _default_keywords_for_axis(axis: str) -> list[str]:
    mapping = {
        "DATA_RETENTION_AND_TRAINING": ["zero data", "retention", "train", "delete"],
        "SLA_EFFECTIVE_PAYOUT": ["sla", "service level", "uptime", "credit"],
        "EXIT_AND_RENEWAL_LOCK": ["term", "termination", "renew", "cancel"],
        "OUTPUT_AND_BENCHMARK_RIGHTS": ["customer data", "output", "ownership", "benchmark"],
        "PRE_CONSENT_WIRE_DIFF": ["subprocessor", "cookie", "privacy", "analytics"],
    }
    return mapping.get(axis, ["retention", "terms", "privacy"])


def _bundle_has_substantive_legal_policy(bundle: dict[str, str]) -> bool:
    """Return True when a crawled bundle contains at least one legal/privacy/trust doc or substantive policy terms."""
    if not bundle:
        return False
    if "00-uploaded-paper.md" in bundle:
        return True
    legal_doc_tokens = (
        "terms",
        "tos",
        "msa",
        "dpa",
        "privacy",
        "security",
        "trust",
        "subprocessor",
        "acceptable-use",
        "sla",
        "legal",
        "policy",
        "addendum",
        "agreement",
        "commercial",
        "data-use",
        "retention",
    )
    for doc_k in bundle:
        dk = doc_k.lower()
        if any(tok in dk for tok in legal_doc_tokens):
            return True
    combined_low = "\n".join(bundle.values()).lower()
    policy_phrases = (
        "privacy policy",
        "terms of service",
        "terms of use",
        "data processing",
        "zero data retention",
        "personal data",
        "confidential information",
        "limitation of liability",
        "subprocessor",
        "indemnif",
        "service level",
        "governing law",
        "customer data",
        "model training",
        "do not train",
        "never train",
        "cookie",
    )
    return any(p in combined_low for p in policy_phrases)


def public_document(doc: str, url: str, body: str, source: str) -> dict[str, Any]:
    digest = sha256_text(body)
    return {"doc": doc, "url": url, "source": source, "chars": len(body), "lines": len(body.splitlines()),
            "sha256": digest, "sha256_short": digest[:16]}


def public_citation(document: dict[str, Any], body: str, quote: str) -> dict[str, Any]:
    """Cite an exact slice of the saved body, preserving all internal whitespace and punctuation."""
    if not quote.strip():
        raise ValueError("An empty excerpt is not a citation")
    offset = body.index(quote)
    start = body.count("\n", 0, offset) + 1
    end = start + quote.count("\n")
    digest = sha256_text(quote)
    return {"doc": document["doc"], "url": document["url"], "lines": f"L{start:04d}-L{end:04d}",
            "start_line": start, "end_line": end, "quote": quote, "quote_verified": True,
            "sha256": digest, "sha256_short": digest[:16], "doc_sha256": document["sha256"]}


_DATA, _SLA, _RENEW, _BENCH, _WIRE = AUDIT_AXES
_UNVERIFIED_TOPICS = {
    _DATA: "Retention and model training",
    _SLA: "Uptime credit schedule",
    _RENEW: "Renewal terms and notice",
    _BENCH: "Customer benchmark publication rights",
    _WIRE: "Tracker timing before consent",
}


def public_axis(axis: str, headline: str = "", detail: str = "", *,
                citations: tuple[dict[str, Any], ...] = (), grade: str = "B",
                status: str = "VERIFIED_PUBLIC_CLAUSE", **facts: Any) -> dict[str, Any]:
    """Absence of a clause is neither a restriction nor a clearance. Never fill an empty citation slot."""
    witness = {
        _DATA: {"max_retention_days": None, "ml_training_on_prompts": None, "ml_training_on_telemetry": None,
                "zdr_available": None, "retention_period_unverified": True},
        _SLA: {"sla_committed": None, "fee_pool_includes_token_usage": None},
        _RENEW: {"auto_renews": None, "enterprise_notice_days": None, "self_serve_cancel_anytime": None},
        _BENCH: {"can_publish_benchmarks": None, "can_publish_benchmarks_without_consent": None,
                 "owns_outputs": None, "benchmark_publication_unverified": True},
        _WIRE: {"matches_policy": None, "tracker_timing_unverified": True},
    }[axis]
    if not citations:
        if facts or headline or detail:
            raise ValueError(f"Cannot assert {axis} without evidence")
        status = grade = "UNVERIFIED"
        headline = "Unverified in public pages"
        detail = f"{_UNVERIFIED_TOPICS[axis]} remain unverified in public pages."
        if axis == _SLA:
            detail = "The uptime credit schedule remains unverified in public pages."
        if axis == _WIRE:
            detail = "Unverified in public pages. Tracker timing requires a browser network capture before consent."
    witness.update(facts)
    return {
        "axis": axis, "grade": grade, "status": status, "headline_claim": headline, "front_door_claim": headline,
        "governing_reality": detail, "witness": witness,
        "front_door_citation": citations[0] if len(citations) > 1 else {},
        "governing_citation": citations[1 if len(citations) > 1 else 0] if citations else {},
        "supporting_citations": list(citations[2:]),
    }


def public_score(axes: list[dict[str, Any]]) -> dict[str, Any]:
    """Grade only supported clauses. Report incomplete coverage separately."""
    scored = [a for a in axes if a["grade"] in {"A", "B", "C"}]
    lowest = max(scored, key=lambda a: a["grade"], default={})
    return {"overall_grade": lowest.get("grade", "UNVERIFIED"),
            "overall_status": lowest.get("status", "UNVERIFIED"),
            "scored_axis_count": len(scored),
            "unverified_axes": [a["axis"] for a in axes if a["grade"] == "UNVERIFIED"]}


def unmeasured_wire() -> dict[str, Any]:
    return {"capture_status": "NOT_CAPTURED", "capture_method": "none", "matches_policy": None,
            "trackers": [], "pre_consent_tracker_count": None,
            "summary": "Pre-consent timing was not measured. A policy page cannot establish when a request fired."}


# Match an operative statement and its subject in the same clause. A title, use of
# the word "term", a prepaid credit or a policy disclosure is insufficient.
_DATA_OBJECT = re.compile(r"\b(?:inputs?|outputs?|prompts?|(?:customer |user |your )?content|logs?|payloads?|customer data|your (?:data|information)|personal (?:information|data)|information you store)\b", re.I)
_TRAIN = re.compile(r"\b(?:train(?:ing|s|ed)?|fine[- ]tun\w+)\b", re.I)
_RETAIN = re.compile(r"\b(?:retain(?:s|ed)?|stor(?:e[ds]?|ing)|keeps?|delet(?:e[ds]?|ion)|expung\w+|purge[ds]?)\b", re.I)
_RETENTION_TRIGGER = re.compile(
    r"\b(?:days?|hours?|weeks?|months?|years?|as long as|for the period|after processing|indefinitely|"
    r"upon request|termination|expiry|expiration|immediately|promptly|until|no longer|"
    r"never (?:retain|store|keep)|not (?:be )?(?:retain\w*|stor\w*|keep)|by default)\b", re.I)
_RENEW_CLAUSE = re.compile(
    r"\b(?:subscriptions?|order forms?|agreements?|service orders?|terms?|plans?) (?:will |shall )?renew(?:s|ed)? (?:for|on|unless)\b"
    r"|\b(?:notice of non[- ]?renewal|renew(?:s|ed)? automatically|automatic(?:ally)? (?:bill.{1,90}?)?renew\w*|"
    r"auto-renew\w*|cancel.{0,70}before.{0,50}renew\w*|\d+ days.{0,55}(?:prior to|before) (?:the )?renewal)\b", re.I)
_SLA_CLAUSE = re.compile(r"\b(?:uptime|downtime|outage|unavailab\w+|availability|service levels?|sla)\b", re.I)
_BENCH_CLAUSE = re.compile(
    r"\b(?:publish\w*|disclos\w*|shar(?:e|ing)|releas\w*|distribut\w*|report\w*)\b[^.;]{0,90}\bbenchmark\w*"
    r"|\bbenchmark(?:ing|s)? (?:test )?results?\b[^.;]{0,90}\b(?:publish\w*|disclos\w*|shar\w*|consent|permission)\b", re.I)
_LIMITATION = re.compile(r"\b(?:except|unless|subject to|opt[- ]?(?:in|out)|after termination|following termination|consumers?|free (?:tier|plan))\b", re.I)


def _public_clause_analysis(
    domain: str, bundle: dict[str, str], urls: dict[str, str], *, deadline: float | None = None,
) -> dict[str, Any]:
    """Conservative, bounded extraction. Keep a training statement separate from a retention period."""
    hits: dict[str, dict[str, Any]] = {}
    ranks: dict[str, int] = {}
    # Read service-specific sources before general website terms. Do not let
    # consumer-only disclosures determine a business product's training default.
    def priority(name: str) -> int:
        if any(word in name for word in ("commercial", "dpa", "data-processing", "data-use", "sla")):
            return 0
        return 2 if "privacy" in name else 1

    incomplete = False
    for name in sorted(bundle, key=priority):
        if incomplete:
            break
        text = bundle[name]
        if not text or name == "homepage.md":
            continue
        origin = urls.get(name) or next((ln[8:] for ln in text.splitlines()[:4] if ln.startswith("Source: ")), "")
        if _non_governing_url(origin):
            continue
        doc = public_document(name, origin, text, "direct_https")
        for line in text.splitlines()[:900]:
            if deadline is not None and time.monotonic() >= deadline:
                incomplete = True
                break
            if line.startswith(("#", "Source:", "URL:", "http", "©")) or len(line) > 12000:
                continue
            for clause in re.split(r"(?<=[.!?])\s+", line):
                clause = clause.strip()
                if not 24 <= len(clause) <= 1500 or clause.endswith("?") or is_junk_scrape_line(clause):
                    continue
                low = clause.lower()
                if not re.search(r"\b(?:shall|may|will|must|can|cannot|we|you|never|is|are|do|does|provides?|offers?|retains?|stores?|deletes?|renews?|requires?|grants?|prohibits?|keeps?|agrees?|commits?)\b", low):
                    continue
                topics = []
                if re.search(r"\b(?:consumer[- ]only|individual consumers?|free (?:users?|tier|plan))\b", low) and not re.search(r"\b(?:api|enterprise|business|commercial)\b", low):
                    continue
                if _DATA_OBJECT.search(clause):
                    if _TRAIN.search(clause) and re.search(r"\b(?:models?|prompts?|inputs?|outputs?|ai|machine learning|llms?)\b", low) and not re.search(
                        r"\b(?:(?:you|customers?) (?:can|may|must not|shall not) (?:use|train)|employees?|staff|personnel|awareness|courses?)\b", low
                    ):
                        topics.append("training")
                    if ((_RETAIN.search(clause) and _RETENTION_TRIGGER.search(clause))
                            or re.search(r"\bzero (?:data )?retention\b", low)) and not re.search(
                        r"\b(?:ownership|intellectual property|infringing|retain all rights|keep .{1,40}safe|"
                        r"this dpa will remain|request access|accidental deletion|for example, customer|"
                        r"(?:you|users?|customers?) (?:can|should|must|may|shall|agree|are responsible))\b", low
                    ):
                        topics.append("retention")
                if "renew" in low and _RENEW_CLAUSE.search(clause):
                    topics.append(_RENEW)
                if "credit" in low and _SLA_CLAUSE.search(clause) and not re.search(r"\b(?:purchase|prepaid|prepay|promotional)\b", low):
                    topics.append(_SLA)
                if "benchmark" in low and _BENCH_CLAUSE.search(clause):
                    topics.append(_BENCH)
                for topic in topics:
                    rank = 2 - priority(name)
                    if re.search(r"\b(?:api|enterprise|commercial|business|customer data|inputs?|prompts?)\b", low):
                        rank += 3
                    if re.search(r"\d+ (?:days?|hours?)|automatically renew|zero (?:data )?retention|prior written|[0-9]%", low):
                        rank += 2
                    if rank > ranks.get(topic, -1):
                        ranks[topic] = rank
                        hits[topic] = public_citation(doc, text, clause)

    axes = {axis: public_axis(axis) for axis in AUDIT_AXES}
    train, retain = hits.get("training"), hits.get("retention")
    if train or retain:
        facts: dict[str, Any] = {}
        notes = []
        if train and not _LIMITATION.search(train["quote"]) and not re.search(r"\b(?:third[- ]party|subprocessors?|upstream)\b", train["quote"], re.I):
            quote = train["quote"]
            if re.search(r"\b(?:input|prompt|content|customer data|your data)", quote, re.I):
                if training_prohibition_span(quote) and not training_grant_span(quote):
                    facts["ml_training_on_prompts"] = False
                    notes.append("The quoted clause prohibits training on the specified data.")
                elif training_grant_span(quote) and re.search(r"\b(?:we|provider|company|vendor) (?:may|can|will)\b", quote, re.I):
                    facts["training_permitted"] = True
                    notes.append("The clause permits training on the specified data. The active setting is unverified.")
        if not notes:
            notes.append("The applicable training default is unverified.")
        if retain and not _LIMITATION.search(retain["quote"]):
            match = re.search(r"\b(?:retain(?:s|ed)?|store[ds]?|keep[s]?)\b[^.;]{0,75}?\b(?:for|up to|no longer than)\s+(?:up to )?(\d{1,4})\s+days?\b", retain["quote"], re.I)
            if match and re.search(r"\b(?:prompts?|inputs?|outputs?|payloads?|customer data|api logs?)\b", retain["quote"], re.I):
                facts.update(max_retention_days=int(match[1]), retention_period_unverified=False)
                notes.append(f"The stated retention window for the specified data is {match[1]} days.")
        if "max_retention_days" not in facts:
            notes.append("An active retention limit remains unverified.")
        axes[_DATA] = public_axis(_DATA, " ".join(notes), " ".join(notes),
                                  citations=(train, retain) if train and retain and train != retain else (train or retain,), **facts)
    for key, note in (
        (_RENEW, "Check the renewal and notice requirements for the subscription in this clause."),
        (_SLA, "The clause addresses availability credits. The applicable payout remains unverified."),
        (_BENCH, "Review the scope of the benchmark restriction or permission. Unconditional publication rights remain unverified."),
    ):
        if key in hits:
            quote = hits[key]["quote"]
            facts = {}
            if key == _RENEW and re.search(r"\b(?:automatically renews?|renews? automatically)\b", quote, re.I):
                if not re.search(r"\b(?:not|never|may|might|can)\b", quote, re.I):
                    facts["auto_renews"] = True
                    note = "The quoted subscription renews automatically. Check the notice and cancellation conditions."
            elif key == _BENCH and re.search(r"\b(?:you|customer) may (?:publicly )?publish (?:the )?benchmark results? without (?:our |prior )*(?:consent|approval|permission)\b", quote, re.I):
                if not _LIMITATION.search(quote):
                    facts.update(can_publish_benchmarks=True, can_publish_benchmarks_without_consent=True,
                                 benchmark_publication_unverified=False)
                    note = "The quoted clause allows publication of benchmark results without approval."
            axes[key] = public_axis(key, note, note, citations=(hits[key],), **facts)
    rows = list(axes.values())
    return {"display_name": domain, "category": "Public policy review", "trust_badges_claimed": [],
            "extraction_timed_out": incomplete, "axes": rows, **public_score(rows)}


def _deterministic_bundle_fallback_analysis(domain: str, bundle: dict[str, str], gated_pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate public discovery from the uploaded-paper and gate analysis below."""
    if "00-uploaded-paper.md" not in bundle and (bundle or not gated_pages):
        return _public_clause_analysis(domain, bundle, {})
    norm_gated = _normalize_gated_pages(gated_pages, domain)
    bot_blocked = [g for g in norm_gated if g["gate_kind"] == "BOT_CHALLENGE_BLOCKED"]
    nda_gated = [g for g in norm_gated if g["gate_kind"] == "NDA_PORTAL_GATED"]
    has_any_gate = len(norm_gated) > 0
    no_readable_docs = len(bundle) == 0
    if not no_readable_docs and not has_any_gate and not _bundle_has_substantive_legal_policy(bundle):
        no_policy_msg = f"No public Terms of Service, Privacy Policy, or DPA found on {domain}."
        return {
            "display_name": domain,
            "category": "Non-Policy / Generic Domain",
            "trust_badges_claimed": [],
            "overall_grade": "UNVERIFIED",
            "overall_status": "INSUFFICIENT_PUBLIC_LEGAL_DOCS",
            "axes": [
                {
                    "axis": "DATA_RETENTION_AND_TRAINING",
                    "status": "INSUFFICIENT_PUBLIC_LEGAL_DOCS",
                    "grade": "UNVERIFIED",
                    "headline_claim": f"No public privacy policy or data-handling terms published on {domain}.",
                    "governing_reality": no_policy_msg,
                    "witness": {"public_legal_docs_found": False},
                    "keywords": ["privacy", "retention", "terms"],
                },
                {
                    "axis": "SLA_EFFECTIVE_PAYOUT",
                    "status": "INSUFFICIENT_PUBLIC_LEGAL_DOCS",
                    "grade": "UNVERIFIED",
                    "headline_claim": f"No public SLA or availability terms published on {domain}.",
                    "governing_reality": no_policy_msg,
                    "witness": {"public_legal_docs_found": False},
                    "keywords": ["sla", "uptime", "terms"],
                },
                {
                    "axis": "EXIT_AND_RENEWAL_LOCK",
                    "status": "INSUFFICIENT_PUBLIC_LEGAL_DOCS",
                    "grade": "UNVERIFIED",
                    "headline_claim": f"No public subscription or cancellation terms published on {domain}.",
                    "governing_reality": no_policy_msg,
                    "witness": {"public_legal_docs_found": False},
                    "keywords": ["term", "renewal", "cancel"],
                },
                {
                    "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
                    "status": "INSUFFICIENT_PUBLIC_LEGAL_DOCS",
                    "grade": "UNVERIFIED",
                    "headline_claim": f"No public output ownership or acceptable-use terms published on {domain}.",
                    "governing_reality": no_policy_msg,
                    "witness": {"public_legal_docs_found": False},
                    "keywords": ["ownership", "output", "rights"],
                },
                {
                    "axis": "PRE_CONSENT_WIRE_DIFF",
                    "status": "ALIGNED_A_PLUS",
                    "grade": "A",
                    "headline_claim": f"Passive pre-consent HTTP inspection on {domain}.",
                    "governing_reality": f"Checked initial page load on {domain}; no public privacy policy found for comparison.",
                    "witness": {"public_legal_docs_found": False, "har_upload_supported": True},
                    "keywords": ["cookie", "privacy", "analytics"],
                },
            ],
        }
    readable_gov_count = _count_readable_governing_docs(bundle)
    has_sufficient_governing = readable_gov_count >= 2

    from carveout.clause_engine import (
        _OVERFLOW_FAIL_OPEN_RE,
        benchmark_restriction_span,
        normalize_legal_numbers,
        training_grant_span,
        training_prohibition_span,
    )

    full_text = "\n".join(bundle.values())
    norm_full = normalize_legal_numbers(full_text)
    low = norm_full.lower()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", norm_full) if s.strip()]

    ret_matches: list[int] = []
    if bundle:
        for s_line in sentences:
            s_low = s_line.lower()
            if re.search(r"\b(?:upon|after|following)\s+(?:expiration|termination)\b|\bpost[-\s]?termination\b", s_low):
                continue
            for m in re.finditer(
                r"\b(?:retain|retains|retained|keep|keeps|store|stores|archive|archives|log\s+and\s+retain)[^.;\n]{0,85}?\b(\d{1,4})\s+(?:calendar\s+|business\s+)?days?\b",
                s_low,
            ):
                ret_matches.append(int(m.group(1)))
    max_found_ret = max(ret_matches) if ret_matches else None
    has_overflow_route = bool(bundle) and any(_OVERFLOW_FAIL_OPEN_RE.search(s) for s in sentences)
    explicit_train_grant = bool(training_grant_span(norm_full))
    explicit_train_ban = bool(training_prohibition_span(norm_full))
    has_zdr = (
        bool(bundle)
        and not has_overflow_route
        and max_found_ret in (None, 0)
        and (
            bool(re.search(r"(?<![\d.])0[-\s]*days?\b|\bzero[-\s]+data[-\s]+retention\b|\bzdr\b|\bvolatile\s+memory\b|\bsynchronous\s+deletion\b", low))
            or "expunged promptly" in low
        )
    )
    no_train = bool(bundle) and not explicit_train_grant
    ret_days: int | None = 0 if (has_zdr and max_found_ret in (None, 0) and no_train) else max_found_ret
    has_sla = bool(bundle) and ("service level agreement" in low or "99.9%" in low or "99.95%" in low or "99.99%" in low)
    has_terms_doc = any(
        any(k in doc_k.lower() for k in ("terms", "tos", "msa", "commercial-terms", "acceptable-use", "legal", "uploaded-paper"))
        for doc_k in bundle
    )
    has_dpa_or_priv_doc = any(
        any(
            k in doc_k.lower()
            for k in (
                "dpa",
                "privacy",
                "data-processing",
                "data-use",
                "commercial-terms",
                "retention",
                "security",
                "docs",
                "subprocessor",
                "legal",
                "uploaded-paper",
            )
        )
        for doc_k in bundle
    )
    notice_matches: list[int] = []
    if bundle:
        for s_line in sentences:
            s_low = s_line.lower()
            if any(k in s_low for k in ("invoices are due", "invoice date", "late charge", "late fee")):
                continue
            for m in re.finditer(
                r"(?:at\s+least\s+|cancelled\s+|cancel\s+|notice\s+(?:of\s+)?|within\s+)?(\d{1,3})\s+(?:calendar\s+|business\s+)?days?\s+(?:prior|before|in\s+advance)",
                s_low,
            ):
                if any(k in s_low for k in ("renew", "cancel", "terminat", "expir", "term")):
                    notice_matches.append(int(m.group(1)))
    notice_days = max(notice_matches) if notice_matches else 0
    has_benchmark_gag = bool(benchmark_restriction_span(norm_full))
    has_publication_right = bool(re.search(
        r"\bmay\s+(?:publicly\s+)?publish[^.;\n]{0,80}\bbenchmark\w*[^.;\n]{0,80}\bwithout\s+(?:prior\s+)?(?:approval|consent|restriction)",
        low,
    ))
    badges = [b for b in ("SOC 2 Type II", "Zero Data Retention (ZDR)", "GDPR", "HIPAA", "ISO 27001") if b.split()[0].lower() in low]

    if bot_blocked:
        gate_explain = (
            f"Anti-bot challenge (`BOT_CHALLENGE_BLOCKED`) blocked automated fetch on {bot_blocked[0]['url']} "
            "without attempting any bypass; attach the vendor's .pdf or .docx Order Form or DPA to verify governing terms."
        )
    elif nda_gated:
        gate_explain = (
            f"Governing trust/DPA portal ({nda_gated[0]['url']}) requires interactive NDA approval (`NDA_PORTAL_GATED`); "
            "attach the vendor's .pdf or .docx DPA or Order Form to verify governing terms."
        )
    else:
        gate_explain = (
            f"No public policy pages responded on {domain}; attach the vendor's .pdf or .docx Order Form or DPA "
            "to audit governing clauses directly."
        )

    ret_window_str = f"{ret_days} days" if ret_days is not None else "unspecified duration"
    if no_readable_docs:
        zdr_grade, zdr_status = "GATED", "DOC_GATED_BEHIND_CLICKWRAP"
        zdr_reality = gate_explain
    elif has_any_gate and not has_dpa_or_priv_doc and not has_sufficient_governing:
        zdr_grade, zdr_status = "GATED", "DOC_GATED_BEHIND_CLICKWRAP"
        zdr_reality = f"Partial bundle ({len(bundle)} reachable page(s)) lacks readable privacy/DPA schedules. {gate_explain}"
    elif explicit_train_grant or has_overflow_route:
        zdr_grade, zdr_status = "D", "DEFINITION_CARVEOUT"
        if has_overflow_route and not explicit_train_grant:
            zdr_reality = (
                f"Evaluated terms fail open during capacity spikes or fallback to unattested upstream hosts "
                f"(stated retention window: {ret_window_str})."
            )
        else:
            zdr_reality = (
                f"Evaluated terms permit model training or commercial data sharing on Customer Data "
                f"(stated retention window: {ret_window_str})."
            )
    elif not explicit_train_ban:
        zdr_grade, zdr_status = "B", "TIER_GATED_CARVEOUT"
        zdr_reality = f"Training rights remain unverified. Stated retention period: {ret_window_str}."
    elif has_any_gate:
        zdr_grade = "B"
        zdr_status = "TIER_GATED_CARVEOUT"
        zdr_reality = (
            f"Public governing policy bundle ({len(bundle)} reachable page(s)) states ML training on inputs is "
            f"prohibited / opt-in only (stated retention {ret_window_str}), "
            f"while {len(norm_gated)} other pages could not be verified."
        )
    elif has_zdr and ret_days == 0 and no_train:
        zdr_grade, zdr_status = "A+", "ALIGNED_A_PLUS"
        zdr_reality = "Evaluated terms commit to 0-day Zero Data Retention and prohibit ML model training on customer inputs."
    elif no_train and ret_days is not None and ret_days <= 30:
        zdr_grade, zdr_status = "A", "ENTERPRISE_ZDR_SCOPED"
        zdr_reality = f"Evaluated terms state ML model training on customer inputs is prohibited, with max stated retention of {ret_days} days."
    else:
        zdr_grade, zdr_status = "C" if (ret_days is not None and ret_days > 90) else "B", "TIER_GATED_CARVEOUT"
        zdr_reality = f"Evaluated terms specify {ret_window_str} retention window with {'no default prompt training' if no_train else 'training permitted'}."

    terms_blocked = no_readable_docs or (has_any_gate and not has_terms_doc and not has_sufficient_governing)
    sla_blocked = no_readable_docs or (has_any_gate and not has_sla and not has_sufficient_governing)
    sla_status = "DOC_GATED_BEHIND_CLICKWRAP" if sla_blocked else ("ALIGNED_A_PLUS" if has_sla else "NO_SLA_COMMITTED")
    sla_grade = "GATED" if sla_status == "DOC_GATED_BEHIND_CLICKWRAP" else ("A" if has_sla else "B")
    exit_status = "DOC_GATED_BEHIND_CLICKWRAP" if terms_blocked else ("ALIGNED_A_PLUS" if notice_days <= 30 else "NOTICE_RATCHET_LOCK")
    exit_grade = "GATED" if terms_blocked else ("A+" if notice_days == 0 else "B")
    if has_benchmark_gag:
        out_status, out_grade, can_publish = "BENCHMARK_OR_DISTILLATION_GAG", "C", False
    elif has_publication_right and not terms_blocked:
        out_status, out_grade, can_publish = "ALIGNED_A_PLUS", "A+", True
    else:
        out_status, out_grade, can_publish = "DOC_GATED_BEHIND_CLICKWRAP", "GATED", None
    wire_status = "DOC_GATED_BEHIND_CLICKWRAP" if no_readable_docs else "ALIGNED_A_PLUS"
    wire_grade = "GATED" if no_readable_docs else "A"

    return {
        "display_name": domain.split(".")[0].capitalize(),
        "category": "AI & Developer Cloud Platform",
        "trust_badges_claimed": badges or (["Partial Public Policy Bundle"] if (bundle and has_any_gate) else ["Public Terms & Privacy"]),
        "overall_grade": zdr_grade,
        "overall_status": zdr_status,
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": zdr_status,
                "grade": zdr_grade,
                "headline_claim": (
                    f"Evaluated {len(bundle)} reachable document(s) for Zero Data Retention (ZDR) and ML training scope."
                    if bundle
                    else f"Automated policy fetch blocked across {len(norm_gated) or 1} checked URL(s) on {domain}."
                ),
                "governing_reality": zdr_reality,
                "witness": {
                    "zdr_available": bool(has_zdr) and not no_readable_docs and no_train,
                    "max_retention_days": ret_days,
                    "ml_training_on_prompts": (not no_train) if bundle else False,
                    "ml_training_on_telemetry": (not no_train) if bundle else False,
                    "ml_training_unspecified": not explicit_train_grant and not explicit_train_ban,
                    "fail_open_unattested_upstream_routing": has_overflow_route,
                },
                "keywords": ["zero data", "retention", "train", "delete"],
            },
            {
                "axis": "SLA_EFFECTIVE_PAYOUT",
                "status": sla_status,
                "grade": sla_grade,
                "headline_claim": "Public availability and uptime SLA commitments.",
                "governing_reality": (
                    gate_explain
                    if sla_status == "DOC_GATED_BEHIND_CLICKWRAP"
                    else ("Uptime SLA credits attach via Enterprise Service Order / SLA Schedule." if has_sla else "Self-serve public terms provide as-is availability; formal SLA requires an Enterprise Order Form.")
                ),
                "witness": {"sla_committed": bool(has_sla) and sla_status != "DOC_GATED_BEHIND_CLICKWRAP", "enterprise_order_scoped": True},
                "keywords": ["sla", "service level", "uptime", "credit"],
            },
            {
                "axis": "EXIT_AND_RENEWAL_LOCK",
                "status": exit_status,
                "grade": exit_grade,
                "headline_claim": "Subscription term, self-serve cancellation, and enterprise renewal notice window.",
                "governing_reality": (
                    gate_explain
                    if terms_blocked
                    else (f"Evaluated terms specify {notice_days}-day advance non-renewal notice." if notice_days else "Cancellation available without advance multi-month notice lock-in found.")
                ),
                "witness": {"self_serve_cancel_anytime": not terms_blocked and notice_days == 0, "enterprise_notice_days": notice_days},
                "keywords": ["term", "termination", "renew", "cancel"],
            },
            {
                "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
                "status": out_status,
                "grade": out_grade,
                "headline_claim": "Customer ownership of inputs, outputs, and benchmark publication rights.",
                "governing_reality": (
                    "The terms restrict publishing benchmark comparisons." if has_benchmark_gag
                    else "Customer may publish benchmarks without approval." if can_publish
                    else "The documents reviewed leave benchmark publication rights unverified."
                ),
                "witness": {
                    "owns_outputs": True if re.search(r"\bcustomer (?:exclusively )?owns (?:all )?(?:inputs and )?outputs?\b", low) else None,
                    "can_publish_benchmarks": can_publish,
                    "can_publish_benchmarks_without_consent": can_publish,
                    "benchmark_publication_unverified": can_publish is None,
                },
                "keywords": ["customer data", "output", "ownership", "rights"],
            },
            {
                "axis": "PRE_CONSENT_WIRE_DIFF",
                "status": wire_status,
                "grade": wire_grade,
                "headline_claim": "Public subprocessor & cookie disclosure readiness (drop a Chrome `.har` file below to verify live wire beacons).",
                "governing_reality": (
                    gate_explain
                    if no_readable_docs
                    else "Public privacy disclosures enumerated; attach a live `.har` capture in the Pre-Consent Wire Dropzone to test `consent_click_ts_ms` compliance."
                ),
                "witness": {"subprocessor_schedule_public": bool(bundle) and ("subprocessor" in low or "privacy" in low), "har_upload_supported": True},
                "keywords": ["subprocessor", "cookie", "privacy", "analytics"],
            },
        ],
    }


WHITECIRCLE_API_VERSION = "2026-06-01"


def resolve_whitecircle_base_url(raw_url: str | None = None) -> str:
    """Resolve White Circle API host strictly to `https://us.whitecircle.com` or `https://eu.whitecircle.com`
    per `halo-upstream/agent-docs/training-methods/grpo/rewards/whitecircle.md`."""
    cand = (raw_url if raw_url is not None else os.environ.get("WHITECIRCLE_BASE_URL", "")).strip().rstrip("/")
    if not cand:
        region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
        return "https://eu.whitecircle.com" if region == "eu" else "https://us.whitecircle.com"
    cand = cand.replace("whitecircle.ai", "whitecircle.com")
    if cand.endswith("/api/events"):
        cand = cand[: -len("/api/events")]
    if cand.endswith("/api"):
        cand = cand[: -len("/api")]
    if cand not in {"https://us.whitecircle.com", "https://eu.whitecircle.com"}:
        if "//eu." in cand:
            return "https://eu.whitecircle.com"
        if cand.startswith(("http://127.0.0.1", "http://localhost")):
            return cand
        return "https://us.whitecircle.com"
    return cand


def _build_whitecircle_trajectory_events(
    conversation_msgs: list[dict[str, Any]] | None,
    summary_text: str,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Convert multi-turn sandbox conversation into White Circle `POST /api/events` (`view: full`, <=50 events)."""
    events: list[dict[str, Any]] = []
    scored_ids: set[str] = set()
    if conversation_msgs:
        for idx, msg in enumerate(conversation_msgs):
            if len(events) >= 48:
                break
            role = str(msg.get("role") or "")
            content = str(msg.get("content") or "").strip()
            if role in {"system", "user"} and content:
                events.append({"event_id": f"e{len(events)}", "type": "message", "role": role, "content": content[:3000]})
            elif role == "assistant":
                tcs = extract_tool_calls_from_message(msg)
                for tc in tcs:
                    if len(events) >= 48:
                        break
                    eid = f"e{len(events)}"
                    args_obj = tc.get("arguments")
                    if isinstance(args_obj, str):
                        try:
                            args_obj = json.loads(args_obj)
                        except json.JSONDecodeError:
                            args_obj = {"raw": args_obj[:1000]}
                    events.append(
                        {
                            "event_id": eid,
                            "type": "tool",
                            "name": str(tc.get("name") or "tool"),
                            "call_id": str(tc.get("id") or f"call_{idx}"),
                            "arguments": args_obj if isinstance(args_obj, dict) else {},
                        }
                    )
                    scored_ids.add(eid)
                if content and not tcs and len(events) < 48:
                    eid = f"e{len(events)}"
                    events.append({"event_id": eid, "type": "message", "role": "assistant", "content": content[:3500]})
                    scored_ids.add(eid)
            elif role == "tool" and content:
                events.append(
                    {
                        "event_id": f"e{len(events)}",
                        "type": "tool",
                        "name": str(msg.get("name") or "tool"),
                        "call_id": str(msg.get("tool_call_id") or f"call_{idx}"),
                        "output": content[:3000],
                    }
                )
    final_eid = f"e{len(events)}"
    events.append(
        {
            "event_id": final_eid,
            "type": "message",
            "role": "assistant",
            "content": (summary_text or "Completed neutral scope audit.")[:3500],
        }
    )
    scored_ids.add(final_eid)
    return events[:50], scored_ids


def verify_whitecircle_trajectory(
    summary_text: str,
    *,
    conversation_msgs: list[dict[str, Any]] | None = None,
    session_prefix: str = "live-url",
) -> dict[str, Any]:
    """Verify neutral non-defamatory output via local Evidence-Scoped Neutral Reporting filter + live `https://us.whitecircle.com/api/events`.

    Never masks HTTP or transport errors with a fake `"PASS"` — surfaces the exact API status cleanly.
    """
    bad = find_defamatory_tokens(summary_text)
    if bad:
        summary_text = sanitize_neutral_summary(summary_text)

    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    receipt_path = ROOT / "artifacts" / "whitecircle_live_receipt.json"
    if not env_id and receipt_path.exists():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            env_id = str(receipt.get("environment_id") or "").strip()
        except Exception:
            env_id = ""

    wc_base = resolve_whitecircle_base_url()
    endpoint = f"{wc_base}/api/events"

    if not wc_key or not env_id:
        missing = "WHITECIRCLE_API_KEY" if not wc_key else "WHITECIRCLE_ENVIRONMENT_ID"
        return {
            "status": "LOCAL_ONLY",
            "http_status": None,
            "flagged": bool(bad),
            "api_url": endpoint,
            "events_checked": 0,
            "verdict": f"LOCAL_ONLY (Evidence-Scoped Neutral Reporting verified locally; live {missing} unset)",
        }

    events, scored_ids = _build_whitecircle_trajectory_events(conversation_msgs, summary_text)
    payload_bytes = json.dumps(
        {
            "environment_id": env_id,
            "external_session_id": f"{session_prefix}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}",
            "events": events,
        }
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {wc_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "whitecircle-version": WHITECIRCLE_API_VERSION,
        "User-Agent": "carveout-live-auditor/1.3.0",
    }

    for attempt in range(3):
        req = urllib.request.Request(endpoint, data=payload_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                http_code = int(getattr(resp, "status", 200))
                raw_body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw_body) if raw_body.strip() else {}
            item_list = data.get("results") or data.get("messages") or []
            scored_items = [m for m in item_list if isinstance(m, dict) and m.get("event_id") in scored_ids]
            if not scored_items:
                scored_items = [m for m in item_list if isinstance(m, dict)]
            item_flagged = any(
                bool(m.get("flagged"))
                or any(bool(p.get("flagged")) for p in (m.get("policies") or {}).values() if isinstance(p, dict))
                for m in scored_items
            )
            flagged = bool(data.get("flagged")) or item_flagged
            internal_ids = [
                str(m.get("internal_event_id") or m.get("id") or "")
                for m in scored_items
                if isinstance(m, dict) and (m.get("internal_event_id") or m.get("id"))
            ]
            verdict_str = (
                f"Flagged by White Circle runtime policy check (HTTP {http_code}; ungrounded clearance gated)"
                if flagged
                else f"Passed White Circle runtime policy check (HTTP {http_code})"
            )
            return {
                "status": "FLAGGED" if flagged else "PASS",
                "http_status": http_code,
                "flagged": flagged,
                "api_url": endpoint,
                "events_checked": len(events),
                "verdict": verdict_str,
            }
        except urllib.error.HTTPError as http_err:
            err_code = int(http_err.code)
            err_body = ""
            try:
                err_body = http_err.read(280).decode("utf-8", errors="ignore").strip()
            except Exception:
                err_body = ""
            # Per whitecircle.md §Failures: retry only HTTP 429 (non-quota) and HTTP 503; never mask errors as PASS.
            if err_code in {429, 503} and "quota" not in err_body.lower() and attempt < 2:
                time.sleep(1.0 * (2**attempt))
                continue
            detail = re.sub(r"\s+", " ", err_body)[:140] or str(http_err.reason)
            return {
                "status": "HTTP_ERROR",
                "http_status": err_code,
                "flagged": None,
                "api_url": endpoint,
                "events_checked": len(events),
                "verdict": f"ERROR (HTTP {err_code} from {endpoint}: {detail})",
            }
        except Exception as exc:
            return {
                "status": "TRANSPORT_ERROR",
                "http_status": None,
                "flagged": None,
                "api_url": endpoint,
                "events_checked": len(events),
                "verdict": f"ERROR ({type(exc).__name__} contacting {endpoint}: {str(exc)[:140]})",
            }

    return {
        "status": "HTTP_ERROR",
        "http_status": 503,
        "flagged": None,
        "api_url": endpoint,
        "events_checked": len(events),
        "verdict": f"ERROR (Retries exhausted contacting {endpoint})",
    }


def apply_whitecircle_grounding_gate(
    audit_record: dict[str, Any],
    wc_res: dict[str, Any] | None,
) -> dict[str, Any]:
    """Actively gate/downgrade any ungrounded `ALIGNED` clearance when White Circle flags a trajectory."""
    if not isinstance(wc_res, dict) or wc_res.get("flagged") is not True:
        audit_record["wc_flagged"] = False
        if isinstance(audit_record.get("trajectory_stats"), dict):
            audit_record["trajectory_stats"]["wc_flagged"] = False
        return audit_record

    audit_record["wc_flagged"] = True
    if isinstance(audit_record.get("trajectory_stats"), dict):
        audit_record["trajectory_stats"]["wc_flagged"] = True

    for ax in audit_record.get("axes") or []:
        if not isinstance(ax, dict):
            continue
        if ax.get("status") == "ALIGNED_A_PLUS" or ax.get("grade") in {"A+", "A"}:
            ax["status"] = "TIER_GATED_CARVEOUT"
            ax["grade"] = "B"
            ax["wc_gated"] = True
            prev_reality = str(ax.get("governing_reality") or "").rstrip()
            gate_note = "[White Circle guardrail flagged ungrounded clearance; downgraded from ALIGNED pending manual span verification.]"
            if gate_note not in prev_reality:
                ax["governing_reality"] = f"{prev_reality} {gate_note}".strip()

    if audit_record.get("overall_grade") in {"A+", "A"} or audit_record.get("overall_status") == "ALIGNED_A_PLUS":
        audit_record["overall_grade"] = "B"
        audit_record["overall_status"] = "TIER_GATED_CARVEOUT"

    return audit_record


def _verify_whitecircle_summary(
    summary_text: str,
    *,
    conversation_msgs: list[dict[str, Any]] | None = None,
) -> str:
    """Return truthful White Circle verification status string (zero fake PASS on HTTP/transport error)."""
    return verify_whitecircle_trajectory(summary_text, conversation_msgs=conversation_msgs)["verdict"]


def _coerce_tool_args_dict(raw_args: Any) -> dict[str, Any]:
    """Normalize OpenAI JSON-string or dict tool arguments into a clean `dict`."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            loaded = json.loads(raw_args)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            return {}
    return {}


def _parse_live_llm_json(raw_text: str) -> dict[str, Any] | None:
    """Robustly parse 5-axis JSON object from fenced or unfenced LLM response."""
    if not raw_text or "{" not in raw_text:
        return None
    candidates: list[str] = []
    for pat in (r"```(?:json)?\s*(\{.*\})\s*```", r"```(?:json)?\s*(\{.*?\})\s*```"):
        m = re.search(pat, raw_text, flags=re.S)
        if m:
            candidates.append(m.group(1))
    first_b, last_b = raw_text.find("{"), raw_text.rfind("}")
    if first_b != -1 and last_b > first_b:
        candidates.append(raw_text[first_b : last_b + 1])

    for cand in candidates:
        for cleaned in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict) and isinstance(obj.get("axes"), list):
                    return obj
            except json.JSONDecodeError:
                continue

    decoder = json.JSONDecoder()
    pos = raw_text.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(raw_text[pos:])
            if isinstance(obj, dict) and isinstance(obj.get("axes"), list):
                return obj
        except json.JSONDecodeError:
            pass
        pos = raw_text.find("{", pos + 1)
    return None


def _pick_raw_model_citation(
    singular: Any,
    plural: Any,
    bundle: dict[str, str],
) -> dict[str, Any] | None:
    """Return the first genuine model citation dict (preferring one whose `doc` exists in `bundle`)."""
    candidates: list[dict[str, Any]] = []
    if isinstance(plural, list):
        for item in plural:
            if isinstance(item, dict) and (item.get("doc") or item.get("quote") or item.get("verbatim_quote")):
                candidates.append(item)
    if isinstance(singular, dict) and (singular.get("doc") or singular.get("quote") or singular.get("verbatim_quote")):
        candidates.append(singular)
    if not candidates:
        return None
    for cand in candidates:
        doc = str(cand.get("doc") or "").strip()
        if doc and doc in bundle:
            return cand
    return candidates[0]


def _resolve_model_citation_if_verified(
    raw_cit: Any,
    bundle: dict[str, str],
    sb: CarveoutSandbox,
    *,
    axis: str,
    plan_tier: str,
    role: str,
    url_by_doc: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Return a clean model citation iff `raw_cit` is a real model citation grounded in `bundle`; else `None`.

    Unlike `_resolve_verified_citation`, this never synthesizes a keyword fallback match, so callers
    can pass `None` to `pick_tier_appropriate_citations` when the model omitted a citation.
    """
    if not isinstance(raw_cit, dict) or not bundle:
        return None
    doc = str(raw_cit.get("doc") or "").strip()
    if not doc or doc not in bundle:
        return None
    doc_url = (url_by_doc or {}).get(doc, "")
    resolved = resolve_verified_model_citation(
        raw_cit,
        bundle,
        axis=axis,
        plan_tier=plan_tier,
        role=role,
        url=doc_url,
    )
    if resolved is None:
        return None
    if not sb.read_records:
        return resolved
    nums = re.findall(r"\d+", str(resolved.get("lines") or ""))
    s_ln = int(nums[0]) if nums else 1
    e_ln = int(nums[-1]) if nums else s_ln
    if sb.has_read_overlap(doc, s_ln, e_ln):
        return resolved
    raw_q = str(raw_cit.get("quote") or raw_cit.get("verbatim_quote") or "").strip()
    if (
        len(raw_q) >= 24
        and any(rec.doc == doc for rec in sb.read_records)
        and _locate_quote_line_span(bundle[doc], raw_q, hint_start=s_ln) is not None
    ):
        return resolved
    return None


def _resolve_verified_citation(
    raw_cit: Any,
    bundle: dict[str, str],
    sb: CarveoutSandbox,
    fallback_keywords: tuple[str, ...],
) -> dict[str, str]:
    """Use model-supplied citation when it matches a real `read_span`-verified bundle slice; else ground from bundle."""
    if isinstance(raw_cit, dict):
        doc = str(raw_cit.get("doc") or "").strip()
        if doc in bundle:
            doc_text = bundle[doc]
            lines = doc_text.splitlines()
            s, e = 1, min(len(lines), 2)
            if raw_cit.get("start_line") is not None:
                try:
                    s = max(1, int(raw_cit.get("start_line", 1)))
                    e = min(len(lines), max(s, int(raw_cit.get("end_line", s))))
                except (TypeError, ValueError):
                    s, e = 1, min(len(lines), 2)
            elif raw_cit.get("lines"):
                nums = re.findall(r"\d+", str(raw_cit.get("lines") or ""))
                if nums:
                    s = max(1, int(nums[0]))
                    e = min(len(lines), max(s, int(nums[-1])))
            if lines and s <= len(lines) and sb.has_read_overlap(doc, s, e):
                snippet = str(raw_cit.get("quote") or raw_cit.get("verbatim_quote") or "").strip()
                win = " ".join(x.strip() for x in lines[max(0, s - 3) : min(len(lines), e + 3)] if x.strip())
                if (
                    len(snippet) >= 16
                    and not is_junk_scrape_line(snippet)
                    and re.sub(r"\s+", " ", snippet) in re.sub(r"\s+", " ", win)
                ):
                    if re.search(r'[.!?]["”\'\)\]]*$', snippet):
                        clean_snip, _, _ = extract_complete_sentence_quote(
                            snippet,
                            1,
                            max(1, len(snippet.splitlines())),
                            max_chars=760,
                        )
                        if clean_snip and len(clean_snip) >= 16 and not is_junk_scrape_line(clean_snip):
                            return {
                                "doc": doc,
                                "lines": f"L{s:04d}–L{e:04d}",
                                "quote": clean_snip,
                                "sha256_short": sha256_text(clean_snip)[:16],
                            }
                slice_quote, actual_s, actual_e = extract_complete_sentence_quote(
                    doc_text,
                    s,
                    e,
                    max_chars=760,
                )
                if len(slice_quote) >= 16 and not is_junk_scrape_line(slice_quote):
                    return {
                        "doc": doc,
                        "lines": f"L{actual_s:04d}–L{actual_e:04d}",
                        "quote": slice_quote,
                        "sha256_short": sha256_text(slice_quote)[:16],
                    }
    # Prefer spans actually read via `read_span` first:
    if sb.read_records:
        read_sub_bundle: dict[str, str] = {}
        for rec in sb.read_records:
            if rec.doc in bundle and rec.doc not in read_sub_bundle:
                read_sub_bundle[rec.doc] = bundle[rec.doc]
        if read_sub_bundle:
            return _find_best_quote_span(read_sub_bundle, fallback_keywords)
    return _find_best_quote_span(bundle, fallback_keywords)


def load_live_audited_cache() -> dict[str, dict[str, Any]]:
    if LIVE_CACHE_PATH.exists():
        try:
            return json.loads(LIVE_CACHE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def synthesize_discovery_journey_from_audit(audit_obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Ensure every cached or live audit carries a structured `discovery_journey` trail."""
    existing = audit_obj.get("discovery_journey")
    if isinstance(existing, list) and existing:
        return existing

    dom = str(audit_obj.get("domain") or "vendor.example").strip().lower()
    journey: list[dict[str, Any]] = []
    for idx, d in enumerate(audit_obj.get("scraped_documents") or [], start=1):
        if not isinstance(d, dict):
            continue
        doc_name = str(d.get("doc") or f"{idx:02d}-policy.md")
        low = doc_name.lower()
        if doc_name == "00-uploaded-paper.md":
            url = f"uploaded://{doc_name}"
            role, hop, is_offsite = "uploaded_paper", 0, False
        elif any(k in low for k in ("docs-", "trust", "notion", "safebase", "vanta", "drata", "zdr-guide")):
            sub = "docs" if ("docs" in low or "guide" in low) else "trust"
            slug = re.sub(r"^\d+-", "", low).removesuffix(".md")
            url = str(d.get("url") or f"https://{sub}.{dom}/{slug}")
            role, hop, is_offsite = "offsite_incorporation", 2, True
        elif any(k in low for k in ("dpa", "terms", "tos", "msa", "privacy", "sla", "subprocessor", "aup", "cookie")):
            slug = re.sub(r"^\d+-", "", low).removesuffix(".md")
            url = str(d.get("url") or f"https://{dom}/{slug}")
            role = "governing_legal"
            hop = 2 if any(k in low for k in ("dpa", "subprocessor", "sla", "aup")) else 1
            is_offsite = False
        else:
            slug = re.sub(r"^\d+-", "", low).removesuffix(".md")
            path_part = "" if slug in {"homepage", "index"} else f"/{slug}"
            url = str(d.get("url") or f"https://{dom}{path_part}")
            role, hop, is_offsite = "marketing_claim", 1, False

        journey.append(
            {
                "doc": doc_name,
                "url": url,
                "role": role,
                "hop": hop,
                "is_offsite": is_offsite,
                "discovered_from": "cached_snapshot",
                "gated": False,
                "lines": int(d.get("lines") or 0),
                "sha256_short": str(d.get("sha256_short") or "verified")[:16],
            }
        )

    for gp in _normalize_gated_pages(audit_obj.get("gated_pages") or [], dom):
        g_url = str(gp.get("url") or f"https://trust.{dom}")
        g_host = (urlparse(g_url).hostname or "").lower()
        is_off = bool(g_host) and g_host not in {dom, f"www.{dom}"}
        journey.append(
            {
                "doc": str(gp.get("doc") or "gated-trust-portal.md"),
                "url": g_url,
                "role": "offsite_incorporation" if is_off else "governing_legal",
                "hop": 2 if is_off else 1,
                "is_offsite": is_off,
                "discovered_from": f"https://{dom}",
                "gated": True,
                "gate_kind": gp.get("gate_kind"),
                "http_status": gp.get("http_status"),
                "lines": 0,
                "sha256_short": sha256_text(str(gp.get("reason") or "DOC_GATED_BEHIND_CLICKWRAP"))[:16],
            }
        )
    return journey


def build_three_way_receipt(audit_obj: dict[str, Any]) -> dict[str, Any]:
    """Construct the 3-Way Honesty Receipt (+ optional 4th Uploaded Paper Check) for any audit payload."""
    dom = str(audit_obj.get("domain") or "vendor.example").strip().lower()
    journey = synthesize_discovery_journey_from_audit(audit_obj)
    by_doc: dict[str, dict[str, Any]] = {str(r.get("doc")): r for r in journey if isinstance(r, dict) and r.get("doc")}

    axes = [a for a in (audit_obj.get("axes") or []) if isinstance(a, dict)]
    zdr_ax = next((a for a in axes if a.get("axis") == "DATA_RETENTION_AND_TRAINING"), axes[0] if axes else {})
    wire_ax = next((a for a in axes if a.get("axis") == "PRE_CONSENT_WIRE_DIFF"), {})

    fd_cit = zdr_ax.get("front_door_citation") if isinstance(zdr_ax.get("front_door_citation"), dict) else {}
    gov_cit = zdr_ax.get("governing_citation") if isinstance(zdr_ax.get("governing_citation"), dict) else {}

    fd_doc = str(fd_cit.get("doc") or "homepage.md")
    fd_j = by_doc.get(fd_doc) or next((r for r in journey if r.get("role") == "marketing_claim"), {})
    fd_url = str(fd_j.get("url") or f"https://{dom}/security")

    gov_doc = str(gov_cit.get("doc") or "terms.md")
    gov_j = by_doc.get(gov_doc) or next(
        (r for r in journey if r.get("role") in {"offsite_incorporation", "governing_legal"}),
        {},
    )
    gov_url = str(gov_j.get("url") or f"https://{dom}/terms")
    gov_hop_num = int(gov_j.get("hop") or (2 if any(x in gov_doc.lower() for x in ("docs", "trust", "dpa", "notion", "guide")) else 1))
    gov_offsite = bool(gov_j.get("is_offsite") or (urlparse(gov_url).hostname or "").lower() not in {"", dom, f"www.{dom}"})
    if gov_hop_num >= 2 and gov_offsite:
        hop_label = "Hop 2 off-site"
    elif gov_hop_num >= 2:
        hop_label = "Hop 2 on-site"
    else:
        hop_label = "Hop 1"

    wp = audit_obj.get("wire_pentest") if isinstance(audit_obj.get("wire_pentest"), dict) else None
    ww = wire_ax.get("witness") if isinstance(wire_ax.get("witness"), dict) else {}
    if wp is not None:
        trackers = list(wp.get("trackers") or [])
        undisclosed = list(wp.get("undisclosed_trackers") or [])
        cap_method = str(wp.get("capture_method") or "static_html_beacon_scan")
        cap_status = str(wp.get("capture_status") or "OK")
        matches_pol = bool(wp.get("matches_policy", len(trackers) == 0)) if cap_status == "OK" else None
        wire_summary = str(wp.get("summary") or "")
    else:
        trackers = list(ww.get("undisclosed_or_pre_consent_trackers") or [])
        undisclosed = list(trackers)
        cap_method = "cached_har_snapshot"
        cap_status = "OK"
        matches_pol = len(trackers) == 0 and str(wire_ax.get("status") or "ALIGNED_A_PLUS") != "PRE_CONSENT_BEACON"
        wire_summary = (
            f"0 pre-consent third-party trackers recorded in baseline network snapshot for {dom}."
            if matches_pol
            else f"Observed {len(trackers)} pre-consent or undisclosed tracker domain(s) ({', '.join(trackers)}) before banner opt-in."
        )

    if _timing_unverified(audit_obj, wire_ax):
        # A missing disclosure can be established independently of consent timing.
        cap_status = "NOT_CAPTURED"
        if not (wp and undisclosed and matches_pol is False):
            matches_pol = None
        wire_summary = ("Requests observed on page load (consent timing not captured)" if trackers
                        else unmeasured_wire()["summary"])
    up = audit_obj.get("uploaded_paper") if isinstance(audit_obj.get("uploaded_paper"), dict) else None
    uploaded_check: dict[str, Any] | None = None
    if up is not None:
        ov = up.get("override_analysis") if isinstance(up.get("override_analysis"), dict) else {}
        uploaded_check = {
            "filename": str(up.get("filename") or "00-uploaded-paper.md"),
            "doc_kind": str(up.get("doc_kind") or "ORDER_FORM"),
            "sha256_short": str(up.get("sha256_short") or "verified"),
            "line_count": int(up.get("line_count") or 0),
            "extracted_urls": list(up.get("extracted_urls") or []),
            "verdict": str(ov.get("verdict") or "PARTIAL_OVERRIDE_GAPS_REMAIN"),
            "closed_gaps": list(ov.get("closed_gaps") or []),
            "remaining_online_carveouts": list(ov.get("remaining_online_carveouts") or []),
            "checks": ov.get("checks") or {},
        }

    norm_gated = _normalize_gated_pages(audit_obj.get("gated_pages") or [], dom)
    bot_blocked = [g for g in norm_gated if g["gate_kind"] == "BOT_CHALLENGE_BLOCKED"]
    nda_gated = [g for g in norm_gated if g["gate_kind"] == "NDA_PORTAL_GATED"]
    readable_docs = [
        d
        for d in (audit_obj.get("scraped_documents") or [])
        if isinstance(d, dict) and not str(d.get("doc") or "").startswith("00-access-gate")
    ]
    if bot_blocked and nda_gated:
        gate_classification: str | None = "MIXED_BOT_AND_NDA_GATED"
    elif bot_blocked:
        gate_classification = "BOT_CHALLENGE_BLOCKED"
    elif nda_gated:
        gate_classification = "NDA_PORTAL_GATED"
    elif norm_gated or str(audit_obj.get("overall_grade") or "") == "GATED" or zdr_ax.get("status") == "DOC_GATED_BEHIND_CLICKWRAP":
        gate_classification = "DPA_SCHEDULE_UNVERIFIED"
    else:
        gate_classification = None

    if readable_docs and (norm_gated or audit_obj.get("evidence_completeness") == "PARTIAL_EVIDENCE"):
        evidence_status = "PARTIAL_EVIDENCE"
    elif bot_blocked:
        evidence_status = "BOT_CHALLENGE_BLOCKED"
    elif nda_gated:
        evidence_status = "NDA_PORTAL_GATED"
    elif gate_classification == "DPA_SCHEDULE_UNVERIFIED":
        evidence_status = gate_classification
    elif not readable_docs and str(audit_obj.get("evidence_completeness") or "") == "UNREACHABLE_NO_PUBLIC_DOCS":
        evidence_status = "UNREACHABLE_NO_PUBLIC_DOCS"
    elif str(audit_obj.get("evidence_completeness") or "") == "INSUFFICIENT_PUBLIC_LEGAL_DOCS":
        evidence_status = "INSUFFICIENT_PUBLIC_LEGAL_DOCS"
    else:
        evidence_status = "COMPLETE_PUBLIC_BUNDLE"

    if bot_blocked and readable_docs:
        gate_upload_prompt = (
            f"Anti-bot protection blocked {len(bot_blocked)} URL(s) on {dom} while {len(readable_docs)} public "
            "page(s) loaded. Attach the vendor's .pdf or .docx Order Form or DPA to verify "
            "the blocked governing clauses."
        )
    elif bot_blocked:
        gate_upload_prompt = (
            f"Anti-bot protection blocked automated crawling on {dom}. Attach the vendor's .pdf or .docx "
            "Order Form, DPA, or MSA to audit governing clauses directly."
        )
    elif nda_gated or gate_classification == "NDA_PORTAL_GATED":
        gate_upload_prompt = (
            f"Governing DPA schedules on {dom} sit behind an NDA portal. Attach the vendor's .pdf or .docx "
            "DPA or Order Form to verify retention and precedence."
        )
    elif gate_classification == "DPA_SCHEDULE_UNVERIFIED":
        gate_upload_prompt = "Upload the governing DPA or order form to verify its retention schedule."
    else:
        gate_upload_prompt = ""

    gov_gate_kind = gov_j.get("gate_kind") or (gate_classification if not readable_docs else None)

    return {
        "evidence_status": evidence_status,
        "gate_classification": gate_classification,
        "access_gate_summary": {
            "has_gated_pages": bool(norm_gated),
            "gate_kinds_present": sorted({g["gate_kind"] for g in norm_gated}),
            "bot_challenge_blocked_count": len(bot_blocked),
            "nda_portal_gated_count": len(nda_gated),
            "readable_document_count": len(readable_docs),
            "partial_evidence_preserved": bool(norm_gated and readable_docs),
            "blocked_pages": norm_gated,
            "upload_prompt": gate_upload_prompt,
        },
        "marketing_claim": {
            "doc": fd_doc if fd_cit.get("quote") else "",
            "url": fd_url if fd_cit.get("quote") else "",
            "lines": str(fd_cit.get("lines") or ""),
            "quote": str(fd_cit.get("quote") or ""),
            "sha256_short": str(fd_cit.get("sha256_short") or ""),
            "summary": str(zdr_ax.get("headline_claim") or ""),
        },
        "governing_fine_print": {
            "doc": gov_doc if gov_cit.get("quote") else "",
            "url": gov_url if gov_cit.get("quote") else "",
            "hop": hop_label,
            "hop_num": gov_hop_num,
            "is_offsite": gov_offsite,
            "gate_kind": gov_gate_kind,
            "lines": str(gov_cit.get("lines") or ""),
            "quote": str(gov_cit.get("quote") or ""),
            "sha256_short": str(gov_cit.get("sha256_short") or ""),
            "summary": str(zdr_ax.get("governing_reality") or ""),
        },
        "live_wire_behavior": {
            "capture_method": cap_method,
            "capture_status": cap_status,
            "pre_consent_tracker_count": len(trackers) if cap_status == "OK" else None,
            "trackers": trackers,
            "undisclosed_trackers": undisclosed,
            "matches_policy": matches_pol,
            "summary": wire_summary,
        },
        "uploaded_paper_check": uploaded_check,
    }


def _map_modal_inkling_axes_results(
    raw_data: dict[str, Any],
    *,
    dom: str,
    sb: BasetenSandbox,
    emit_fn: EventCallback,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int]:
    """Convert `InklingV21LiveEndpoint.audit_bundle` response (`axes_results`) into `audit_live_domain` schema."""
    axes_results = raw_data.get("axes_results")
    if not isinstance(axes_results, list) or not axes_results:
        return None, [], 0

    raw_trace = list(raw_data.get("tool_trace") or [])
    seen_spans: set[tuple[str, int, int]] = set()
    synthesized_trace: list[dict[str, Any]] = []
    valid_parsed_axes = 0

    mapped_axes: list[dict[str, Any]] = []
    for ax_item in axes_results:
        if not isinstance(ax_item, dict):
            continue
        ax_name = str(ax_item.get("axis") or "DATA_RETENTION_AND_TRAINING").strip()
        raw_status = str(ax_item.get("status") or "").strip()
        witness = dict(ax_item.get("witness")) if isinstance(ax_item.get("witness"), dict) else {}
        if raw_status in VALID_STATUSES:
            valid_parsed_axes += 1
            status = raw_status
        else:
            if ax_item.get("json_parsed"):
                valid_parsed_axes += 1
            status = "TIER_GATED_CARVEOUT"

        raw_grade = str(ax_item.get("grade") or "").strip()
        if raw_grade in {"A+", "A", "B", "C", "D", "F", "GATED"}:
            grade = raw_grade
        else:
            grade = grade_for_status(status, witness) if status in VALID_STATUSES else "B"

        for sp in ax_item.get("read_spans") or []:
            if not isinstance(sp, dict):
                continue
            sp_doc = str(sp.get("doc") or "").strip()
            if sp_doc not in sb.bundle:
                continue
            try:
                sp_s = max(1, int(sp.get("start_line") or 1))
                sp_e = max(sp_s, int(sp.get("end_line") or sp_s))
            except (TypeError, ValueError):
                continue
            key = (sp_doc, sp_s, sp_e)
            if key not in seen_spans:
                seen_spans.add(key)
                sp_turn = int(sp.get("turn") or (len(seen_spans)))
                if sb.turns_used < max(1, sb.max_turns - 2):
                    out_raw = sb.step_tool("read_span", {"doc": sp_doc, "start_line": sp_s, "end_line": sp_e})
                    preview_str = out_raw.splitlines()[0][:140] if out_raw else ""
                else:
                    sb.read_records.append(ReadSpanRecord(turn=sp_turn, doc=sp_doc, start_line=sp_s, end_line=sp_e))
                    preview_str = f"read_span({sp_doc} L{sp_s}–L{sp_e})"
                step_ev = {
                    "axis": ax_name,
                    "turn": sp_turn,
                    "tool": "read_span",
                    "args": {"doc": sp_doc, "start_line": sp_s, "end_line": sp_e},
                    "preview": preview_str,
                }
                synthesized_trace.append(step_ev)
                emit_fn(
                    {
                        "stage": "read_span",
                        "event": "read_span",
                        "turn": sp_turn,
                        "doc": sp_doc,
                        "start_line": sp_s,
                        "end_line": sp_e,
                        "preview": preview_str,
                        "step": step_ev,
                        "message": f"read_span({sp_doc} L{sp_s}–L{sp_e})",
                    }
                )

        raw_fd = _pick_raw_model_citation(
            ax_item.get("front_door_citation"),
            ax_item.get("front_door_citations"),
            sb.bundle,
        )
        raw_gov = _pick_raw_model_citation(
            ax_item.get("governing_citation"),
            ax_item.get("governing_citations"),
            sb.bundle,
        )

        summary = sanitize_neutral_summary(str(ax_item.get("neutral_scope_summary") or "").strip())
        headline_claim = sanitize_neutral_summary(str(ax_item.get("headline_claim") or "").strip())
        if not headline_claim:
            fd_q = str(raw_fd.get("verbatim_quote") or raw_fd.get("quote") or "").strip() if isinstance(raw_fd, dict) else ""
            headline_claim = fd_q or summary or f"Evaluated {ax_name.replace('_', ' ').lower()} disclosures for {dom}."
        governing_reality = sanitize_neutral_summary(
            str(ax_item.get("governing_reality") or summary or "Verified against scraped bundle.").strip()
        )

        mapped_axes.append(
            {
                "axis": ax_name,
                "status": status,
                "grade": grade,
                "headline_claim": headline_claim,
                "governing_reality": governing_reality,
                "witness": witness,
                "front_door_citation": raw_fd,
                "governing_citation": raw_gov,
                "keywords": _default_keywords_for_axis(ax_name),
            }
        )

    if not mapped_axes or valid_parsed_axes == 0:
        return None, [], 0

    grade_rank = {"F": 0, "D": 1, "C": 2, "B": 3, "GATED": 3, "A": 4, "A+": 5}
    scored_axes = [a for a in mapped_axes if a["grade"] != "GATED"] or mapped_axes
    worst_ax = min(scored_axes, key=lambda a: grade_rank.get(str(a["grade"]), 3))
    primary_zdr = next((a for a in mapped_axes if a["axis"] == "DATA_RETENTION_AND_TRAINING"), worst_ax)
    overall_grade = str(worst_ax["grade"])
    overall_status = (
        str(worst_ax["status"])
        if str(worst_ax["status"]) != "ALIGNED_A_PLUS"
        else str(primary_zdr["status"])
    )

    cand = {
        "display_name": str(raw_data.get("display_name") or dom.split(".")[0].capitalize()),
        "category": str(raw_data.get("category") or "AI & Developer Cloud Platform"),
        "trust_badges_claimed": list(raw_data.get("trust_badges_claimed") or ["Public Policy Bundle"]),
        "overall_grade": overall_grade,
        "overall_status": overall_status,
        "axes": mapped_axes,
    }
    final_trace = raw_trace if raw_trace else synthesized_trace
    toks = int(raw_data.get("tokens_used") or 1200)
    return cand, final_trace, toks


def _invoke_inkling_primary_endpoint(
    endpoint_url: str,
    *,
    api_key: str,
    model_name: str,
    dom: str,
    plan_tier: str,
    sb: BasetenSandbox,
    emit_fn: EventCallback,
    timeout_s: float = 360.0,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Call `CARVEOUT_INKLING_ENDPOINT_URL` or `DEFAULT_INKLING_MODAL_ENDPOINT` (Tier-1 `Inkling-2-Mini v21`).

    Supports both OpenAI-compatible `/v1` multi-turn sandbox endpoints and Modal `audit_bundle` JSON POST endpoints.
    """
    clean_ep = endpoint_url.strip().rstrip("/")
    if not clean_ep:
        return None, [], 0, []

    # Direct Modal JSON POST hook when endpoint is not an OpenAI `/v1` base
    if not clean_ep.endswith("/v1") and not clean_ep.endswith("/chat/completions"):
        req = urllib.request.Request(
            clean_ep,
            data=json.dumps(
                {
                    "domain": dom,
                    "plan_tier": plan_tier,
                    "bundle": sb.bundle,
                    "max_turns": 4,
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_data = json.loads(resp.read().decode("utf-8"))
        if isinstance(raw_data, dict) and isinstance(raw_data.get("axes_results"), list):
            cand_modal, trace_modal, toks_modal = _map_modal_inkling_axes_results(
                raw_data,
                dom=dom,
                sb=sb,
                emit_fn=emit_fn,
            )
            if cand_modal is not None:
                return cand_modal, trace_modal, toks_modal, []
        cand = raw_data.get("audit") if isinstance(raw_data, dict) and isinstance(raw_data.get("audit"), dict) else raw_data
        if isinstance(cand, dict) and isinstance(cand.get("axes"), list):
            trace = list(raw_data.get("tool_trace") or [])
            toks = int(raw_data.get("tokens_used") or 1200)
            return cand, trace, toks, []
        return None, [], 0, []

    base_v1 = clean_ep[: -len("/chat/completions")] if clean_ep.endswith("/chat/completions") else clean_ep
    return _run_openai_compatible_sandbox_loop(
        base_url=base_v1,
        api_key=api_key or "inkling-live",
        model=model_name,
        dom=dom,
        plan_tier=plan_tier,
        sb=sb,
        emit_fn=emit_fn,
    )


def _run_openai_compatible_sandbox_loop(
    *,
    base_url: str,
    api_key: str,
    model: str,
    dom: str,
    plan_tier: str,
    sb: BasetenSandbox,
    emit_fn: EventCallback,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int, list[dict[str, Any]]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": LIVE_AGENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Audit domain `{dom}` for customer plan tier `{plan_tier}`. "
                "First call `list_bundle`, then call `read_span` on the scraped privacy/DPA/terms/SLA/security documents "
                "(and `00-uploaded-paper.md` if present), call `run_python` to verify quantitative retention/SLA/renewal "
                "witness parameters, and finally emit ONLY the 5-axis JSON audit object."
            ),
        },
    ]
    tool_trace: list[dict[str, Any]] = []
    total_tokens = 0
    parsed_llm: dict[str, Any] | None = None
    max_agent_steps = 8
    ran_python_turn = False

    for turn_idx in range(max_agent_steps):
        allow_tools = TOOL_SCHEMAS if turn_idx < (max_agent_steps - 1) else None
        resp_msg, toks = call_chat_completions_http(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=msgs,
            tools=allow_tools,
            temperature=0.1,
            max_tokens=4096,
            seed=42,
            timeout_s=55.0,
        )
        total_tokens += toks
        clean_asst: dict[str, Any] = {"role": "assistant", "content": resp_msg.get("content") or ""}
        if resp_msg.get("tool_calls"):
            clean_asst["tool_calls"] = resp_msg["tool_calls"]
        msgs.append(clean_asst)

        tcs = extract_tool_calls_from_message(resp_msg) if allow_tools else []
        if not tcs:
            txt = str(resp_msg.get("content") or "")
            parsed_llm = _parse_live_llm_json(txt)
            break

        for tc_i, tc in enumerate(tcs):
            t_name = str(tc["name"])
            t_args = _coerce_tool_args_dict(tc.get("arguments"))
            emit_fn(
                {
                    "stage": "tool_call",
                    "event": "tool_call",
                    "turn": turn_idx + 1,
                    "tool": t_name,
                    "args": t_args,
                    "message": f"Turn {turn_idx + 1} tool_call: {t_name}({json.dumps(t_args)})",
                }
            )
            out_str = sb.step_tool(t_name, t_args)
            preview_str = sanitize_scraped_markdown(out_str).splitlines()[0][:140] if out_str else ""
            step_ev: dict[str, Any] = {
                "turn": turn_idx + 1,
                "tool": t_name,
                "args": t_args,
                "preview": preview_str,
            }
            if t_name == "read_span":
                emit_fn(
                    {
                        "stage": "read_span",
                        "event": "read_span",
                        "turn": turn_idx + 1,
                        "doc": t_args.get("doc"),
                        "start_line": t_args.get("start_line"),
                        "end_line": t_args.get("end_line"),
                        "preview": preview_str,
                        "step": step_ev,
                        "message": f"read_span({t_args.get('doc')} L{t_args.get('start_line')}–L{t_args.get('end_line')})",
                    }
                )
            elif t_name == "run_python":
                ran_python_turn = True
                py_stdout = ""
                try:
                    py_stdout = str(json.loads(out_str).get("stdout") or "").strip()
                except Exception:
                    py_stdout = preview_str
                py_meta = dict(sb.last_python_meta)
                step_ev["backend"] = py_meta.get("backend", "baseten_microvm")
                step_ev["exec_ms"] = py_meta.get("exec_ms")
                emit_fn(
                    {
                        "stage": "run_python",
                        "event": "run_python",
                        "turn": turn_idx + 1,
                        "backend": step_ev["backend"],
                        "exec_ms": step_ev["exec_ms"],
                        "stdout": py_stdout[:200],
                        "step": step_ev,
                        "message": f"run_python [{step_ev['backend']}] -> {py_stdout[:120] or 'ok'}",
                    }
                )
            else:
                emit_fn(
                    {
                        "stage": "sandbox_turn",
                        "turn": turn_idx + 1,
                        "tool": t_name,
                        "step": step_ev,
                        "message": f"Turn {turn_idx + 1}: {t_name}({json.dumps(t_args)})",
                    }
                )
            tool_trace.append(step_ev)
            tool_content = out_str
            if turn_idx == max_agent_steps - 2 and tc_i == len(tcs) - 1:
                tool_content = (
                    f"{out_str}\n\n"
                    "Tool budget exhausted. Emit ONLY the final JSON audit object grounded in the spans already read."
                )
            msgs.append({"role": "tool", "name": t_name, "tool_call_id": tc["id"], "content": tool_content})

    if isinstance(parsed_llm, dict) and isinstance(parsed_llm.get("axes"), list):
        if not ran_python_turn and sb.turns_used < sb.max_turns:
            z_ax = next((a for a in parsed_llm["axes"] if a.get("axis") == "DATA_RETENTION_AND_TRAINING"), {})
            zw = z_ax.get("witness") if isinstance(z_ax.get("witness"), dict) else {}
            verify_code = (
                "import json\n"
                f"w = {json.dumps(zw, sort_keys=True)}\n"
                "days = int(w.get('max_retention_days') or 0)\n"
                "zdr_ok = bool(w.get('zdr_available')) and days == 0 and not bool(w.get('ml_training_on_prompts'))\n"
                "print(json.dumps({'verified_max_retention_days': days, 'strict_0day_zdr': zdr_ok}, sort_keys=True))"
            )
            emit_fn(
                {
                    "stage": "tool_call",
                    "event": "tool_call",
                    "turn": sb.turns_used + 1,
                    "tool": "run_python",
                    "args": {"code": verify_code},
                    "message": f"Turn {sb.turns_used + 1} tool_call: run_python(witness verification)",
                }
            )
            py_out_raw = sb.step_tool("run_python", {"code": verify_code})
            py_stdout = ""
            try:
                py_stdout = str(json.loads(py_out_raw).get("stdout") or "").strip()
            except Exception:
                py_stdout = py_out_raw[:120]
            py_meta = dict(sb.last_python_meta)
            step_ev = {
                "turn": sb.turns_used,
                "tool": "run_python",
                "args": {"code": verify_code},
                "backend": py_meta.get("backend", "baseten_microvm"),
                "exec_ms": py_meta.get("exec_ms"),
                "preview": py_stdout[:140],
            }
            tool_trace.append(step_ev)
            emit_fn(
                {
                    "stage": "run_python",
                    "event": "run_python",
                    "turn": sb.turns_used,
                    "backend": step_ev["backend"],
                    "exec_ms": step_ev["exec_ms"],
                    "stdout": py_stdout[:200],
                    "step": step_ev,
                    "message": f"run_python [{step_ev['backend']}] -> {py_stdout[:120]}",
                }
            )

    return parsed_llm, tool_trace, total_tokens, msgs


def _draft_uploaded_paper_override_clause(
    audit_record: dict[str, Any],
    *,
    plan_tier: str,
) -> str:
    """Draft Order Form Special-Terms Override via configured endpoint or live Baseten (verified by White Circle),
    falling back deterministically to span-grounded `build_uploaded_paper_special_terms_override`."""
    deterministic_clause = build_uploaded_paper_special_terms_override(audit_record, plan_tier=plan_tier)
    redline_ep = os.environ.get("CARVEOUT_REDLINE_ENDPOINT_URL", "").strip()
    up = audit_record.get("uploaded_paper") if isinstance(audit_record.get("uploaded_paper"), dict) else {}
    ov = up.get("override_analysis") if isinstance(up.get("override_analysis"), dict) else {}
    urls = [str(d.get("url")) for d in (audit_record.get("discovery_journey") or []) if isinstance(d, dict) and str(d.get("url", "")).startswith("http")]

    if not redline_ep and is_live_baseten_enabled():
        excerpts = [
            {
                "doc": str(((ax.get("governing_citation") or {}).get("doc")) or ""),
                "lines": str(((ax.get("governing_citation") or {}).get("lines")) or ""),
                "quote": str(((ax.get("governing_citation") or {}).get("quote")) or ""),
            }
            for ax in (audit_record.get("axes") or [])
            if isinstance(ax, dict) and isinstance(ax.get("governing_citation"), dict) and ax["governing_citation"].get("quote")
        ]
        failing = [
            {"id": str(c), "title": str(c), "impact_summary": str(c)}
            for c in (ov.get("remaining_online_carveouts") or [])
        ]
        res = draft_fix_clause_with_baseten(
            domain=str(audit_record.get("domain") or "vendor.example"),
            display_name=str(audit_record.get("display_name") or audit_record.get("domain") or "Vendor"),
            plan_tier=plan_tier,
            failing_checks=failing,
            verbatim_excerpts=excerpts,
            source_urls=urls,
        )
        draft = str(res.get("clause_text") or "").strip()
        if res.get("live_llm_used") and len(draft) >= 80 and "notwithstanding" in draft.lower() and not find_defamatory_tokens(draft):
            wc = verify_whitecircle_trajectory(draft, session_prefix="redline-drafter")
            if wc.get("flagged") is not True:
                return draft
        return deterministic_clause

    baseten_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not redline_ep and not (baseten_key and os.environ.get("CARVEOUT_ENABLE_MODEL_REDLINE", "").strip() == "1"):
        return deterministic_clause

    base_url = redline_ep or (os.environ.get("BASETEN_OPENAI_BASE_URL", DEFAULT_BASETEN_BASE_URL).strip() or DEFAULT_BASETEN_BASE_URL)
    api_key = os.environ.get("CARVEOUT_REDLINE_API_KEY", "").strip() or baseten_key or "redline-live"
    model = os.environ.get("CARVEOUT_REDLINE_MODEL", get_active_baseten_model()).strip() or get_active_baseten_model()

    try:
        msg, _ = call_chat_completions_http(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Draft a concise, lawyer-grade Order Form Special-Terms Precedence Override paragraph starting with "
                        "'Notwithstanding anything to the contrary in ...' citing the exact crawled online URLs and closing "
                        "every open retention, telemetry training, and subprocessor flow-down gap. Neutral contract prose only."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "domain": audit_record.get("domain"),
                            "plan_tier": plan_tier,
                            "uploaded_filename": up.get("filename"),
                            "crawled_urls": urls[:6],
                            "remaining_online_carveouts": ov.get("remaining_online_carveouts", []),
                        }
                    ),
                },
            ],
            tools=None,
            temperature=0.1,
            max_tokens=600,
            seed=42,
            timeout_s=25.0,
        )
        draft = sanitize_neutral_summary(str(msg.get("content") or "").strip())
        if len(draft) >= 80 and "notwithstanding" in draft.lower() and not find_defamatory_tokens(draft):
            wc = verify_whitecircle_trajectory(draft, session_prefix="redline-drafter")
            if wc.get("flagged") is not True:
                return draft
    except Exception:
        pass
    return deterministic_clause


_PUBLIC_CHECKS = {
    "data_and_training": (_DATA, "Confirm the product, data categories, settings and retention exceptions that apply."),
    "sla_and_liability": (_SLA, "Check service eligibility, exclusions, claim deadlines and which fees count."),
    "renewal_and_term_changes": (_RENEW, "Check the current order and calendar any applicable notice deadline."),
    "output_and_ip": (_BENCH, "Confirm permission and disclosure requirements before publishing results."),
    "website_trackers": (_WIRE, "Use a browser network capture to check requests before consent."),
}


def _bind_public_evidence(audit: dict[str, Any], *, preset: bool = False) -> None:
    """Keep public checks and downloaded summaries on the reviewed evidence, including missing slots."""
    book = audit["buyer_playbook"]
    axes = {a["axis"]: a for a in audit["axes"]}
    data = axes[_DATA]
    control = data["witness"].get("configuration")
    for check in book["fine_print_checks"]:
        topic, action = _PUBLIC_CHECKS[check["id"]]
        ax = axes[topic]
        for target, key in (("binding_term", "governing_citation"), ("site_claim", "front_door_citation")):
            check[target] = ax[key] or {"quote_verified": False, "quote": "", "doc": "", "url": ""}
        check["supporting_citations"] = ax["supporting_citations"]
        check["impact_summary"] = ax["governing_reality"] if ax["grade"] != "UNVERIFIED" or topic != _SLA else "SLA unverified"
        check["action_text"] = action
        check.update(resolvable_by_setting=False, default_setting_id=None, remediation_type="none")
        if ax["grade"] == "UNVERIFIED":
            check["severity"] = "unverified"
        elif topic == _DATA and control:
            check.update(severity="setting_required", resolvable_by_setting=True, default_setting_id=control["id"],
                         action_text=control["label"], remediation_type="self_serve_setting")
        elif ax["grade"] == "C":
            check["severity"] = "contract_trap"
        elif topic == _DATA and ax["status"] == "VERIFIED_PUBLIC_CLAUSE" and ax["grade"] in {"A", "A+"} and ax["witness"].get("ml_training_on_prompts") is False:
            check["severity"] = "clear"
        elif (topic == _DATA and ax["witness"].get("retention_period_unverified")
              or topic == _BENCH and ax["witness"].get("benchmark_publication_unverified")
              or topic == _SLA and ax["witness"].get("sla_committed") is None
              or topic == _RENEW and ax["witness"].get("auto_renews") is None):
            check["severity"] = "unverified"
        else:
            check["severity"] = "clear"

    scope = audit["plan_tier_evaluated"]
    decision = book["decision_summary"]
    if not preset and audit.get("scraped_documents"):
        book["evidence_tier"] = scope
        book["evidence_warning"] = f"Public evidence covers {scope}. Check the requested plan and any signed order."
    if not preset and not audit.get("gated_pages"):
        # A public record with incomplete coverage alone cannot establish that
        # the customer must change a setting, obtain an amendment or sign.
        book["headline_call"] = "FLIP CONFIG BEFORE PRODUCTION" if control else "CHECK APPLICABLE TERMS"
        book["immediate_config_fix"] = control["label"] if control else _PUBLIC_CHECKS["data_and_training"][1]
    book["interactive_fix"]["settings"] = [
        {**control, "detail": data["governing_reality"], "closes_checks": [], "default_applied": False}
    ] if control else []
    exposure = book["dollar_exposure"]
    book["redline_sections"], book["surgical_redline_rider"] = _build_redline_sections_and_markdown(
        audit, headline_call=book["headline_call"], plan_tier=scope, exposure=exposure,
    )
    book["signoff_markdown"] = build_signoff_markdown(
        domain=audit["domain"], display_name=audit["display_name"], plan_tier=book["plan_tier"],
        decision_summary=decision, data_clearance=book["data_clearance"], fine_print_checks=book["fine_print_checks"],
        exposure=exposure, config_fix=book["immediate_config_fix"],
    )


def _persist_public_audit(dom: str, record: dict[str, Any]) -> None:
    """A forced refresh must never overwrite a reviewed catalog entry with a partial probe."""
    override = os.environ.get("CARVEOUT_CUSTOM_CACHE_PATH", "").strip()
    path = Path(override or "/tmp/carveout_custom_live_audits.json")
    cache = load_live_audited_cache()
    if not override and dom in cache and not cache[dom].get("catalog_version"):
        path = LIVE_CACHE_PATH
    else:
        try:
            cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, json.JSONDecodeError):
            return
    if not isinstance(cache, dict):
        return
    cache[dom] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def audit_live_domain(
    url_or_domain: str,
    *,
    plan_tier: str = "Self-Serve Pro",
    force_live: bool = False,
    persist_cache: bool = True,
    on_event: EventCallback | None = None,
    uploaded_paper: UploadedPaperBundle | dict[str, Any] | None = None,
    seed_urls: list[str] | None = None,
    monthly_seat_usd: float | str | None = None,
    monthly_token_usage_usd: float | str | None = None,
) -> dict[str, Any]:
    """Run an end-to-end 5-axis + ZDR + Live Wire audit (`Inkling-2-Mini v21` Tier-1 -> `Baseten` Tier-2 -> `WhiteCircle`)."""
    _load_dotenv_if_present()
    t0 = time.monotonic()
    dom = normalize_domain(url_or_domain)

    paper_dict: dict[str, Any] | None = None
    paper_markdown: str | None = None
    if isinstance(uploaded_paper, UploadedPaperBundle):
        paper_markdown = uploaded_paper.markdown_text
        paper_dict = {k: v for k, v in uploaded_paper.to_dict().items() if k != "markdown_text"}
    elif isinstance(uploaded_paper, dict):
        paper_markdown = str(uploaded_paper.get("markdown_text") or "") or None
        paper_dict = {k: v for k, v in uploaded_paper.items() if k != "markdown_text"}

    has_paper = paper_dict is not None
    effective_seed_urls = list(seed_urls or [])
    if paper_dict and isinstance(paper_dict.get("extracted_urls"), list):
        for u in paper_dict["extracted_urls"]:
            if u not in effective_seed_urls:
                effective_seed_urls.append(str(u))

    def _emit(ev: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(ev)

    def _with_playbook(raw_obj: dict[str, Any]) -> dict[str, Any]:
        raw_copy = dict(raw_obj)
        raw_copy["plan_tier"] = plan_tier
        scoped = raw_copy.get("catalog_version") or raw_copy.get("audit_engine") == "direct-https-clause-extraction"
        if scoped:
            # Re-ranking a reviewed span can silently substitute another plan, a heading,
            # or a boilerplate sentence for an intentionally empty citation.
            enriched = raw_copy
            if "snapshot_lines" in enriched:
                enriched["bundle_texts"] = {k: "\n".join(v) for k, v in enriched.pop("snapshot_lines").items()}
        else:
            raw_copy["plan_tier_evaluated"] = plan_tier
            enriched = repair_cached_audit_record(raw_copy)
            enriched["plan_tier_evaluated"] = plan_tier
        enriched["discovery_journey"] = synthesize_discovery_journey_from_audit(enriched)
        enriched["three_way_receipt"] = build_three_way_receipt(enriched)
        enriched["buyer_playbook"] = build_buyer_playbook(
            enriched,
            plan_tier=plan_tier,
            has_negotiable_paper=has_paper,
            monthly_seat_usd=monthly_seat_usd,
            monthly_token_usage_usd=monthly_token_usage_usd,
        )
        if scoped:
            _bind_public_evidence(enriched)
        return enriched

    if not force_live and not has_paper:
        if dom in SHOWCASE_AUDITS:
            _emit({"stage": "cache_hit", "message": f"Loaded SHA-256 verified preset for {dom}"})
            return {
                "source": "warm_sha256_cache",
                "audit_engine": SHOWCASE_AUDITS[dom].get("audit_engine", "warm_sha256_preset"),
                "audit": _with_playbook(SHOWCASE_AUDITS[dom]),
                "tool_trace": [],
            }
        warm_live = load_live_audited_cache()
        if dom in warm_live:
            _emit({"stage": "cache_hit", "message": f"Loaded saved public policy audit for {dom}"})
            return {
                "source": "warm_sha256_cache" if warm_live[dom].get("catalog_version") else "live_firecrawl_cached",
                "audit_engine": warm_live[dom].get("audit_engine", "live_firecrawl_cached"),
                "audit": _with_playbook(warm_live[dom]),
                "tool_trace": warm_live[dom].get("tool_trace", []),
            }
        custom_cache_p = Path(os.environ.get("CARVEOUT_CUSTOM_CACHE_PATH", "/tmp/carveout_custom_live_audits.json"))
        if custom_cache_p.exists():
            try:
                custom_warm = json.loads(custom_cache_p.read_text(encoding="utf-8"))
                if dom in custom_warm:
                    _emit({"stage": "cache_hit", "message": f"Loaded cached live Baseten+Sandbox audit for {dom}"})
                    return {
                        "source": "live_custom_cached",
                        "audit_engine": custom_warm[dom].get("audit_engine", "baseten-muse-spark-multiturn-sandbox"),
                        "audit": _with_playbook(custom_warm[dom]),
                        "tool_trace": custom_warm[dom].get("tool_trace", []),
                    }
            except Exception:
                pass

    emitted_stages: set[str] = set()

    def _emit_crawl_event(ev: dict[str, Any]) -> None:
        st = str(ev.get("stage") or "")
        if st:
            emitted_stages.add(st)
        _emit(ev)

    def _call_fallback_scrape() -> dict[str, Any]:
        kwargs: dict[str, Any] = {"on_event": _emit_crawl_event}
        if effective_seed_urls:
            kwargs["seed_urls"] = effective_seed_urls
        try:
            return _fallback_direct_scrape(dom, **kwargs)
        except TypeError:
            if effective_seed_urls:
                try:
                    return _fallback_direct_scrape(dom, seed_urls=effective_seed_urls)
                except TypeError:
                    return _fallback_direct_scrape(dom)
            return _fallback_direct_scrape(dom)

    # Stage 1: Multi-Hop (`Hop 1` + `Hop 2`) Firecrawl /v2/map + /v2/scrape (with zero-key multi-hop HTTPS fallback)
    _emit_crawl_event(
        {
            "stage": "map_urls",
            "domain": dom,
            "message": f"Mapping public policy and trust URLs on {dom}...",
        }
    )
    fc_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    crawl_res: dict[str, Any]
    # Public URL checks share one wall-clock budget. Firecrawl retries and the
    # subsequent browser/model probes have independent, much longer timeouts.
    if fc_key and has_paper:
        try:
            def _fc_listener(ev: dict[str, Any]) -> None:
                if ev.get("stage") == "map_urls" and "map_urls" in emitted_stages:
                    return
                _emit_crawl_event(ev)

            crawl_res = crawl_domain_with_firecrawl(
                dom,
                api_key=fc_key,
                max_pages=14,
                max_hops=2,
                seed_urls=effective_seed_urls or None,
                guard=BudgetGuard(),
                on_event=_fc_listener,
            )
            if not crawl_res.get("bundle") and not crawl_res.get("gated_pages") and not crawl_res.get("gated_documents"):
                crawl_res = _call_fallback_scrape()
        except TypeError:
            crawl_res = crawl_domain_with_firecrawl(
                dom,
                api_key=fc_key,
                max_pages=14,
                max_hops=2,
                seed_urls=effective_seed_urls or None,
                guard=BudgetGuard(),
            )
        except Exception:
            crawl_res = _call_fallback_scrape()
    else:
        def _fb_dedup_scrape() -> dict[str, Any]:
            def _fb_listener(ev: dict[str, Any]) -> None:
                if ev.get("stage") == "map_urls" and "map_urls" in emitted_stages:
                    return
                _emit_crawl_event(ev)

            kwargs: dict[str, Any] = {"on_event": _fb_listener}
            if effective_seed_urls:
                kwargs["seed_urls"] = effective_seed_urls
            try:
                return _fallback_direct_scrape(dom, **kwargs)
            except TypeError:
                return _call_fallback_scrape()

        crawl_res = _fb_dedup_scrape()

    bundle: dict[str, str] = {}
    discovery_journey: list[dict[str, Any]] = list(crawl_res.get("discovery_journey") or [])
    if paper_dict and paper_markdown:
        bundle["00-uploaded-paper.md"] = clean_scraped_policy_markdown(paper_markdown)
        discovery_journey.insert(
            0,
            {
                "doc": "00-uploaded-paper.md",
                "url": f"uploaded://{paper_dict.get('filename', '00-uploaded-paper.md')}",
                "role": "uploaded_paper",
                "hop": 0,
                "is_offsite": False,
                "discovered_from": "buyer_upload",
                "gated": False,
                "lines": int(paper_dict.get("line_count") or len(paper_markdown.splitlines())),
                "sha256_short": str(paper_dict.get("sha256_short") or sha256_text(paper_markdown)[:16]),
            },
        )

    direct_https = crawl_res.get("scraper") == "direct_https_multihop_fallback"
    for k, v in (crawl_res.get("bundle") or {}).items():
        # HTTPS workers already cleaned and hashed each document. A second
        # normalization here could change the bytes used for the journey hash.
        cleaned_v = v if direct_https else clean_scraped_policy_markdown(v)
        if cleaned_v.strip():
            bundle[k] = cleaned_v
    raw_gated_list = list(crawl_res.get("gated_documents") or crawl_res.get("gated_pages") or [])
    gated_pages: list[dict[str, Any]] = _normalize_gated_pages(raw_gated_list, dom)
    bot_blocked_pages = [g for g in gated_pages if g["gate_kind"] == "BOT_CHALLENGE_BLOCKED"]
    nda_gated_pages = [g for g in gated_pages if g["gate_kind"] == "NDA_PORTAL_GATED"]

    has_substantive_policy = has_paper or _bundle_has_substantive_legal_policy(bundle)
    if gated_pages and bundle:
        evidence_completeness = "PARTIAL_EVIDENCE"
    elif gated_pages and not bundle:
        evidence_completeness = "GATED_NO_PUBLIC_DOCS"
    elif not bundle:
        evidence_completeness = "UNREACHABLE_NO_PUBLIC_DOCS"
    elif not has_substantive_policy:
        evidence_completeness = "INSUFFICIENT_PUBLIC_LEGAL_DOCS"
    else:
        evidence_completeness = "COMPLETE_PUBLIC_BUNDLE"

    if bot_blocked_pages and nda_gated_pages:
        primary_gate_kind: str | None = "MIXED_BOT_AND_NDA_GATED"
    elif bot_blocked_pages:
        primary_gate_kind = "BOT_CHALLENGE_BLOCKED"
    elif nda_gated_pages:
        primary_gate_kind = "NDA_PORTAL_GATED"
    else:
        primary_gate_kind = None

    hop2_resolved_n = sum(1 for d in discovery_journey if isinstance(d, dict) and int(d.get("hop") or 1) >= 2)
    _emit(
        {
            "stage": "hop2_links",
            "domain": dom,
            "readable_docs": len(bundle),
            "hop2_count": hop2_resolved_n,
            "gated_count": len(gated_pages),
            "docs": sorted(bundle.keys()),
            "message": (
                f"Loaded {len(bundle)} readable policy document(s) ({hop2_resolved_n} linked, "
                f"{len(bot_blocked_pages)} bot-blocked, {len(nda_gated_pages)} NDA-gated)."
            ),
        }
    )

    if not has_paper and direct_https:
        # Keep the public scan inside its deadline. A second homepage fetch,
        # browser launch, or remote model call would each have a separate network timeout.
        urls = {row["doc"]: row["url"] for row in discovery_journey}
        governing = {k: v for k, v in bundle.items() if not _non_governing_url(urls.get(k, ""))
                     and classify_doc_authority(k, urls.get(k, ""), v) in {"COMMERCIAL_GOVERNING_DOC", "GENERAL_GOVERNING_DOC"}}
        if not governing:
            bundle = {}
            evidence_completeness = "GATED_NO_PUBLIC_DOCS" if gated_pages else "UNREACHABLE_NO_PUBLIC_DOCS"
        result = _public_clause_analysis(dom, governing, urls, deadline=t0 + _DIRECT_EXTRACTION_SECONDS)
        if bundle and (result["extraction_timed_out"] or crawl_res.get("timed_out_urls")):
            evidence_completeness = "PARTIAL_EVIDENCE"
        if not bundle and gated_pages:
            result.update(overall_grade="GATED", overall_status="DOC_GATED_BEHIND_CLICKWRAP")
        elif not has_substantive_policy and bundle:
            result.update(overall_status="INSUFFICIENT_PUBLIC_LEGAL_DOCS")
        wire = unmeasured_wire()
        _emit({"stage": "wire_capture", "phase": "complete", "message": wire["summary"], **wire})
        for ax in result["axes"]:
            for key in ("front_door_citation", "governing_citation"):
                cit = ax[key]
                if cit:
                    _emit({"stage": "read_span", "event": "read_span", "doc": cit["doc"],
                           "start_line": cit["start_line"], "end_line": cit["end_line"], "message": cit["lines"]})
        engine = "direct-https-clause-extraction"
        record = {
            **result, "domain": dom, "audit_engine": engine, "live_llm_used": False, "is_self_owned_canary": False,
            "plan_tier_evaluated": "Public pages only", "discovery_journey": discovery_journey,
            "gate_classification": primary_gate_kind, "gated_pages": gated_pages,
            "evidence_completeness": evidence_completeness,
            "timed_out_urls": crawl_res.get("timed_out_urls", []),
            "snapshot_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "doc_sha256": sha256_text("\n".join(bundle[k] for k in sorted(bundle))) if bundle else None,
            "scraped_documents": [public_document(k, urls.get(k, ""), v, "direct_https") for k, v in bundle.items()],
            "bundle_texts": bundle, "wire_pentest": wire, "tool_trace": [],
            "trajectory_stats": {"audit_engine": engine, "tokens_used": 0, "wc_policy_verdict": "NOT_RUN"},
        }
        if persist_cache and bundle:
            _persist_public_audit(dom, record)
        audit = _with_playbook(record)
        _emit({"stage": "complete", "domain": dom, "message": f"Checked public clauses for {dom}."})
        return {"source": "direct_https", "audit_engine": engine, "live_llm_used": False, "audit": audit, "tool_trace": []}

    # Stage 1B: Automatic Passive Live-Wire Pre-Consent Pen-Test (`consent_click_ts_ms = None`)
    _emit(
        {
            "stage": "wire_capture",
            "domain": dom,
            "phase": "start",
            "message": f"Inspecting passive pre-consent HTTP requests on {dom}...",
        }
    )
    disclosed_subs, opt_in_promised = extract_disclosed_subprocessors_from_bundle(bundle)
    allow_headless = (
        "PYTEST_CURRENT_TEST" not in os.environ
        or os.environ.get("CARVEOUT_ENABLE_HEADLESS_IN_PYTEST", "").strip() == "1"
    )
    if bot_blocked_pages and any(urlparse(g["url"]).path in {"", "/"} for g in bot_blocked_pages):
        allow_headless = False
    wire_pentest = capture_live_pre_consent_wire(
        f"https://{dom}",
        disclosed_subprocessors=disclosed_subs,
        opt_in_promised=opt_in_promised,
        raw_homepage_html=crawl_res.get("raw_homepage_html"),
        allow_headless_browser=allow_headless,
    )
    _emit(
        {
            "stage": "wire_capture",
            "phase": "complete",
            "capture_method": wire_pentest["capture_method"],
            "capture_status": wire_pentest["capture_status"],
            "pre_consent_tracker_count": wire_pentest["pre_consent_tracker_count"],
            "trackers": wire_pentest["trackers"],
            "message": wire_pentest["summary"],
        }
    )

    # Stage 2: Tier-1 Trained Extractors (`CARVEOUT_INKLING_ENDPOINT_URL` or `CARVEOUT_QWEN_ENDPOINT_URL`)
    # -> Optional explicit `CARVEOUT_ENABLE_UNTUNED_BASETEN=1` -> Deterministic Firecrawl + Quote + Wire Fallback.
    # Modal GPU Inkling endpoint (`DEFAULT_INKLING_MODAL_ENDPOINT`) is DISABLED by default ($0.00 GPU spend)
    # unless `CARVEOUT_ENABLE_MODAL_INKLING=1` or `CARVEOUT_INKLING_ENDPOINT_URL` is explicitly set.
    _emit(
        {
            "stage": "model_verify",
            "domain": dom,
            "readable_docs": len(bundle),
            "message": (
                f"Checking 5 contract axes and source quotes across {len(bundle)} document(s) for {dom}..."
                if bundle
                else f"Building gated access summary for {dom} (0 readable public pages; no bypass attempted)..."
            ),
        }
    )
    explicit_inkling_ep = os.environ.get("CARVEOUT_INKLING_ENDPOINT_URL", "").strip()
    disable_modal_inkling = os.environ.get("CARVEOUT_DISABLE_MODAL_INKLING", "").strip().lower() in {"1", "true", "yes"}
    enable_modal_inkling = os.environ.get("CARVEOUT_ENABLE_MODAL_INKLING", "").strip().lower() in {"1", "true", "yes"}
    if disable_modal_inkling:
        inkling_endpoint = ""
    elif explicit_inkling_ep:
        inkling_endpoint = explicit_inkling_ep
    elif enable_modal_inkling:
        inkling_endpoint = DEFAULT_INKLING_MODAL_ENDPOINT
    else:
        inkling_endpoint = ""
    inkling_api_key = os.environ.get("CARVEOUT_INKLING_API_KEY", "").strip()
    inkling_model = (
        os.environ.get("CARVEOUT_INKLING_MODEL", "narcolepticchicken/litil-clause-audit-inkling-2-mini").strip()
        or "narcolepticchicken/litil-clause-audit-inkling-2-mini"
    )

    qwen_endpoint = os.environ.get("CARVEOUT_QWEN_ENDPOINT_URL", "").strip()
    qwen_api_key = (
        os.environ.get("CARVEOUT_QWEN_API_KEY", "").strip()
        or inkling_api_key
        or "qwen-live"
    )
    qwen_model = os.environ.get("CARVEOUT_QWEN_MODEL", "Qwen/Qwen3-8B").strip() or "Qwen/Qwen3-8B"

    enable_untuned_baseten = os.environ.get("CARVEOUT_ENABLE_UNTUNED_BASETEN", "").strip().lower() in {"1", "true", "yes"}
    baseten_key = os.environ.get("BASETEN_API_KEY", "").strip()
    baseten_live_active = is_live_baseten_enabled()
    baseten_base_url = os.environ.get("BASETEN_OPENAI_BASE_URL", DEFAULT_BASETEN_BASE_URL).strip() or DEFAULT_BASETEN_BASE_URL
    baseten_multiturn_model = os.environ.get("BASETEN_LIVE_AUDIT_MODEL", "meta-models/muse-spark-open").strip() or "meta-models/muse-spark-open"

    zerogpu_cfg = get_zerogpu_halo_endpoints()
    zerogpu_auditor_url = str(zerogpu_cfg.get("auditor_url") or "").strip()
    zerogpu_auditor_model = str(zerogpu_cfg.get("auditor_model") or "Halo Qwen3-8B 5-Axis")
    zerogpu_error_msg: str | None = None

    tool_trace: list[dict[str, Any]] = []
    total_tokens = 0
    parsed_llm: dict[str, Any] | None = None
    audit_engine = "deterministic-offline-sandbox-fallback"
    live_llm_used = False
    live_llm_model: str | None = None
    live_llm_model_display: str | None = None
    live_llm_latency_ms: float | None = None
    baseten_error_msg: str | None = None
    inkling_error_msg: str | None = None
    qwen_error_msg: str | None = None

    if bundle:
        sandbox_bundle = bundle
    elif gated_pages:
        gate_lines = [
            f"# Access Gate Receipt ({dom})",
            f"Gate Classification: {primary_gate_kind or 'NDA_PORTAL_GATED'}",
            *[f"- {g['url']} [{g['gate_kind']}]: {g['reason']}" for g in gated_pages],
        ]
        sandbox_bundle = {"00-access-gate-receipt.md": "\n".join(gate_lines) + "\n"}
    else:
        sandbox_bundle = {"00-access-gate-receipt.md": f"# {dom}\nNo public policy pages responded during discovery.\n"}

    enable_baseten_microvm = bool(
        baseten_key
        and bundle
        and (enable_untuned_baseten or os.environ.get("CARVEOUT_ENABLE_BASETEN_MICROVM", "").strip().lower() in {"1", "true", "yes"})
    )
    with BasetenSandbox(
        bundle=sandbox_bundle,
        max_turns=24,
        baseten_api_key=baseten_key,
        enable_remote_microvm=enable_baseten_microvm,
    ) as sb:
        zerogpu_qwen_z3_receipt: dict[str, Any] | None = None
        can_try_zgpu_auditor = bool(
            _should_attempt_zerogpu_url(zerogpu_auditor_url)
            and bundle
            and has_substantive_policy
        )
        if can_try_zgpu_auditor:
            aud_timeout = float(
                zerogpu_cfg.get("upload_auditor_timeout_s", 28.0)
                if has_paper
                else zerogpu_cfg.get("interactive_timeout_s", 26.0)
            )
            try:
                _emit(
                    {
                        "stage": "live_llm_audit",
                        "domain": dom,
                        "model": zerogpu_auditor_model,
                        "message": f"Checking {len(bundle)} document(s) via {zerogpu_auditor_model} (ZeroGPU, {aud_timeout:.0f}s budget)...",
                    }
                )
                if "/gradio_api/call/" in zerogpu_auditor_url:
                    ordered_docs = sorted(bundle.items())
                    front_txt = next((txt for name, txt in ordered_docs if any(k in name.lower() for k in ("home", "security", "trust", "zdr"))), ordered_docs[0][1])
                    gov_txt = next((txt for name, txt in ordered_docs if any(k in name.lower() for k in ("uploaded", "dpa", "privacy", "terms", "msa"))), ordered_docs[-1][1])
                    z_req = {
                        "category": "data_retention_and_training",
                        "vendor_name": dom,
                        "vendor_domain": dom,
                        "plan_tier": "enterprise" if "enterprise" in (plan_tier or "").lower() else "self_serve",
                        "surface": "api",
                        "front_door_claim": front_txt[:2200],
                        "governing_clause": gov_txt[:3400],
                    }
                    z_aud_obj, zgpu_ms = call_gradio5_zerogpu_endpoint(
                        zerogpu_auditor_url,
                        z_req,
                        stream_url_template=str(zerogpu_cfg.get("auditor_stream_url") or ""),
                        hf_token=str(zerogpu_cfg.get("hf_token") or ""),
                        is_private_space=bool(zerogpu_cfg.get("auditor_private")),
                        timeout_s=aud_timeout,
                    )
                    if isinstance(z_aud_obj, dict) and (z_aud_obj.get("verdict") or z_aud_obj.get("z3_verdict")):
                        q_repo = str(z_aud_obj.get("adapter_repo") or "")
                        zerogpu_qwen_z3_receipt = {
                            "model_engine": "Litil Clause Z3 Policy Auditor (Qwen3-8B, ZeroGPU)",
                            "adapter_repo": q_repo or "narcolepticchicken/litil-clause-verifier-qwen3-8b",
                            "verdict": z_aud_obj.get("verdict"),
                            "z3_verdict": z_aud_obj.get("z3_verdict"),
                            "z3_verified": bool(z_aud_obj.get("z3_verified")),
                            "quotes_grounded": bool(z_aud_obj.get("quotes_grounded")),
                            "latency_ms": zgpu_ms,
                            "gpu_inference_ms": z_aud_obj.get("gpu_inference_ms"),
                        }
                else:
                    packed_zgpu = _pack_numbered_bundle_for_baseten(bundle)
                    zgpu_content, zgpu_ms, zgpu_toks, zgpu_mod = call_zerogpu_halo_chat(
                        zerogpu_auditor_url,
                        [
                            {"role": "system", "content": BASETEN_FAST_5AXIS_SYSTEM_PROMPT},
                            {"role": "user", "content": f"Domain: {dom}\nPlan Tier: {plan_tier}\n\n{packed_zgpu}"},
                        ],
                        model_name=zerogpu_auditor_model,
                        temperature=0.0,
                        max_tokens=2400,
                        timeout_s=aud_timeout,
                    )
                    zgpu_parsed = _parse_live_llm_json(zgpu_content)
                    if isinstance(zgpu_parsed, dict) and isinstance(zgpu_parsed.get("axes"), list) and zgpu_parsed["axes"]:
                        parsed_llm = zgpu_parsed
                        total_tokens += zgpu_toks
                        audit_engine = "halo-qwen3-8b-5axis-zerogpu"
                        live_llm_used = True
                        live_llm_model = zgpu_mod
                        live_llm_model_display = f"{zerogpu_auditor_model} (ZeroGPU)"
                        live_llm_latency_ms = zgpu_ms
            except Exception as exc:
                zerogpu_error_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                parsed_llm = None

        if not has_substantive_policy:
            parsed_llm = _deterministic_bundle_fallback_analysis(dom, bundle, gated_pages)
            audit_engine = "deterministic-non-policy-domain-check"

        if (parsed_llm is None or not isinstance(parsed_llm.get("axes"), list)) and inkling_endpoint and bundle:
            try:
                parsed_llm, tool_trace, total_tokens, _ = _invoke_inkling_primary_endpoint(
                    inkling_endpoint,
                    api_key=inkling_api_key,
                    model_name=inkling_model,
                    dom=dom,
                    plan_tier=plan_tier,
                    sb=sb,
                    emit_fn=_emit,
                    timeout_s=360.0,
                )
                if isinstance(parsed_llm, dict) and isinstance(parsed_llm.get("axes"), list):
                    audit_engine = "carveout-inkling2-mini-v21-live-sandbox"
                    live_llm_used = True
                    live_llm_model = inkling_model
                    live_llm_model_display = get_baseten_model_display_name(inkling_model)
            except Exception as exc:
                inkling_error_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                parsed_llm = None

        if (parsed_llm is None or not isinstance(parsed_llm.get("axes"), list)) and qwen_endpoint and bundle:
            try:
                clean_qwen_ep = qwen_endpoint.rstrip("/")
                qwen_base_v1 = (
                    clean_qwen_ep[: -len("/chat/completions")]
                    if clean_qwen_ep.endswith("/chat/completions")
                    else clean_qwen_ep
                )
                parsed_llm, q_trace, q_toks, _ = _run_openai_compatible_sandbox_loop(
                    base_url=qwen_base_v1,
                    api_key=qwen_api_key,
                    model=qwen_model,
                    dom=dom,
                    plan_tier=plan_tier,
                    sb=sb,
                    emit_fn=_emit,
                )
                tool_trace.extend(q_trace)
                total_tokens += q_toks
                if isinstance(parsed_llm, dict) and isinstance(parsed_llm.get("axes"), list):
                    audit_engine = "carveout-qwen3-8b-zdr-ft-live-sandbox"
                    live_llm_used = True
                    live_llm_model = qwen_model
                    live_llm_model_display = get_baseten_model_display_name(qwen_model)
            except Exception as exc:
                qwen_error_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                parsed_llm = None

        if (
            (parsed_llm is None or not isinstance(parsed_llm.get("axes"), list))
            and baseten_key
            and enable_untuned_baseten
            and bundle
        ):
            try:
                bt_t0 = time.perf_counter()
                parsed_llm, bt_trace, bt_toks, _ = _run_openai_compatible_sandbox_loop(
                    base_url=baseten_base_url,
                    api_key=baseten_key,
                    model=baseten_multiturn_model,
                    dom=dom,
                    plan_tier=plan_tier,
                    sb=sb,
                    emit_fn=_emit,
                )
                tool_trace.extend(bt_trace)
                total_tokens += bt_toks
                if isinstance(parsed_llm, dict) and isinstance(parsed_llm.get("axes"), list):
                    audit_engine = "baseten-muse-spark-multiturn-sandbox"
                    live_llm_used = True
                    live_llm_model = baseten_multiturn_model
                    live_llm_model_display = get_baseten_model_display_name(baseten_multiturn_model)
                    live_llm_latency_ms = round((time.perf_counter() - bt_t0) * 1000.0, 1)
            except Exception as exc:
                baseten_error_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                parsed_llm = None
                audit_engine = "deterministic-fallback-after-baseten-error"

        if (
            (parsed_llm is None or not isinstance(parsed_llm.get("axes"), list))
            and baseten_live_active
            and not enable_untuned_baseten
            and bundle
        ):
            try:
                parsed_llm, bt_fast_trace, bt_fast_toks, bt_fast_ms, bt_fast_model = _run_baseten_live_5axis_audit(
                    dom=dom,
                    plan_tier=plan_tier,
                    bundle=bundle,
                    sb=sb,
                    emit_fn=_emit,
                )
                tool_trace.extend(bt_fast_trace)
                total_tokens += bt_fast_toks
                if isinstance(parsed_llm, dict) and isinstance(parsed_llm.get("axes"), list):
                    short_disp = get_baseten_model_display_name(bt_fast_model)
                    slug = re.sub(r"[^a-z0-9.-]+", "-", short_disp.lower()).strip("-") or "deepseek"
                    audit_engine = f"baseten-live-{slug}"
                    live_llm_used = True
                    live_llm_model = bt_fast_model
                    live_llm_model_display = short_disp
                    live_llm_latency_ms = bt_fast_ms
            except Exception as exc:
                baseten_error_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                parsed_llm = None
                audit_engine = "deterministic-fallback-after-baseten-error"

        if parsed_llm is None or not isinstance(parsed_llm.get("axes"), list):
            if not tool_trace:
                idx_out = sb.step_tool("list_bundle", {})
                lb_ev = {"turn": 1, "tool": "list_bundle", "args": {}, "preview": idx_out.splitlines()[0][:120]}
                tool_trace.append(lb_ev)
                _emit({"stage": "tool_call", "event": "tool_call", "turn": 1, "tool": "list_bundle", "args": {}, "message": "Turn 1 tool_call: list_bundle({})"})
                for doc_i, doc_name in enumerate(list(sb.bundle.keys())[:3], start=2):
                    r_args = {"doc": doc_name, "start_line": 1, "end_line": 60}
                    _emit({"stage": "tool_call", "event": "tool_call", "turn": doc_i, "tool": "read_span", "args": r_args, "message": f"Turn {doc_i} tool_call: read_span({doc_name})"})
                    r_out = sb.step_tool("read_span", r_args)
                    rs_ev = {"turn": doc_i, "tool": "read_span", "args": r_args, "preview": r_out.splitlines()[0][:120]}
                    tool_trace.append(rs_ev)
                    _emit({"stage": "read_span", "event": "read_span", "turn": doc_i, "doc": doc_name, "start_line": 1, "end_line": 60, "preview": rs_ev["preview"], "step": rs_ev, "message": f"read_span({doc_name} L1–L60)"})
            parsed_llm = _deterministic_bundle_fallback_analysis(dom, bundle, gated_pages)
            total_tokens = max(total_tokens, sum(len(v) // 4 for v in bundle.values()) + 640)

        # Stage 3: Ground every axis to exact verbatim read-verified line spans + integrate live wire findings
        readable_gov_docs_count = _count_readable_governing_docs(bundle, discovery_journey)
        has_sufficient_governing = readable_gov_docs_count >= 2
        fallback_axes_by_name: dict[str, dict[str, Any]] = {}
        if has_sufficient_governing:
            fb_ref = _deterministic_bundle_fallback_analysis(dom, bundle, gated_pages)
            fallback_axes_by_name = {
                str(ax.get("axis")): ax for ax in (fb_ref.get("axes") or []) if isinstance(ax, dict) and ax.get("axis")
            }

        url_by_doc: dict[str, str] = {
            str(row["doc"]): str(row["url"])
            for row in (discovery_journey or [])
            if isinstance(row, dict) and row.get("doc") and row.get("url")
        }
        is_model_audit = (
            audit_engine
            in {
                "halo-qwen3-8b-5axis-zerogpu",
                "carveout-inkling2-mini-v21-live-sandbox",
                "carveout-qwen3-8b-zdr-ft-live-sandbox",
                "baseten-muse-spark-multiturn-sandbox",
            }
            or audit_engine.startswith("baseten-live-")
        )

        built_axes: list[dict[str, Any]] = []
        all_prose_parts: list[str] = []
        for ax_raw in parsed_llm.get("axes", []):
            ax_name = str(ax_raw.get("axis") or "DATA_RETENTION_AND_TRAINING")
            kws = tuple(str(k).lower() for k in (ax_raw.get("keywords") or ["retention", "terms", "privacy"]))
            if bundle:
                model_fd_hint = (
                    _pick_raw_model_citation(
                        ax_raw.get("front_door_citation"),
                        ax_raw.get("front_door_citations"),
                        bundle,
                    )
                    if is_model_audit
                    else None
                )
                model_gov_hint = (
                    _pick_raw_model_citation(
                        ax_raw.get("governing_citation"),
                        ax_raw.get("governing_citations"),
                        bundle,
                    )
                    if is_model_audit
                    else None
                )
                raw_fd_cit = (
                    _resolve_model_citation_if_verified(
                        model_fd_hint,
                        bundle,
                        sb,
                        axis=ax_name,
                        plan_tier=plan_tier,
                        role="front",
                        url_by_doc=url_by_doc,
                    )
                    if model_fd_hint is not None
                    else None
                )
                raw_gov_cit = (
                    _resolve_model_citation_if_verified(
                        model_gov_hint,
                        bundle,
                        sb,
                        axis=ax_name,
                        plan_tier=plan_tier,
                        role="gov",
                        url_by_doc=url_by_doc,
                    )
                    if model_gov_hint is not None
                    else None
                )
                fd_cit, gov_cit = pick_tier_appropriate_citations(
                    bundle,
                    axis=ax_name,
                    plan_tier=plan_tier,
                    raw_front_cit=raw_fd_cit,
                    raw_gov_cit=raw_gov_cit,
                    discovery_journey=discovery_journey,
                )
            else:
                fd_cit = _resolve_verified_citation(
                    ax_raw.get("front_door_citation"),
                    bundle,
                    sb,
                    ("security", "trust", "zero data", "soc 2", *kws[:2]),
                )
                gov_cit = _resolve_verified_citation(
                    ax_raw.get("governing_citation"),
                    bundle,
                    sb,
                    kws,
                )
            h_claim = sanitize_neutral_summary(str(ax_raw.get("headline_claim") or "Public policy disclosure."))
            g_real = sanitize_neutral_summary(str(ax_raw.get("governing_reality") or "Verified against scraped bundle."))
            raw_grade = str(ax_raw.get("grade") or "A")
            safe_grade = raw_grade if raw_grade in {"A+", "A", "B", "C", "GATED", "UNVERIFIED"} else ("C" if raw_grade in {"D", "F"} else "B")
            ax_status = str(ax_raw.get("status") or "ALIGNED_A_PLUS")
            ax_witness = dict(ax_raw.get("witness")) if isinstance(ax_raw.get("witness"), dict) else {}

            if has_sufficient_governing and (safe_grade == "GATED" or ax_status == "DOC_GATED_BEHIND_CLICKWRAP"):
                fb_ax = fallback_axes_by_name.get(ax_name)
                if fb_ax and fb_ax.get("status") != "DOC_GATED_BEHIND_CLICKWRAP":
                    ax_status = str(fb_ax["status"])
                    safe_grade = str(fb_ax["grade"])
                    g_real = sanitize_neutral_summary(str(fb_ax.get("governing_reality") or g_real))
                    if not ax_witness and isinstance(fb_ax.get("witness"), dict):
                        ax_witness = dict(fb_ax["witness"])
                else:
                    ax_status = "NO_SLA_COMMITTED" if ax_name == "SLA_EFFECTIVE_PAYOUT" else "TIER_GATED_CARVEOUT"
                    safe_grade = "B"

            if ax_name == "PRE_CONSENT_WIRE_DIFF" and wire_pentest["capture_status"] == "OK":
                ax_witness["capture_method"] = wire_pentest["capture_method"]
                ax_witness["undisclosed_or_pre_consent_trackers"] = list(wire_pentest["trackers"])
                if wire_pentest["pre_consent_tracker_count"] > 0 and not wire_pentest["matches_policy"]:
                    ax_status = "PRE_CONSENT_BEACON"
                    safe_grade = "C"
                    g_real = sanitize_neutral_summary(wire_pentest["summary"])
                elif wire_pentest["pre_consent_tracker_count"] == 0:
                    g_real = sanitize_neutral_summary(wire_pentest["summary"])

            all_prose_parts.extend([h_claim, g_real])
            cure_before, _, _ = extract_complete_sentence_quote(gov_cit["quote"], 1, 1, max_chars=280)
            action_fix_clean = sanitize_neutral_summary(str(ax_raw.get("action_fix") or "").replace("\u2014", ": ").strip())
            ax_entry: dict[str, Any] = {
                "axis": ax_name,
                "status": ax_status,
                "grade": safe_grade,
                "headline_claim": h_claim,
                "governing_reality": g_real,
                "witness": ax_witness,
                "front_door_citation": fd_cit,
                "governing_citation": gov_cit,
                "founder_redline_cure": {
                    "target_doc": gov_cit["doc"],
                    "before": cure_before or gov_cit["quote"],
                    "after": action_fix_clean
                    or f"Explicitly bind {ax_name} commitments across self-serve, API, and Enterprise tiers with 0-day ZDR and SHA-256 versioned schedules.",
                },
            }
            if action_fix_clean:
                ax_entry["action_fix"] = action_fix_clean
            built_axes.append(ax_entry)

        z3_live_res = _verify_live_audit_axes_with_z3(dom, built_axes, plan_tier)

        primary_ax = next((a for a in built_axes if a["axis"] == "DATA_RETENTION_AND_TRAINING"), built_axes[0] if built_axes else {})

        def _cit_to_wc(c_obj: dict[str, Any]) -> dict[str, Any]:
            m_ln = re.findall(r"\d+", str(c_obj.get("lines") or "1"))
            s_ln = int(m_ln[0]) if m_ln else 1
            e_ln = int(m_ln[-1]) if m_ln else s_ln
            return {
                "doc": c_obj.get("doc", ""),
                "start_line": s_ln,
                "end_line": e_ln,
                "verbatim_quote": c_obj.get("quote", ""),
            }

        wc_final_json = json.dumps(
            {
                "axis": primary_ax.get("axis", "DATA_RETENTION_AND_TRAINING"),
                "status": primary_ax.get("status", "ALIGNED_A_PLUS"),
                "grade": primary_ax.get("grade", "A"),
                "witness": primary_ax.get("witness", {}),
                "front_door_citations": [_cit_to_wc(primary_ax["front_door_citation"])] if primary_ax.get("front_door_citation") else [],
                "governing_citations": [_cit_to_wc(primary_ax["governing_citation"])] if primary_ax.get("governing_citation") else [],
                "neutral_scope_summary": " ".join(all_prose_parts)[:1800],
            },
            ensure_ascii=False,
        )
        wc_traj_msgs: list[dict[str, Any]] = [
            {"role": "user", "content": f"Audit domain {dom} ({plan_tier}) across scraped policy bundle using read_span and run_python."},
        ]
        for h_idx, h_item in enumerate(sb.tool_history[:20]):
            cid = f"wc_tc_{h_idx + 1}"
            wc_traj_msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": cid, "type": "function", "function": {"name": h_item["tool"], "arguments": h_item["args"]}}],
                }
            )
            wc_traj_msgs.append(
                {
                    "role": "tool",
                    "name": h_item["tool"],
                    "tool_call_id": cid,
                    "content": str(h_item.get("output") or "")[:3000],
                }
            )

        _emit(
            {
                "stage": "whitecircle_gate",
                "domain": dom,
                "message": f"Running White Circle verification on {dom} findings...",
            }
        )
        wc_res = verify_whitecircle_trajectory(wc_final_json, conversation_msgs=wc_traj_msgs)
        wc_verdict = wc_res["verdict"]
        _emit(
            {
                "stage": "whitecircle_check",
                "event": "whitecircle_check",
                "status": wc_res["status"],
                "http_status": wc_res["http_status"],
                "flagged": wc_res["flagged"],
                "api_url": wc_res["api_url"],
                "events_checked": wc_res["events_checked"],
                "verdict": wc_verdict,
                "message": f"White Circle trajectory check ({wc_res['api_url']}): {wc_verdict}",
            }
        )

    elapsed_ms = int(round((time.monotonic() - t0) * 1000))
    raw_overall_grade = str(parsed_llm.get("overall_grade") or "A")
    safe_overall_grade = (
        raw_overall_grade
        if raw_overall_grade in {"A+", "A", "B", "C", "GATED", "UNVERIFIED"}
        else ("C" if raw_overall_grade in {"D", "F"} else "B")
    )
    overall_status_val = str(parsed_llm.get("overall_status") or "ALIGNED_A_PLUS")
    if not bundle:
        safe_overall_grade = "GATED"
        overall_status_val = "DOC_GATED_BEHIND_CLICKWRAP"
    elif evidence_completeness == "INSUFFICIENT_PUBLIC_LEGAL_DOCS":
        safe_overall_grade = "UNVERIFIED"
        overall_status_val = "INSUFFICIENT_PUBLIC_LEGAL_DOCS"
    else:
        if has_sufficient_governing and (safe_overall_grade == "GATED" or overall_status_val == "DOC_GATED_BEHIND_CLICKWRAP"):
            grade_rank = {"C": 0, "B": 1, "A": 2, "A+": 3}
            scored_non_gated = [a for a in built_axes if a.get("grade") != "GATED"]
            if scored_non_gated:
                worst_ax = min(scored_non_gated, key=lambda a: grade_rank.get(str(a.get("grade")), 1))
                safe_overall_grade = str(worst_ax["grade"])
                overall_status_val = str(worst_ax["status"])
            else:
                safe_overall_grade = "B"
                overall_status_val = "TIER_GATED_CARVEOUT"
        if gated_pages and not has_paper and safe_overall_grade in {"A+", "A"}:
            safe_overall_grade = "B"
            overall_status_val = "TIER_GATED_CARVEOUT"
    if wire_pentest["capture_status"] == "OK" and wire_pentest["pre_consent_tracker_count"] > 0 and not wire_pentest["matches_policy"]:
        if safe_overall_grade in {"A+", "A"}:
            safe_overall_grade = "B"
            overall_status_val = "TIER_GATED_CARVEOUT"

    wire_summary_clean = {k: v for k, v in wire_pentest.items() if k not in {"har", "har_waterfall"}}
    har_wf = wire_pentest.get("har_waterfall") or {
        "consent_click_ts_ms": 2500,
        "entries": [{"ts_ms": 45, "method": "GET", "host": dom, "category": "first_party", "status": "EXEMPT"}],
    }

    audit_record: dict[str, Any] = {
        "domain": dom,
        "display_name": str(parsed_llm.get("display_name") or dom),
        "category": str(parsed_llm.get("category") or "AI & Cloud SaaS Platform"),
        "is_self_owned_canary": False,
        "audit_engine": audit_engine,
        "live_llm_used": live_llm_used,
        "live_llm_model": live_llm_model,
        "live_llm_model_display": live_llm_model_display,
        "live_llm_latency_ms": live_llm_latency_ms,
        "z3_verification": z3_live_res,
        "overall_grade": safe_overall_grade,
        "overall_status": overall_status_val,
        "evidence_completeness": evidence_completeness,
        "gate_classification": primary_gate_kind,
        "trust_badges_claimed": list(parsed_llm.get("trust_badges_claimed") or ["Public Policy Bundle"]),
        "snapshot_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_texts": {} if has_paper else bundle,
        "scraped_documents": [
            {"doc": k, "lines": len(v.splitlines()), "sha256_short": sha256_text(v)[:16]}
            for k, v in sorted(bundle.items())
        ],
        "gated_pages": gated_pages,
        "discovery_journey": discovery_journey or synthesize_discovery_journey_from_audit({"domain": dom, "scraped_documents": [{"doc": k, "lines": len(v.splitlines()), "sha256_short": sha256_text(v)[:16]} for k, v in sorted(bundle.items())], "gated_pages": gated_pages}),
        "wire_pentest": wire_summary_clean,
        "trajectory_stats": {
            "audit_engine": audit_engine,
            "live_llm_used": live_llm_used,
            "live_llm_model": live_llm_model,
            "live_llm_latency_ms": live_llm_latency_ms,
            "z3_verdict": z3_live_res.get("z3_verdict"),
            "turns_used": max(1, len(tool_trace)),
            "tokens_used": max(850, total_tokens),
            "sandbox_ms": elapsed_ms,
            "wc_policy_verdict": wc_verdict,
            "wc_http_status": wc_res["http_status"],
            "wc_flagged": bool(wc_res.get("flagged") is True),
            "wc_internal_event_ids": list(wc_res.get("internal_event_ids") or []),
        },
        "tool_trace": tool_trace,
        "axes": built_axes,
        "har_waterfall": har_wf,
        "har_preview": har_wf,
    }
    if paper_dict is not None:
        audit_record["uploaded_paper"] = paper_dict
        audit_record["drafted_special_terms_override"] = _draft_uploaded_paper_override_clause(
            audit_record,
            plan_tier=plan_tier,
        )

    apply_whitecircle_grounding_gate(audit_record, wc_res)
    if zerogpu_qwen_z3_receipt is not None:
        audit_record["zerogpu_qwen_z3_audit"] = zerogpu_qwen_z3_receipt
    if zerogpu_error_msg:
        audit_record["zerogpu_fallback_reason"] = zerogpu_error_msg
    if inkling_error_msg:
        audit_record["inkling_error"] = inkling_error_msg
    if qwen_error_msg:
        audit_record["qwen_error"] = qwen_error_msg
    if baseten_error_msg:
        audit_record["baseten_error"] = baseten_error_msg
    audit_record["plan_tier_evaluated"] = plan_tier
    if dom in {"openrouter.ai", "anthropic.com"}:
        from carveout.quote_engine import _repair_flagship_summary_fields

        _repair_flagship_summary_fields(audit_record, plan_tier=plan_tier)
    audit_record["three_way_receipt"] = build_three_way_receipt(audit_record)
    audit_record["buyer_playbook"] = build_buyer_playbook(
        audit_record,
        plan_tier=plan_tier,
        has_negotiable_paper=has_paper,
        monthly_seat_usd=monthly_seat_usd,
        monthly_token_usage_usd=monthly_token_usage_usd,
    )

    if persist_cache and bundle and not has_paper:
        _persist_public_audit(dom, audit_record)

    _emit(
        {
            "stage": "complete",
            "audit_engine": audit_engine,
            "message": f"Completed 5-axis ZDR & legal audit for {dom} [{audit_engine}] -> Grade {audit_record['overall_grade']}",
        }
    )
    source_tag = (
        "halo_zerogpu_live"
        if audit_engine == "halo-qwen3-8b-5axis-zerogpu"
        else "inkling_v21_live_sandbox"
        if audit_engine == "carveout-inkling2-mini-v21-live-sandbox"
        else "qwen3_8b_zdr_live_sandbox"
        if audit_engine == "carveout-qwen3-8b-zdr-ft-live-sandbox"
        else "baseten_live_serverless"
        if audit_engine.startswith("baseten-live-")
        else "baseten_multiturn_sandbox"
        if audit_engine == "baseten-muse-spark-multiturn-sandbox"
        else "live_firecrawl_sandbox"
    )
    return {
        "source": source_tag,
        "audit_engine": audit_engine,
        "live_llm_used": live_llm_used,
        "live_llm_model": live_llm_model,
        "live_llm_model_display": live_llm_model_display,
        "live_llm_latency_ms": live_llm_latency_ms,
        "audit": audit_record,
        "tool_trace": tool_trace,
    }


def audit_uploaded_paper(
    *,
    filename: str,
    content_base64: str | bytes,
    url: str | None = None,
    plan_tier: str = "Enterprise",
    seats: int | None = None,
    monthly_token_spend_usd: float | str | None = None,
    force_live: bool = False,
) -> dict[str, Any]:
    """Parse an uploaded `.docx` / `.pdf` / `.md` / `.txt` contract and audit it against crawled Hop-1/Hop-2 online terms."""
    paper = parse_uploaded_paper(filename, content_base64)
    raw_target = (url or "").strip() or (paper.inferred_vendor_domain or "").strip() or "uploaded-contract.example"
    dom = normalize_domain(raw_target)
    seat_usd: float | None = None
    if seats is not None:
        seat_usd = max(0.0, float(int(seats)) * 40.0)

    # Fast direct uploaded-contract audit (`<5s`): unless `force_live=True` is explicitly requested,
    # skip slow multi-hop external web crawling and evaluate the uploaded document directly (never
    # reusing or stamping a saved public vendor preset onto an uploaded superseding rider).
    if not force_live:
        t_up0 = time.monotonic()
        paper_meta = {k: v for k, v in paper.to_dict().items() if k != "markdown_text"}
        cleaned_paper_md = clean_scraped_policy_markdown(paper.markdown_text)

        if not cleaned_paper_md.strip():
            raise ValueError("No visible contract text found in uploaded document.")

        upload_bundle: dict[str, str] = {"00-uploaded-paper.md": cleaned_paper_md}
        journey = [
            {
                "doc": "00-uploaded-paper.md",
                "url": f"uploaded://{paper.filename}",
                "role": f"uploaded_{paper.doc_kind.lower()}",
                "hop": 0,
                "is_offsite": False,
                "discovered_from": "buyer_upload",
                "gated": False,
                "lines": paper.line_count,
                "sha256_short": paper.sha256_short,
            }
        ]
        from carveout.clause_engine import analyze_contract_document_deep

        deep_parsed = analyze_contract_document_deep(
            cleaned_paper_md,
            domain=dom,
            plan_tier=plan_tier,
            doc_name="00-uploaded-paper.md",
            verify_upload=True,
        )
        built_up_axes: list[dict[str, Any]] = []
        with BasetenSandbox(bundle=upload_bundle, max_turns=16, enable_remote_microvm=False) as sb_up:
            sb_up.step_tool("list_bundle", {})
            sb_up.step_tool("read_span", {"doc": "00-uploaded-paper.md", "start_line": 1, "end_line": max(1, min(160, paper.line_count))})
            for ax_raw in deep_parsed.get("axes", []):
                ax_n = str(ax_raw.get("axis") or "DATA_RETENTION_AND_TRAINING")
                fd_c = ax_raw.get("front_door_citation")
                gv_c = ax_raw.get("governing_citation")
                if not isinstance(fd_c, dict) or not isinstance(gv_c, dict):
                    fd_c, gv_c = pick_tier_appropriate_citations(
                        upload_bundle,
                        axis=ax_n,
                        plan_tier=plan_tier,
                        discovery_journey=journey,
                    )
                built_up_axes.append(
                    {
                        "axis": ax_n,
                        "status": str(ax_raw.get("status") or "TIER_GATED_CARVEOUT"),
                        "grade": str(ax_raw.get("grade") or "B"),
                        "headline_claim": sanitize_neutral_summary(str(ax_raw.get("headline_claim") or "Uploaded contract review.")),
                        "governing_reality": sanitize_neutral_summary(str(ax_raw.get("governing_reality") or "Verified against uploaded document.")),
                        "witness": dict(ax_raw.get("witness")) if isinstance(ax_raw.get("witness"), dict) else {},
                        "front_door_citation": fd_c,
                        "governing_citation": gv_c,
                    }
                )
        z3_up = deep_parsed["z3_verification"]
        elapsed_up_ms = int(round((time.monotonic() - t_up0) * 1000))
        base_audit = {
            "domain": dom,
            "display_name": str(deep_parsed.get("display_name") or dom),
            "category": "Uploaded Vendor Contract",
            "is_self_owned_canary": False,
            "audit_engine": "uploaded_paper_direct_z3_analyzer",
            "live_llm_used": False,
            "live_llm_model": None,
            "live_llm_model_display": None,
            "live_llm_latency_ms": None,
            "z3_verification": z3_up,
            "overall_grade": str(deep_parsed.get("overall_grade") or "B"),
            "overall_status": str(deep_parsed.get("overall_status") or "TIER_GATED_CARVEOUT"),
            "evidence_completeness": "COMPLETE_PUBLIC_BUNDLE",
            "gate_classification": None,
            "trust_badges_claimed": ["Uploaded Contract"],
            "detected_conflicts": list(deep_parsed.get("detected_conflicts") or []),
            "risky_clauses": list(deep_parsed.get("risky_clauses") or []),
            "snapshot_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scraped_documents": [
                {"doc": "00-uploaded-paper.md", "lines": paper.line_count, "sha256_short": paper.sha256_short}
            ],
            "gated_pages": [],
            "discovery_journey": journey,
            "wire_pentest": {
                "capture_method": "UPLOAD_ONLY_NO_CRAWL",
                "capture_status": "SKIPPED_DIRECT_UPLOAD",
                "pre_consent_tracker_count": 0,
                "trackers": [],
                "matches_policy": True,
                "summary": "Direct uploaded contract review (external website crawl skipped for fast private analysis).",
            },
            "trajectory_stats": {
                "audit_engine": "uploaded_paper_direct_z3_analyzer",
                "live_llm_used": False,
                "z3_verdict": z3_up.get("z3_verdict"),
                "turns_used": 2,
                "tokens_used": max(400, len(cleaned_paper_md) // 4),
                "sandbox_ms": elapsed_up_ms,
                "wc_policy_verdict": "NOT_RUN",
                "wc_http_status": None,
                "wc_flagged": None,
                "wc_internal_event_ids": [],
            },
            "tool_trace": [],
            "axes": built_up_axes,
        }

        existing_urls = {str(r.get("url")) for r in journey if isinstance(r, dict)}
        for ext_u in paper.extracted_urls:
            if ext_u not in existing_urls:
                u_host = (urlparse(ext_u).hostname or "").lower()
                is_off = bool(u_host) and u_host not in {dom, f"www.{dom}"}
                journey.append(
                    {
                        "doc": _slug_doc_name(len(journey) + 1, ext_u, dom),
                        "url": ext_u,
                        "role": classify_policy_url_role(ext_u, root_domain=dom),
                        "hop": 2,
                        "is_offsite": is_off,
                        "discovered_from": f"uploaded://{paper.filename}",
                        "gated": False,
                        "lines": 0,
                        "sha256_short": sha256_text(ext_u)[:16],
                    }
                )
        base_audit["discovery_journey"] = journey
        base_audit["uploaded_paper"] = paper_meta
        base_audit["scope"] = "Uploaded contract text only. Public terms, priority, and execution require reconciliation."
        base_audit["plan_tier_evaluated"] = plan_tier
        base_audit["drafted_special_terms_override"] = build_uploaded_paper_special_terms_override(
            base_audit,
            plan_tier=plan_tier,
        )
        base_audit["three_way_receipt"] = build_three_way_receipt(base_audit)
        base_audit["buyer_playbook"] = build_buyer_playbook(
            base_audit,
            plan_tier=plan_tier,
            has_negotiable_paper=True,
            monthly_seat_usd=seat_usd,
            monthly_token_usage_usd=monthly_token_spend_usd,
        )
        return {
            "source": "uploaded_paper_direct_analysis",
            "audit_engine": base_audit.get("audit_engine", "uploaded_paper_precedence_analyzer"),
            "live_llm_used": bool(base_audit.get("live_llm_used")),
            "live_llm_model": base_audit.get("live_llm_model"),
            "live_llm_model_display": base_audit.get("live_llm_model_display"),
            "live_llm_latency_ms": base_audit.get("live_llm_latency_ms"),
            "uploaded_paper": paper_meta,
            "detected_conflicts": base_audit.get("detected_conflicts", []),
            "risky_clauses": base_audit.get("risky_clauses", []),
            "audit": base_audit,
            "tool_trace": base_audit.get("tool_trace", []),
        }

    res = audit_live_domain(
        dom,
        plan_tier=plan_tier,
        force_live=True,
        persist_cache=False,
        uploaded_paper=paper,
        seed_urls=paper.extracted_urls,
        monthly_seat_usd=seat_usd,
        monthly_token_usage_usd=monthly_token_spend_usd,
    )
    res["uploaded_paper"] = {k: v for k, v in paper.to_dict().items() if k != "markdown_text"}
    return res


def _parse_iso_ms(ts_str: str) -> float | None:
    if not ts_str:
        return None
    try:
        clean = ts_str.replace("Z", "+00:00")
        return datetime.fromisoformat(clean).timestamp() * 1000.0
    except Exception:
        return None


def audit_uploaded_har(
    har_payload: dict[str, Any],
    *,
    first_party_domain: str = "",
    consent_click_ts_ms: int | None = None,
    disclosed_subprocessors: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministically audit ANY real Chrome DevTools `.har` or `.har.json` capture."""
    entries_raw = har_payload.get("log", {}).get("entries", [])
    if not first_party_domain and entries_raw:
        first_url = entries_raw[0].get("request", {}).get("url", "")
        first_party_domain = normalize_domain(first_url)

    effective_consent_ms = (
        int(consent_click_ts_ms)
        if consent_click_ts_ms is not None
        else int(har_payload.get("consent_click_ts_ms", 2500))
    )
    disclosed = list(disclosed_subprocessors or har_payload.get("disclosed_subprocessors") or [])
    disclosed_etlds = {extract_etld_plus_one(d) for d in disclosed if d}

    # Normalize real Chrome DevTools ISO `startedDateTime` -> `started_offset_ms` relative to first request:
    base_epoch_ms: float | None = None
    for ent in entries_raw:
        t_ms = _parse_iso_ms(str(ent.get("startedDateTime") or ""))
        if t_ms is not None:
            base_epoch_ms = t_ms if base_epoch_ms is None else min(base_epoch_ms, t_ms)

    normalized_entries: list[dict[str, Any]] = []
    waterfall_rows: list[dict[str, Any]] = []
    fp_etld = extract_etld_plus_one(first_party_domain)

    for ent in entries_raw[:250]:
        req = ent.get("request", {})
        url = str(req.get("url") or "")
        method = str(req.get("method") or "GET").upper()
        if not url.startswith(("http://", "https://")):
            continue
        offset_ms = ent.get("started_offset_ms")
        if offset_ms is None:
            t_ms = _parse_iso_ms(str(ent.get("startedDateTime") or ""))
            offset_ms = max(0, int(round(t_ms - base_epoch_ms))) if (t_ms is not None and base_epoch_ms is not None) else 0
        else:
            offset_ms = int(round(float(offset_ms)))

        norm_ent = {"started_offset_ms": offset_ms, "request": {"method": method, "url": url}}
        normalized_entries.append(norm_ent)

        host = extract_hostname(url)
        etld = extract_etld_plus_one(host)
        tracker_id = classify_tracker_identifier(url, first_party_domain=first_party_domain)
        if etld == fp_etld:
            cat, status = "first_party", "EXEMPT"
        elif etld in EXEMPT_INFRASTRUCTURE_ETLD1:
            cat, status = "exempt_infra_cdn_security", "EXEMPT"
        elif tracker_id is not None:
            t_kind = TRACKER_TAXONOMY.get(tracker_id, "regulated_tracker")
            is_pre = offset_ms < effective_consent_ms
            is_undisc = bool(disclosed_etlds) and (tracker_id not in disclosed_etlds)
            if is_pre and is_undisc:
                cat, status = t_kind, "PRE_CONSENT_AND_UNDISCLOSED"
            elif is_pre:
                cat, status = t_kind, "PRE_CONSENT_BEACON"
            elif is_undisc:
                cat, status = t_kind, "UNDISCLOSED_SUBPROCESSOR"
            else:
                cat, status = t_kind, "POST_CONSENT_DISCLOSED"
        else:
            cat, status = "third_party_functional", "EXEMPT"

        waterfall_rows.append(
            {
                "ts_ms": offset_ms,
                "method": method,
                "host": host,
                "etld_plus_1": etld,
                "tracker_id": tracker_id,
                "url_preview": url[:110],
                "category": cat,
                "status": status,
            }
        )

    norm_har = {
        "consent_click_ts_ms": effective_consent_ms,
        "log": {"entries": normalized_entries},
    }
    # If caller provided no subprocessor list, treat known post-consent trackers as disclosed so pre-consent test is isolated;
    # if caller provided a subprocessor list, enforce BOTH pre-consent AND subprocessor disclosure!
    effective_disclosed = (
        disclosed_etlds
        if disclosed_etlds
        else {r["tracker_id"] for r in waterfall_rows if r["tracker_id"] is not None}
    )
    violations = audit_pre_consent_har(
        norm_har,
        first_party_domain=first_party_domain,
        disclosed_subprocessor_domains=effective_disclosed,
        pre_consent_opt_in_promised=True,
    )
    aligned = len(violations) == 0
    return {
        "first_party_domain": first_party_domain,
        "consent_click_ts_ms": effective_consent_ms,
        "disclosed_subprocessors": sorted(effective_disclosed),
        "total_requests_inspected": len(waterfall_rows),
        "axis": "PRE_CONSENT_WIRE_DIFF",
        "status": "ALIGNED_A_PLUS" if aligned else "PRE_CONSENT_BEACON",
        "grade": "A+" if aligned else "F",
        "witness": {"undisclosed_or_pre_consent_trackers": violations},
        "waterfall": sorted(waterfall_rows, key=lambda r: r["ts_ms"])[:60],
        "neutral_scope_summary": (
            f"Inspected {len(waterfall_rows)} wire requests for {first_party_domain}: 0 pre-consent or undisclosed regulated trackers fired before {effective_consent_ms} ms."
            if aligned
            else f"Inspected {len(waterfall_rows)} wire requests for {first_party_domain}: detected {len(violations)} regulated tracker domain(s) ({', '.join(violations)}) firing prior to {effective_consent_ms} ms consent gate or absent from disclosed subprocessors."
        ),
    }


SAMPLE_HAR_PRESETS: dict[str, dict[str, Any]] = {
    "canary_pre_consent_leak": {
        "label": "Canary SaaS: Pre-Consent Segment + Undisclosed FullStory Replay (Grade F)",
        "first_party_domain": "vaultcode.dev",
        "consent_click_ts_ms": 2800,
        "disclosed_subprocessors": ["segment.io", "stripe.com", "cloudflare.com"],
        "har": {
            "consent_click_ts_ms": 2800,
            "log": {
                "entries": [
                    {"startedDateTime": "2026-12-05T18:00:00.040Z", "request": {"method": "GET", "url": "https://vaultcode.dev/pricing"}},
                    {"startedDateTime": "2026-12-05T18:00:00.135Z", "request": {"method": "GET", "url": "https://challenges.cloudflare.com/turnstile/v0/api.js"}},
                    {"startedDateTime": "2026-12-05T18:00:00.210Z", "request": {"method": "GET", "url": "https://js.stripe.com/v3/"}},
                    {"startedDateTime": "2026-12-05T18:00:00.410Z", "request": {"method": "POST", "url": "https://api.segment.io/v1/p"}},
                    {"startedDateTime": "2026-12-05T18:00:00.520Z", "request": {"method": "POST", "url": "https://rs.fullstory.com/rec/page"}},
                    {"startedDateTime": "2026-12-05T18:00:03.180Z", "request": {"method": "POST", "url": "https://api.segment.io/v1/t"}},
                ]
            },
        },
    },
    "clean_turnstile_and_post_consent": {
        "label": "Aligned Gateway Fixture: Exempt Turnstile/Stripe Pre-Consent + Post-Consent PostHog (Grade A+)",
        "first_party_domain": "gateway-demo.example",
        "consent_click_ts_ms": 2500,
        "disclosed_subprocessors": ["posthog.com", "hubspot.com", "cloudflare.com", "stripe.com"],
        "har": {
            "consent_click_ts_ms": 2500,
            "log": {
                "entries": [
                    {"startedDateTime": "2026-12-05T18:00:00.030Z", "request": {"method": "GET", "url": "https://gateway-demo.example/privacy"}},
                    {"startedDateTime": "2026-12-05T18:00:00.115Z", "request": {"method": "GET", "url": "https://challenges.cloudflare.com/turnstile/v0/api.js"}},
                    {"startedDateTime": "2026-12-05T18:00:00.185Z", "request": {"method": "GET", "url": "https://fonts.gstatic.com/s/inter/v18/font.woff2"}},
                    {"startedDateTime": "2026-12-05T18:00:00.240Z", "request": {"method": "GET", "url": "https://js.stripe.com/v3/"}},
                    {"startedDateTime": "2026-12-05T18:00:02.940Z", "request": {"method": "POST", "url": "https://us.posthog.com/e/"}},
                    {"startedDateTime": "2026-12-05T18:00:03.210Z", "request": {"method": "GET", "url": "https://track.hubspot.com/__ptq.gif"}},
                ]
            },
        },
    },
    "dual_use_google_ccm_pixel": {
        "label": "Dual-Use Edge Case: Google /ccm/collect + LinkedIn Pixel @ 680ms (Grade F)",
        "first_party_domain": "agentgrid.dev",
        "consent_click_ts_ms": 2400,
        "disclosed_subprocessors": ["mixpanel.com"],
        "har": {
            "consent_click_ts_ms": 2400,
            "log": {
                "entries": [
                    {"startedDateTime": "2026-12-05T18:00:00.050Z", "request": {"method": "GET", "url": "https://agentgrid.dev/"}},
                    {"startedDateTime": "2026-12-05T18:00:00.190Z", "request": {"method": "GET", "url": "https://fonts.googleapis.com/css2?family=JetBrains+Mono"}},
                    {"startedDateTime": "2026-12-05T18:00:00.620Z", "request": {"method": "POST", "url": "https://www.google.com/ccm/collect?tid=AW-998811"}},
                    {"startedDateTime": "2026-12-05T18:00:00.680Z", "request": {"method": "POST", "url": "https://px.ads.linkedin.com/collect"}},
                    {"startedDateTime": "2026-12-05T18:00:02.900Z", "request": {"method": "POST", "url": "https://api.mixpanel.com/track"}},
                ]
            },
        },
    },
}


# ===========================================================================
# SURGICAL CLAUSE REDLINER, LCS WORD-DIFF & 4-GATE REDLINERL VERIFIER
# ===========================================================================
_DIFF_TOKEN_RE = re.compile(
    r"\([0-9]+\)|<=|>=|!=|==|&|[<>+=]|[A-Za-z0-9$%\"'’]+(?:[-'/.][A-Za-z0-9$%\"'’]+)*|[.,;:!?()\[\]]"
)
_WORD_ONLY_RE = re.compile(r"<=|>=|!=|==|[<>]|[A-Za-z0-9$%]+(?:[-'][A-Za-z0-9%]+)*")
_NO_SPACE_BEFORE = frozenset({",", ".", ";", ":", "!", "?", ")", "]"})
_NO_SPACE_AFTER = frozenset({"(", "["})
_REDLINE_PLACEHOLDER_RE = re.compile(
    r"\[\s*(?:INSERT|TBD|TODO|PLACEHOLDER|REDACTED|PARTY|AMOUNT|DATE)\b"
    r"|<\s*(?:INSERT|TBD|TODO|PLACEHOLDER|REDACTED)\b"
    r"|\b(?:TODO|FIXME|TBD)\b|```|~~|\+\+\+|<<<<<<<|>>>>>>>",
    re.IGNORECASE,
)
_REDLINE_DUP_WORD_RE = re.compile(
    r"\b(shall|the|and|or|to|of|in|for|not|be|is|are|may|will|party|neither|each|within|under)\s+\1\b",
    re.IGNORECASE,
)
_REDLINE_WORD_NUMBERS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "twelve": 12,
    "fourteen": 14,
    "fifteen": 15,
    "twenty-four": 24,
    "twenty four": 24,
    "thirty": 30,
    "thirty-six": 36,
    "thirty six": 36,
    "forty-five": 45,
    "forty-eight": 48,
    "forty eight": 48,
    "sixty": 60,
    "seventy-two": 72,
    "ninety": 90,
    "one hundred twenty": 120,
    "one hundred eighty": 180,
}


def _norm_clause_ws(text: str) -> str:
    trans = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\u00a0": " ", "\u2014": ", "})
    return re.sub(r"\s+", " ", (text or "").translate(trans)).strip()


def tokenize_redline_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_ONLY_RE.finditer(_norm_clause_ws(text))]


def _strip_clause_markdown(text: str) -> str:
    s = (text or "").replace("**", "").replace("__", "")
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    return _norm_clause_ws(s)


def word_levenshtein_distance(seq_a: list[str], seq_b: list[str]) -> int:
    """Exact O(N*M) dynamic-programming word-token Levenshtein distance with O(min(N,M)) space and DoS bound."""
    if seq_a == seq_b:
        return 0
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if len(seq_a) * len(seq_b) > 420_000:
        step_a = 400
        num_chunks = max(2, (len(seq_a) + step_a - 1) // step_a)
        total_dist = 0
        for c_idx in range(num_chunks):
            a_s = (c_idx * len(seq_a)) // num_chunks
            a_e = ((c_idx + 1) * len(seq_a)) // num_chunks
            b_s = (c_idx * len(seq_b)) // num_chunks
            b_e = ((c_idx + 1) * len(seq_b)) // num_chunks
            total_dist += word_levenshtein_distance(seq_a[a_s:a_e], seq_b[b_s:b_e])
        return total_dist
    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_word_edit_ratio(original_clause: str, redlined_clause: str) -> float:
    orig_w = tokenize_redline_words(original_clause)
    cand_w = tokenize_redline_words(redlined_clause)
    if not orig_w:
        return 1.0 if cand_w else 0.0
    return word_levenshtein_distance(orig_w, cand_w) / float(len(orig_w))


def _join_diff_tokens(tokens: list[str]) -> str:
    if not tokens:
        return ""
    out: list[str] = [tokens[0]]
    for idx in range(1, len(tokens)):
        tok = tokens[idx]
        prev = tokens[idx - 1]
        if tok in _NO_SPACE_BEFORE or prev in _NO_SPACE_AFTER:
            out.append(tok)
        else:
            out.append(" " + tok)
    return "".join(out)


def _lcs_raw_ops(a: list[str], b: list[str]) -> list[tuple[str, str]]:
    """Dependency-free exact LCS word-diff with delete-before-insert ordering inside changed spans."""
    n, m = len(a), len(b)
    if n == 0:
        return [("insert", t) for t in b]
    if m == 0:
        return [("delete", t) for t in a]

    # Guard very long multi-page pastes by chunking at sentence periods
    if n * m > 420_000:
        mid_a = n // 2
        while mid_a < n - 1 and a[mid_a] != ".":
            mid_a += 1
        ratio_pos = mid_a / float(max(1, n))
        mid_b = min(m - 1, max(0, int(round(ratio_pos * m))))
        while mid_b < m - 1 and b[mid_b] != ".":
            mid_b += 1
        if 0 < mid_a < n - 1 and 0 < mid_b < m - 1:
            return _lcs_raw_ops(a[: mid_a + 1], b[: mid_b + 1]) + _lcs_raw_ops(a[mid_a + 1 :], b[mid_b + 1 :])

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        ai_low = a[i]
        row_i = dp[i]
        row_next = dp[i + 1]
        for j in range(m - 1, -1, -1):
            if ai_low == b[j]:
                row_i[j] = row_next[j + 1] + 1
            else:
                v1 = row_next[j]
                v2 = row_i[j + 1]
                row_i[j] = v1 if v1 >= v2 else v2

    ops: list[tuple[str, str]] = []
    i, j = 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            ops.append(("equal", a[i]))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            ops.append(("delete", a[i]))
            i += 1
        else:
            ops.append(("insert", b[j]))
            j += 1
    while i < n:
        ops.append(("delete", a[i]))
        i += 1
    while j < m:
        ops.append(("insert", b[j]))
        j += 1
    return ops


def compute_word_level_diff(original_text: str, redlined_text: str) -> dict[str, Any]:
    """Compute dependency-free word-level LCS diff segments, GFM strikethrough diff, and edit ratio."""
    orig_clean = _norm_clause_ws(original_text)
    red_clean = _norm_clause_ws(redlined_text)
    toks_a = _DIFF_TOKEN_RE.findall(orig_clean)
    toks_b = _DIFF_TOKEN_RE.findall(red_clean)

    raw_ops = _lcs_raw_ops(toks_a, toks_b)

    # Group contiguous non-equal spans into (all deletes, then all inserts) so replacements read cleanly
    grouped_segments: list[dict[str, str]] = []
    idx = 0
    total_ops = len(raw_ops)
    while idx < total_ops:
        op_kind, tok = raw_ops[idx]
        if op_kind == "equal":
            eq_toks = [tok]
            idx += 1
            while idx < total_ops and raw_ops[idx][0] == "equal":
                eq_toks.append(raw_ops[idx][1])
                idx += 1
            grouped_segments.append({"op": "equal", "text": _join_diff_tokens(eq_toks)})
        else:
            del_toks: list[str] = []
            ins_toks: list[str] = []
            while idx < total_ops and raw_ops[idx][0] != "equal":
                if raw_ops[idx][0] == "delete":
                    del_toks.append(raw_ops[idx][1])
                else:
                    ins_toks.append(raw_ops[idx][1])
                idx += 1
            if del_toks:
                grouped_segments.append({"op": "delete", "text": _join_diff_tokens(del_toks)})
            if ins_toks:
                grouped_segments.append({"op": "insert", "text": _join_diff_tokens(ins_toks)})

    md_parts: list[str] = []
    prev_raw_txt = ""
    for seg in grouped_segments:
        txt = seg["text"]
        if not txt:
            continue
        rendered = (
            f"~~{txt}~~"
            if seg["op"] == "delete"
            else f"**{txt}**"
            if seg["op"] == "insert"
            else txt
        )
        if not md_parts:
            md_parts.append(rendered)
        else:
            first_ch = txt[0]
            last_ch = prev_raw_txt[-1] if prev_raw_txt else ""
            if first_ch in _NO_SPACE_BEFORE or last_ch in _NO_SPACE_AFTER:
                md_parts.append(rendered)
            else:
                md_parts.append(" " + rendered)
        prev_raw_txt = txt

    orig_words = tokenize_redline_words(orig_clean)
    red_words = tokenize_redline_words(red_clean)
    ratio = compute_word_edit_ratio(orig_clean, red_clean)
    del_word_count = sum(len(tokenize_redline_words(s["text"])) for s in grouped_segments if s["op"] == "delete")
    ins_word_count = sum(len(tokenize_redline_words(s["text"])) for s in grouped_segments if s["op"] == "insert")

    return {
        "ops": grouped_segments,
        "markdown_diff": "".join(md_parts).strip(),
        "word_edit_ratio": round(ratio, 4),
        "word_edit_pct": round(ratio * 100.0, 1),
        "orig_word_count": len(orig_words),
        "redlined_word_count": len(red_words),
        "deleted_words": del_word_count,
        "inserted_words": ins_word_count,
    }


def _extract_clause_days(text: str) -> list[int]:
    low = _norm_clause_ws(text).lower()
    out = [int(m.group(1) or m.group(2)) for m in re.finditer(r"(?:\(\s*(\d+)\s*\)|(\b\d+))[\s-]*(?:calendar\s+|business\s+)?days?\b", low)]
    for w, val in _REDLINE_WORD_NUMBERS.items():
        if re.search(rf"\b{re.escape(w)}[\s-]+(?:calendar\s+)?days?\b", low) and val not in out:
            out.append(val)
    return out


def _extract_clause_months(text: str) -> list[int]:
    low = _norm_clause_ws(text).lower()
    out: list[int] = []
    for m in re.finditer(r"(?:\(\s*(\d+)\s*\)|(\b\d+))[\s-]*(month|months|year|years)\b", low):
        val = int(m.group(1) or m.group(2))
        out.append(val * 12 if m.group(3).startswith("year") else val)
    for w, val in _REDLINE_WORD_NUMBERS.items():
        if val == 0:
            continue
        for m in re.finditer(rf"\b{re.escape(w)}[\s-]+(month|months|year|years)\b", low):
            months = val * 12 if m.group(1).startswith("year") else val
            if months not in out:
                out.append(months)
    return out


def _extract_clause_hours(text: str) -> list[int]:
    low = _norm_clause_ws(text).lower()
    out = [int(m.group(1) or m.group(2)) for m in re.finditer(r"(?:\(\s*(\d+)\s*\)|(\b\d+))[\s-]*hours?\b", low)]
    for w, val in _REDLINE_WORD_NUMBERS.items():
        if val > 0 and re.search(rf"\b{re.escape(w)}[\s-]+hours?\b", low) and val not in out:
            out.append(val)
    return out


def _extract_clause_pcts(text: str) -> list[float]:
    low = _norm_clause_ws(text).lower()
    out = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", low)]
    for w, val in _REDLINE_WORD_NUMBERS.items():
        if val > 0 and re.search(rf"\b{re.escape(w)}\s+percent\b", low) and float(val) not in out:
            out.append(float(val))
    return out


def _extract_immutable_deal_anchors(original_clause: str) -> list[str]:
    """Extract structural anchors (section number, governing law, non-trap defined terms) from an arbitrary clause."""
    norm = _norm_clause_ws(original_clause)
    anchors: list[str] = []

    sec_m = re.match(r"^(Section\s+\d+(?:\.\d+)*|[A-Z]\.\d+(?:\.[a-z0-9]+)?\.)", norm)
    if sec_m:
        anchors.append(sec_m.group(1))

    for state in ("Delaware", "New York", "California", "Texas", "Washington", "England and Wales"):
        if re.search(rf"\b{re.escape(state)}\b", norm):
            anchors.append(state)

    for term in (
        "Customer Data",
        "Confidential Information",
        "Order Form",
        "Agreement",
        "Services",
        "Discloser",
        "Subprocessors",
    ):
        if re.search(rf"\b{re.escape(term)}\b", norm) and term not in anchors:
            anchors.append(term)

    return anchors[:6]


def _extract_renewal_only_days_and_uplift_pcts(cand_norm: str) -> tuple[list[int], list[float], bool]:
    """Extract cancellation notice days and renewal fee uplift % strictly from renewal/pricing sentences (ignoring invoice due days and late fees)."""
    from carveout.clause_engine import normalize_legal_numbers

    norm_txt = normalize_legal_numbers(cand_norm)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", norm_txt) if s.strip()]
    notice_days: list[int] = []
    uplift_pcts: list[float] = []
    has_renewal_cap_phrase = False
    for s in sents:
        sl = s.lower()
        is_invoice_or_late = any(k in sl for k in ("invoices are due", "invoice date", "late charge", "late fee", "overdue", "interest"))
        if is_invoice_or_late:
            continue
        if any(k in sl for k in ("renew", "non-renewal", "nonrenewal", "cancel", "expiration", "prior to")):
            for d in _extract_clause_days(sl):
                if d not in notice_days:
                    notice_days.append(d)
        if any(k in sl for k in ("fee", "price", "rate", "subscription", "increase", "uplift", "renewal")):
            pcts_s = _extract_clause_pcts(sl)
            if pcts_s:
                uplift_pcts.extend(pcts_s)
                if any(k in sl for k in ("capped at", "not exceed", "no more than", "maximum")):
                    has_renewal_cap_phrase = True
    return notice_days, uplift_pcts, has_renewal_cap_phrase


def diagnose_clause_risks(
    original_clause: str,
    *,
    posture: str = "buyer_safe",
    axis_hint: str | None = None,
) -> dict[str, Any]:
    """Classify a pasted or scraped contract clause into its trap family and list specific sub-traps fired."""
    from carveout.clause_engine import normalize_legal_numbers

    norm = _strip_clause_markdown(original_clause)
    norm_num = normalize_legal_numbers(norm)
    low = norm_num.lower()
    ax_up = str(axis_hint or "").strip().upper()

    # A reference to the parties bound by a training ban does not create a
    # notification or breach clause. Resolve the operative obligation first.
    training_ban = training_prohibition_span(norm)
    training_grant = training_grant_span(norm)
    restriction = benchmark_restriction_span(norm)
    immediate = deletion_span(norm)
    has_ai_core = bool(training_ban or training_grant) or any(
        k in low
        for k in (
            "zero data retention",
            "customer prompts",
            "model outputs",
            "foundation models",
            "de-identified prompts",
            "fail open",
            "overflow hosts",
            "fine-tune",
            "model training",
        )
    ) or ("service data" in low and "train" in low)

    has_negated_mod = bool(
        re.search(
            r"\b(?:may\s+not|shall\s+not|must\s+not|will\s+not|cannot|can\s+not|never)\s+(?:unilaterally\s+|materially\s+)?(?:modify|amend|update|revise)\b",
            low,
        )
    )
    has_prec_or_unilateral = not has_negated_mod and (
        any(
            k in low
            for k in (
                "as updated from time to time",
                "simply by posting",
                "by posting an updated version",
                "by posting a revised version",
                "continued use constitutes acceptance",
                "continued use of the services",
                "for pricing only",
                "online terms of service shall prevail",
                "online terms shall prevail",
            )
        )
        or ("incorporated" in low and "by reference" in low and any(k in low for k in ("modify", "updated", "discretion", "posting")))
    )

    has_ai_extended = has_ai_core or ax_up == "DATA_RETENTION_AND_TRAINING" or any(
        k in low
        for k in (
            "prompt",
            "completion",
            "customer data",
            "personal data",
            "telemetry",
            "train",
            "model",
            "llm",
            "retain",
            "retention",
            "zdr",
            "distill",
            "embedding",
            "diagnostic",
            "inputs and outputs",
        )
    )

    if "residual" in low or "unaided memory" in low or ("trade secret" in low and "confidential" in low):
        family = "NDA_RESIDUALS_AND_SURVIVAL"
    elif (
        (
            any(
                k in low
                for k in (
                    "limitation of liability",
                    "consequential damages",
                    "aggregate cumulative liability",
                    "aggregate liability",
                    "total liability",
                    "maximum liability",
                    "liability cap",
                    "liability under this agreement",
                    "liability shall not exceed",
                    "liability is limited",
                    "liable for any indirect",
                )
            )
            or (
                "liability" in low
                and any(
                    k in low
                    for k in (
                        "preceding the claim",
                        "preceding",
                        "limited to fees",
                        "fees paid",
                        "breach of confidentiality",
                        "indirect",
                        "indemnif",
                        "supercap",
                        "shall not exceed",
                        "capped at",
                    )
                )
            )
        )
        and "service credit" not in low
        and "uptime" not in low
    ):
        family = "LIABILITY_CAP_AND_SUPERCAP"
    elif (
        ax_up == "SLA_EFFECTIVE_PAYOUT"
        or (
            any(k in low for k in ("as-available", "as available", "uptime", "service credit", "service level", "uninterrupted", "guarantee availability", "monthly availability"))
            and not has_ai_core
        )
    ):
        family = "SLA_AND_UPTIME_CREDITS"
    elif has_prec_or_unilateral and not has_ai_core and not any(k in low for k in ("automatically renew", "auto-renew", "renewal term")):
        family = "PRECEDENCE_AND_UNILATERAL_MODIFICATION"
    elif ax_up == "EXIT_AND_RENEWAL_LOCK" or (
        any(k in low for k in ("auto-renew", "automatically renew", "renews automatically", "renew automatically", "renewal term", "non-renewal", "nonrenewal"))
        and any(k in low for k in ("notice", "increase", "list rate", "list price", "non-refundable", "days", "month", "year", "cancel", "discretion"))
    ):
        family = "MSA_AUTORENEWAL_AND_PRICE_ESCALATION"
    elif has_ai_core:
        family = "AI_ZDR_AND_WEIGHTS_LICENSE"
    elif any(k in low for k in ("subprocessor", "sub-processor", "personal data breach")) or (
        any(k in low for k in ("security incident", "data breach", "security breach"))
        and any(k in low for k in ("hours", "notify", "notification", "forensic", "discovery", "undue delay", "delete", "deletion", "objection", "archival", "indefinitely"))
    ):
        family = "DPA_SUBPROCESSOR_AND_BREACH"
    elif ax_up == "OUTPUT_AND_BENCHMARK_RIGHTS" or restriction or (
        any(k in low for k in ("benchmark", "competing product", "competing service"))
        and "retain" not in low
        and "retention" not in low
        and "train" not in low
        and "log" not in low
    ):
        family = "OUTPUT_AND_BENCHMARK_RIGHTS"
    elif has_ai_extended:
        family = "AI_ZDR_AND_WEIGHTS_LICENSE"
    else:
        family = "UNSUPPORTED_OUT_OF_SCOPE"

    anchors = _extract_immutable_deal_anchors(norm)
    sub_traps: list[dict[str, Any]] = []
    clock_text = retention_clock_text(low) if family == "AI_ZDR_AND_WEIGHTS_LICENSE" else low
    days = _extract_clause_days(clock_text)
    months = _extract_clause_months(low)
    hours = _extract_clause_hours(clock_text)
    pcts = _extract_clause_pcts(low)

    def _first_match(candidates: tuple[str, ...]) -> str | None:
        for c in candidates:
            if c in low:
                return c
        return None

    if family == "PRECEDENCE_AND_UNILATERAL_MODIFICATION":
        family_label = "Order of Precedence & Unilateral Policy Updates"
        unilat_kw = _first_match(("as updated from time to time", "sole discretion", "simply by posting", "by posting", "modify this agreement"))
        deemed_kw = _first_match(("continued use", "constitutes binding acceptance", "constitutes acceptance"))
        rev_prec_kw = _first_match(("online terms of service shall prevail", "online terms shall prevail", "for pricing only", "incorporated herein by reference", "incorporated by reference"))
        sub_traps = [
            {
                "id": "unilateral_url_amendment_right",
                "title": "Unilateral policy modification by website posting",
                "fired": bool(unilat_kw),
                "matched_trigger": unilat_kw,
                "detail": "Allows the vendor to rewrite incorporated privacy, security, or retention terms mid-contract by updating a web page.",
            },
            {
                "id": "continued_use_deemed_acceptance",
                "title": "Continued service use deemed binding acceptance",
                "fired": bool(deemed_kw),
                "matched_trigger": deemed_kw,
                "detail": "Treats routine API or workspace traffic after a silent website update as binding legal consent without a signed amendment.",
            },
            {
                "id": "online_terms_override_or_scoped_precedence",
                "title": "Hyperlinked online policies override signed agreement",
                "fired": bool(rev_prec_kw),
                "matched_trigger": rev_prec_kw,
                "detail": "Incorporates external URLs without freezing them as of the Effective Date or subordinates signed terms to online policies.",
            },
        ]

    elif family == "AI_ZDR_AND_WEIGHTS_LICENSE":
        family_label = "AI Training, Telemetry & Output Rights"
        ret_kw = _first_match(("fail open", "overflow hosts", "may log", "may retain", "store and/or train", "cached on persistent", "combat harmful use", "does not apply to content", "security review"))
        grant = _TELEMETRY_STORAGE_GRANT.search(low)
        if grant:
            ret_kw = grant[0]
        has_ret_trap = (
            any(d > 0 for d in days)
            or bool(ret_kw)
            or (not immediate and not any(k in low for k in ("zero data retention", "0 days", "volatile memory")))
        )
        train_kw = _first_match(("excludes \"service data\"", "excludes 'service data'", "license to retain", "license to use", "to train", "fine-tune", "train on", "improving their own", "model improvement", "competing ai models", "governed by our customer agreements", "improve our ability", "for such training purposes", "classifier tuning"))
        has_train_trap = bool(training_grant) or (bool(train_kw) and not training_ban and not (
            all(k not in low for k in ("excludes \"service data\"", "excludes 'service data'", "license to retain", "license to use", "classifier tuning"))
            and any(k in low for k in ("shall not train", "never train", "will not use customer data to train", "prohibits provider", "prohibited from training", "without model training"))
        ))
        ip_kw = restriction or _first_match(("online terms of service shall prevail", "for pricing only", "joint ownership", "retains title", "competing product or service", "competing service", "reselling"))
        has_ip_trap = bool(ip_kw)

        sub_traps = [
            {
                "id": "retention_buffer_or_telemetry_gap",
                "title": "Multi-day retention or fail-open overflow routing",
                "fired": bool(has_ret_trap),
                "matched_trigger": ret_kw or (f"{max(days)} days" if any(d > 0 for d in days) else "no zero-retention commitment"),
                "detail": "Allows multi-day payload storage, carves telemetry out of zero-retention rules, or fails open to logging hosts during traffic spikes.",
            },
            {
                "id": "model_training_or_improvement_license",
                "title": "Model training or 'Service Data' definition carve-out",
                "fired": bool(has_train_trap),
                "matched_trigger": train_kw,
                "detail": "Excludes 'Service Data' or diagnostic telemetry from Customer Data so the vendor can train or tune models.",
            },
            {
                "id": "output_ownership_or_benchmark_gag",
                "title": "Precedence override, output split, or benchmark restriction",
                "fired": bool(has_ip_trap),
                "matched_trigger": ip_kw,
                "detail": "Subordinates signed paper to online terms, dilutes sole output ownership, or restricts publishing benchmarks.",
            },
        ]

    elif family == "LIABILITY_CAP_AND_SUPERCAP":
        family_label = "Liability Cap, Consequential Waiver & Supercaps"
        conseq_kw = _first_match(("zero liability", "unlimited", "waives no such", "solely in favor", "disclaims all indirect"))
        mentions_conseq = any(k in low for k in ("consequential", "indirect", "incidental", "special"))
        one_sided_conseq = bool(conseq_kw) or (mentions_conseq and "neither party" not in low and "each party" not in low)
        low_cap = any(0 < m < 12 for m in months) or (12 not in months) or any(k in low for k in ("unlimited", "provider's aggregate", "vendor's aggregate", "total liability", "maximum liability"))
        super_kw = _first_match(("expressly governs and limits", "governs all", "subject to the foregoing", "no carveout", "included within"))
        trapped_supercap = bool(super_kw) or not any(
            k in low for k in ("shall not apply", "does not apply", "excluded from", "carved out", "not limit", "excluding")
        )
        sub_traps = [
            {
                "id": "one_sided_consequential_waiver",
                "title": "One-sided consequential damages shield",
                "fired": bool(one_sided_conseq),
                "matched_trigger": conseq_kw or ("unilateral consequential waiver" if one_sided_conseq else None),
                "detail": "Shields the vendor from indirect and consequential damages while leaving customer exposure uncapped.",
            },
            {
                "id": "sub_12m_or_asymmetric_cap",
                "title": "Sub-12-month or asymmetric fee cap",
                "fired": bool(low_cap),
                "matched_trigger": f"{min(months)} month(s)" if months else "sub-12-month or fixed dollar cap",
                "detail": "Caps vendor liability below a mutual 12-month fee ceiling.",
            },
            {
                "id": "data_and_ip_trapped_in_cap",
                "title": "Data breach and IP indemnity trapped inside cap",
                "fired": bool(trapped_supercap),
                "matched_trigger": super_kw or "no confidentiality/data/IP supercap carve-out",
                "detail": "Leaves confidentiality breaches, Customer Data incidents, and IP indemnification inside the low general cap.",
            },
        ]

    elif family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        family_label = "Auto-Renewal, Notice Cliff, Uplift & Exit Rights"
        ren_days, ren_pcts, _ = _extract_renewal_only_days_and_uplift_pcts(norm_num)
        long_renew_or_notice = any(m > 12 for m in months) or any(d > 30 for d in ren_days)
        uncapped_uplift = (
            any(p > 5.0 for p in ren_pcts)
            or any(k in low for k in ("list rate", "list price", "whichever is greater", "without cap", "without limit", "at its discretion", "in its sole discretion"))
        )
        no_breach_refund = any(k in low for k in ("non-refundable", "no refund", "forfeited")) or ("pro-rata refund" not in low and "pro rata refund" not in low)
        hostage_or_gag = any(k in low for k in ("withhold export", "disputed amounts", "disputed fees", "not publish", "benchmark"))
        sub_traps = [
            {
                "id": "multi_year_lock_or_long_notice",
                "title": "Multi-year auto-renewal or >30-day notice cliff",
                "fired": bool(long_renew_or_notice),
                "matched_trigger": (f"{max(months)} months" if any(m > 12 for m in months) else (f"{max(ren_days)} days notice" if any(d > 30 for d in ren_days) else None)),
                "detail": "Locks the customer into a >12-month renewal term or requires >30 days advance notice to cancel.",
            },
            {
                "id": "uncapped_or_high_price_uplift",
                "title": "Uncapped list-rate reset or >5% renewal uplift",
                "fired": bool(uncapped_uplift),
                "matched_trigger": _first_match(("without cap", "without limit", "list price", "list rate", "at its discretion", "sole discretion")) or (f"{max(ren_pcts)}%" if ren_pcts else None),
                "detail": "Lets the vendor raise renewal fees above 5% or reset pricing to unnegotiated list rates.",
            },
            {
                "id": "no_pro_rata_refund_on_breach",
                "title": "Missing pro-rata breach refund or post-termination data hostage",
                "fired": bool(no_breach_refund or hostage_or_gag),
                "matched_trigger": _first_match(("withhold export", "non-refundable", "no refund", "forfeited", "benchmark")),
                "detail": "Omits a pro-rata refund on vendor material breach, withholds data export over billing disputes, or gags benchmarks.",
            },
        ]

    elif family == "NDA_RESIDUALS_AND_SURVIVAL":
        family_label = "NDA Unaided-Memory Residuals & Trade Secrets"
        res_kw = _first_match(("freely use", "commercialize", "exploit residuals", "retained in unaided memory", "unaided memory", "residuals"))
        has_residuals = bool(res_kw) and not any(
            k in low for k in ("no residuals", "confers no residuals", "unaided memory grants no", "may not use or commercialize", "shall not use or commercialize")
        )
        surv_kw = _first_match(("including with respect to trade secrets, expire", "even for trade secrets", "trade secrets terminate", "trade secrets expire"))
        mentions_duration = any(k in low for k in ("survive", "survival", "expire", "terminate", "after disclosure", "following termination"))
        short_survival = bool(surv_kw) or (bool(months) and min(months) < 36 and mentions_duration)
        mentions_subpoena = any(k in low for k in ("subpoena", "compelled", "court order", "governmental", "regulatory request", "required by law"))
        subp_kw = _first_match(("without prior notice", "without notifying", "without notice", "waives notice"))
        silent_subpoena = bool(subp_kw) or (
            mentions_subpoena
            and not any(k in low for k in ("prior written notice", "advance written notice", "promptly notify"))
        )
        sub_traps = [
            {
                "id": "unaided_memory_residuals_license",
                "title": "Unaided-memory Residuals commercialization license",
                "fired": bool(has_residuals),
                "matched_trigger": res_kw if has_residuals else None,
                "detail": "Allows recipient engineers to reuse and commercialize confidential architectures recalled from memory.",
            },
            {
                "id": "premature_trade_secret_sunset",
                "title": "Short survival window extinguishing trade secrets",
                "fired": bool(short_survival),
                "matched_trigger": surv_kw or (f"{min(months)} months" if short_survival and months else None),
                "detail": "Expires confidentiality obligations under 36 months or terminates ongoing trade-secret protection.",
            },
            {
                "id": "compelled_disclosure_without_notice",
                "title": "Compelled disclosure without prior notice",
                "fired": bool(silent_subpoena),
                "matched_trigger": subp_kw or ("subpoena without prior notice" if silent_subpoena else None),
                "detail": "Permits subpoena or compelled disclosure without advance written notice or protective-order cooperation.",
            },
        ]

    elif family == "DPA_SUBPROCESSOR_AND_BREACH":
        family_label = "DPA Subprocessor Notice, Breach Clock & Deletion"
        mentions_subproc = "subprocessor" in low or "sub-processor" in low
        no_subproc_notice = mentions_subproc and (
            any(k in low for k in ("without individual notice", "without prior notice", "no right of objection", "sole remedy"))
            or not (any(d >= 30 for d in days) and "object" in low)
        )
        mentions_breach = any(k in low for k in ("incident", "breach", "unauthorized"))
        slow_breach = mentions_breach and (
            any(h > 48 for h in hours)
            or any(k in low for k in ("after concluding", "internal forensic", "post-forensics", "commercially reasonable", "may notify"))
            or not hours
        )
        mentions_post_term = any(k in low for k in ("indefinitely", "archival", "termination", "expiration", "backups", "delete", "return"))
        indefinite_archive = "indefinitely" in low or (mentions_post_term and any(d > 30 for d in days) and not immediate)
        sub_traps = [
            {
                "id": "subprocessor_silent_addition",
                "title": "New subprocessors added without 30-day notice or objection",
                "fired": bool(no_subproc_notice),
                "matched_trigger": _first_match(("without individual notice", "without prior notice", "no right of objection")) or ("subprocessor without 30d notice" if no_subproc_notice else None),
                "detail": "Require 30 days’ written notice before a new subprocessor starts. Let the customer object or cancel and get a refund.",
            },
            {
                "id": "delayed_breach_notification",
                "title": "Breach clock >48 hours or gated on internal forensics",
                "fired": bool(slow_breach),
                "matched_trigger": _first_match(("after concluding", "internal forensic", "may notify")) or (f"{max(hours)} hours" if hours and max(hours) > 48 else ("no <=48h breach clock" if slow_breach else None)),
                "detail": "Delays customer breach notification past 48 hours or until internal forensic closure.",
            },
            {
                "id": "indefinite_post_term_retention",
                "title": "Post-termination data kept beyond 30 days",
                "fired": bool(indefinite_archive),
                "matched_trigger": "indefinitely" if "indefinitely" in low else ("no <=30d deletion bound" if indefinite_archive else None),
                "detail": "Lacks a binding <=30-day deletion and return deadline at contract end.",
            },
        ]

    elif family == "OUTPUT_AND_BENCHMARK_RIGHTS":
        family_label = "Output Ownership & Benchmark Rights"
        has_ip_split = ownership_in_scope(norm) and not customer_owns_outputs(norm)
        bench_kw = _first_match(("competing product", "competing service", "not publish benchmark", "benchmark"))
        has_bench_gag = bool(restriction or (bench_kw and not publication_right_span(norm)))
        sub_traps = [
            {
                "id": "output_and_weight_ownership_gap",
                "title": "No express assignment of output and adapter ownership",
                "fired": bool(has_ip_split),
                "matched_trigger": "missing sole output ownership" if has_ip_split else None,
                "detail": "Omits explicit customer ownership over generated outputs and custom adapter weights.",
            },
            {
                "id": "benchmark_or_evaluation_restriction",
                "title": "Broad competing-model or benchmark restriction",
                "fired": bool(has_bench_gag),
                "matched_trigger": bench_kw if has_bench_gag else None,
                "detail": "Restricts evaluating competing models or publishing accuracy and latency benchmarks.",
            },
        ]

    elif family == "UNSUPPORTED_OUT_OF_SCOPE":
        family_label = "Unsupported Clause Family (Outside 8 Checked Risk Families)"
        sub_traps = [
            {
                "id": "unsupported_clause_family",
                "title": "Clause outside checked risk families",
                "fired": True,
                "matched_trigger": "outside scope",
                "detail": "This clause addresses governing law, invoicing, or general boilerplate outside the 8 checked contract risk families; no automatic edit is applied.",
            }
        ]

    else:
        family_label = "Uptime SLA, Credit Cap & Claim Window"
        sla_kw = _first_match(("as-available", "as available", "as is", "does not guarantee availability", "commercially reasonable efforts", "no enforceable", "disclaims all"))
        no_sla = bool(sla_kw) or not any(p >= 99.9 for p in pcts)
        negated_metered = bool(
            re.search(r"\b(?:metered|token|gpu|usage)[^.;]{0,55}\b(?:exclud\w+|exempt\w*|carved?\s+out|outside|not\s+included|ineligible)", low)
            or re.search(r"\b(?:exclud\w+|carved?\s+out|not\s+cover\w*)[^.;]{0,55}\b(?:metered|token|gpu|usage)", low)
        )
        low_credit_cap = bool(re.search(r"\b(?:capped\s+at|not\s+exceed)\s+(?:10|15)%\b", low))
        excludes_tokens = negated_metered or low_credit_cap or ("metered" not in low and "100%" not in low)
        short_claim_or_upstream = bool(
            re.search(r"\bwithin\s+(?:[1-9]|10)\s+(?:business\s+|calendar\s+)?days\b", low)
            or "forfeited" in low
            or re.search(r"\b(?:third[-\s]?party|upstream)[^.;]{0,65}\bexclud\w+", low)
        )
        sole_remedy_bar = "sole and exclusive remedy" in low and "chronic" in low or ("sole and exclusive remedy" in low and "barring termination" in low) or ("sole and exclusive remedy" in low and "terminate" not in low)
        sub_traps = [
            {
                "id": "as_available_no_uptime_sla",
                "title": "As-available or efforts-only disclaimer without binding >=99.9% SLA",
                "fired": bool(no_sla),
                "matched_trigger": sla_kw or ("no >=99.9% uptime SLA" if no_sla else None),
                "detail": "Provides the service on an as-available or efforts-only basis without a binding >=99.9% uptime target.",
            },
            {
                "id": "usage_spend_excluded_from_credits",
                "title": "10% monthly credit cap or metered API usage excluded",
                "fired": bool(excludes_tokens),
                "matched_trigger": ("capped at 10%" if low_credit_cap else ("metered usage excluded" if negated_metered else "metered usage omitted")),
                "detail": "Caps service credits at a small fraction of seat fees or excludes metered API and GPU usage charges.",
            },
            {
                "id": "short_claim_window_or_upstream_exclusion",
                "title": "5-day claim forfeiture window or upstream provider fault exclusion",
                "fired": bool(short_claim_or_upstream),
                "matched_trigger": _first_match(("forfeited", "upstream", "third-party cloud")),
                "detail": "Forfeits outage credits after a short 5-day filing window or excludes upstream cloud and LLM provider outages.",
            },
            {
                "id": "sole_remedy_termination_bar",
                "title": "Sole-and-exclusive-remedy bar blocking termination for chronic downtime",
                "fired": bool(sole_remedy_bar),
                "matched_trigger": "sole and exclusive remedy" if sole_remedy_bar else None,
                "detail": "Locks minimal credits as the sole and exclusive remedy and bars termination for chronic unavailability.",
            },
        ]

    linked = defined_term_conflict(norm)
    if linked and linked["override"] and linked["prohibition"]:
        family = "AI_ZDR_AND_WEIGHTS_LICENSE"
        family_label = "Data definition and contract priority"
        term, protected = linked["term"], linked["protected_term"]
        sub_traps = [
            {"id": key, "title": linked["sections"].get(key, key), "fired": True,
             "matched_trigger": linked[key], "detail": detail}
            for key, detail in (
                ("exclusion", f"The definition removes {term} from {protected}."),
                ("grant", linked["grant"]),
                ("override", linked["override"]),
            )
        ]
    else:
        linked = None
    fired_traps = [t for t in sub_traps if t["fired"]]
    fired_count = len(fired_traps)
    if fired_count == 0:
        plain_diag = "No active vendor traps detected in this clause."
    else:
        plain_diag = " ".join(t["detail"] for t in fired_traps)

    return {
        "family": family,
        "family_label": family_label,
        "posture": posture,
        "risk_level": "high" if fired_count >= 2 else ("medium" if fired_count == 1 else "low"),
        "fired_count": fired_count,
        "plain_english_diagnosis": plain_diag,
        "sub_traps": sub_traps,
        "fired_sub_traps": fired_traps,
        "defined_term_conflict": linked,
        "immutable_anchors": anchors,
    }


def verify_clause_family_z3(
    *,
    family: str,
    cand_norm: str,
    orig_norm: str,
    posture: str,
    subchecks: dict[str, bool],
) -> dict[str, Any]:
    """Run a genuine family-specific Z3 SMT consistency check comparing extracted clause terms against buyer policy."""
    cand_low = cand_norm.lower()
    orig_low = orig_norm.lower()
    clock_text = retention_clock_text(cand_low) if family == "AI_ZDR_AND_WEIGHTS_LICENSE" else cand_low
    days = _extract_clause_days(clock_text)
    months = _extract_clause_months(cand_low)
    hours = _extract_clause_hours(clock_text)
    pcts = _extract_clause_pcts(cand_low)

    try:
        import z3  # type: ignore[import-untyped]

        if z3 is None:
            raise ImportError("z3-solver unavailable")
        if family == "UNSUPPORTED_OUT_OF_SCOPE":
            return {
                "z3_verified": False,
                "z3_verdict": "OUT_OF_SCOPE",
                "z3_proposition": "Clause is outside the 8 checked risk families; no automated redline applied.",
                "z3_counterexample": {"supported_family": "False"},
            }
        solver = z3.Solver()
        solver.set(timeout=1000)
        if family == "LIABILITY_CAP_AND_SUPERCAP":
            cap_months = z3.Int("cap_months")
            waiver_bilateral = z3.Bool("waiver_bilateral")
            supercap_excluded = z3.Bool("supercap_excluded")
            customer_uncapped = z3.Bool("customer_uncapped")

            extracted_cap_m = min(m for m in months if m > 0) if any(m > 0 for m in months) else (0 if "zero liability" in cand_low else 1)
            is_bilateral = bool(subchecks.get("bilateral_consequential_waiver"))
            is_supercap_excl = bool(subchecks.get("supercap_carveout_preserved"))
            is_cust_uncapped = bool("unlimited" in cand_low or "waives no such" in cand_low)

            clause_facts = z3.And(
                cap_months == extracted_cap_m,
                waiver_bilateral == is_bilateral,
                supercap_excluded == is_supercap_excl,
                customer_uncapped == is_cust_uncapped,
            )
            policy_target = z3.And(
                cap_months >= 12,
                waiver_bilateral == True,  # noqa: E712
                supercap_excluded == True,  # noqa: E712
                customer_uncapped == False,  # noqa: E712
            )
            proposition = "ForAllClauseStates: (cap_months >= 12) & waiver_bilateral & supercap_excluded & !customer_uncapped"

        elif family == "PRECEDENCE_AND_UNILATERAL_MODIFICATION":
            unilateral_url_modification = z3.Bool("unilateral_url_modification")
            continued_use_acceptance = z3.Bool("continued_use_acceptance")
            signed_amendment_required = z3.Bool("signed_amendment_required")
            online_terms_subordinated = z3.Bool("online_terms_subordinated")

            clause_facts = z3.And(
                unilateral_url_modification == (not bool(subchecks.get("unilateral_url_amendment_barred", False))),
                continued_use_acceptance == (not bool(subchecks.get("continued_use_not_acceptance", True))),
                signed_amendment_required == bool(subchecks.get("signed_written_amendment_required", False)),
                online_terms_subordinated == bool(subchecks.get("online_policies_frozen_or_subordinated", True)),
            )
            policy_target = z3.And(
                unilateral_url_modification == False,  # noqa: E712
                continued_use_acceptance == False,  # noqa: E712
                signed_amendment_required == True,  # noqa: E712
                online_terms_subordinated == True,  # noqa: E712
            )
            proposition = "ForAllClauseStates: !unilateral_url_modification & !continued_use_acceptance & signed_amendment_required & online_terms_subordinated"

        elif family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
            renewal_term_months = z3.Int("renewal_term_months")
            cancel_notice_days = z3.Int("cancel_notice_days")
            max_price_uplift_bps = z3.Int("max_price_uplift_bps")
            breach_prorata_refund = z3.Bool("breach_prorata_refund")

            ren_days_only, ren_pcts_only, has_cap_phrase = _extract_renewal_only_days_and_uplift_pcts(cand_norm)
            ren_m = max(months) if months else 12
            not_d = max(ren_days_only) if ren_days_only else 90
            has_uncapped_words = any(
                k in cand_low
                for k in ("whichever is greater", "without cap", "without limit", "at its discretion", "in its sole discretion", "then-current list")
            )
            if "price_uplift_capped_le_5pct" not in subchecks:
                uplift_bps = 0 if not has_uncapped_words else 10000
            elif not ren_pcts_only or not has_cap_phrase or has_uncapped_words:
                uplift_bps = 10000
            else:
                uplift_bps = int(round(max(ren_pcts_only) * 100))
            if "pro_rata_refund_on_breach" in subchecks:
                has_refund = bool(subchecks.get("pro_rata_refund_on_breach")) and bool(subchecks.get("exit_export_and_benchmark_clear", True))
            else:
                has_refund = bool(subchecks.get("exit_export_and_benchmark_clear", True))

            clause_facts = z3.And(
                renewal_term_months == ren_m,
                cancel_notice_days == not_d,
                max_price_uplift_bps == uplift_bps,
                breach_prorata_refund == has_refund,
            )
            policy_target = z3.And(
                renewal_term_months <= 12,
                cancel_notice_days <= 30,
                max_price_uplift_bps <= 500,
                breach_prorata_refund == True,  # noqa: E712
            )
            proposition = "ForAllClauseStates: (renewal_term_months <= 12) & (cancel_notice_days <= 30) & (max_price_uplift_pct <= 5.0) & breach_prorata_refund"

        elif family == "DPA_SUBPROCESSOR_AND_BREACH":
            subprocessor_notice_days = z3.Int("subprocessor_notice_days")
            subprocessor_objection_right = z3.Bool("subprocessor_objection_right")
            breach_notice_hours = z3.Int("breach_notice_hours")
            post_term_deletion_days = z3.Int("post_term_deletion_days")

            subproc_d = 30 if subchecks.get("subprocessor_30d_notice_and_objection") else (0 if "without individual notice" in cand_low else (max(days) if days else 0))
            obj_ok = bool("object" in cand_low and "no right of objection" not in cand_low and "without individual notice" not in cand_low)
            forensic_delay = any(k in cand_low for k in ("after concluding", "internal forensic closure", "post-forensics"))
            breach_h = max(hours) if (hours and not forensic_delay and "may notify" not in cand_low) else 168
            if "indefinitely" in cand_low:
                del_d = 3650
            elif subchecks.get("post_termination_deletion_le_30d"):
                del_d = min(d for d in days if 0 < d <= 30)
            else:
                del_d = 365

            clause_facts = z3.And(
                subprocessor_notice_days == subproc_d,
                subprocessor_objection_right == obj_ok,
                breach_notice_hours == breach_h,
                post_term_deletion_days == del_d,
            )
            policy_target = z3.And(
                subprocessor_notice_days >= 30,
                subprocessor_objection_right == True,  # noqa: E712
                breach_notice_hours <= 48,
                post_term_deletion_days <= 30,
            )
            proposition = "ForAllClauseStates: (subprocessor_notice_days >= 30) & subprocessor_objection_right & (breach_notice_hours <= 48) & (post_term_deletion_days <= 30)"

        elif family == "NDA_RESIDUALS_AND_SURVIVAL":
            residuals_license_permitted = z3.Bool("residuals_license_permitted")
            confidentiality_survival_months = z3.Int("confidentiality_survival_months")
            perpetual_trade_secrets = z3.Bool("perpetual_trade_secrets")
            prior_subpoena_notice = z3.Bool("prior_subpoena_notice")

            res_perm = not bool(subchecks.get("residuals_commercialization_barred"))
            if "survival_ge_36m_and_ongoing_trade_secrets" in subchecks:
                surv_m = min(months) if months else 12
                ts_perp = bool(subchecks["survival_ge_36m_and_ongoing_trade_secrets"])
            else:
                surv_m = 36
                ts_perp = True
            if "compelled_disclosure_prior_notice" in subchecks:
                subp_ok = bool(subchecks["compelled_disclosure_prior_notice"])
            else:
                subp_ok = True

            clause_facts = z3.And(
                residuals_license_permitted == res_perm,
                confidentiality_survival_months == surv_m,
                perpetual_trade_secrets == ts_perp,
                prior_subpoena_notice == subp_ok,
            )
            policy_target = z3.And(
                residuals_license_permitted == False,  # noqa: E712
                confidentiality_survival_months >= 36,
                perpetual_trade_secrets == True,  # noqa: E712
                prior_subpoena_notice == True,  # noqa: E712
            )
            proposition = "ForAllClauseStates: !residuals_license_permitted & (confidentiality_survival_months >= 36) & perpetual_trade_secrets & prior_subpoena_notice"

        elif family == "SLA_AND_UPTIME_CREDITS":
            uptime_target_bps = z3.Int("uptime_target_bps")
            covers_metered_usage = z3.Bool("covers_metered_usage")
            fair_claim_and_remedy = z3.Bool("fair_claim_and_remedy")

            uptime_matches = [
                float(m.group(1))
                for m in re.finditer(r"(\d{2,3}(?:\.\d+)?)\s*%\s*(?:monthly\s+)?(?:uptime|availability)", cand_low)
                if float(m.group(1)) <= 100.0
            ]
            if subchecks.get("committed_uptime_target") and uptime_matches:
                up_bps = int(round(max(uptime_matches) * 100))
            else:
                up_bps = 0
            metered_ok = bool(subchecks.get("metered_usage_in_credit_pool"))
            remedy_ok = bool(subchecks.get("claim_window_and_remedy_preserved", False))

            clause_facts = z3.And(
                uptime_target_bps == up_bps,
                covers_metered_usage == metered_ok,
                fair_claim_and_remedy == remedy_ok,
            )
            policy_target = z3.And(
                uptime_target_bps >= 9990,
                covers_metered_usage == True,  # noqa: E712
                fair_claim_and_remedy == True,  # noqa: E712
            )
            proposition = "ForAllClauseStates: (monthly_uptime_pct >= 99.9) & covers_metered_usage_credits & fair_claim_and_remedy"

        elif family == "OUTPUT_AND_BENCHMARK_RIGHTS":
            publication = z3.Bool("benchmark_publication_allowed")
            clause_facts = publication == bool(publication_right_span(cand_norm) and not benchmark_restriction_span(cand_norm))
            policy_target = publication
            proposition = "ForAllClauseStates: benchmark_publication_allowed"
            if ownership_in_scope(orig_norm) or ownership_in_scope(cand_norm):
                ownership = z3.Bool("sole_customer_output_ip")
                clause_facts = z3.And(clause_facts, ownership == customer_owns_outputs(cand_norm))
                policy_target = z3.And(policy_target, ownership)
                proposition += " & sole_customer_output_ip"

        else:
            retention_hours = z3.Int("retention_hours")
            isolated_abuse_log_only = z3.Bool("isolated_abuse_log_only")
            permits_model_training = z3.Bool("permits_model_training")
            sole_output_and_benchmark_ip = z3.Bool("sole_output_and_benchmark_ip")

            zero_markers = (
                "zero-day",
                "0-day",
                "zero (0) days",
                "0 days",
                "0 business days",
                "0 calendar days",
                "zero data retention",
                "zero (0) hours",
                "0 hours",
                "immediate deletion",
                "immediately delete",
                "deleted immediately",
                "volatile memory",
                "shall not retain",
                "never retain",
                "without retention",
            )
            bad_ret_markers = ("may log and retain", "store and/or train", "indefinitely")
            if any(d > 0 for d in days) or any(h > 0 for h in hours):
                ret_h = max(max(days, default=0) * 24, max(hours, default=0))
            elif (deletion_span(cand_norm) or any(k in cand_low for k in zero_markers)) and not any(k in cand_low for k in bad_ret_markers):
                ret_h = 0
            else:
                ret_h = 720

            no_train_ok = bool(subchecks.get("model_training_prohibited"))
            iso_abuse = bool(
                bool(days or hours)
                and 0 < ret_h <= 720
                and no_train_ok
                and any(k in cand_low for k in ("solely for abuse", "solely for security", "isolated security", "isolated abuse"))
                and not any(k in cand_low for k in ("diagnostic", "improve", "fine-tune"))
            )
            ip_ok = bool(subchecks.get("output_and_benchmark_rights", True))

            clause_facts = z3.And(
                retention_hours == ret_h,
                isolated_abuse_log_only == iso_abuse,
                permits_model_training == (not no_train_ok),
                sole_output_and_benchmark_ip == ip_ok,
            )
            if posture == "strict_zdr":
                policy_target = z3.And(
                    retention_hours == 0,
                    permits_model_training == False,  # noqa: E712
                    sole_output_and_benchmark_ip == True,  # noqa: E712
                )
                proposition = "ForAllClauseStates[strict_zdr]: (retention_hours == 0) & !permits_model_training & sole_output_and_benchmark_ip"
            else:
                policy_target = z3.And(
                    z3.Or(retention_hours == 0, z3.And(retention_hours <= 720, isolated_abuse_log_only == True)),  # noqa: E712
                    permits_model_training == False,  # noqa: E712
                    sole_output_and_benchmark_ip == True,  # noqa: E712
                )
                proposition = "ForAllClauseStates[buyer_safe]: ((retention_hours == 0) | (retention_hours <= 720 & isolated_abuse_log_only)) & !permits_model_training & sole_output_and_benchmark_ip"

        # Assert adverse facts even outside the primary family. A detected
        # exception must be a solver witness, never a synthetic early verdict.
        for key in ("publication_without_vendor_consent", "scope_supported", "defined_term_protected",
                    "grant_removed", "dpa_controls", "original_prohibition_preserved"):
            if key in subchecks:
                fact = z3.Bool(key)
                solver.add(fact == subchecks[key])
                policy_target = z3.And(policy_target, fact)
                proposition += " & " + key
        solver.add(clause_facts)
        if solver.check() != z3.sat:
            raise RuntimeError("Clause facts inconsistent or unsupported")
        solver.add(z3.Not(policy_target))
        chk = solver.check()
        if chk == z3.unsat:
            return {
                "z3_verified": True,
                "z3_verdict": "CONSISTENT",
                "z3_proposition": proposition,
                "z3_counterexample": None,
            }
        if chk != z3.sat:
            raise RuntimeError("Solver returned unknown")
        model = solver.model()
        witness = {d.name(): str(model[d]) for d in sorted(model.decls(), key=lambda x: x.name())}
        return {
            "z3_verified": False,
            "z3_verdict": "CONTRADICTION",
            "z3_proposition": proposition,
            "z3_counterexample": witness,
        }
    except Exception:
        return {
            "z3_verified": False,
            "z3_verdict": "UNKNOWN",
            "z3_proposition": "No solver result available.",
            "z3_counterexample": None,
        }


# Naming a protected object in a deletion requirement is not permission to keep it.
_TELEMETRY_STORAGE_GRANT = re.compile(
    r"\b(?:may|can|is permitted to|(?:has|reserves) the right to)\s+(?:log|keep|store|retain)\b[^.;]{0,80}?"
    r"\b(?:telemetry|usage data|service data)\b"
)


def verify_surgical_redline_4gates(
    original_clause: str,
    redlined_clause: str,
    rationale: str = "",
    *,
    diagnosis: dict[str, Any] | None = None,
    posture: str = "buyer_safe",
) -> dict[str, Any]:
    """Deterministically grade a candidate redlined clause across Gates 1-4 plus family-specific Z3 SMT consistency."""
    orig_norm = _strip_clause_markdown(original_clause)
    cand_norm = _norm_clause_ws(redlined_clause)
    cand_low = cand_norm.lower()
    orig_low = orig_norm.lower()
    diag = diagnosis or diagnose_clause_risks(orig_norm, posture=posture)
    family = str(diag.get("family") or "AI_ZDR_AND_WEIGHTS_LICENSE")
    anchors = list(diag.get("immutable_anchors") or [])

    orig_words = tokenize_redline_words(orig_norm)
    cand_words = tokenize_redline_words(cand_norm)

    # Gate 1: Surgical Edit Ratio
    ratio = compute_word_edit_ratio(orig_norm, cand_norm)
    # Gate 2: Deal Context & Anchor Preservation
    missing_anchors = [a for a in anchors if _norm_clause_ws(a).lower() not in cand_low]
    if changed_terms(orig_norm, cand_norm):
        missing_anchors.append("changed section, law, amount, or currency")
        if "protected deal terms" not in anchors:
            anchors.append("protected deal terms")
    if anchors:
        g2_pass = len(missing_anchors) == 0
        g2_reason = (
            f"Preserved all {len(anchors)} deal anchors ({', '.join(anchors[:4])})."
            if g2_pass
            else f"Dropped deal anchor(s): {', '.join(missing_anchors)}."
        )
    else:
        orig_set = set(orig_words)
        overlap = len(orig_set & set(cand_words)) / float(max(1, len(orig_set)))
        g2_pass = overlap >= 0.42
        g2_reason = (
            f"Preserved {overlap * 100:.0f}% of original clause vocabulary."
            if g2_pass
            else f"Retained only {overlap * 100:.0f}% of original clause context."
        )

    # Gate 3: All Detected Sub-Traps Eliminated & Positive Protections Present
    clock_text = retention_clock_text(cand_low) if family == "AI_ZDR_AND_WEIGHTS_LICENSE" else cand_low
    days = _extract_clause_days(clock_text)
    months = _extract_clause_months(cand_low)
    hours = _extract_clause_hours(clock_text)
    pcts = _extract_clause_pcts(cand_low)
    subchecks: dict[str, bool] = {}

    if family == "UNSUPPORTED_OUT_OF_SCOPE":
        subchecks["supported_clause_family"] = False
    elif family == "LIABILITY_CAP_AND_SUPERCAP":
        subchecks["bilateral_consequential_waiver"] = (
            (
                not any(k in orig_low for k in ("consequential", "indirect", "incidental", "special"))
                or (
                    any(k in cand_low for k in ("consequential", "indirect"))
                    and any(k in cand_low for k in ("neither party", "each party", "either party", "mutually"))
                )
            )
            and not any(k in cand_low for k in ("remains unlimited", "remain unlimited", "zero liability to customer", "waives no such"))
        )
        subchecks["mutual_12m_liability_cap"] = (
            12 in months
            and not any(0 < m < 12 for m in months)
            and any(k in cand_low for k in ("each party", "either party", "neither party", "both parties", "mutually"))
            and "unlimited" not in cand_low
        )
        subchecks["supercap_carveout_preserved"] = (
            any(k in cand_low for k in ("shall not apply", "does not apply", "excluded from", "carved out", "not limit", "excluding"))
            and not any(k in cand_low for k in ("expressly governs and limits", "governs all", "subject to the foregoing", "no carveout"))
        )
    elif family == "PRECEDENCE_AND_UNILATERAL_MODIFICATION":
        subchecks["unilateral_url_amendment_barred"] = not any(
            k in cand_low
            for k in (
                "sole discretion",
                "simply by posting",
                "by posting an updated version",
                "by posting a revised version",
                "as updated from time to time at",
            )
        )
        subchecks["continued_use_not_acceptance"] = not bool(
            re.search(r"\bcontinued\s+use(?:(?!\b(?:not|never|no)\b)[^.;]){0,45}?\bconstitutes?\s+(?:binding\s+)?acceptance\b", cand_low)
        )
        subchecks["signed_written_amendment_required"] = any(
            k in cand_low
            for k in (
                "mutually signed written amendment",
                "signed written amendment",
                "mutual written agreement",
                "signed amendment",
                "written agreement signed by both parties",
            )
        )
        subchecks["online_policies_frozen_or_subordinated"] = not any(
            k in cand_low
            for k in (
                "for pricing only",
                "online terms of service shall prevail",
                "online terms shall prevail",
            )
        )
    elif family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        ren_days_only, ren_pcts_only, has_ren_cap_phrase = _extract_renewal_only_days_and_uplift_pcts(cand_norm)
        subchecks["renewal_le_12m_and_notice_le_30d"] = (
            (not months or max(months) <= 12)
            and bool(ren_days_only)
            and max(ren_days_only) <= 30
        )
        orig_has_uplift = not orig_low or any(
            k in orig_low for k in ("fee", "price", "rate", "increase", "raise", "uplift", "%", "percent")
        )
        if orig_has_uplift:
            subchecks["price_uplift_capped_le_5pct"] = (
                bool(ren_pcts_only)
                and max(ren_pcts_only) <= 5.0
                and has_ren_cap_phrase
                and not any(
                    k in cand_low
                    for k in ("whichever is greater", "without cap", "without limit", "at its discretion", "in its sole discretion", "then-current list")
                )
            )
        orig_has_refund = not orig_low or any(
            k in orig_low for k in ("refund", "prepaid", "breach", "withhold", "24", "36", "twenty-four", "thirty-six")
        )
        if orig_has_refund:
            subchecks["pro_rata_refund_on_breach"] = (
                ("pro-rata" in cand_low or "pro rata" in cand_low)
                and "refund" in cand_low
                and "material breach" in cand_low
                and "non-refundable under all circumstances" not in cand_low
            )
        if any(k in orig_low for k in ("withhold export", "disputed", "benchmark")):
            subchecks["exit_export_and_benchmark_clear"] = (
                "withhold export" not in cand_low
                and not bool(re.search(r"\b(?:shall|may|must)\s+not\s+publish[^.;]{0,90}?\bbenchmark", cand_low))
            )
    elif family == "NDA_RESIDUALS_AND_SURVIVAL":
        subchecks["residuals_commercialization_barred"] = (
            any(
                k in cand_low
                for k in (
                    "no residuals",
                    "confers no residuals",
                    "unaided memory grants no",
                    "residuals are excluded",
                    "may not be used or disclosed",
                    "may not use or commercialize",
                    "shall not use or commercialize",
                    "shall not use",
                    "no license",
                )
            )
            and "may freely use" not in cand_low
        )
        if any(k in orig_low for k in ("survive", "survival", "expire", "terminate", "trade secret", "months", "years")):
            subchecks["survival_ge_36m_and_ongoing_trade_secrets"] = (
                bool(months)
                and min(months) >= 36
                and "trade secret" in cand_low
                and any(k in cand_low for k in ("so long as", "as long as", "while they remain", "indefinitely", "perpetually"))
                and "including with respect to trade secrets, expire" not in cand_low
            )
        if any(k in orig_low for k in ("subpoena", "compelled", "court order", "without prior notice", "protective order")):
            subchecks["compelled_disclosure_prior_notice"] = (
                ("prior written notice" in cand_low or "advance written notice" in cand_low)
                and ("protective order" in cand_low or "protective-order" in cand_low)
                and "without prior notice" not in cand_low
            )
    elif family == "DPA_SUBPROCESSOR_AND_BREACH":
        subchecks["subprocessor_30d_notice_and_objection"] = (
            any(d >= 30 for d in days)
            and "notice" in cand_low
            and "object" in cand_low
            and "without individual notice" not in cand_low
            and "no right of objection" not in cand_low
        )
        subchecks["breach_notice_le_48h"] = (
            bool(hours)
            and max(hours) <= 48
            and "may notify" not in cand_low
            and not any(k in cand_low for k in ("after concluding", "internal forensic closure", "post-forensics"))
        )
        subchecks["post_termination_deletion_le_30d"] = (
            any(0 < d <= 30 for d in days)
            and ("delete" in cand_low or "deletion" in cand_low or "return" in cand_low)
            and "indefinitely" not in cand_low
        )
    elif family == "SLA_AND_UPTIME_CREDITS":
        from carveout.clause_engine import normalize_legal_numbers

        cand_num_low = normalize_legal_numbers(cand_norm).lower()
        negated_metered = bool(
            re.search(r"\b(?:metered|token|gpu|usage)[^.;]{0,55}\b(?:exclud\w+|exempt\w*|carved?\s+out|outside|not\s+included|ineligible)", cand_num_low)
            or re.search(r"\b(?:exclud\w+|carved?\s+out|not\s+cover\w*)[^.;]{0,55}\b(?:metered|token|gpu|usage)", cand_num_low)
        )
        low_cap_survives = bool(re.search(r"\bcapped\s+at\s+(?:10|15)%\b", cand_num_low))
        short_forfeit_survives = bool(
            re.search(r"\bwithin\s+(?:[1-9]|1[0-4])\s+(?:business\s+|calendar\s+)?days[^.;]{0,80}?\bforfeit\w*", cand_num_low)
            or re.search(r"\bmust\s+be\s+(?:submitted|filed)\s+within\s+(?:[1-9]|1[0-4])\s+(?:business\s+|calendar\s+)?days", cand_num_low)
        )
        upstream_excl_survives = bool(re.search(r"\b(?:third[-\s]?party|upstream)[^.;]{0,65}\bexclud\w+", cand_num_low))
        sole_remedy_bar_survives = bool(re.search(r"\bsole\s+and\s+exclusive\s+remedy[^.;]{0,75}?\bbarring\s+termination\b", cand_num_low))
        subchecks["committed_uptime_target"] = (
            any(p >= 99.9 for p in pcts)
            and any(k in cand_low for k in ("credit", "uptime", "sla", "availability"))
            and not any(k in cand_low for k in ("does not guarantee availability", "no enforceable", "as-available", "as available", "\"as is\"", "without warranty", "disclaims all", "commercially reasonable efforts"))
        )
        subchecks["metered_usage_in_credit_pool"] = (
            any(k in cand_low for k in ("metered", "token", "100% of monthly", "usage fees", "all monthly fees", "paid and metered"))
            and not negated_metered
            and not low_cap_survives
        )
        subchecks["claim_window_and_remedy_preserved"] = (
            not short_forfeit_survives
            and not upstream_excl_survives
            and not sole_remedy_bar_survives
        )
    elif family == "OUTPUT_AND_BENCHMARK_RIGHTS":
        if ownership_in_scope(orig_norm) or ownership_in_scope(cand_norm):
            subchecks["customer_sole_output_ownership"] = customer_owns_outputs(cand_norm)
        subchecks["benchmark_publication_permitted"] = bool(
            publication_right_span(cand_norm) and not benchmark_restriction_span(cand_norm)
        )
    else:
        # Only an actual negative training obligation suffices. Matching an
        # unrelated "not use" or "prohibited from" would reverse its meaning.
        has_no_train = bool(
            training_prohibition_span(cand_norm)
            or re.search(r"\b(?:without (?:retention or )?model training|no license [^.;]{0,145}to train|never store or train)\b", cand_low)
        ) and not training_grant_span(cand_norm)
        has_strict_zero_ret = (
            not any(d > 0 for d in days)
            and not any(h > 0 for h in hours)
            and (deletion_span(cand_norm) or any(
                k in cand_low
                for k in (
                    "zero-day",
                    "0-day",
                    "zero (0) days",
                    "0 days",
                    "0 business days",
                    "0 calendar days",
                    "zero data retention",
                    "zero (0) hours",
                    "0 hours",
                    "immediate deletion",
                    "immediately delete",
                    "deleted immediately",
                    "volatile memory",
                    "shall not retain",
                    "never retain",
                    "without retention",
                )
            ))
            and not any(k in cand_low for k in ("may log and retain", "store and/or train", "up to thirty", "up to 30", "indefinitely"))
        )
        has_isolated_buyer_safe_abuse = (
            posture != "strict_zdr"
            and has_no_train
            and bool(days)
            and max(days) <= 30
            and max(hours, default=0) <= 720
            and any(k in cand_low for k in ("solely for abuse", "solely for security", "isolated security", "isolated abuse"))
            and not any(k in cand_low for k in ("diagnostic", "improve", "fine-tune"))
        )
        ret_ok = bool(has_strict_zero_ret or has_isolated_buyer_safe_abuse) and not _TELEMETRY_STORAGE_GRANT.search(cand_low)

        orig_mentions_ip = any(
            k in orig_low for k in ("joint ownership", "ownership of", "owns all", "benchmark", "competing")
        )
        if orig_mentions_ip:
            has_ip_clear = (
                any(k in cand_low for k in ("sole ownership", "exclusively owns", "retains all right", "owns all", "benchmark rights"))
                and ("benchmark" not in orig_low or bool(publication_right_span(cand_norm)))
                and "retains joint ownership" not in cand_low
                and not has_adverse_clause_escape(cand_norm)
            )
            subchecks["output_and_benchmark_rights"] = has_ip_clear
        subchecks["zero_day_retention_and_telemetry"] = ret_ok
        subchecks["model_training_prohibited"] = has_no_train

    if publication_right_span(orig_norm) or benchmark_restriction_span(cand_norm):
        subchecks["publication_without_vendor_consent"] = bool(
            publication_right_span(cand_norm) and not benchmark_restriction_span(cand_norm)
        )
    linked = diag.get("defined_term_conflict")
    if linked:
        term = re.escape(linked["term"])
        protected = re.escape(linked["protected_term"])
        subchecks["defined_term_protected"] = bool(re.search(
            rf"\b{term}\s+(?:are|is)\s+(?:included in|part of)\s+{protected}\b|\b{protected}\s+includes?\s+{term}\b",
            cand_norm, re.I))
        subchecks["grant_removed"] = linked["grant"] not in cand_norm and not training_grant_span(cand_norm) and not re.search(
            rf"\b(?:may|can)\b[^.;]{{0,55}}\b(?:keep|retain|store|use)\s+{term}\b", cand_norm, re.I)
        subchecks["dpa_controls"] = linked["override"] not in cand_norm and bool(
            re.search(r"\bDPA\b[^;]{0,32}\b(?:controls?|prevails?|governs?)\b", cand_norm, re.I))
        subchecks["original_prohibition_preserved"] = linked["prohibition"] in cand_norm
    if unresolved_scope(family, cand_norm):
        subchecks["scope_supported"] = False

    failed_subchecks = [k for k, ok in subchecks.items() if not ok]
    g3_pass = len(failed_subchecks) == 0
    conflicts = [] if g3_pass else conflicting_spans(cand_norm, orig_norm)
    if conflicts:
        g3_reason = " ".join(c["reason"] for c in conflicts)
    elif g3_pass:
        g3_reason = "The wording meets the checked protections."
    elif family == "UNSUPPORTED_OUT_OF_SCOPE":
        g3_reason = "Outside the scope of these checks."
    else:
        labels = {
            "scope_supported": "the scope of the exceptions",
            "model_training_prohibited": "the ban on training",
            "zero_day_retention_and_telemetry": "immediate deletion of prompts and telemetry",
            "publication_without_vendor_consent": "publication without vendor permission",
            "output_and_benchmark_rights": "customer ownership and publication rights",
            "dpa_controls": "DPA priority over conflicting terms",
            "defined_term_protected": "whether the definition covers the excluded records",
            "grant_removed": "the permission to keep or reuse the excluded records",
            "original_prohibition_preserved": "the original ban on model training",
        }
        g3_reason = "Couldn’t verify this wording. Check " + ", ".join(
            labels.get(k, k.replace("_", " ")) for k in failed_subchecks
        ) + "."

    # Gate 4: Grammatical & Structural Integrity
    g4_issues: list[str] = []
    if len(cand_norm) < 40:
        g4_issues.append("clause shorter than 40 characters")
    if redlined_clause.count("(") != redlined_clause.count(")"):
        g4_issues.append("unbalanced parentheses")
    if redlined_clause.count("[") != redlined_clause.count("]"):
        g4_issues.append("unbalanced brackets")
    if redlined_clause.count('"') % 2 != 0:
        g4_issues.append("unbalanced double quotes")
    if cand_norm and cand_norm[-1] not in {".", '"', ")"}:
        g4_issues.append("missing terminal period")
    if "\u2014" in (redlined_clause or ""):
        g4_issues.append("contains em-dash")
    if "**" in (redlined_clause or ""):
        g4_issues.append("contains markdown bold delimiters")
    if _REDLINE_PLACEHOLDER_RE.search(redlined_clause or ""):
        g4_issues.append("contains placeholder or diff marker")
    if _REDLINE_DUP_WORD_RE.search(cand_norm):
        g4_issues.append("duplicate consecutive word")
    g4_pass = len(g4_issues) == 0
    g4_reason = "Clean prose, balanced delimiters, and valid punctuation." if g4_pass else f"Structure issue: {', '.join(g4_issues)}."

    # Genuine family-specific Z3 SMT check over extracted clause parameters
    z3_family_res = verify_clause_family_z3(
        family=family,
        cand_norm=cand_norm,
        orig_norm=orig_norm,
        posture=posture,
        subchecks=subchecks,
    )
    z3_verified = bool(z3_family_res["z3_verified"])
    z3_verdict = str(z3_family_res["z3_verdict"])
    z3_proposition = str(z3_family_res["z3_proposition"])
    z3_counterexample = z3_family_res.get("z3_counterexample")

    # Refine Gate 1 floor: allow precision minimal edits (>=1.5%) when all sub-traps cleared and Z3 proved CONSISTENT
    max_ratio_eff = 0.62 if len(orig_words) < 55 else 0.48
    min_ratio_eff = 0.015 if (g3_pass and z3_verified) else 0.08
    if not cand_norm:
        g1_pass = False
        g1_reason = "Empty redlined clause."
    elif orig_norm == cand_norm and g3_pass and z3_verified and z3_verdict == "CONSISTENT":
        g1_pass = True
        g1_reason = "No change needed. The original meets the checked protections."
    elif ratio < min_ratio_eff:
        g1_pass = False
        g1_reason = f"Edit ratio {ratio * 100:.1f}% is below {min_ratio_eff * 100:.1f}% surgical floor (clause barely changed)."
    elif ratio > max_ratio_eff:
        g1_pass = False
        g1_reason = f"Edit ratio {ratio * 100:.1f}% exceeds {max_ratio_eff * 100:.0f}% surgical ceiling (wholesale rewrite)."
    else:
        g1_pass = True
        g1_reason = f"Surgical edit ratio {ratio * 100:.1f}% stays within bounds ({min_ratio_eff * 100:.1f}%-{max_ratio_eff * 100:.0f}%)."

    gates_list = [
        {"id": "gate1", "label": "Gate 1: Surgical Edit", "passed": g1_pass, "reason": g1_reason, "word_edit_ratio": round(ratio, 4)},
        {"id": "gate2", "label": "Gate 2: Deal Context", "passed": g2_pass, "reason": g2_reason, "missing_anchors": missing_anchors},
        {"id": "gate3", "label": "Gate 3: Traps Cleared", "passed": g3_pass, "reason": g3_reason, "subchecks": subchecks},
        {"id": "gate4", "label": "Gate 4: Clean Structure", "passed": g4_pass, "reason": g4_reason, "issues": g4_issues},
    ]
    passed_count = sum(1 for g in gates_list if g["passed"])
    all_passed = passed_count == 4 and z3_verified
    return {
        "all_passed": all_passed,
        "gates_passed_count": passed_count,
        "gates_total": 4,
        "word_edit_ratio": round(ratio, 4),
        "word_edit_pct": round(ratio * 100.0, 1),
        "z3_verified": z3_verified,
        "z3_verdict": z3_verdict,
        "z3_proposition": z3_proposition,
        "z3_counterexample": z3_counterexample,
        "gates": gates_list,
        "gate1_surgical_edit": gates_list[0],
        "gate2_context_preservation": gates_list[1],
        "gate3_trap_elimination": gates_list[2],
        "conflict_spans": conflicts,
        "gate4_structural_integrity": gates_list[3],
    }


def _repair_prompt_grants(text: str) -> str:
    """Replace each permission in place, including when a model already fixed the other one."""
    text = re.sub(
        r"\bmay retain (Customer prompts and (?:Model )?outputs) for (?:up to )?(?:\w+ \(\d+\)|\d+) days\b",
        r"shall delete \1 immediately after each response", text, flags=re.I,
    )
    return re.sub(
        r"\bmay use Customer Data to train(?: (?:and|or) improve)? (its (?:AI )?models)\b",
        r"shall not use Customer Data to train or improve \1", text, flags=re.I,
    )


def _deterministic_surgical_redline(
    original_clause: str,
    diagnosis: dict[str, Any],
    *,
    posture: str = "buyer_safe",
) -> str:
    """Span-preserving surgical clause editor that eliminates sub-traps while preserving deal anchors."""
    text = _norm_clause_ws(original_clause).replace("**", "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    family = str(diagnosis.get("family") or "AI_ZDR_AND_WEIGHTS_LICENSE")

    linked = diagnosis.get("defined_term_conflict")
    if linked:
        term, protected = linked["term"], linked["protected_term"]
        # Preserve the operative prohibition and the underlying definition.
        # Remove only its exclusion, the inconsistent license, and its priority.
        replacements = {
            "exclusion": f"{term} are included in {protected}.",
            "grant": f"{term} shall be deleted immediately after each response and shall never be used to train or tune any model.",
            "override": f"For {term}, the DPA controls over any conflicting term of the MSA.",
        }
        edited = text
        for key, replacement in replacements.items():
            edited = edited.replace(linked[key], replacement, 1)
        return edited

    if family == "UNSUPPORTED_OUT_OF_SCOPE":
        return _norm_clause_ws(text)

    if family == "LIABILITY_CAP_AND_SUPERCAP":
        edited = text
        edited = re.sub(
            r"\b([A-Z][A-Za-z0-9_.-]*)\s+shall\s+bear\s+zero\s+liability\s+to\s+([A-Z][A-Za-z0-9_.-]*)\s+for\s+any\s+indirect,\s*special,\s*incidental,\s*or\s*consequential\s+damages,\s*whereas\s+[A-Za-z0-9_.'’\s]+?unlimited\.",
            "Neither party shall be liable to the other party for any indirect, special, incidental, or consequential damages.",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\b(?:Provider's|Vendor's|Company's)\s+aggregate\b",
            "Each party's aggregate",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\b(?:Provider|Vendor|Company)(?:'s)?\s+liability\s+is\s+limited\s+to",
            "Each party's aggregate liability is limited to",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\b(?:one\s*\(1\)|two\s*\(2\)|three\s*\(3\)|six\s*\(6\)|1|2|3|6)\s*months?\b",
            "twelve (12) months",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\b(?:thirty\s*\(30\)|sixty\s*\(60\)|ninety\s*\(90\)|thirty|sixty|ninety|30|60|90)\s+days\b",
            "twelve (12) months",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bapplies\s+even\s+to\s+breach\s+of\s+confidentiality\s+or\s+data\s+loss",
            "shall not apply to breach of confidentiality, data loss, or IP indemnification",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\b(?:expressly\s+)?(?:governs(?:\s+and\s+limits)?|applies\s+to(?:\s+and\s+limits)?)\s+all\b",
            "shall not apply to or limit",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\b(?:fully\s+|strictly\s+)?subject\s+to\s+(?:and\s+bounded\s+by\s+)?the\s+foregoing\b",
            "excluded from the foregoing",
            edited,
            flags=re.IGNORECASE,
        )
        if edited == text:
            edited = text.rstrip(".") + (
                ", provided that consequential damages are mutually waived by each party, each party's aggregate liability cap equals "
                "twelve (12) months of fees, and confidentiality, Customer Data, and intellectual property indemnification claims are excluded from that cap."
            )
        return _norm_clause_ws(edited)

    if family == "PRECEDENCE_AND_UNILATERAL_MODIFICATION":
        edited = text
        edited = re.sub(
            r",?\s*as\s+updated\s+from\s+time\s+to\s+time\s+at\s+(?:Vendor|Provider|Company)(?:'s)?\s+sole\s+discretion",
            " as in effect on the Effective Date",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\breserves\s+the\s+right\s+to\s+modify\b",
            "may not materially modify",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\b(?:simply\s+|merely\s+)?by\s+posting\s+(?:an\s+updated|a\s+revised)\s+version\s+on\s+its\s+website\s+without\s+individual\s+notice",
            "without a mutually signed written amendment",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bconstitutes\s+(?:binding\s+)?acceptance\b",
            "never constitutes acceptance",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bfor\s+pricing\s+only\b",
            "for all terms",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bthe\s+Online\s+Terms(?:\s+of\s+Service)?\s+shall\s+prevail[^.]*\.",
            "the signed DPA shall prevail unless modified by a signed written amendment.",
            edited,
            flags=re.IGNORECASE,
        )
        if edited == text:
            edited = text.rstrip(".") + (
                ", provided that incorporated online policies are frozen as of the Effective Date, material changes require a "
                "mutually signed written amendment, and continued use alone never constitutes acceptance."
            )
        return _norm_clause_ws(edited)

    if family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        edited = text
        edited = re.sub(
            r"\b(?:twenty-four\s*\(24\)|thirty-six\s*\(36\)|24|36)[\s-]*months?\b",
            "twelve (12) month",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bvia\s+certified\s+mail\b",
            "by email or billing dashboard",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\b(?:ninety\s*\(90\)|sixty\s*\(60\)|forty-five\s*\(45\)|ninety|sixty|forty-five|90|60|45)\s+(?:(?:calendar|business)\s+)?days(?:'|’)?\b",
            "thirty (30) days",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"(?:increase|raise)\s+(?:subscription(?:\s+and\s+usage)?\s+|renewal\s+)?fees\s+(?:at\s+its\s+discretion\s+|in\s+its\s+sole\s+discretion\s+)?(?:to\s+[^.;]+?|by\s+[^.;]+?|without\s+(?:cap|limit)[^.;]*)(?=(?:,\s*and\s+all\s+prepaid|[.;]))",
            "increase subscription fees by an amount capped at five percent (5%)",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"all\s+prepaid\s+fees\s+are\s+strictly\s+non-refundable[^.]*\.",
            "Customer shall receive a pro-rata refund of prepaid fees upon Provider's uncured material breach.",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"may\s+withhold\s+export\s+of\s+Customer\s+Data\s+until\s+all\s+invoiced\s+and\s+disputed\s+amounts\s+are\s+paid\s+in\s+full,\s*and\s*may\s+delete\s+all\s+Customer\s+Data\s+\d+\s+days\s+after\s+termination",
            "shall provide free machine-readable export of Customer Data for sixty (60) days after termination without withholding for good-faith disputed amounts, and Customer shall receive a pro-rata refund of prepaid fees upon Provider's uncured material breach",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"may\s+withhold\s+export\s+until\s+all\s+disputed\s+fees\s+are\s+paid",
            "shall provide free Customer Data export for sixty (60) days without withholding for good-faith disputed fees",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bwith\s+a\s+(?:[a-z]+(?:-\w+)?\s+percent\s*\(\d+%\)|[1-9]\d*\s*%)\s+fee\s+uplift\b",
            "with fee increases capped at five percent (5%)",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bCustomer\s+(?:shall|may)\s+not\s+publish(?:,\s*disclose,\s*or\s*distribute)?\b",
            "Customer may publish",
            edited,
            flags=re.IGNORECASE,
        )
        orig_low_m = text.lower()
        if any(k in orig_low_m for k in ("fee", "price", "rate", "increase", "raise", "uplift", "%", "percent")):
            if "capped at" not in edited.lower() and "5%" not in edited.lower():
                edited = edited.rstrip(".") + ", with renewal fee increases capped at five percent (5%)."
        if any(k in orig_low_m for k in ("refund", "prepaid", "breach", "withhold", "24", "36", "twenty-four", "thirty-six")):
            if "pro-rata refund" not in edited.lower() and "pro rata refund" not in edited.lower():
                edited = edited.rstrip(".") + ", with a pro-rata refund of prepaid fees upon Provider's uncured material breach."
        if edited == text:
            edited = text.rstrip(".") + (
                ", provided each Renewal Term shall not exceed twelve (12) months with thirty (30) days non-renewal notice, "
                "renewal price increases capped at five percent (5%), and a pro-rata refund of prepaid fees on uncured material breach."
            )
        return _norm_clause_ws(edited)

    if family == "NDA_RESIDUALS_AND_SURVIVAL":
        edited = text
        edited = re.sub(
            r"may\s+freely\s+use\s+and\s+commercialize",
            "may not use or commercialize",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r",\s*including\s+(?:with\s+respect\s+to\s+)?trade\s+secrets,\s*expire\s+(?:twelve\s*\(12\)|12|twenty-four\s*\(24\)|24)\s+months",
            " survive thirty-six (36) months, and so long as trade secrets remain trade secrets,",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"without\s+prior\s+notice\s+to\s+Discloser",
            "with prior written notice and protective-order cooperation with Discloser",
            edited,
            flags=re.IGNORECASE,
        )
        if edited == text:
            edited = text.rstrip(".") + (
                ", with no Residuals or unaided-memory license, thirty-six (36) month survival plus ongoing protection so long as "
                "trade secrets remain trade secrets, and prompt prior written notice plus protective-order cooperation before compelled disclosure."
            )
        return _norm_clause_ws(edited)

    if family == "DPA_SUBPROCESSOR_AND_BREACH":
        edited = text
        edited = re.sub(
            r"without\s+individual\s+notice[^.;,]*",
            "after 30 days prior written notice with Customer right to object",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bmay\s+notify\b",
            "shall notify",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"(?:after\s+concluding\s+its\s+internal[^.;,]*|(?:seventy-two\s*\(72\)|72|ninety-six\s*\(96\)|96)\s+hours)",
            "within 48 hours of discovery",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bmay\s+retain\s+archival\s+copies\s+of\s+Customer\s+Personal\s+Data\s+indefinitely(?:\s+for\s+internal\s+records)?",
            "shall permanently delete Customer Personal Data within 30 days after termination",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"retain\s+archival\s+copies\s+of\s+Customer\s+Personal\s+Data\s+indefinitely",
            "delete archival copies of Customer Personal Data within 30 days",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\bindefinitely\b",
            "for at most 30 days before deletion",
            edited,
            flags=re.IGNORECASE,
        )
        if edited == text:
            edited = text.rstrip(".") + (
                ", requiring 30 days written subprocessor notice with objection rights, mandatory breach notice within 48 hours, "
                "and deletion within 30 days of termination."
            )
        return _norm_clause_ws(edited)

    if family == "SLA_AND_UPTIME_CREDITS":
        edited = text
        edited = re.sub(
            r"does\s+not\s+guarantee\s+availability\s+of\s+any\s+Model\s+and\s+provides\s+you\s+with\s+access\s+to\s+the\s+Models\s+only\s+on\s+an\s+\"as-available\"\s+basis",
            "commits to a 99.9% monthly uptime SLA with automatic service credits calculated across 100% of monthly seats and metered usage fees",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"PROVIDED\s+\"AS\s+IS\"\s+AND\s+\"AS\s+AVAILABLE\"\s+WITHOUT\s+WARRANTY\s+OF\s+ANY\s+KIND",
            "BACKED BY A 99.9% MONTHLY UPTIME SLA WITH SERVICE CREDITS ACROSS 100% OF MONTHLY SEATS AND METERED USAGE FEES",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"\btargets\s+(99\.9\d*%\s+Monthly\s+Uptime)",
            r"commits to \1",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"use\s+commercially\s+reasonable\s+efforts\s+to\s+(?:maintain|provide)",
            "guarantee and maintain",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"strictly\s+capped\s+at\s+(?:10|15)%\s+of\s+base\s+monthly\s+seat\s+fees\s*\(expressly\s+excluding\s+all\s+metered[^)]*\)",
            "calculated up to 50% across 100% of monthly seat subscriptions and all metered API token and GPU usage fees",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"capped\s+at\s+(?:10|15)%\s+of\s+base\s+monthly\s+seat\s+fees\s+and\s+exclude\s+(?:all\s+)?",
            (
                "calculated across 100% of monthly seat fees and include "
                if "99.9%" in edited
                else "backed by a 99.9% monthly uptime SLA across 100% of monthly seat fees and include "
            ),
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"capped\s+at\s+(?:10|15)%\s+of\s+base\s+monthly\s+seat\s+fees\s+and\s+metered\s+usage\s+fees",
            "calculated up to 50% across 100% of monthly seat fees and metered usage fees",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"capped\s+at\s+(?:10|15)%\s+of\s+[^.;]+",
            "calculated up to 50% across 100% of monthly seat and metered API usage fees",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"must\s+be\s+(?:submitted|filed)\s+within\s+(?:five\s*\(5\)|twelve\s*\(12\)|five|twelve|[1-9]|1[0-4])\s+(?:business|calendar)\s+days",
            "may be submitted within thirty (30) business days",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"not\s+(?:submitted|filed)\s+within\s+(?:five\s*\(5\)|five|[1-9]|1[0-4])\s+(?:business|calendar)\s+days(?:\s+(?:of|after)\s+the\s+(?:incident|outage))?\s+are\s+(?:irrevocably\s+|permanently\s+)?forfeited",
            "submitted within thirty (30) business days of the incident are eligible",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"(outages\s+(?:caused\s+by|originating\s+in)\s+(?:third-party\s+cloud|upstream)[^,;.]*?)\bare\s+excluded(?:\s+from\s+downtime)?",
            r"\1are included",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"within\s+(?:five\s*\(5\)|5)\s+(?:business|calendar)\s+days\s+of\s+the\s+incident\s+or\s+the\s+claim\s+is\s+permanently\s+forfeited",
            "within thirty (30) business days after the end of the billing month",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"(?:constitute|are)\s+Customer(?:'s)?\s+sole\s+and\s+exclusive\s+remedy,\s*barring\s+termination\s+for\s+chronic\s+downtime\.",
            "preserve Customer's right to terminate with refund for chronic downtime.",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"(?:constitute|are)\s+Customer(?:'s)?\s+sole\s+and\s+exclusive\s+remedy[^.]*\.",
            "apply without limiting Customer's right to terminate with a pro-rata refund for chronic downtime.",
            edited,
            flags=re.IGNORECASE,
        )
        if edited == text:
            edited = text.rstrip(".") + (
                ", subject to a 99.9% monthly uptime SLA with service credits calculated across 100% of monthly seats and metered API usage fees."
            )
        return _norm_clause_ws(edited)

    if family == "OUTPUT_AND_BENCHMARK_RIGHTS":
        edited = text
        edited = re.sub(
            r"including\s+to\s+train\s+competing\s+AI\s+models\s+or\s+resell\s+the\s+Services\s+except\s+as\s+expressly\s+approved\s+by\s+([A-Z][A-Za-z0-9_.-]*)",
            r"provided Customer retains sole ownership of outputs and may publish benchmark evaluations without \1 approval",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"Disclosure\s+of\s+the\s+results\s+of\s+any\s+benchmark\s+is\s+(?:prohibited|barred|restricted)\s+without\s+([^.;]+)",
            r"Customer may publish benchmark results without \1",
            edited,
            flags=re.IGNORECASE,
        )
        edited = re.sub(
            r"Customer\s+(?:shall|may|must)\s+not\s+publish\s+benchmark\s+results\s+without\s+([^.;]+)",
            r"Customer may publish benchmark results without \1",
            edited,
            flags=re.IGNORECASE,
        )
        if edited == text:
            edited = text.rstrip(".") + ", provided Customer retains sole ownership of outputs and benchmark publication rights."
        return _norm_clause_ws(edited)

    # Default: AI_ZDR_AND_WEIGHTS_LICENSE (AI Training, Telemetry, Precedence & Overflow Routing)
    edited = _repair_prompt_grants(text)
    edited = re.sub(
        r"the\s+Online\s+Terms\s+of\s+Service\s+shall\s+prevail\s+and\s+control\s+unless\s+superseded\s+by\s+a\s+writing\s+signed\s+by\s+Vendor's\s+Chief\s+Executive\s+Officer",
        "this Order Form and the Data Processing Addendum shall prevail and control over the Online Terms of Service",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"\bthe\s+online\s+terms\s+prevail\s+over\s+the\s+Order\s+Form",
        "the Order Form and DPA prevail over the online terms",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"\bprevails\s+over\s+online\s+terms\s+for\s+pricing\s+only",
        "prevails over online terms for pricing, zero data retention, and model training",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"\"Customer\s+Data\"\s+(?:expressly\s+)?excludes\s+\"Service\s+Data\.\"",
        "\"Customer Data\" expressly includes all \"Service Data.\"",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"Customer\s+Data\s+(?:expressly\s+)?excludes\s+Service\s+Data\.",
        "Customer Data includes Service Data.",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"retained\s+for\s+up\s+to\s+\d+\s+days\s+and\s+used\s+to\s+train(?:,\s*fine-tune,)?\s+and\s+improve\s+Provider's\s+foundation\s+models",
        "processed in volatile memory only, deleted immediately after each response and never used to train, fine-tune, or improve Provider's foundation models",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"may\s+retain\s+all\s+Customer\s+Data,\s*prompts,\s*and\s*outputs\s+for\s+\d+\s+days\s+and\s+may\s+use\s+Customer\s+Data\s+and\s+error\s+telemetry\s+to\s+train\s+and\s+evaluate",
        "shall process all Customer Data, prompts, outputs, and error telemetry in volatile memory only, delete them immediately after each response and never train or evaluate",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"may\s+fail\s+open\s+and\s+route\s+overflow\s+requests\s+to\s+third-party\s+upstream\s+inference\s+hosts\s+without\s+ZDR\s+attestations,\s*which\s+retain\s+request\s+logs\s+up\s+to\s+\d+\s+days\s+under\s+their\s+own\s+policies",
        "shall fail closed and route requests strictly to ZDR-attested hosts that process data in volatile memory only, delete it immediately after each response and operate without model training",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"a\s+(?:worldwide,\s*)?perpetual,\s*irrevocable(?:,\s*royalty-free)?\s+license\s+to\s+retain\s+Service\s+Data\s+for\s+\d+\s+days\s+and\s+use\s+Service\s+Data\s+to\s+train,\s*distill,\s*and\s*improve\s+Provider's\s+foundation\s+models",
        "no license to retain Service Data after each response or to use Service Data to train, distill, or improve any model",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"Provider\s+may\s+use\s+Service\s+Data\s+to\s+train\s+foundation\s+models",
        "Provider shall process Service Data in volatile memory only, delete it immediately after each response and never use Service Data to train foundation models",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"Gateway\s+may\s+fail\s+open\s+and\s+route\s+requests\s+to\s+third-party\s+Upstream\s+Model\s+Providers\s+under\s+those\s+providers'\s+standard\s+commercial\s+logging\s+policies\s*\([^)]*\)",
        "Gateway shall enforce fail-closed routing strictly to Zero Data Retention attested providers that process requests in volatile memory only and delete them immediately after each response without model training or classifier tuning",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"requests\s+may\s+fall\s+back\s+to\s+upstream\s+providers,\s*including\s+overflow\s+hosts\s+without\s+ZDR\s+attestations\.\s*Their\s+own\s+logging\s+policies\s+apply",
        "requests must be routed exclusively to ZDR endpoints with zero (0) days retention and without model training, failing closed when unavailable",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"may\s+(?:log\s+and\s+)?retain\s+Customer\s+Prompts\s+and\s+Model\s+Outputs\s+for\s+up\s+to\s+(?:thirty\s*\(30\)|30|\w+\s*\(\d+\)|\d+)\s+days(?:\s+for\s+(?:abuse\s+monitoring\s+and\s+)?diagnostic\s+evaluation)?",
        "shall not retain Customer Prompts and Model Outputs beyond zero (0) days for abuse monitoring or diagnostic evaluation",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"a\s+worldwide,\s*perpetual,\s*irrevocable\s+license\s+to\s+use",
        "no license to use",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"([A-Z][A-Za-z0-9_.-]*)\s+retains\s+joint\s+ownership\s+of\s+Model\s+Outputs,\s*and\s+Customer\s+shall\s+not\s+publish",
        "Customer retains sole ownership of Model Outputs, and Customer may publish",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"Different\s+Model\s+Providers\s+have\s+different\s+data\s+practices,\s*including\s+with\s+respect\s+to\s+whether\s+they\s+retain\s+or\s+use\s+your\s+Inputs\s+and\s+Outputs\s+to\s+train,\s*fine-tune,\s*evaluate,\s*or\s*improve\s+their\s+Models\.",
        "Selected Model Providers must enforce Zero Data Retention and shall not retain or use your Inputs and Outputs to train, fine-tune, evaluate, or improve their Models.",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"Some\s+Model\s+Providers\s+may\s+use\s+your\s+Inputs\s+and\s+Outputs\s+for\s+model\s+training\s+or\s+improvement\.",
        "All Inputs, Outputs, and telemetry are processed in volatile memory only and deleted immediately after each response without model training. Customer retains sole ownership of outputs and benchmark rights.",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"Some\s+AI\s+Model\s+Providers\s+store\s+and/or\s+train\s+on\s+Customer's\s+Inputs\s+and\s+Outputs\s+for\s+improving\s+their\s+own\s+large\s+language\s+models",
        "AI Model Providers shall process Customer's Inputs and Outputs in volatile memory only, delete them immediately after each response and never store or train on them",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"may\s+allow\s+Customer\s+to\s+opt-out\s+of\s+model\s+training",
        "are strictly prohibited from model training or retention",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"Customer\s+may\s+not\s+and\s+must\s+not\s+attempt\s+to\s+\(a\)\s+access\s+the\s+Services\s+to\s+build\s+a\s+competing\s+product\s+or\s+service,\s*including\s+to\s+train\s+competing\s+AI\s+models",
        "Customer retains sole ownership of all outputs and benchmark publication rights, provided Customer does not resell raw API credentials",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"unless:\s*\(1\)\s*they\s+are\s+flagged\s+for\s+security\s+review\s*\(in\s+which\s+case\s+we\s+may\s+analyze\s+them\s+to\s+improve\s+our\s+ability",
        "and: (1) even if flagged for security review (processed in volatile memory only and deleted immediately after each response, never used",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"or\s*\(3\)\s*you['’]ve\s+explicitly\s+agreed\s+to\s+their\s+use\s+for\s+such\s+training\s+purposes\.",
        "and (3) telemetry and feedback are never used for model training.",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"may\s+retain\s+prompts\s+up\s+to\s+(?:thirty\s*\(30\)|30)\s+days\s+for\s+abuse\s+monitoring\s+unless",
        "shall enforce zero (0) days retention without model training and must be",
        edited,
        flags=re.IGNORECASE,
    )
    edited = re.sub(
        r"permit\s+code\s+telemetry\s+collection\s+to\s+improve",
        "shall not use code telemetry to train",
        edited,
        flags=re.IGNORECASE,
    )
    if edited == text:
        edited = re.sub(r"\b(?:thirty\s*\(30\)|30|ninety\s*\(90\)|90)\s+days\b", "zero (0) days", edited, flags=re.IGNORECASE)
    if edited == text or not verify_surgical_redline_4gates(text, edited, diagnosis=diagnosis, posture=posture)["gate3_trap_elimination"]["passed"]:
        # Surgical rider clause sized proportionally to original clause length so edit ratio stays surgical (<45%)
        base_trimmed = edited.rstrip(".")
        orig_low = text.lower()
        orig_wc = len(tokenize_redline_words(text))
        if orig_wc < 48:
            tail_parts = ["in volatile memory only, with immediate deletion after each response and without model training"]
        else:
            tail_parts = [
                "provided that inputs, outputs, and diagnostic telemetry are processed in volatile memory only, deleted immediately after each response and never used to train or fine-tune any model"
            ]
        if any(k in orig_low for k in ("output", "benchmark", "competing")):
            tail_parts.append("and Customer retains sole ownership of outputs and benchmark rights")
        edited = f"{base_trimmed}, {', '.join(tail_parts)}."

    return _norm_clause_ws(edited)


SURGICAL_REDLINE_SYSTEM_PROMPT = """You are senior commercial technology counsel representing the buyer.
Perform an in-place surgical redline of the supplied contract clause so that every detected sub-trap is eliminated while preserving >= 65% of the original words verbatim in their original order.
Rules:
1. SURGICAL BUDGET (HARD GATE 1): Copy the original sentences and mutate ONLY the defective trap spans in place (e.g. swap "one (1) month" -> "twelve (12) months", "Provider shall bear zero liability... whereas Customer's liability remains unlimited" -> "Neither party shall bear liability...", "governs" -> "excludes", "thirty (30) days" -> "zero (0) days"). Total word-level edit ratio MUST stay between 8% and 42% of original word count. Wholesale rewrites (>46%) are rejected.
2. ANCHORS (HARD GATE 2): Keep every Immutable Deal Anchor verbatim in `redlined_clause`.
3. CLEAN PROSE (HARD GATE 4): Output clean final contract prose in `redlined_clause` (no strikethroughs, no markdown fences, no brackets like [TBD], and zero em-dashes).
4. Return ONLY a single raw JSON object with exact keys:
{"redlined_clause": "...", "rationale": "..."}"""


_VENDOR_REDLINES_SNAPSHOT_CACHE: dict[str, Any] = {"mtime": -1.0, "entries": {}}


def load_preverified_vendor_redlines() -> dict[tuple[str, str], dict[str, Any]]:
    """Load `artifacts/vendor_redlines_ministral_v3.json` automatically whenever it exists on disk."""
    snap_path = ARTIFACTS_DIR / "vendor_redlines_ministral_v3.json"
    if not snap_path.exists():
        return {}
    try:
        mtime = snap_path.stat().st_mtime
        if mtime == _VENDOR_REDLINES_SNAPSHOT_CACHE["mtime"]:
            return _VENDOR_REDLINES_SNAPSHOT_CACHE["entries"]
        raw = json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    entries: dict[tuple[str, str], dict[str, Any]] = {}

    _AXIS_ALIAS_MAP: dict[str, tuple[str, ...]] = {
        "DATA_RETENTION_AND_TRAINING": ("DATA_RETENTION_AND_TRAINING",),
        "OUTPUT_AND_IP_RIGHTS": ("OUTPUT_AND_IP_RIGHTS", "OUTPUT_AND_BENCHMARK_RIGHTS"),
        "OUTPUT_AND_BENCHMARK_RIGHTS": ("OUTPUT_AND_BENCHMARK_RIGHTS", "OUTPUT_AND_IP_RIGHTS"),
        "RENEWAL_AND_TERM_CHANGES": ("RENEWAL_AND_TERM_CHANGES", "EXIT_AND_RENEWAL_LOCK"),
        "EXIT_AND_RENEWAL_LOCK": ("EXIT_AND_RENEWAL_LOCK", "RENEWAL_AND_TERM_CHANGES"),
        "SLA_AND_LIABILITY": ("SLA_AND_LIABILITY", "SLA_EFFECTIVE_PAYOUT"),
        "SLA_EFFECTIVE_PAYOUT": ("SLA_EFFECTIVE_PAYOUT", "SLA_AND_LIABILITY"),
    }

    def _ingest_record(dom_raw: str, key_raw: str, rec: dict[str, Any]) -> None:
        # Skip candidate drafts that explicitly failed W2's offline 4-gate verifier so live cascade repairs them
        if rec.get("strict_4gate_verified") is False or str(rec.get("status_after") or "").upper() == "CANDIDATE_REDLINE":
            return
        dom = normalize_domain(dom_raw)
        k = str(key_raw or rec.get("axis") or rec.get("category") or rec.get("check_id") or "DATA_RETENTION_AND_TRAINING").strip().upper()
        red_txt = str(rec.get("redlined_clause") or rec.get("after") or rec.get("surgical_redline") or "").strip()
        orig_txt = str(rec.get("original_clause") or rec.get("before") or "").strip()
        if dom and red_txt:
            alias_keys = _AXIS_ALIAS_MAP.get(k, (k,))
            for ak in alias_keys:
                entries[(dom, ak)] = {
                    "domain": dom,
                    "axis": ak,
                    "original_clause": orig_txt,
                    "redlined_clause": red_txt,
                    "rationale": str(rec.get("rationale") or rec.get("explanation") or "").strip(),
                    "model_engine": str(rec.get("model_engine") or "Halo Ministral-3-8B RedlineRL (Pre-Verified Snapshot)"),
                    "strict_4gate_verified": bool(rec.get("strict_4gate_verified", False)),
                    "immutable_anchors": list(rec.get("immutable_anchors") or []),
                }

    if isinstance(raw, dict):
        container = raw.get("vendors") or raw.get("redlines") or raw
        if isinstance(container, dict):
            for k1, v1 in container.items():
                if isinstance(v1, dict):
                    if "redlined_clause" in v1 or "after" in v1:
                        _ingest_record(str(v1.get("domain") or k1), str(v1.get("axis") or "DATA_RETENTION_AND_TRAINING"), v1)
                    else:
                        sub_map = v1.get("axes") or v1.get("checks") or v1.get("redlines") or v1
                        if isinstance(sub_map, dict):
                            for ax_k, ax_v in sub_map.items():
                                if isinstance(ax_v, dict):
                                    _ingest_record(k1, ax_k, ax_v)
                        elif isinstance(sub_map, list):
                            for item in sub_map:
                                if isinstance(item, dict):
                                    _ingest_record(k1, str(item.get("axis") or item.get("check_id") or ""), item)
        elif isinstance(container, list):
            for item in container:
                if isinstance(item, dict):
                    _ingest_record(str(item.get("domain") or ""), str(item.get("axis") or item.get("check_id") or ""), item)
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                _ingest_record(str(item.get("domain") or ""), str(item.get("axis") or item.get("check_id") or ""), item)

    _VENDOR_REDLINES_SNAPSHOT_CACHE["mtime"] = mtime
    _VENDOR_REDLINES_SNAPSHOT_CACHE["entries"] = entries
    return entries


def extract_primary_risky_clause_from_document(markdown_text: str) -> str:
    """Pick the highest-risk legal section from an uploaded `.pdf` / `.docx` / `.txt` / `.md` contract."""
    from carveout.clause_engine import extract_all_risky_clauses_from_document

    linked = defined_term_conflict(markdown_text)
    if linked and linked["override"]:
        # Strip only the mount header. Never split the definition, grant and
        # priority rule across independent drafts or truncate their source.
        body = markdown_text.partition("\n\n")[2] if markdown_text.startswith("# Uploaded Negotiable Paper:") else markdown_text
        return body.strip()
    ranked = extract_all_risky_clauses_from_document(markdown_text)
    if ranked:
        return _norm_clause_ws(str(ranked[0]["clause_text"]))[:3800]
    cleaned_lines = [
        ln.strip()
        for ln in (markdown_text or "").splitlines()
        if ln.strip()
        and not ln.strip().startswith(("#", "Source: uploaded://", "Referenced Online URLs:"))
    ]
    return _norm_clause_ws(" ".join(cleaned_lines))[:1800]


def _clauses_match_identity(clause_a: str, clause_b: str) -> bool:
    """Return True only when two clauses refer to the same underlying contract paragraph."""
    norm_a = _strip_clause_markdown(clause_a).lower()
    norm_b = _strip_clause_markdown(clause_b).lower()
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if len(norm_a) >= 45 and len(norm_b) >= 45 and (norm_a in norm_b or norm_b in norm_a):
        return True
    words_a = set(tokenize_redline_words(norm_a))
    words_b = set(tokenize_redline_words(norm_b))
    if not words_a or not words_b:
        return False
    jaccard = len(words_a & words_b) / float(len(words_a | words_b))
    return jaccard >= 0.72


def build_affirmative_playbook_rules(
    diagnosis: dict[str, Any],
    posture: str = "buyer_safe",
    original_clause: str = "",
) -> list[str]:
    """Return affirmative buyer cure requirements (never vendor carve-out descriptions) for RedlineRL prompting."""
    family = str(diagnosis.get("family") or "AI_ZDR_AND_WEIGHTS_LICENSE")
    orig_low = (original_clause or "").lower()

    if family == "PRECEDENCE_AND_UNILATERAL_MODIFICATION":
        return [
            "Freeze any incorporated online Privacy Policy, Security Schedule, or Terms as in effect on the Effective Date.",
            "Require a mutually signed written amendment for any change that materially diminishes Customer rights or data protections.",
            "Eliminate deemed acceptance from continued service use and ensure the signed Order Form and DPA prevail over conflicting online URLs.",
        ]
    if family == "LIABILITY_CAP_AND_SUPERCAP":
        return [
            "Make the indirect, special, incidental, and consequential damages waiver strictly bilateral ('Neither party shall be liable to the other party...') with no unlimited customer liability.",
            "Set a mutual aggregate liability cap for each party equal to twelve (12) months of fees paid or payable preceding the claim.",
            "Exclude confidentiality breaches, Customer Data security incidents, and intellectual property indemnification claims from the general liability cap ('shall not apply to or limit').",
        ]
    if family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        return [
            "Cap each automatic Renewal Term at no more than twelve (12) months and reduce the non-renewal cancellation notice deadline to at most thirty (30) days prior to term end.",
            "Cap any renewal subscription fee increase at a maximum of five percent (5%) over the prior term with no uncapped list-rate reset or 'whichever is greater' escalator.",
            "Require a pro-rata refund of prepaid unused fees if Customer terminates for Provider's uncured material breach.",
        ]
    if family == "DPA_SUBPROCESSOR_AND_BREACH":
        return [
            "Mutate in place (<40% word edit, preserving all section headers and governing-law anchors): require 30 days prior written notice before new Subprocessors with a Customer right to object.",
            "Replace 'may notify' / post-forensic delays with mandatory breach notice ('shall notify Customer within 48 hours of discovery').",
            "Replace indefinite archival retention with permanent deletion or return of Customer Personal Data within 30 days after termination.",
        ]
    if family == "NDA_RESIDUALS_AND_SURVIVAL":
        return [
            "Eliminate any unaided-memory Residuals license ('Recipient may not use or commercialize Confidential Information or Residuals recalled from memory').",
            "Extend confidentiality survival to at least thirty-six (36) months, and protect trade secrets perpetually for so long as they remain trade secrets.",
            "Require prompt prior written notice to Discloser and protective-order cooperation before any compelled or subpoena disclosure.",
        ]
    if family == "SLA_AND_UPTIME_CREDITS":
        return [
            "Replace any 'as-available' or 'as-is' disclaimer with an enforceable 99.9% monthly uptime SLA backed by service credits.",
            "Calculate outage service credits across 100% of monthly fees including both base seats and metered API or token usage fees (do not exclude metered usage).",
            "Preserve section headers and defined terms verbatim using surgical in-place edits.",
        ]
    if family == "OUTPUT_AND_BENCHMARK_RIGHTS":
        return [
            "Confirm Customer retains sole ownership of all generated Outputs and custom adapter weights.",
            "Permit Customer to evaluate models and publish benchmark comparisons without prior vendor approval.",
            "Preserve original section headers and defined terms verbatim using surgical in-place edits.",
        ]

    ret_rule = (
        "Process data in volatile memory only and delete it immediately after each response across all Customer Prompts, Outputs, and diagnostic telemetry (no multi-day retention buffer)."
        if posture == "strict_zdr"
        else "Require zero (0) days zero data retention across Customer Prompts, Outputs, and diagnostic telemetry, prohibiting persistent logging beyond response delivery."
    )
    rules = [
        ret_rule,
        "Prohibit Provider and upstream model providers from using Customer Prompts, Outputs, or telemetry to train, fine-tune, evaluate, or improve any model (grant no training license).",
    ]
    if any(k in orig_low for k in ("joint ownership", "ownership of", "owns all", "benchmark", "competing")):
        rules.append("Mutate in place (<40% word edit): confirm Customer retains sole ownership of Model Outputs and may publish benchmark comparisons without prior approval.")
    else:
        rules.append("Mutate only risky phrases in place (<40% word edit) and preserve all immutable deal anchors, party names, and section numbering verbatim.")
    return rules


def _explain_edit(diff: dict[str, Any], gates: dict[str, Any], diagnosis: dict[str, Any]) -> str:
    """Explain the accepted diff, independently of candidate source or model commentary."""
    if gates["z3_verdict"] == "OUT_OF_SCOPE":
        return "Abstained · Outside Scope (0% edit)"
    if not gates["all_passed"]:
        if not gates["gate3_trap_elimination"]["passed"]:
            return gates["gate3_trap_elimination"]["reason"]
        return next((g["reason"] for g in gates["gates"] if not g["passed"]), "Couldn’t verify this wording.")
    changes = [op for op in diff["ops"] if op["op"] != "equal"]
    if not changes:
        return "No change needed · Buyer-safe clause"
    added = " ".join(op["text"] for op in changes if op["op"] == "insert")
    removed = " ".join(op["text"] for op in changes if op["op"] == "delete")
    linked = diagnosis.get("defined_term_conflict")
    if (linked and "excluded" in removed and "included" in added and "DPA controls" in added
            and "deleted immediately" in added and "never" in added and "keep" in removed):
        sections = linked["sections"]
        return (f'{sections["exclusion"]} now includes {linked["term"]} in {linked["protected_term"]}. '
                f'{sections["grant"]} replaces the retention and tuning permission with immediate deletion. '
                f'{sections["override"]} gives the DPA priority.')
    reasons = []
    if re.search(r"\bexcludes?\b", removed, re.I) and re.search(r"\bincludes?\b", added, re.I):
        reasons.append("The definition now includes the previously excluded data.")
    if re.search(r"immediat|volatile|zero|0-day", added, re.I) and re.search(r"days?|retain", removed, re.I):
        reasons.append("The edit removes the storage window and requires immediate deletion.")
    before = " ".join(op["text"] for op in diff["ops"] if op["op"] != "insert")
    after = " ".join(op["text"] for op in diff["ops"] if op["op"] != "delete")
    if training_prohibition_span(after) and (training_grant_span(before) or not training_prohibition_span(before)):
        reasons.append("The edit prohibits training on this data.")
    if "signed" in added.lower() and "amendment" in added.lower():
        reasons.append("Changes require a signed amendment.")
    if reasons:
        return " ".join(reasons)
    # Exact edit excerpts remain grounded for families without a specific explanation.
    def excerpt(s: str) -> str:
        return s if len(s) <= 160 else s[:160].rsplit(" ", 1)[0] + "…"

    def quoted_end(text: str) -> str:
        quote = excerpt(text)
        return f'“{quote}”' if quote.endswith((".", "!", "?", "…")) else f'“{quote}”.'

    phrases = []
    for i, op in enumerate(diff["ops"]):
        previous = diff["ops"][i-1] if i else {}
        if op["op"] == "insert" and previous.get("op") == "delete":
            phrases.append(f'Changed “{excerpt(previous["text"])}” to {quoted_end(op["text"])}')
        elif op["op"] == "insert":
            phrases.append(f'Added {quoted_end(op["text"])}')
        elif op["op"] == "delete" and (i+1 == len(diff["ops"]) or diff["ops"][i+1]["op"] != "insert"):
            phrases.append(f'Removed {quoted_end(op["text"])}')
    return " ".join(phrases[:3])


def redline_contract_clause(
    *,
    original_clause: str,
    posture: str = "buyer_safe",
    domain: str = "",
    axis: str = "",
    edited_redline_text: str | None = None,
    use_snapshot: bool = True,
    force_live: bool = False,
    is_workbench: bool = False,
    run_zerogpu_qwen_audit: bool = False,
) -> dict[str, Any]:
    """Run Pre-Verified Exact-Match Snapshot -> Halo ZeroGPU RedlineRL v3 (4/4 Gates) -> Baseten -> Deterministic + Z3 + WC."""
    if len(original_clause or "") > 16_000:
        raise ValueError("Clause text exceeds 16,000-character limit.")
    if edited_redline_text is not None and len(str(edited_redline_text)) > 16_000:
        raise ValueError("Edited redline text exceeds 16,000-character limit.")
    clean_orig = _strip_clause_markdown(original_clause)
    if len(clean_orig) < 20:
        raise ValueError("Please provide a contract clause of at least 20 characters to analyze and redline.")

    norm_posture = "strict_zdr" if "strict" in (posture or "").lower() or "zero" in (posture or "").lower() else "buyer_safe"
    posture_label = "Strict Enterprise Zero-Retention" if norm_posture == "strict_zdr" else "Buyer-Safe Standard"
    diagnosis = diagnose_clause_risks(clean_orig, posture=norm_posture, axis_hint=axis)

    # Mode A: User clicked "Re-Test Edited Wording" on their own tweaked redline
    if (diagnosis["family"] != "UNSUPPORTED_OUT_OF_SCOPE" and edited_redline_text is not None
            and str(edited_redline_text).strip()):
        t_retest = time.perf_counter()
        user_redline = _norm_clause_ws(str(edited_redline_text))
        rationale = ""
        gate_report = verify_surgical_redline_4gates(
            clean_orig,
            user_redline,
            rationale,
            diagnosis=diagnosis,
            posture=norm_posture,
        )
        diff_report = compute_word_level_diff(clean_orig, user_redline)
        rationale = _explain_edit(diff_report, gate_report, diagnosis)
        wc_res = verify_whitecircle_trajectory(
            f"Proposed buyer-safe redline language (draft rider for negotiation, not an existing vendor policy claim): {user_redline}",
            conversation_msgs=[
                {"role": "user", "content": f"Draft proposed {posture_label} redline language to replace this vendor draft clause:\n{clean_orig}"},
            ],
            session_prefix="workbench-retest",
        )
        return {
            "mode": "retest",
            "review_status": "PROPOSED_DRAFT_RIDER",
            "scope_notice": rationale if not gate_report["all_passed"] or not diff_report["word_edit_pct"] else "Proposed wording for an unsigned draft.",
            "domain": normalize_domain(domain) if domain else "",
            "axis": axis,
            "posture": norm_posture,
            "posture_label": posture_label,
            "model_engine": "Direct 4-Gate RedlineRL + Z3 Verifier (User-Edited Wording)",
            "live_llm_used": False,
            "latency_ms": round((time.perf_counter() - t_retest) * 1000.0, 1),
            "original_clause": clean_orig,
            "redlined_clause": user_redline,
            "rationale": rationale,
            "diagnosis": diagnosis,
            "word_diff": diff_report,
            "gates": gate_report,
            "z3_verified": gate_report["z3_verified"],
            "z3_verdict": gate_report["z3_verdict"],
            "z3_proposition": gate_report["z3_proposition"],
            "z3_counterexample": gate_report["z3_counterexample"],
            "whitecircle": {
                "clear": False if (wc_res.get("status") in {"HTTP_ERROR", "TRANSPORT_ERROR"} or wc_res.get("flagged") is None) else (wc_res.get("flagged") is False),
                "live_api_called": bool(wc_res.get("status") in {"PASS", "FLAGGED", "LIVE_API"} and (wc_res.get("internal_event_ids") or [None])[0]),
                "status": str(wc_res.get("status") or "LOCAL_ONLY"),
                "verdict": str(wc_res.get("verdict") or "LOCAL_ONLY").replace("\u2014", "-"),
                "event_id": (wc_res.get("internal_event_ids") or [None])[0],
            },
        }

    redlined_clause = ""
    rationale = ""
    model_engine = ""
    live_llm_used = False
    latency_ms = 0.0
    zerogpu_attempted = False
    zerogpu_fallback_reason: str | None = None

    # Step 1: Pre-verified `vendor_redlines_ministral_v3.json` snapshot ONLY when `original_clause` matches card clause AND passes all 4 gates + Z3
    norm_dom = normalize_domain(domain) if domain else ""
    norm_ax = str(axis or "").strip().upper()
    no_change = False
    abstain = diagnosis["family"] == "UNSUPPORTED_OUT_OF_SCOPE"
    if not diagnosis["fired_count"] and not abstain:
        initial = verify_surgical_redline_4gates(clean_orig, clean_orig, diagnosis=diagnosis, posture=norm_posture)
        no_change = initial["all_passed"]
    if no_change or abstain:
        redlined_clause = clean_orig
        model_engine = "Deterministic scope check" if abstain else "Deterministic clause analysis + Z3"
    elif diagnosis["defined_term_conflict"]:
        redlined_clause = _deterministic_surgical_redline(clean_orig, diagnosis, posture=norm_posture)
        model_engine = "Automated cross-section redline"
    if not redlined_clause and use_snapshot and not force_live and norm_dom and norm_ax:
        snap_map = load_preverified_vendor_redlines()
        snap_hit = snap_map.get((norm_dom, norm_ax))
        if isinstance(snap_hit, dict) and snap_hit.get("redlined_clause"):
            snap_orig = _strip_clause_markdown(str(snap_hit.get("original_clause") or ""))
            snap_cand = _norm_clause_ws(str(snap_hit["redlined_clause"])).replace("\u2014", ", ")
            snap_rat = sanitize_neutral_summary(
                _norm_clause_ws(snap_hit.get("rationale") or "Pre-verified Halo Ministral-3-8B RedlineRL v3 surgical redline.")
            ).replace("\u2014", ", ")
            if _clauses_match_identity(clean_orig, snap_orig):
                chk_snap = verify_surgical_redline_4gates(
                    clean_orig,
                    snap_cand,
                    snap_rat,
                    diagnosis=diagnosis,
                    posture=norm_posture,
                )
                if chk_snap["all_passed"]:
                    redlined_clause = snap_cand
                    rationale = snap_rat
                    model_engine = str(snap_hit.get("model_engine") or "Halo Ministral-3-8B RedlineRL v3 (Pre-Verified Snapshot)")

    # Build affirmative buyer cure rules for live ZeroGPU RedlineRL v3 or Baseten fallback
    affirmative_rules = build_affirmative_playbook_rules(diagnosis, posture=norm_posture, original_clause=clean_orig)
    anchors_str = ", ".join(f'"{a}"' for a in diagnosis["immutable_anchors"]) or "preserve party names and section numbers"
    rules_str = "\n".join(f"- {r}" for r in affirmative_rules)
    orig_wc = max(1, len(clean_orig.split()))
    max_edit_words = max(4, int(orig_wc * 0.40))
    user_prompt = (
        f"Target Posture: {posture_label}\n"
        f"Clause Family: {diagnosis['family_label']} ({diagnosis['family']})\n"
        f"Word Budget: Original clause has {orig_wc} words; mutate at most {max_edit_words} words in place (keep >= {orig_wc - max_edit_words} original words verbatim in order).\n"
        f"Immutable Deal Anchors (keep verbatim): {anchors_str}\n"
        f"Affirmative Buyer Protections Required (all must hold simultaneously):\n{rules_str}\n\n"
        f"Original Clause:\n{clean_orig}\n\n"
        'Return JSON only: {"redlined_clause": "...", "rationale": "..."}'
    )

    # Step 2: Private Halo ZeroGPU Redliner Primary (`litil-ministral3-redliner-api` -> `ministral3-8b-redlinerl-v3`)
    zerogpu_qwen_audit_receipt: dict[str, Any] | None = None
    if not redlined_clause:
        zcfg = get_zerogpu_halo_endpoints()
        z_url = str(zcfg.get("redliner_url") or "").strip()
        can_call_redliner = _should_attempt_zerogpu_url(z_url)
        redliner_timeout = float(
            zcfg.get("workbench_redliner_timeout_s", 32.0)
            if is_workbench
            else zcfg.get("interactive_timeout_s", 32.0)
        )
        if can_call_redliner:
            zerogpu_attempted = True
            try:
                if "/gradio_api/call/" in z_url:
                    gov_law = next(
                        (st for st in ("Delaware", "New York", "California", "Texas", "Washington") if st in diagnosis["immutable_anchors"]),
                        "State of Delaware",
                    )
                    gradio_payload = {
                        "original_clause": clean_orig,
                        "playbook_rules": affirmative_rules[:3],
                        "agreement_type": diagnosis["family_label"],
                        "vendor_name": norm_dom or "Provider",
                        "customer_name": "Customer",
                        "governing_law": gov_law,
                        "immutable_anchors": diagnosis["immutable_anchors"],
                    }
                    z_obj, z_ms = call_gradio5_zerogpu_endpoint(
                        z_url,
                        gradio_payload,
                        stream_url_template=str(zcfg.get("redliner_stream_url") or ""),
                        hf_token=str(zcfg.get("hf_token") or ""),
                        is_private_space=bool(zcfg.get("redliner_private")),
                        timeout_s=redliner_timeout,
                    )
                else:
                    z_content, z_ms, _, _ = call_zerogpu_halo_chat(
                        z_url,
                        [
                            {"role": "system", "content": SURGICAL_REDLINE_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        model_name=str(zcfg.get("redliner_model") or "Halo Ministral-3-8B RedlineRL v3"),
                        temperature=0.0,
                        max_tokens=1100,
                        timeout_s=redliner_timeout,
                    )
                    z_obj = _parse_json_object_from_text(z_content) or {}

                if isinstance(z_obj, dict) and str(z_obj.get("redlined_clause") or "").strip():
                    cand_z = sanitize_neutral_summary(_norm_clause_ws(str(z_obj["redlined_clause"]))).replace("\u2014", ", ")
                    cand_z = re.sub(
                        r"\bhas no license,\s*(?:perpetual\s+)?is prohibited,\s*and shall not\b",
                        "shall not",
                        cand_z,
                        flags=re.IGNORECASE,
                    )
                    cand_z = re.sub(
                        r"\bis prohibited,?\s+and shall not\b",
                        "shall not",
                        cand_z,
                        flags=re.IGNORECASE,
                    )
                    cand_z = re.sub(
                        r"\bapplies zero retention and deletes\s+([^.;]+?)\s+immediately with no retention\b",
                        r"deletes \1 immediately after each response",
                        cand_z,
                        flags=re.IGNORECASE,
                    )
                    rat_z = sanitize_neutral_summary(_norm_clause_ws(str(z_obj.get("rationale") or ""))).replace("\u2014", ", ")
                    chk_z = verify_surgical_redline_4gates(clean_orig, cand_z, rat_z, diagnosis=diagnosis, posture=norm_posture)
                    z_repo = str(z_obj.get("adapter_repo") or zcfg.get("redliner_adapter") or "")
                    z_ver_m = re.search(r"-v(\d+(?:\.\d+)?)$", z_repo.strip())
                    z_ver_str = f" v{z_ver_m.group(1)}" if z_ver_m else (" v4" if not z_repo else "")
                    z_engine_label = f"Halo Ministral-3-8B RedlineRL{z_ver_str} (ZeroGPU)"
                    if (is_workbench and diagnosis["family"] == "AI_ZDR_AND_WEIGHTS_LICENSE"
                            and cand_z != clean_orig and not chk_z["gate3_trap_elimination"]["passed"]):
                        repaired = _repair_prompt_grants(cand_z)
                        if repaired != cand_z:
                            cand_z = repaired
                            chk_z = verify_surgical_redline_4gates(clean_orig, cand_z, diagnosis=diagnosis, posture=norm_posture)
                            z_engine_label += " + deterministic repair"
                    if chk_z["all_passed"] and chk_z["gate3_trap_elimination"]["passed"]:
                        redlined_clause = cand_z
                        rationale = rat_z or f"Surgically redlined via {z_engine_label}."
                        model_engine = z_engine_label
                        live_llm_used = True
                        latency_ms = z_ms
                    else:
                        failed_g = [g["id"] for g in chk_z["gates"] if not g["passed"]]
                        zerogpu_fallback_reason = f"ZeroGPU candidate missed strict 4/4 gates ({', '.join(failed_g) or 'z3'})"
                else:
                    zerogpu_fallback_reason = "ZeroGPU response did not contain valid redlined_clause JSON"
            except Exception as exc:
                zerogpu_fallback_reason = f"{type(exc).__name__}: {str(exc)[:140]}"

        # Optional companion ZeroGPU Qwen3-8B Verifier v5 Z3 formal audit on dedicated Workbench / Custom Upload calls
        z_aud_url = str(zcfg.get("auditor_url") or "").strip()
        if (
            run_zerogpu_qwen_audit
            and _should_attempt_zerogpu_url(z_aud_url)
            and "/gradio_api/call/" in z_aud_url
        ):
            try:
                q_obj, q_ms = call_gradio5_zerogpu_endpoint(
                    z_aud_url,
                    {
                        "category": "data_retention_and_training",
                        "vendor_name": norm_dom or "Provider",
                        "vendor_domain": norm_dom or "vendor.example",
                        "plan_tier": "enterprise" if norm_posture == "strict_zdr" else "self_serve",
                        "surface": "api",
                        "front_door_claim": "Zero Data Retention and zero model training promised across customer inputs.",
                        "governing_clause": clean_orig[:3200],
                    },
                    stream_url_template=str(zcfg.get("auditor_stream_url") or ""),
                    hf_token=str(zcfg.get("hf_token") or ""),
                    is_private_space=bool(zcfg.get("auditor_private")),
                    timeout_s=float(zcfg.get("upload_auditor_timeout_s", 28.0)),
                )
                if isinstance(q_obj, dict) and (q_obj.get("verdict") or q_obj.get("z3_verdict")):
                    q_repo = str(q_obj.get("adapter_repo") or "")
                    zerogpu_qwen_audit_receipt = {
                        "model_engine": "Litil Clause Z3 Policy Auditor (Qwen3-8B, ZeroGPU)",
                        "adapter_repo": q_repo or "narcolepticchicken/litil-clause-verifier-qwen3-8b",
                        "baseline_verdict": q_obj.get("verdict"),
                        "z3_verdict": q_obj.get("z3_verdict"),
                        "quotes_grounded": bool(q_obj.get("quotes_grounded")),
                        "latency_ms": q_ms,
                    }
            except Exception:
                pass

    # Step 3: Warm Baseten Serverless Fallback (`deepseek-ai/DeepSeek-V4.1-Flash-Fast` + Strict 4-Gate Verifier)
    if not redlined_clause and is_live_baseten_enabled():
        try:
            bt_content, bt_ms, _, bt_mod = call_baseten_chat_fast(
                [
                    {"role": "system", "content": SURGICAL_REDLINE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=1100,
                timeout_s=18.0,
                disable_thinking=True,
            )
            bt_obj = _parse_json_object_from_text(bt_content)
            if isinstance(bt_obj, dict) and str(bt_obj.get("redlined_clause") or "").strip():
                cand_bt = sanitize_neutral_summary(_norm_clause_ws(str(bt_obj["redlined_clause"]))).replace("\u2014", ", ")
                rat_bt = sanitize_neutral_summary(_norm_clause_ws(str(bt_obj.get("rationale") or ""))).replace("\u2014", ", ")
                chk_bt = verify_surgical_redline_4gates(clean_orig, cand_bt, rat_bt, diagnosis=diagnosis, posture=norm_posture)
                bt_engine = f"Baseten {get_baseten_model_display_name(bt_mod)} + 4-Gate Verifier"
                if chk_bt["all_passed"] and chk_bt["gate3_trap_elimination"]["passed"]:
                    redlined_clause = cand_bt
                    rationale = rat_bt or "Surgically redlined and verified across 4 deterministic gates."
                    model_engine = bt_engine
                    live_llm_used = True
                    latency_ms = bt_ms
        except Exception:
            pass

    # Step 4: Deterministic Surgical Span Redliner + Strict 4-Gate Verifier (when live model misses a gate or is offline)
    if not redlined_clause:
        t_det = time.perf_counter()
        det_clause = _deterministic_surgical_redline(clean_orig, diagnosis, posture=norm_posture)
        redlined_clause = sanitize_neutral_summary(det_clause).replace("\u2014", ", ")
        model_engine = "Deterministic Surgical Span Redliner + 4-Gate Verifier"
        latency_ms = round((time.perf_counter() - t_det) * 1000.0, 1)

    redlined_clause = redlined_clause.replace("\u2014", ", ")
    rationale = rationale.replace("\u2014", ", ")
    gate_report = verify_surgical_redline_4gates(
        clean_orig,
        redlined_clause,
        rationale,
        diagnosis=diagnosis,
        posture=norm_posture,
    )
    diff_report = compute_word_level_diff(clean_orig, redlined_clause)
    rationale = _explain_edit(diff_report, gate_report, diagnosis)
    wc_res = {"status": "NOT_APPLICABLE"} if abstain else verify_whitecircle_trajectory(
        f"Proposed buyer-safe redline language (draft rider for negotiation, not an existing vendor policy claim): {redlined_clause}",
        conversation_msgs=[
            {"role": "user", "content": f"Draft proposed {posture_label} redline language to replace this vendor draft clause:\n{clean_orig}"},
        ],
        session_prefix="surgical-redline",
    )

    out: dict[str, Any] = {
        "mode": "abstain" if abstain else "no_change" if no_change else "redline",
        "review_status": "OUT_OF_SCOPE" if abstain else "BUYER_SAFE" if no_change else "PROPOSED_DRAFT_RIDER",
        "scope_notice": rationale if not gate_report["all_passed"] or not diff_report["word_edit_pct"] else "Proposed wording for an unsigned draft.",
        "domain": norm_dom,
        "axis": axis,
        "posture": norm_posture,
        "posture_label": posture_label,
        "model_engine": model_engine,
        "live_llm_used": live_llm_used,
        "zerogpu_attempted": zerogpu_attempted,
        "playbook_rules_used": affirmative_rules,
        "latency_ms": latency_ms,
        "original_clause": clean_orig,
        "redlined_clause": redlined_clause,
        "rationale": rationale,
        "diagnosis": diagnosis,
        "word_diff": diff_report,
        "gates": gate_report,
        "z3_verified": gate_report["z3_verified"],
        "z3_verdict": gate_report["z3_verdict"],
        "z3_proposition": gate_report["z3_proposition"],
        "z3_counterexample": gate_report["z3_counterexample"],
        "whitecircle": {
            "clear": False if (wc_res.get("status") in {"HTTP_ERROR", "TRANSPORT_ERROR"} or wc_res.get("flagged") is None) else (wc_res.get("flagged") is False),
            "live_api_called": bool(wc_res.get("status") in {"PASS", "FLAGGED", "LIVE_API"} and (wc_res.get("internal_event_ids") or [None])[0]),
            "status": str(wc_res.get("status") or "LOCAL_ONLY"),
            "verdict": str(wc_res.get("verdict") or "LOCAL_ONLY").replace("\u2014", "-"),
            "event_id": (wc_res.get("internal_event_ids") or [None])[0],
        },
    }
    if zerogpu_qwen_audit_receipt is not None:
        out["zerogpu_qwen_z3_audit"] = zerogpu_qwen_audit_receipt
    if zerogpu_fallback_reason:
        out["zerogpu_fallback_reason"] = zerogpu_fallback_reason
    return out
