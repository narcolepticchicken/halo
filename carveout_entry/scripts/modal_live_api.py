"""Serverless CPU-Only (`0` GPU) Modal HTTPS + SSE Backend for CARVEOUT & Lovable.

Exposes CORS-enabled JSON & Server-Sent Event endpoints backed by server-side Modal
Secret `carveout-live-secrets` (`FIRECRAWL_API_KEY`, `BASETEN_API_KEY`, `WHITECIRCLE_API_KEY`)
with `min_containers=0` (`$0.00/hr` when idle) and strict file allowlisting (zero `.env` or
`.git` uploads).
"""

import os
from pathlib import Path
import queue
import threading
from typing import Any

try:
    import modal  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure FastAPI Docker / HF Space runtime
    modal = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent

app = modal.App("carveout-live-api") if modal is not None else None

ALLOWED_ARTIFACTS = [
    "live_audited_domains.json",
    "live_96_companies_carveout_traces.json",
    "firecrawl_live_openrouter.json",
    "flagship_clean_bundles.json",
    "whitecircle_real_trajectories_240.json",
    "b200_trajectory_replays.json",
    "paired_triplet_cluster_stats.json",
    "whitecircle_v20_trajectory_audit.json",
    "whitecircle_v22_native_halo_rl_receipt.json",
    "whitecircle_v22_vs_base_540_trajectories.json",
    "partner_load_bearing_proofs.json",
    "pareto_6family.json",
    "baseten_turn_scaling.json",
    "baseten_microvm_and_router.json",
    "baseten_muse_test_90ep.json",
    "blind_uncertainty_router_report.json",
    "blind_uncertainty_router_v21_report.json",
    "eval_surgical_counterfactual_flip.json",
    "whitecircle_ablation_and_roc.json",
    "openrouter_zdr_benchmark.json",
    "pilot_zdr_alignment_20261209.json",
    "eval_contractnli_inkling2.json",
    "eval_contractnli_ministral3.json",
    "eval_carveout_final_3seed.json",
    "eval_base_2048_3seed.json",
    "eval_base_test_force_json_3seed.json",
    "eval_v19_ep3_100_3seed.json",
    "eval_v20_val_k2_all_episodes.json",
    "eval_v20_test_k2_all_episodes.json",
    "eval_val_v21_round3.json",
    "eval_v21_test_3seed.json",
    "eval_v22_whitecircle_test_3seed.json",
    "eval_clauseshield_ministral3_3seed.json",
    "eval_ministral3_base_fair_3seed.json",
    "eval_clauseshield_ministral3_v2_3seed.json",
    "eval_qwen3_8b_5axis_base_dev.json",
    "eval_qwen3_8b_5axis_sft_dev.json",
    "eval_qwen3_8b_5axis_ft_dev.json",
    "eval_qwen3_8b_5axis_ft_val.json",
    "real_vendors_qwen3_v2_z3.json",
    "eval_qwen3_8b_5axis_base_3seed.json",
    "eval_qwen3_8b_5axis_ft_dev_3seed.json",
    "eval_qwen3_8b_5axis_ft_val_3seed.json",
    "eval_qwen3_8b_5axis_real_world_blind_base_3seed.json",
    "eval_qwen3_8b_5axis_real_world_blind_ft_3seed.json",
    "eval_qwen3_8b_5axis_v3_3seed.json",
    "vendor_redlines_ministral_v3.json",
    "vendor_5axis_qwen3_v5.json",
    "realmix_v3_crawled_bundles.json",
    "nemotron_ssd_scan_benchmark.json",
    "gate2_baseline_report.json",
    "whitecircle_live_receipt.json",
]

if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "fastapi[standard]==0.167.0",
            "pyyaml==6.0.4",
            "pypdf==7.3.1",
            "python-docx>=1.1.0",
            "z3-solver==5.5.0.0",
        )
        .env({"PYTHONPATH": "/app"})
        .add_local_dir(str(ROOT / "carveout"), remote_path="/app/carveout", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(ROOT / "web"), remote_path="/app/web")
        .add_local_file(str(ROOT / "scripts" / "firecrawl_ingest.py"), remote_path="/app/scripts/firecrawl_ingest.py")
        .add_local_file(
            str(ROOT / "scripts" / "generate_rollouts_and_offline_grpo.py"),
            remote_path="/app/scripts/generate_rollouts_and_offline_grpo.py",
        )
    )

    for _fname in ALLOWED_ARTIFACTS:
        _fpath = ROOT / "artifacts" / _fname
        if _fpath.exists():
            image = image.add_local_file(str(_fpath), remote_path=f"/app/artifacts/{_fname}")

    _zerogpu_cfg_path = ROOT / "artifacts" / "zerogpu_halo_endpoints.json"
    if _zerogpu_cfg_path.exists():
        image = image.add_local_file(str(_zerogpu_cfg_path), remote_path="/app/artifacts/zerogpu_halo_endpoints.json")

    for _demo_fname in (
        "litil_clause_check_walkthrough_1080p.mp4",
        "litil_clause_check_walkthrough_1080p.webm",
        "litil_clause_check_walkthrough_1080p.vtt",
        "litil_clause_check_poster_1080p.png",
    ):
        _demo_fpath = ROOT / "artifacts" / "demo_video" / _demo_fname
        if _demo_fpath.exists():
            image = image.add_local_file(
                str(_demo_fpath),
                remote_path=f"/app/artifacts/demo_video/{_demo_fname}",
            )
else:
    image = None


def create_modal_fastapi_app() -> Any:
    import ipaddress
    import json
    from fastapi import FastAPI, Request, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    from carveout.live_auditor import (
        SAMPLE_HAR_PRESETS,
        audit_live_domain,
        audit_uploaded_har,
    )
    from carveout.mcp_server import execute_mcp_tool
    from carveout.policy_verifier import HAS_Z3
    from carveout.web_api import (
        ALLOWED_ARTIFACTS as WEB_ALLOWED_ARTIFACTS,
        ALLOWED_CORS_ORIGINS,
        ALLOWED_DEMO_MEDIA,
        ARTIFACTS_DIR,
        CONTENT_SECURITY_POLICY_HEADER,
        LIVE_CRAWL_RATE_LIMITER,
        LIVE_TIER2_PROVENANCE_DISPLAY_BADGE,
        MAX_ASGI_BODY_BYTES,
        _attach_top_level_buyer_fields,
        _load_json_if_exists,
        build_benchmarks_payload,
        build_doc_preview_payload,
        build_health_payload,
        build_observatory_payload,
        build_presets_payload,
        build_redline_dpo_export,
        build_stats_payload,
        build_vendor_comparison_payload,
        draft_vendor_fix_clause,
        enrich_audit_provenance,
        extract_safe_client_ip,
        handle_agent_surface_query,
        handle_audit_upload_payload,
        handle_redline_clause_payload,
        handle_workbench_redline_payload,
        iter_audit_sse_events,
        set_private_upload_external_store,
        should_enforce_baseten_rate_limit,
        should_enforce_live_rate_limit,
        simulate_financials,
        stash_bundle_texts_from_audit,
        verify_policy_fix,
    )
    from carveout.zdr_canary import get_default_canary_store

    if modal is not None:
        try:
            set_private_upload_external_store(
                modal.Dict.from_name("carveout-private-upload-previews", create_if_missing=True)
            )
        except Exception:
            pass

    api = FastAPI(
        title="Litil Clause Check & CARVEOUT Live ZDR Audit API",
        version="4.0.0",
        description=(
            "CPU-only serverless API ($0/hr idle, gpu=None, min_containers=0) serving audited SaaS/AI "
            "vendor bundles, verbatim SHA-256 document previews, Z3 SMT live policy fix re-testing, "
            "and optional live URL / document upload verification."
        ),
    )

    class BodySizeLimitAndSecurityHeadersMiddleware:
        """Enforce <= 12.5 MiB request body before JSON parsing and attach hardening headers."""

        def __init__(self, app_inner: Any, max_body_bytes: int = MAX_ASGI_BODY_BYTES) -> None:
            self.app = app_inner
            self.max_body_bytes = int(max_body_bytes)

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http":
                await self.app(scope, receive, send)
                return

            raw_headers = scope.get("headers") or []
            for hk, hv in raw_headers:
                if hk.lower() == b"content-length":
                    try:
                        if int(hv.decode("latin-1").strip()) > self.max_body_bytes:
                            await self._send_413(send)
                            return
                    except ValueError:
                        pass

            seen_bytes = 0
            exceeded = False

            async def _guarded_receive() -> dict[str, Any]:
                nonlocal seen_bytes, exceeded
                msg = await receive()
                if msg.get("type") == "http.request":
                    chunk = msg.get("body") or b""
                    seen_bytes += len(chunk)
                    if seen_bytes > self.max_body_bytes:
                        exceeded = True
                        raise _PayloadTooLargeError()
                return msg

            async def _guarded_send(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start":
                    hdrs = list(message.get("headers") or [])
                    existing = {k.lower() for k, _ in hdrs}
                    is_hf_space = bool(os.environ.get("SPACE_ID", "").strip())
                    sec_pairs = [
                        (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"strict-origin-when-cross-origin"),
                        (b"content-security-policy", CONTENT_SECURITY_POLICY_HEADER.encode("latin-1")),
                    ]
                    if not is_hf_space:
                        sec_pairs.append((b"x-frame-options", b"DENY"))
                    for sk, sv in sec_pairs:
                        if sk not in existing:
                            hdrs.append((sk, sv))
                    message = {**message, "headers": hdrs}
                await send(message)

            class _PayloadTooLargeError(Exception):
                pass

            try:
                await self.app(scope, _guarded_receive, _guarded_send)
            except _PayloadTooLargeError:
                if exceeded:
                    await self._send_413(send)

        async def _send_413(self, send: Any) -> None:
            payload = json.dumps({"error": "Request body exceeds 12.5 MiB maximum size limit."}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 413,
                    "headers": [
                        (b"content-type", b"application/json; charset=utf-8"),
                        (b"content-length", str(len(payload)).encode("ascii")),
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"strict-origin-when-cross-origin"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": payload})

    api.add_middleware(GZipMiddleware, minimum_size=1024)
    api.add_middleware(BodySizeLimitAndSecurityHeadersMiddleware, max_body_bytes=MAX_ASGI_BODY_BYTES)
    api.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_CORS_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "X-Preview-Token"],
    )

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        return build_health_payload(
            service="carveout-live-api",
            runtime_mode="cpu_only_serverless",
        )

    @api.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    _presets_gzip_cache: dict[str, bytes] = {}

    def _get_precompressed_presets() -> tuple[bytes, bytes]:
        if "raw" not in _presets_gzip_cache:
            import gzip as _gzip

            raw_b = json.dumps(build_presets_payload(), ensure_ascii=False).encode("utf-8")
            _presets_gzip_cache["raw"] = raw_b
            _presets_gzip_cache["gzip"] = _gzip.compress(raw_b, compresslevel=6)
        return _presets_gzip_cache["raw"], _presets_gzip_cache["gzip"]

    # Pre-warm presets memo once during ASGI app initialization so first user GET /api/presets is <150ms
    try:
        _get_precompressed_presets()
    except Exception:
        pass

    @api.get("/api/presets")
    def presets(request: Request) -> Response:
        raw_b, gz_b = _get_precompressed_presets()
        accept_enc = (request.headers.get("accept-encoding") or "").lower()
        if "gzip" in accept_enc:
            return Response(
                content=gz_b,
                media_type="application/json",
                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding", "Cache-Control": "no-store"},
            )
        return Response(content=raw_b, media_type="application/json", headers={"Cache-Control": "no-store"})

    @api.get("/api/benchmarks")
    def benchmarks() -> dict[str, Any]:
        return build_benchmarks_payload()

    @api.get("/api/observatory")
    def observatory() -> dict[str, Any]:
        return build_observatory_payload()

    @api.get("/api/stats")
    def stats() -> dict[str, Any]:
        return build_stats_payload()

    @api.get("/api/doc_preview")
    def doc_preview(request: Request, domain: str = "openrouter.ai", doc: str = "", preview_token: str = "") -> Any:
        try:
            eff_tok = (request.headers.get("X-Preview-Token") or "").strip() or preview_token
            payload = build_doc_preview_payload(domain, doc, preview_token=eff_tok)
            if eff_tok:
                return JSONResponse(content=payload, headers={"Cache-Control": "private, no-store"})
            return payload
        except PermissionError as perm_err:
            return JSONResponse(status_code=403, content={"error": str(perm_err)})
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.get("/api/zdr_router_audit")
    def zdr_router_audit(
        request: Request,
        model: str = "google/gemma-4-26b-a4b-it",
        force_live: bool = False,
    ) -> Any:
        from carveout.live_telemetry import inspect_openrouter_zdr_model

        if bool(force_live) and should_enforce_live_rate_limit(url_or_domain="openrouter-zdr.live", force_live=True):
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"telemetry:{_request_client_ip(request)}")
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for live router probes ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        try:
            return inspect_openrouter_zdr_model(model, force_live=bool(force_live))
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.get("/api/surface_xray")
    def surface_xray(
        request: Request,
        domain: str = "openrouter.ai",
        force_live: bool = False,
    ) -> Any:
        from carveout.live_telemetry import inspect_public_surface_xray

        if bool(force_live) and should_enforce_live_rate_limit(url_or_domain=domain, force_live=True):
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"telemetry:{_request_client_ip(request)}")
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for live surface probes ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        try:
            return inspect_public_surface_xray(domain, force_live=bool(force_live))
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.get("/api/agent_surface")
    def agent_surface(
        request: Request,
        domain: str = "openrouter.ai",
        force_live: bool = False,
    ) -> Any:
        if bool(force_live) and should_enforce_live_rate_limit(url_or_domain=domain, force_live=True):
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"telemetry:{_request_client_ip(request)}")
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for live agent surface probes ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        try:
            return handle_agent_surface_query(domain, force_live=bool(force_live))
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.get("/api/compare_vendors")
    def compare_vendors(
        domain_a: str | None = None,
        domain_b: str | None = None,
        domain: str | None = None,
        second: str | None = None,
        plan_tier: str = "Self-Serve Pro",
    ) -> Any:
        from fastapi.responses import JSONResponse

        resolved_a = domain_a or domain or "anthropic.com"
        resolved_b = domain_b or second or "openai.com"
        try:
            return build_vendor_comparison_payload(resolved_a, resolved_b, plan_tier=plan_tier)
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.api_route("/demo/{filename}", methods=["GET", "HEAD"])
    def get_demo_media(filename: str) -> Any:
        from fastapi import HTTPException
        from fastapi.responses import FileResponse

        media_type = ALLOWED_DEMO_MEDIA.get(filename)
        if not media_type:
            raise HTTPException(status_code=403, detail=f"Demo media {filename!r} is not allowlisted")
        fpath = ARTIFACTS_DIR / "demo_video" / filename
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail=f"Demo media {filename!r} not found")
        return FileResponse(path=str(fpath), media_type=media_type)

    @api.get("/api/artifacts/{filename}")
    def get_artifact(filename: str) -> Any:
        from fastapi import HTTPException

        if filename not in WEB_ALLOWED_ARTIFACTS:
            raise HTTPException(status_code=403, detail=f"Artifact {filename!r} is not allowlisted")
        fpath = ARTIFACTS_DIR / filename
        if not fpath.exists():
            raise HTTPException(status_code=404, detail=f"Artifact {filename!r} not yet generated")
        from carveout.web_api import sanitize_public_api_payload
        return sanitize_public_api_payload(_load_json_if_exists(fpath, {}))

    @api.get("/api/trajectories")
    def trajectories() -> dict[str, Any]:
        from carveout.web_api import sanitize_public_api_payload
        return sanitize_public_api_payload(_load_json_if_exists(ARTIFACTS_DIR / "b200_trajectory_replays.json", {"cases": []}))

    @api.get("/api/audit/stream")
    def audit_stream(
        request: Request,
        url: str = "openrouter.ai",
        plan_tier: str = "Self-Serve Pro",
        force_live: bool = False,
    ) -> Any:
        from fastapi.responses import JSONResponse

        if should_enforce_live_rate_limit(url_or_domain=url, force_live=bool(force_live)):
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(_request_client_ip(request))
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for uncached live audits ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        def _gen():
            for item in iter_audit_sse_events(
                url,
                plan_tier=plan_tier,
                force_live=bool(force_live),
                persist_cache=False,
                audit_fn=audit_live_domain,
            ):
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.post("/api/audit")
    def audit_post(request: Request, body: dict[str, Any]) -> Any:
        from fastapi.responses import JSONResponse

        url_val = str(body.get("url", "vaultcode.dev")).strip()
        force_live = bool(body.get("force_live", False))
        if should_enforce_live_rate_limit(url_or_domain=url_val, force_live=force_live):
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(_request_client_ip(request))
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for uncached live audits ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        out = execute_mcp_tool(
            "audit_url",
            {
                "url": url_val,
                "plan_tier": body.get("plan_tier", "Self-Serve Pro"),
                "force_live": force_live,
            },
        )
        _attach_top_level_buyer_fields(out)
        stash_bundle_texts_from_audit(out)
        return out

    @api.post("/api/audit_upload")
    def audit_upload_post(request: Request, body: dict[str, Any]) -> Any:
        from fastapi.responses import JSONResponse

        url_hint = str(body.get("url") or "").strip()
        force_live = bool(body.get("force_live", False))
        if should_enforce_live_rate_limit(url_or_domain=url_hint or "uncached-upload.live", force_live=force_live):
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(_request_client_ip(request))
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for uncached live audits ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        try:
            upload_out = handle_audit_upload_payload(body)
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})
        stash_bundle_texts_from_audit(upload_out)
        return JSONResponse(content=upload_out, headers={"Cache-Control": "private, no-store"})

    @api.post("/api/audit_har")
    def audit_har_post(body: dict[str, Any]) -> Any:
        try:
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            preset_id = body.get("preset_id")
            if preset_id and preset_id in SAMPLE_HAR_PRESETS:
                p = SAMPLE_HAR_PRESETS[preset_id]
                return audit_uploaded_har(
                    p["har"],
                    first_party_domain=str(body.get("first_party_domain") or p["first_party_domain"]),
                    consent_click_ts_ms=int(body.get("consent_click_ts_ms", p["consent_click_ts_ms"])),
                    disclosed_subprocessors=body.get("disclosed_subprocessors") or p["disclosed_subprocessors"],
                )
            har_obj = body.get("har") if isinstance(body.get("har"), dict) else body
            subs_raw = body.get("disclosed_subprocessors")
            if isinstance(subs_raw, str):
                subs = [s.strip() for s in subs_raw.replace(",", "\n").splitlines() if s.strip()]
            elif isinstance(subs_raw, list):
                subs = [str(s).strip() for s in subs_raw if str(s).strip()]
            else:
                subs = None
            return audit_uploaded_har(
                har_obj,
                first_party_domain=str(body.get("first_party_domain") or ""),
                consent_click_ts_ms=int(body["consent_click_ts_ms"]) if "consent_click_ts_ms" in body and body["consent_click_ts_ms"] is not None else None,
                disclosed_subprocessors=subs,
            )
        except (ValueError, TypeError, KeyError) as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.post("/api/simulate")
    def simulate_post(body: dict[str, Any]) -> Any:
        try:
            return simulate_financials(body)
        except (ValueError, TypeError, KeyError) as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.post("/api/verify_fix")
    def verify_fix_post(request: Request, body: dict[str, Any]) -> Any:
        from fastapi.responses import JSONResponse

        custom_txt = str(
            body.get("custom_clause_text")
            if body.get("custom_clause_text") is not None
            else (body.get("override_clause_text") or "")
        ).strip()
        if custom_txt and should_enforce_baseten_rate_limit():
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"baseten:{_request_client_ip(request)}")
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for live AI clause verification ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        try:
            return verify_policy_fix(body)
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.post("/api/draft_fix_clause")
    def draft_fix_clause_post(request: Request, body: dict[str, Any]) -> Any:
        from fastapi.responses import JSONResponse

        if should_enforce_baseten_rate_limit():
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"baseten:{_request_client_ip(request)}")
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for live AI clause drafting ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        try:
            return draft_vendor_fix_clause(body)
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.post("/api/whitecircle_verify")
    def whitecircle_verify_post(request: Request, body: dict[str, Any]) -> Any:
        from fastapi.responses import JSONResponse
        from carveout.live_telemetry import verify_audit_with_whitecircle

        allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"wc:{_request_client_ip(request)}")
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"available": False, "error": "Rate limit exceeded for live White Circle checks.", "retry_after_seconds": retry_after},
                headers={"Retry-After": str(retry_after)},
            )
        return verify_audit_with_whitecircle(
            domain=str(body.get("domain") or "openrouter.ai"),
            plan_tier=str(body.get("plan_tier") or "Self-Serve Pro"),
            summary_text=str(body.get("summary_text") or ""),
            citations=body.get("citations") if isinstance(body.get("citations"), list) else None,
        )

    @api.post("/api/redline")
    def redline_post(body: dict[str, Any]) -> Any:
        try:
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            return build_redline_dpo_export(
                str(body.get("domain", "vaultcode.dev")),
                body.get("axis"),
                str(body.get("plan_tier", "Self-Serve Pro")),
            )
        except (ValueError, TypeError, KeyError) as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.post("/api/redline_clause")
    def redline_clause_post(request: Request, body: dict[str, Any]) -> Any:
        from fastapi.responses import JSONResponse

        if should_enforce_baseten_rate_limit():
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"baseten:{_request_client_ip(request)}")
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for live AI clause redlining ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        try:
            return handle_redline_clause_payload(body)
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.post("/api/workbench_redline")
    def workbench_redline_post(request: Request, body: dict[str, Any]) -> Any:
        from fastapi.responses import JSONResponse

        is_retest_only = bool(body.get("edited_redline_text") and str(body.get("edited_redline_text")).strip())
        if not is_retest_only and should_enforce_baseten_rate_limit():
            allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"baseten:{_request_client_ip(request)}")
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": f"Rate limit exceeded for live AI workbench redlining ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        try:
            return handle_workbench_redline_payload(body)
        except ValueError as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    def _request_base_url(request: Request, explicit_base: str | None = None) -> str:
        if explicit_base and str(explicit_base).strip().startswith(("http://", "https://")):
            return str(explicit_base).strip().rstrip("/")
        proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "https").split(",")[0].strip()
        host = (request.headers.get("host") or request.url.netloc or "127.0.0.1:4188").strip()
        return f"{proto}://{host}"

    def _request_client_ip(request: Request) -> str:
        fallback_host = request.client.host if request.client else "127.0.0.1"
        return extract_safe_client_ip(request.headers.get("x-forwarded-for") or "", fallback_host)

    @api.get("/api/canary/generate")
    def canary_generate_get(
        request: Request,
        domain: str = "openrouter.ai",
        model: str | None = None,
        endpoint_url: str | None = None,
        plan_tier: str = "Self-Serve Pro",
        callback_base_url: str | None = None,
    ) -> Any:
        try:
            return get_default_canary_store().generate_probe(
                domain=domain,
                model=model,
                endpoint_url=endpoint_url,
                plan_tier=plan_tier,
                callback_base_url=_request_base_url(request, callback_base_url),
            )
        except (ValueError, TypeError) as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.post("/api/canary/generate")
    def canary_generate_post(request: Request, body: dict[str, Any]) -> Any:
        try:
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            return get_default_canary_store().generate_probe(
                domain=str(body.get("domain") or "openrouter.ai"),
                model=body.get("model"),
                endpoint_url=body.get("endpoint_url"),
                plan_tier=str(body.get("plan_tier") or "Self-Serve Pro"),
                callback_base_url=_request_base_url(request, body.get("callback_base_url")),
            )
        except (ValueError, TypeError) as val_err:
            return JSONResponse(status_code=400, content={"error": str(val_err)})

    @api.api_route("/api/canary/hit/{token}", methods=["GET", "POST"])
    def canary_hit(token: str, request: Request, sim: str = "0") -> dict[str, Any]:
        from fastapi import HTTPException

        is_sim = str(sim).lower() in {"1", "true", "yes"}
        full_path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        rec = get_default_canary_store().record_hit(
            token,
            user_agent=request.headers.get("user-agent", ""),
            request_path=full_path,
            client_ip=_request_client_ip(request),
            is_simulated=is_sim,
        )
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Invalid canary token {token!r}")
        return rec

    @api.get("/api/canary/status/{token}")
    def canary_status(token: str) -> dict[str, Any]:
        from fastapi import HTTPException

        st = get_default_canary_store().get_status(token)
        if st is None:
            raise HTTPException(status_code=404, detail=f"Unknown canary token {token!r}")
        return st

    static_web_dir = Path("/app/web") if Path("/app/web").exists() else (ROOT / "web")
    api.mount("/", StaticFiles(directory=str(static_web_dir), html=True), name="static")
    return api


if modal is not None and app is not None and image is not None:

    @app.function(
        image=image,
        gpu=None,
        cpu=0.5,
        memory=512,
        min_containers=0,
        scaledown_window=60,
        secrets=[modal.Secret.from_name("carveout-live-secrets")],
    )
    @modal.asgi_app()
    def web() -> Any:
        return create_modal_fastapi_app()
