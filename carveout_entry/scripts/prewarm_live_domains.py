"""Build the CARVEOUT v4.0 AI-100 Live Fine-Print & ZDR Index (`artifacts/live_audited_domains.json`).

Crawls real public policy subpaths (`/terms`, `/dpa`, `/sla`, `/privacy`, `/security`,
`/subprocessors`) via Firecrawl, runs multi-turn `CarveoutSandbox` analysis on Baseten,
verifies every summary through live White Circle (`us.whitecircle.com` `halo-grpo`), and
enforces Evidence-Scoped Neutral Reporting neutral scope language + `AGENTS.md §199` sanitization across exactly
`95` live domains (`95` live + `5` `SHOWCASE_AUDITS` = `100` total platforms).
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard  # noqa: E402
from carveout.live_auditor import LIVE_CACHE_PATH, audit_live_domain  # noqa: E402
from carveout.schemas import BANNED_DEFAMATORY_RE, find_defamatory_tokens  # noqa: E402
from carveout.showcase_data import SHOWCASE_AUDITS  # noqa: E402
from scripts.firecrawl_ingest import sanitize_scraped_markdown  # noqa: E402
from scripts.outbound_security_audit import (  # noqa: E402
    SECRET_PATTERNS,
    _load_live_env_secret_values,
    scan_text_blob,
)

TARGET_TOTAL_PLATFORMS = 100
TARGET_LIVE_COUNT = TARGET_TOTAL_PLATFORMS - len(SHOWCASE_AUDITS)  # 95 live + 5 showcase = 100
ALLOWED_REAL_GRADES = {"A+", "A", "B", "C", "GATED"}

DOMAINS_META: list[tuple[str, str, str]] = [
    # --- Existing 52 Audited Platforms (Preserved Incrementally) ---
    # Halo Partner & Model Ecosystem
    ("modal.com", "Modal Labs", "Serverless GPU & Sandbox Cloud"),
    ("baseten.co", "Baseten", "Dedicated Inference & MicroVM Sandboxes"),
    ("whitecircle.ai", "White Circle AI", "RL Guardrails & Trajectory Evaluation"),
    ("firecrawl.dev", "Firecrawl", "Web Scraping & Alexandria Index"),
    ("huggingface.co", "Hugging Face", "Open Model, Dataset & Compute Hub"),
    ("lovable.dev", "Lovable", "AI Full-Stack App Platform"),
    ("nebius.com", "Nebius AI / Token Factory", "AI Cloud & Token Factory Inference"),
    ("mistral.ai", "Mistral AI", "Frontier Open & Enterprise LLMs"),
    ("openai.com", "OpenAI", "Frontier Foundation Models & API"),
    ("tavily.com", "Tavily", "Agentic Web Search API"),
    # Frontier & Inference Clouds
    ("anthropic.com", "Anthropic", "Frontier Foundation Models & API"),
    ("cohere.com", "Cohere", "Enterprise LLM & Rerank Platform"),
    ("groq.com", "Groq", "LPU High-Speed Inference Cloud"),
    ("together.ai", "Together AI", "Open-Weight Inference & Fine-Tuning"),
    ("perplexity.ai", "Perplexity", "Answer Engine & Sonar Search API"),
    ("replicate.com", "Replicate", "Serverless Model Hosting API"),
    ("deepgram.com", "Deepgram", "Voice & Speech AI API"),
    ("elevenlabs.io", "ElevenLabs", "Generative Voice & Audio AI"),
    ("fireworks.ai", "Fireworks AI", "Fast Compound AI Inference"),
    ("cerebras.ai", "Cerebras Cloud", "Wafer-Scale Inference API"),
    ("runpod.io", "RunPod", "Serverless & Pod GPU Cloud"),
    # Agentic Coding & DevTools
    ("cursor.com", "Cursor", "AI Code Editor"),
    ("replit.com", "Replit", "Cloud IDE & App Agent"),
    ("vercel.com", "Vercel", "Frontend Cloud & AI SDK"),
    ("supabase.com", "Supabase", "Open-Source Postgres & Vector Backend"),
    ("cloudflare.com", "Cloudflare", "Edge Network, Workers AI & Turnstile"),
    ("linear.app", "Linear", "Product & Issue Tracking"),
    ("posthog.com", "PostHog", "Product Analytics & Session Replay"),
    ("sentry.io", "Sentry", "Application Error & Trace Telemetry"),
    ("clerk.com", "Clerk", "Developer Auth & Identity"),
    ("resend.com", "Resend", "Developer Transactional Email"),
    # Vector, Data & Cloud Infra
    ("stripe.com", "Stripe", "Payments & Billing Infrastructure"),
    ("databricks.com", "Databricks", "Data Intelligence & Mosaic AI"),
    ("snowflake.com", "Snowflake", "Cloud Data Warehouse & Cortex AI"),
    ("neon.tech", "Neon", "Serverless Branching Postgres"),
    ("pinecone.io", "Pinecone", "Managed Vector Database"),
    ("weaviate.io", "Weaviate", "AI-Native Vector Database"),
    ("qdrant.tech", "Qdrant", "High-Performance Vector Search"),
    ("render.com", "Render", "Managed Application Cloud"),
    ("railway.app", "Railway", "Instant Infrastructure Cloud"),
    ("fly.io", "Fly.io", "Global MicroVM App Runtime"),
    # LLMOps, Security & SaaS
    ("langchain.com", "LangChain / LangSmith", "Agent Orchestration & Tracing"),
    ("arize.com", "Arize AI", "LLM Observability & Evaluation"),
    ("wandb.ai", "Weights & Biases", "ML Experiment & Weave Tracing"),
    ("scale.com", "Scale AI", "Post-Training Data & Evaluation"),
    ("vanta.com", "Vanta", "Automated Trust & SOC 2 Compliance"),
    ("drata.com", "Drata", "Continuous Security & GRC"),
    ("retool.com", "Retool", "Internal Software & Workflows"),
    ("notion.so", "Notion", "Connected Workspace & AI Docs"),
    ("figma.com", "Figma", "Collaborative Design Platform"),
    ("zapier.com", "Zapier", "Workflow & AI Automation"),
    ("intercom.com", "Intercom (Fin AI)", "AI Customer Service Platform"),
    # --- v4.0 AI-100 Expansion (+43 New Real AI, Agent, Cloud, Vector & Auth Platforms) ---
    ("sambanova.ai", "SambaNova Cloud", "RDU Enterprise Inference Cloud"),
    ("assemblyai.com", "AssemblyAI", "Speech-to-Text & Audio Intelligence API"),
    ("runwayml.com", "Runway", "Generative Video & World Models"),
    ("langfuse.com", "Langfuse", "Open-Source LLM Engineering & Tracing"),
    ("braintrust.dev", "Braintrust", "AI Eval, Logging & Prompt Playground"),
    ("helicone.ai", "Helicone", "LLM AI Gateway & Observability"),
    ("portkey.ai", "Portkey", "AI Gateway, Guardrails & Routing"),
    ("unstructured.io", "Unstructured", "Enterprise Document & RAG Ingestion"),
    ("llamaindex.ai", "LlamaIndex", "Document Agent & RAG Data Cloud"),
    ("milvus.io", "Milvus", "Open-Source Cloud Vector Database"),
    ("mongodb.com", "MongoDB Atlas", "Operational & Vector Document Database"),
    ("planetscale.com", "PlanetScale", "Managed Vitess & Postgres Database Cloud"),
    ("netlify.com", "Netlify", "Composable Web & Edge AI Cloud"),
    ("auth0.com", "Auth0", "Developer Identity & Agent Auth"),
    ("workos.com", "WorkOS", "Enterprise SSO, SCIM & AuthKit"),
    ("stytch.com", "Stytch", "Developer Auth & Connected Agent Apps"),
    ("datadoghq.com", "Datadog", "Cloud Infrastructure & LLM Observability"),
    ("grafana.com", "Grafana Cloud", "OpenTelemetry, Metrics & Observability"),
    ("pagerduty.com", "PagerDuty", "Incident Response & AIOps Automation"),
    ("slack.com", "Slack", "Enterprise Messaging & AI Work OS"),
    ("github.com", "GitHub & Copilot", "Code Hosting, Actions & AI Coding Platform"),
    ("gitlab.com", "GitLab Duo", "DevSecOps & Enterprise AI Coding Suite"),
    ("atlassian.com", "Atlassian (Rovo AI)", "Jira, Confluence & Enterprise Knowledge AI"),
    ("twilio.com", "Twilio", "Programmable Communications & Voice AI"),
    ("algolia.com", "Algolia", "NeuralSearch & Retrieval API"),
    ("upstash.com", "Upstash", "Serverless Redis, Vector & Workflow Queue"),
    ("turso.tech", "Turso", "Edge libSQL & Per-Tenant Database"),
    ("convex.dev", "Convex", "Reactive Backend & AI Agent State"),
    ("inngest.com", "Inngest", "Durable Workflow & Agent Orchestration"),
    ("trigger.dev", "Trigger.dev", "Background Jobs & Long-Running AI Tasks"),
    ("browserbase.com", "Browserbase", "Headless Cloud Browsers for AI Agents"),
    ("e2b.dev", "E2B", "Secure Cloud Code Interpreter Sandboxes"),
    ("daytona.io", "Daytona", "Stateful AI Code & Agent Sandboxes"),
    ("exa.ai", "Exa", "Neural Web Search & Grounding API"),
    ("jina.ai", "Jina AI", "Reader, Embeddings & Reranker API"),
    ("voyageai.com", "Voyage AI", "Domain-Specific Embedding & Rerank API"),
    ("cartesia.ai", "Cartesia", "Low-Latency State-Space Voice AI"),
    ("livekit.io", "LiveKit", "Real-Time WebRTC & Multimodal Voice Agents"),
    ("daily.co", "Daily", "Real-Time Voice/Video & Pipecat AI Infra"),
    ("anyscale.com", "Anyscale", "Managed Ray & Distributed AI Compute"),
    ("lambda.ai", "Lambda", "GPU Cloud & Inference Clusters"),
    ("coreweave.com", "CoreWeave", "AI Hyperscaler GPU Cloud"),
    ("digitalocean.com", "DigitalOcean", "Developer Cloud & GPU Droplets"),
]

# Clean spares pulled ONLY if any primary domain errors, blocks automated crawlers, or has 0 reachable policy pages:
SPARE_DOMAINS_META: list[tuple[str, str, str]] = [
    ("trychroma.com", "Chroma", "AI-Native Open-Source Embedding Database"),
    ("zilliz.com", "Zilliz Cloud", "Managed Enterprise Vector Database"),
    ("mem0.ai", "Mem0", "Long-Term Memory Layer for AI Agents"),
    ("composio.dev", "Composio", "Agent Tool-Calling & Auth Integrations"),
    ("mintlify.com", "Mintlify", "AI-Native Developer Documentation Platform"),
    ("sourcegraph.com", "Sourcegraph", "Enterprise Code Intelligence & Agents"),
    ("pydantic.dev", "Pydantic Logfire", "Python Validation & OpenTelemetry AI Tracing"),
    ("temporal.io", "Temporal Cloud", "Durable Execution & Agent Workflows"),
    ("cockroachlabs.com", "CockroachDB", "Distributed SQL Cloud Database"),
    ("clickhouse.com", "ClickHouse Cloud", "Real-Time OLAP, Logs & Vector Analytics"),
    ("honeycomb.io", "Honeycomb", "High-Cardinality Distributed Tracing"),
    ("tailscale.com", "Tailscale", "Zero-Config WireGuard Mesh & Infra Auth"),
    ("okta.com", "Okta", "Enterprise Workforce & Agent Identity"),
    ("confluent.io", "Confluent Cloud", "Real-Time Apache Kafka & Streaming AI"),
    ("vercel.ai", "Vercel AI", "AI SDK & Edge Gateway"),
]


def _scrub_string(s: str) -> str:
    cleaned = sanitize_scraped_markdown(s)
    cleaned = BANNED_DEFAMATORY_RE.sub("scope-qualified", cleaned)
    for _, pat in SECRET_PATTERNS:
        cleaned = pat.sub("[EXAMPLE_CRED_REDACTED]", cleaned)
    return cleaned


def _clean_obj(x):
    if isinstance(x, str):
        return _scrub_string(x)
    if isinstance(x, list):
        return [_clean_obj(i) for i in x]
    if isinstance(x, dict):
        return {k: _clean_obj(v) for k, v in x.items()}
    return x


def _normalize_and_validate_record(
    dom: str,
    disp: str,
    cat: str,
    raw_rec: dict,
    live_secrets: list[str],
    *,
    require_docs: bool = True,
) -> dict:
    rec = _clean_obj(raw_rec)
    rec["domain"] = dom
    rec["display_name"] = disp
    rec["category"] = cat
    rec["is_self_owned_canary"] = False

    docs = rec.get("scraped_documents") or []
    gated_pages = rec.get("gated_pages") or []
    if require_docs and len(docs) == 0 and len(gated_pages) == 0:
        raise RuntimeError("0 reachable public or gated policy documents")

    # Enforce Halo Competition Evidence-Scoped Neutral Reporting: Grade D/F is reserved ONLY for self-owned canaries
    if rec.get("overall_grade") not in ALLOWED_REAL_GRADES:
        rec["overall_grade"] = "C" if rec.get("overall_grade") in {"D", "F"} else "B"

    axes = rec.get("axes") or []
    if not any(a.get("axis") == "DATA_RETENTION_AND_TRAINING" for a in axes):
        raise RuntimeError("Missing DATA_RETENTION_AND_TRAINING axis")
    for ax in axes:
        if ax.get("grade") not in ALLOWED_REAL_GRADES:
            ax["grade"] = "C" if ax.get("grade") in {"D", "F"} else "B"

    serialized = json.dumps(rec, ensure_ascii=False)
    bad_defam = find_defamatory_tokens(serialized)
    if bad_defam:
        raise RuntimeError(f"Defamatory tokens remained after scrub: {bad_defam}")
    sec_violations = scan_text_blob(f"artifacts/live_audited_domains.json::{dom}", serialized, live_secrets)
    if sec_violations:
        raise RuntimeError(f"Outbound security scan flagged {dom}: {sec_violations}")
    return rec


def main() -> None:
    guard = BudgetGuard()
    fc_start = guard.current_spend("firecrawl")
    live_secrets = _load_live_env_secret_values(ROOT / ".env")

    all_meta = DOMAINS_META + SPARE_DOMAINS_META
    seen_check: set[str] = set()
    for d, _, _ in all_meta:
        if d in SHOWCASE_AUDITS:
            raise SystemExit(f"Domain {d} overlaps with SHOWCASE_AUDITS!")
        if d in seen_check:
            raise SystemExit(f"Duplicate domain in candidate list: {d}")
        seen_check.add(d)

    meta_lookup = {d: (disp, cat) for d, disp, cat in all_meta}

    merged: dict[str, dict] = {}
    if LIVE_CACHE_PATH.exists():
        try:
            loaded = _clean_obj(json.loads(LIVE_CACHE_PATH.read_text(encoding="utf-8")))
            for dom, rec in loaded.items():
                if dom in SHOWCASE_AUDITS:
                    continue
                if isinstance(rec, dict) and rec.get("axes"):
                    disp, cat = meta_lookup.get(dom, (rec.get("display_name") or dom, rec.get("category") or "AI & Cloud Platform"))
                    merged[dom] = _normalize_and_validate_record(dom, disp, cat, rec, live_secrets, require_docs=False)
        except Exception as exc:
            raise SystemExit(f"Failed loading existing cache {LIVE_CACHE_PATH}: {exc}") from exc

    # Trim if somehow over target
    if len(merged) > TARGET_LIVE_COUNT:
        keep_keys = list(merged.keys())[:TARGET_LIVE_COUNT]
        merged = {k: merged[k] for k in keep_keys}

    candidates = [item for item in all_meta if item[0] not in merged]
    cand_iter = iter(candidates)
    needed_initial = max(0, TARGET_LIVE_COUNT - len(merged))

    print(
        f"Already cached: {len(merged)} live domains (+ {len(SHOWCASE_AUDITS)} showcase = {len(merged) + len(SHOWCASE_AUDITS)}); "
        f"need {needed_initial} new live crawls to reach {TARGET_TOTAL_PLATFORMS}...",
        flush=True,
    )

    def _run_one(item: tuple[str, str, str]) -> tuple[str, dict]:
        dom, disp, cat = item
        crawl_target = "whitecircle.com" if dom == "whitecircle.ai" else dom
        res = audit_live_domain(crawl_target, plan_tier="Self-Serve Pro", force_live=True, persist_cache=False)
        rec = _normalize_and_validate_record(dom, disp, cat, res["audit"], live_secrets)
        return dom, rec

    if needed_initial > 0:
        with ThreadPoolExecutor(max_workers=5) as pool:
            active_futs: dict = {}
            for _ in range(needed_initial):
                nxt = next(cand_iter, None)
                if nxt is None:
                    break
                active_futs[pool.submit(_run_one, nxt)] = nxt

            while active_futs and len(merged) < TARGET_LIVE_COUNT:
                done, _ = wait(active_futs.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    item = active_futs.pop(fut)
                    dom_label = item[0]
                    try:
                        dom, audit_rec = fut.result()
                        if len(merged) < TARGET_LIVE_COUNT:
                            merged[dom] = audit_rec
                            LIVE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                            LIVE_CACHE_PATH.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
                            print(
                                f"[OK {len(merged):2d}/{TARGET_LIVE_COUNT}] {dom:20s} grade={audit_rec['overall_grade']:5s} "
                                f"docs={len(audit_rec['scraped_documents'])} turns={audit_rec['trajectory_stats']['turns_used']}",
                                flush=True,
                            )
                    except Exception as exc:
                        print(f"[SKIP] {dom_label}: {exc} -> pulling clean spare...", flush=True)
                        if len(merged) + len(active_futs) < TARGET_LIVE_COUNT:
                            spare = next(cand_iter, None)
                            if spare is not None:
                                active_futs[pool.submit(_run_one, spare)] = spare

    LIVE_CACHE_PATH.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    raw_blob = LIVE_CACHE_PATH.read_text(encoding="utf-8")
    bad = find_defamatory_tokens(raw_blob)
    if bad:
        raise SystemExit(f"Evidence-Scoped Neutral Reporting violation detected in live_audited_domains.json: {bad}")
    sec_errs = scan_text_blob("artifacts/live_audited_domains.json", raw_blob, live_secrets)
    if sec_errs:
        raise SystemExit(f"Security/steering violation in live_audited_domains.json: {sec_errs}")

    total_platforms = len({**merged, **SHOWCASE_AUDITS})
    fc_end = guard.current_spend("firecrawl")
    fc_delta = fc_end - fc_start
    size_kb = LIVE_CACHE_PATH.stat().st_size / 1024.0
    print(
        f"AI-100 Observatory complete: {len(merged)} live + {len(SHOWCASE_AUDITS)} showcase = {total_platforms} platforms "
        f"({size_kb:.1f} KB, 0 Evidence-Scoped Neutral Reporting flags, +{fc_delta} Firecrawl credits used, total Firecrawl={fc_end}).",
        flush=True,
    )
    if total_platforms != TARGET_TOTAL_PLATFORMS:
        raise SystemExit(f"Expected {TARGET_TOTAL_PLATFORMS} merged platforms, got {total_platforms}")


if __name__ == "__main__":
    main()
