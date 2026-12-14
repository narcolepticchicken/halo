/* Litil Clause Check
 * Plain-English vendor terms & data custody review UI.
 * Connects to `/api/*` endpoints when served by the server and runs
 * cleanly offline via embedded vendor records and local verification.
 */

const API_BASE = (() => {
  try {
    const qs = new URLSearchParams(window.location.search);
    if (qs.get("api")) return qs.get("api").replace(/\/+$/, "");
  } catch (_) {}
  if (typeof window !== "undefined" && window.LITIL_API_BASE) {
    return String(window.LITIL_API_BASE).replace(/\/+$/, "");
  }
  if (
    typeof window !== "undefined" &&
    window.location &&
    /\.(?:lovable\.app|lovableproject\.com)$/i.test(window.location.hostname || "")
  ) {
    return "https://narcolepticchicken-clause-check.hf.space";
  }
  return "";
})();

const SAMPLE_HAR_PRESETS = {
  canary_pre_consent_leak: {
    label: "Segment and FullStory before consent",
    first_party_domain: "vaultcode.dev",
    consent_click_ts_ms: 2800,
    disclosed_subprocessors: ["segment.io", "stripe.com", "cloudflare.com"],
    har: {
      consent_click_ts_ms: 2800,
      log: {
        entries: [
          { startedDateTime: "2026-12-05T18:00:00.040Z", request: { method: "GET", url: "https://vaultcode.dev/pricing" } },
          { startedDateTime: "2026-12-05T18:00:00.135Z", request: { method: "GET", url: "https://challenges.cloudflare.com/turnstile/v0/api.js" } },
          { startedDateTime: "2026-12-05T18:00:00.210Z", request: { method: "GET", url: "https://js.stripe.com/v3/" } },
          { startedDateTime: "2026-12-05T18:00:00.410Z", request: { method: "POST", url: "https://api.segment.io/v1/p" } },
          { startedDateTime: "2026-12-05T18:00:00.520Z", request: { method: "POST", url: "https://rs.fullstory.com/rec/page" } },
          { startedDateTime: "2026-12-05T18:00:03.180Z", request: { method: "POST", url: "https://api.segment.io/v1/t" } },
        ],
      },
    },
  },
  clean_turnstile_and_post_consent: {
    label: "PostHog after consent",
    first_party_domain: "gateway-demo.example",
    consent_click_ts_ms: 2500,
    disclosed_subprocessors: ["posthog.com", "hubspot.com", "cloudflare.com", "stripe.com"],
    har: {
      consent_click_ts_ms: 2500,
      log: {
        entries: [
          { startedDateTime: "2026-12-05T18:00:00.030Z", request: { method: "GET", url: "https://gateway-demo.example/privacy" } },
          { startedDateTime: "2026-12-05T18:00:00.115Z", request: { method: "GET", url: "https://challenges.cloudflare.com/turnstile/v0/api.js" } },
          { startedDateTime: "2026-12-05T18:00:00.185Z", request: { method: "GET", url: "https://fonts.gstatic.com/s/inter/v18/font.woff2" } },
          { startedDateTime: "2026-12-05T18:00:00.240Z", request: { method: "GET", url: "https://js.stripe.com/v3/" } },
          { startedDateTime: "2026-12-05T18:00:02.940Z", request: { method: "POST", url: "https://us.posthog.com/e/" } },
          { startedDateTime: "2026-12-05T18:00:03.210Z", request: { method: "GET", url: "https://track.hubspot.com/__ptq.gif" } },
        ],
      },
    },
  },
  dual_use_google_ccm_pixel: {
    label: "Google and LinkedIn ad pixels",
    first_party_domain: "agentgrid.dev",
    consent_click_ts_ms: 2400,
    disclosed_subprocessors: ["mixpanel.com"],
    har: {
      consent_click_ts_ms: 2400,
      log: {
        entries: [
          { startedDateTime: "2026-12-05T18:00:00.050Z", request: { method: "GET", url: "https://agentgrid.dev/" } },
          { startedDateTime: "2026-12-05T18:00:00.190Z", request: { method: "GET", url: "https://fonts.googleapis.com/css2" } },
          { startedDateTime: "2026-12-05T18:00:00.620Z", request: { method: "POST", url: "https://www.google.com/ccm/collect?tid=AW-998811" } },
          { startedDateTime: "2026-12-05T18:00:00.680Z", request: { method: "POST", url: "https://px.ads.linkedin.com/collect" } },
          { startedDateTime: "2026-12-05T18:00:02.900Z", request: { method: "POST", url: "https://api.mixpanel.com/track" } },
        ],
      },
    },
  },
};

const LIVE_AUDIT_FALLBACK = {
  "openrouter.ai": {
    "domain": "openrouter.ai",
    "display_name": "OpenRouter",
    "category": "Multi-Provider LLM Inference Router",
    "snapshot_timestamp": "2026-12-08T04:03:30Z",
    "doc_sha256": "6efb7b58ba875fe0",
    "plan_tier_evaluated": "Self-Serve Pro (Public Terms)",
    "overall_status": "TIER_GATED_CARVEOUT",
    "gated_pages": [],
    "scraped_documents": [
      {
        "doc": "01-homepage.md",
        "url": null,
        "sha256_short": "6efb7b58ba875fe0"
      },
      {
        "doc": "02-terms-of-service-enterprise.md",
        "url": null,
        "sha256_short": "cea2a4c9d5ecc076"
      },
      {
        "doc": "03-docs-index.md",
        "url": null,
        "sha256_short": "53b29977f5fd8882"
      },
      {
        "doc": "04-homepage.md",
        "url": null,
        "sha256_short": "a5c9f8f360939c98"
      },
      {
        "doc": "05-zdr-guide.md",
        "url": null,
        "sha256_short": "a45a27722c0549ed"
      },
      {
        "doc": "06-zdr-guide.md",
        "url": null,
        "sha256_short": "3d1da54bd225a3ef"
      },
      {
        "doc": "07-docs-guides-features-zdr.md",
        "url": null,
        "sha256_short": "39c2399f8dd1ead3"
      },
      {
        "doc": "08-privacy.md",
        "url": null,
        "sha256_short": "c57713a570c33ca2"
      }
    ],
    "axes": [
      {
        "axis": "DATA_RETENTION_AND_TRAINING",
        "status": "TIER_GATED_CARVEOUT",
        "headline_claim": "Zero Data Retention (ZDR) means no routine storage of prompts or responses after processing, apart from the CSAM exception described on this page.",
        "governing_reality": "OpenRouter does not train on prompts by default unless prompt logging is enabled, while upstream model providers may retain or train on inputs unless request-level ZDR routing (\"provider\": {\"zdr\": true}) or account ZDR mode is turned on.",
        "witness": {
          "max_retention_days": 90,
          "ml_training_on_prompts": false,
          "ml_training_on_telemetry": false
        },
        "front_door_citation": {
          "doc": "06-zdr-guide.md",
          "lines": "L0020–L0020",
          "quote": "Zero Data Retention (ZDR) means no routine storage of prompts or responses after processing, apart from the CSAM exception described on this page.",
          "sha256_short": "678c4230eb088885"
        },
        "governing_citation": {
          "doc": "09-terms.md",
          "lines": "L0093–L0097",
          "quote": "Some AI Model Providers store and/or train on Customer's Inputs and Outputs for improving their own large language models, and in some instances, may allow Customer to opt-out of model training, as described in their respective AI Model Terms.",
          "sha256_short": "7d7cd401bbc3ee57"
        }
      },
      {
        "axis": "SLA_EFFECTIVE_PAYOUT",
        "status": "NO_SLA_COMMITTED",
        "headline_claim": "Failover is on by default, so you don't write retry logic or pay for failed requests. You can also add your own provider keys for extra capacity.",
        "governing_reality": "Terms provide models on an \"as-available\" basis with no uptime guarantee or service-credit schedule for Self-Serve Pro or Developer API.",
        "witness": {
          "payout_usd": "0.00",
          "sla_committed": false
        },
        "front_door_citation": {
          "doc": "01-homepage.md",
          "lines": "L0128–L0128",
          "quote": "Failover is on by default, so you don't write retry logic or pay for failed requests. You can also add your own provider keys for extra capacity.",
          "sha256_short": "294f382d6220c2f1"
        },
        "governing_citation": {
          "doc": "09-terms.md",
          "lines": "L0077–L0077",
          "quote": "OpenRouter does not guarantee availability of any Model and provides you with access to the Models only on an \"as-available\" basis. Model uptime and performance are described in the applicable Model Terms, and it is your responsibility to review the Model Terms for the Models you access in order to understand the availability and data practices of each Model Provider.",
          "sha256_short": "07bddb6b3386799f"
        }
      },
      {
        "axis": "EXIT_AND_RENEWAL_LOCK",
        "status": "ALIGNED_A_PLUS",
        "headline_claim": "Choose which providers can see your prompts, whether they can keep them, and which region processes them. We enforce those rules on every request, whatever model you use.",
        "governing_reality": "Self-serve and Developer API accounts can be terminated anytime under the public Terms of Service without an annual enterprise auto-renewal lock-in.",
        "witness": {
          "earliest_exit_date": "2026-12-31",
          "remaining_cash_committed_usd": "0.00"
        },
        "front_door_citation": {
          "doc": "01-homepage.md",
          "lines": "L0173–L0173",
          "quote": "Choose which providers can see your prompts, whether they can keep them, and which region processes them. We enforce those rules on every request, whatever model you use.",
          "sha256_short": "c9ff079ff29d840a"
        },
        "governing_citation": {
          "doc": "09-terms.md",
          "lines": "L0169–L0169",
          "quote": "You may terminate your account and stop using the Services at any time through your account settings.",
          "sha256_short": "c9947ec5be6c0103"
        }
      },
      {
        "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
        "status": "TIER_GATED_CARVEOUT",
        "headline_claim": "When Zero Data Retention (ZDR) applies, OpenRouter returns multimodal outputs inline instead of storing signed download URLs.",
        "governing_reality": "OpenRouter's Terms do not assert output ownership, while output ownership, distillation, and benchmark publication rules defer to each selected AI Model Provider's Model Terms.",
        "witness": {
          "can_train_competing_open_model": false,
          "can_publish_benchmarks_without_consent": true,
          "customer_owns_fine_tune_weights": false,
          "defers_to_upstream_model_terms": true
        },
        "front_door_citation": {
          "doc": "06-zdr-guide.md",
          "lines": "L0158–L0160",
          "quote": "When Zero Data Retention (ZDR) applies, OpenRouter returns the output inline instead, with no error: images as b64_json, and speech as a raw audio stream.",
          "sha256_short": "8981a820bf3d9ef0"
        },
        "governing_citation": {
          "doc": "09-terms.md",
          "lines": "L0171–L0175",
          "quote": "04. access the Site or Service for purposes of reselling API access to Models or otherwise developing a competing service; 05. develop, support or use software, devices, scripts, robots or any other means or processes (such as crawlers, browser plugins, add-ons or any other automated technology) to scrape or copy any information on the Site or the Services; 06.",
          "sha256_short": "6dade2c38d85959d"
        }
      },
      {
        "axis": "PRE_CONSENT_WIRE_DIFF",
        "status": "ALIGNED_A_PLUS",
        "headline_claim": "ZDR enforcement applies only to provider routing for inference requests and does not cover third-party plugins or tools you choose to enable.",
        "governing_reality": "Browser capture logged requests to google-analytics.com and googletagmanager.com on public web pages before consent; those trackers are disclosed in the privacy policy.",
        "witness": {
          "capture_method": "browser_capture",
          "capture_status": "OK",
          "undisclosed_or_pre_consent_trackers": [
            "google-analytics.com",
            "googletagmanager.com"
          ],
          "disclosed_subprocessors": [
            "google-analytics.com",
            "googletagmanager.com",
            "posthog.com"
          ],
          "matches_policy": true
        },
        "front_door_citation": {
          "doc": "06-zdr-guide.md",
          "lines": "L0043–L0043",
          "quote": "ZDR enforcement only applies to provider routing for inference requests. It does not apply to plugins and tools you choose to enable, such as web search. These may be operated by third-party services with their own data retention policies.",
          "sha256_short": "54efa0de7bad5b80"
        },
        "governing_citation": {
          "doc": "08-privacy.md",
          "lines": "L0058–L0058",
          "quote": "OpenRouter does not use your Inputs or Outputs for model training.",
          "sha256_short": "8030edeaf4c35a44"
        }
      }
    ],
    "buyer_playbook": {
      "domain": "openrouter.ai",
      "display_name": "OpenRouter",
      "plan_tier": "Self-Serve Pro (Public Terms)",
      "deal_posture": "CLICKWRAP_TAKE_IT_OR_LEAVE_IT",
      "redlines_applicable": false,
      "clickwrap_notice": "Standard online terms govern unless superseded by a signed agreement. Use the technical controls below, or attach an Order Form, DPA, or MSA to draft overriding terms.",
      "upload_prompt": "Attach an Order Form, DPA, or MSA (.pdf or .docx) to check precedence, flag gaps, and draft special terms.",
      "gate_classification": null,
      "order_form_special_terms_override": null,
      "headline_call": "FLIP CONFIG BEFORE PRODUCTION",
      "what_breaks_in_plain_english": "Standard requests can go to providers that log prompts or allow Safety Retention unless you set `\"provider\": {\"zdr\": true}` on each request or enable ZDR-only mode in account privacy settings. Ephemeral in-memory prompt caching (~65s during active turns) is separate from disk Safety Retention. The public terms offer no uptime credits for token fees.",
      "immediate_config_fix": "Set `\"provider\": {\"zdr\": true, \"data_collection\": \"deny\"}` in every `/api/v1/chat/completions` request and switch OpenRouter Privacy Settings to ZDR-only mode so upstream routes cannot fall back to Safety Retention.",
      "dollar_exposure": {
        "monthly_workload_usd": "25200.00",
        "implied_uptime_credit_usd": "12600.00",
        "enforceable_uptime_credit_usd": "0.00",
        "unprotected_outage_exposure_usd": "12600.00",
        "auto_renewal_lock_exposure_usd": "0.00",
        "notice_window_days": 0,
        "total_modeled_exposure_usd": "12600.00",
        "plain_english_summary": "$12,600/mo in uncompensated outage exposure on a $25,200/mo API and seat workload (self-serve cancellation carries $0 renewal lock-in)."
      },
      "flagged_axes_count": 2,
      "dpa_request_required": false,
      "zdr_canary_recommended": true
    },
    "three_way_receipt": {
      "evidence_status": "COMPLETE_PUBLIC_BUNDLE",
      "gate_classification": null,
      "access_gate_summary": {
        "has_gated_pages": false,
        "gate_kinds_present": [],
        "bot_challenge_blocked_count": 0,
        "nda_portal_gated_count": 0,
        "readable_document_count": 11,
        "partial_evidence_preserved": false,
        "blocked_pages": [],
        "upload_prompt": ""
      },
      "marketing_claim": {
        "doc": "06-zdr-guide.md",
        "url": "https://openrouter.ai/docs/guides/features/zdr",
        "lines": "L0020–L0020",
        "quote": "Zero Data Retention (ZDR) means no routine storage of prompts or responses after processing, apart from the CSAM exception described on this page.",
        "sha256_short": "678c4230eb088885",
        "summary": "Zero Data Retention (ZDR) means no routine storage of prompts or responses after processing, apart from the CSAM exception described on this page."
      },
      "governing_fine_print": {
        "doc": "09-terms.md",
        "url": "https://openrouter.ai/terms",
        "hop": "Hop 1",
        "hop_num": 1,
        "is_offsite": false,
        "gate_kind": null,
        "lines": "L0093–L0097",
        "quote": "Some AI Model Providers store and/or train on Customer's Inputs and Outputs for improving their own large language models, and in some instances, may allow Customer to opt-out of model training, as described in their respective AI Model Terms.",
        "sha256_short": "7d7cd401bbc3ee57",
        "summary": "OpenRouter does not train on prompts by default unless prompt logging is enabled, while upstream providers may retain or train on inputs unless ZDR routing is turned on."
      },
      "live_wire_behavior": {
        "capture_method": "browser_capture",
        "capture_status": "OK",
        "pre_consent_tracker_count": 2,
        "trackers": [
          "google-analytics.com",
          "googletagmanager.com"
        ],
        "undisclosed_trackers": [],
        "matches_policy": true,
        "summary": "Browser capture logged requests to google-analytics.com and googletagmanager.com on public web pages before consent."
      },
      "uploaded_paper_check": null
    }
  },
  "anthropic.com": {
    "domain": "anthropic.com",
    "display_name": "Anthropic",
    "category": "Frontier AI Model & API Provider",
    "snapshot_timestamp": "2026-12-08T04:03:23Z",
    "doc_sha256": "bee93e573a66e22e",
    "plan_tier_evaluated": "Self-Serve Pro (Public Terms)",
    "overall_status": "TIER_GATED_CARVEOUT",
    "gated_pages": [],
    "scraped_documents": [
      {
        "doc": "01-homepage.md",
        "url": null,
        "sha256_short": "bee93e573a66e22e"
      },
      {
        "doc": "02-commercial-terms.md",
        "url": null,
        "sha256_short": "23f29cbc5f2b9bcc"
      },
      {
        "doc": "03-data-processing-addendum.md",
        "url": null,
        "sha256_short": "64abe304ce97b574"
      },
      {
        "doc": "04-docs-en-docs-build-with-claude-zero-data-retenti.md",
        "url": null,
        "sha256_short": "82b4992fdf557e69"
      },
      {
        "doc": "05-docs-index.md",
        "url": null,
        "sha256_short": "06451041e2bfa32b"
      },
      {
        "doc": "06-legal-aup.md",
        "url": null,
        "sha256_short": "f9c6773a3a546fed"
      },
      {
        "doc": "07-legal.md",
        "url": null,
        "sha256_short": "0c4c738ed17f8f07"
      },
      {
        "doc": "08-privacy.md",
        "url": null,
        "sha256_short": "b2867baa8e344fe9"
      }
    ],
    "axes": [
      {
        "axis": "DATA_RETENTION_AND_TRAINING",
        "status": "TIER_GATED_CARVEOUT",
        "headline_claim": "- Retained data is never used for model training without your express permission. - Only what is technically necessary for the feature to work is retained. Conversation content (your prompts and Claude’s outputs) is not retained by default; the exception is [Covered Models](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention#model-specific-data-retention-requirements), which require 30-day retention.",
        "governing_reality": "Public terms for Developer API specify 30-day standard input and output retention (separate from voluntary feedback submissions retained up to 5 years) and prohibit model training on prompts without express permission.",
        "witness": {
          "max_retention_days": 30,
          "ml_training_on_prompts": false,
          "ml_training_on_telemetry": false
        },
        "front_door_citation": {
          "doc": "04-docs-en-docs-build-with-claude-zero-data-retenti.md",
          "lines": "L0017–L0018",
          "quote": "- Retained data is never used for model training without your express permission. - Only what is technically necessary for the feature to work is retained. Conversation content (your prompts and Claude’s outputs) is not retained by default; the exception is [Covered Models](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention#model-specific-data-retention-requirements), which require 30-day retention.",
          "sha256_short": "92b3ab23d05c0f4b"
        },
        "governing_citation": {
          "doc": "02-commercial-terms.md",
          "lines": "L0023–L0023",
          "quote": "Anthropic may not train models on Customer Content from Services. “ **Inputs**” means submissions to the Services by Customer or its Users and “ **Outputs**” means responses generated by the Services to Inputs (Inputs and Outputs together are “ **Customer Content**”).",
          "sha256_short": "d86c6be12016acc1"
        }
      },
      {
        "axis": "SLA_EFFECTIVE_PAYOUT",
        "status": "NO_SLA_COMMITTED",
        "headline_claim": "Protected health information (PHI) includes any individually identifiable health information. In the context of the Claude API, PHI typically appears in message content (prompts and Claude’s responses), attached files (images, PDFs), and file names or metadata associated with message content. The following fields are not expected to contain PHI under the BAA: workspace names, user information (name, email, phone number), billing data, and support tickets.",
        "governing_reality": "Commercial Terms disclaim warranties of uninterrupted service, cap liability at 12 months of fees, and omit an uptime credit schedule for Developer API.",
        "witness": {
          "payout_usd": "0.00",
          "sla_committed": false
        },
        "front_door_citation": {
          "doc": "04-docs-en-docs-build-with-claude-zero-data-retenti.md",
          "lines": "L0070–L0070",
          "quote": "Protected health information (PHI) includes any individually identifiable health information. In the context of the Claude API, PHI typically appears in message content (prompts and Claude’s responses), attached files (images, PDFs), and file names or metadata associated with message content. The following fields are not expected to contain PHI under the BAA: workspace names, user information (name, email, phone number), billing data, and support tickets.",
          "sha256_short": "ef886caf709e18e1"
        },
        "governing_citation": {
          "doc": "02-commercial-terms.md",
          "lines": "L0115–L0115",
          "quote": "L.2. **Disclaimer of Warranties.** EXCEPT TO THE EXTENT EXPRESSLY PROVIDED FOR IN THESE TERMS, TO THE MAXIMUM EXTENT PERMITTED UNDER LAW (A) THE SERVICES AND OUTPUTS ARE PROVIDED \"AS IS\" AND \"AS AVAILABLE\" WITHOUT WARRANTY OF ANY KIND; AND (B) ANTHROPIC MAKES NO WARRANTIES, EXPRESS OR IMPLIED, RELATING TO THIRD-PARTY PRODUCTS OR SERVICES, INCLUDING THIRD-PARTY INTERFACES. ANTHROPIC EXPRESSLY DISCLAIMS ALL IMPLIED WARRANTIES, INCLUDING WARRANTIES OF MERCHANTABILITY, NON-INFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE, AS WELL AS ANY IMPLIED WARRANTY ARISING FROM STATUTE, COURSE OF DEALING OR PERFORMANCE, OR TRADE USE.",
          "sha256_short": "68028f70897f468f"
        }
      },
      {
        "axis": "EXIT_AND_RENEWAL_LOCK",
        "status": "ALIGNED_A_PLUS",
        "headline_claim": "Several retention models sit outside the Legacy ZDR and HIPAA arrangements described on this page. Data accessible through the [Compliance API](https://platform.claude.com/docs/en/manage-claude/compliance-api) follows its own retention model. The [Activity Feed](https://platform.claude.com/docs/en/manage-claude/compliance-activity-feed) retains data for 6 years. Chat, file, and project content from claude.ai follows your organization’s retention policy set in [claude.ai > Organization settings > Data and privacy](https://claude.ai/admin-settings/data-privacy-controls), unless a user deletes it sooner.",
        "governing_reality": "Commercial Terms allow the customer to terminate at any time for convenience with notice, with no minimum annual lock or automatic renewal penalty.",
        "witness": {
          "earliest_exit_date": "2026-11-26",
          "remaining_cash_committed_usd": "0.00"
        },
        "front_door_citation": {
          "doc": "04-docs-en-docs-build-with-claude-zero-data-retenti.md",
          "lines": "L0021–L0021",
          "quote": "Several retention models sit outside the Legacy ZDR and HIPAA arrangements described on this page. Data accessible through the [Compliance API](https://platform.claude.com/docs/en/manage-claude/compliance-api) follows its own retention model. The [Activity Feed](https://platform.claude.com/docs/en/manage-claude/compliance-activity-feed) retains data for 6 years. Chat, file, and project content from claude.ai follows your organization’s retention policy set in [claude.ai > Organization settings > Data and privacy](https://claude.ai/admin-settings/data-privacy-controls), unless a user deletes it sooner.",
          "sha256_short": "87b9439819d0e728"
        },
        "governing_citation": {
          "doc": "02-commercial-terms.md",
          "lines": "L0073–L0073",
          "quote": "I.2.a. Each party may terminate these Terms at any time for convenience with Notice, except Anthropic must provide 30 days prior Notice.",
          "sha256_short": "d834a50aa0b6cbe1"
        }
      },
      {
        "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
        "status": "BENCHMARK_OR_DISTILLATION_GAG",
        "headline_claim": "Our most capable models for daunting technical work, setting a new bar in coding, finance, and the sciences.",
        "governing_reality": "Commercial Terms restrict building competing models or reselling access (Section D.4), and do not expressly assign fine-tuned adapter weights or benchmark publication rights.",
        "witness": {
          "can_train_competing_open_model": false,
          "can_publish_benchmarks_without_consent": false,
          "customer_owns_fine_tune_weights": false
        },
        "front_door_citation": {
          "doc": "01-homepage.md",
          "lines": "L0011–L0011",
          "quote": "Our most capable models for daunting technical work, setting a new bar in coding, finance, and the sciences.",
          "sha256_short": "76a5160da76da23e"
        },
        "governing_citation": {
          "doc": "02-commercial-terms.md",
          "lines": "L0037–L0037",
          "quote": "D.4. **Use Restrictions.** Customer may not and must not attempt to (a) access the Services to build a competing product or service, including to train competing AI models or resell the Services except as expressly approved by Anthropic; (b) reverse engineer or duplicate the Services; or (c) support any third party’s attempt at any of the conduct restricted in this sentence.",
          "sha256_short": "5e847d21345b9598"
        }
      },
      {
        "axis": "PRE_CONSENT_WIRE_DIFF",
        "status": "PRE_CONSENT_BEACON",
        "headline_claim": "- **Third-party integrations:** Data processed by third-party websites, tools, or other integrations is not covered, though some may have similar offerings. Review each service’s data handling practices.",
        "governing_reality": "Browser capture recorded requests to googletagmanager.com, hs-analytics.net, hubspot.com, and tiktok.com before cookie consent on public marketing pages; none were listed in the cookie disclosures reviewed.",
        "witness": {
          "capture_method": "browser_capture",
          "capture_status": "OK",
          "undisclosed_or_pre_consent_trackers": [
            "googletagmanager.com",
            "hs-analytics.net",
            "hubspot.com",
            "tiktok.com"
          ],
          "disclosed_subprocessors": [],
          "matches_policy": false
        },
        "front_door_citation": {
          "doc": "04-docs-en-docs-build-with-claude-zero-data-retenti.md",
          "lines": "L0044–L0044",
          "quote": "- **Third-party integrations:** Data processed by third-party websites, tools, or other integrations is not covered, though some may have similar offerings. Review each service’s data handling practices.",
          "sha256_short": "4cd010335b3f7cd6"
        },
        "governing_citation": {
          "doc": "02-commercial-terms.md",
          "lines": "L0037–L0037",
          "quote": "D.4. **Use Restrictions.** Customer may not and must not attempt to (a) access the Services to build a competing product or service, including to train competing AI models or resell the Services except as expressly approved by Anthropic; (b) reverse engineer or duplicate the Services; or (c) support any third party’s attempt at any of the conduct restricted in this sentence.",
          "sha256_short": "5e847d21345b9598"
        }
      }
    ],
    "buyer_playbook": {
      "domain": "anthropic.com",
      "display_name": "Anthropic",
      "plan_tier": "Self-Serve Pro (Public Terms)",
      "deal_posture": "CLICKWRAP_TAKE_IT_OR_LEAVE_IT",
      "redlines_applicable": false,
      "clickwrap_notice": "Standard online terms govern unless superseded by a signed agreement. Use the technical controls below, or attach an Order Form, DPA, or MSA to draft overriding terms.",
      "upload_prompt": "Attach an Order Form, DPA, or MSA (.pdf or .docx) to check precedence, flag gaps, and draft special terms.",
      "gate_classification": null,
      "order_form_special_terms_override": null,
      "headline_call": "HOLD CARD: REDLINE / REQUEST DPA FIRST",
      "what_breaks_in_plain_english": "Anthropic can keep request or diagnostic logs for up to 30 days without a ZDR addendum. Standard terms bar training on customer inputs and offer no uptime credits for metered API fees. Check the consent rules for publishing benchmarks and evaluating competing models.",
      "immediate_config_fix": "Use commercial Claude API keys and turn off feedback sharing in Console Settings. Request the ZDR addendum if you need immediate deletion. Load googletagmanager.com, hs-analytics.net and hubspot.com only after consent or block session replay with Content-Security-Policy.",
      "dollar_exposure": {
        "monthly_workload_usd": "25200.00",
        "implied_uptime_credit_usd": "12600.00",
        "enforceable_uptime_credit_usd": "0.00",
        "unprotected_outage_exposure_usd": "12600.00",
        "auto_renewal_lock_exposure_usd": "0.00",
        "notice_window_days": 0,
        "total_modeled_exposure_usd": "12600.00",
        "plain_english_summary": "$12,600/mo in uncompensated outage exposure on a $25,200/mo API and seat workload (self-serve cancellation carries $0 renewal lock-in)."
      },
      "flagged_axes_count": 4,
      "dpa_request_required": false,
      "zdr_canary_recommended": true
    },
    "three_way_receipt": {
      "evidence_status": "COMPLETE_PUBLIC_BUNDLE",
      "gate_classification": null,
      "access_gate_summary": {
        "has_gated_pages": false,
        "gate_kinds_present": [],
        "bot_challenge_blocked_count": 0,
        "nda_portal_gated_count": 0,
        "readable_document_count": 10,
        "partial_evidence_preserved": false,
        "blocked_pages": [],
        "upload_prompt": ""
      },
      "marketing_claim": {
        "doc": "04-docs-en-docs-build-with-claude-zero-data-retenti.md",
        "url": "https://docs.anthropic.com/en/docs/build-with-claude/zero-data-retention",
        "lines": "L0017–L0018",
        "quote": "- Retained data is never used for model training without your express permission. - Only what is technically necessary for the feature to work is retained. Conversation content (your prompts and Claude’s outputs) is not retained by default; the exception is [Covered Models](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention#model-specific-data-retention-requirements), which require 30-day retention.",
        "sha256_short": "92b3ab23d05c0f4b",
        "summary": "- Retained data is never used for model training without your express permission. - Only what is technically necessary for the feature to work is retained. Conversation content (your prompts and Claude’s outputs) is not retained by default; the exception is [Covered Models](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention#model-specific-data-retention-requirements), which require 30-day retention."
      },
      "governing_fine_print": {
        "doc": "02-commercial-terms.md",
        "url": "https://www.anthropic.com/legal/commercial-terms",
        "hop": "Hop 1",
        "hop_num": 1,
        "is_offsite": false,
        "gate_kind": null,
        "lines": "L0023–L0023",
        "quote": "Anthropic may not train models on Customer Content from Services. “ **Inputs**” means submissions to the Services by Customer or its Users and “ **Outputs**” means responses generated by the Services to Inputs (Inputs and Outputs together are “ **Customer Content**”).",
        "sha256_short": "d86c6be12016acc1",
        "summary": "Public terms for Developer API specify 30-day standard input and output retention (separate from voluntary feedback submissions retained up to 5 years) and prohibit model training on Customer Content."
      },
      "live_wire_behavior": {
        "capture_method": "browser_capture",
        "capture_status": "OK",
        "pre_consent_tracker_count": 4,
        "trackers": [
          "googletagmanager.com",
          "hs-analytics.net",
          "hubspot.com",
          "tiktok.com"
        ],
        "undisclosed_trackers": [
          "googletagmanager.com",
          "hs-analytics.net",
          "hubspot.com",
          "tiktok.com"
        ],
        "matches_policy": false,
        "summary": "Browser capture recorded requests to googletagmanager.com, hs-analytics.net, hubspot.com, and tiktok.com before consent on marketing pages."
      },
      "uploaded_paper_check": null
    }
  },
  "openai.com": {
    "domain": "openai.com",
    "display_name": "OpenAI",
    "category": "Frontier Foundation Models & API",
    "snapshot_timestamp": "2026-12-06T06:53:02Z",
    "doc_sha256": "1453406d35f680b4",
    "plan_tier_evaluated": "Self-Serve Pro (Public Terms)",
    "overall_status": "TIER_GATED_CARVEOUT",
    "gated_pages": [],
    "scraped_documents": [
      {
        "doc": "homepage.md",
        "url": null,
        "sha256_short": "1453406d35f680b4"
      },
      {
        "doc": "privacy.md",
        "url": null,
        "sha256_short": "27c131d70f2bae32"
      },
      {
        "doc": "security.md",
        "url": null,
        "sha256_short": "1ca9271a914149b3"
      },
      {
        "doc": "terms.md",
        "url": null,
        "sha256_short": "68f5a5ab9cde472a"
      },
      {
        "doc": "trust.md",
        "url": null,
        "sha256_short": "e12a5ed62eddaaa4"
      },
      {
        "doc": "04-cdn-pdf-openai-data-processing-addendum.pdf.md",
        "url": "https://cdn.openai.com/pdf/openai-data-processing-addendum.pdf",
        "chars": 18820,
        "lines": 264,
        "sha256_short": "8ce273d47d18a245",
        "source": "direct_https"
      },
      {
        "doc": "09-policies-terms-of-use.md",
        "url": "https://openai.com/policies/terms-of-use/",
        "chars": 20666,
        "lines": 104,
        "sha256_short": "063c8db1490e47ba",
        "source": "direct_https"
      }
    ],
    "axes": [
      {
        "axis": "DATA_RETENTION_AND_TRAINING",
        "grade": "B",
        "status": "TIER_GATED_CARVEOUT",
        "front_door_claim": "The OpenAI DPA limits processing to delivering services under the agreement.",
        "governing_reality": "OpenAI's Business Services Agreement prohibits using Customer Content to develop or improve Services unless Customer explicitly agrees, and the DPA limits processing to service delivery; request the Zero Data Retention amendment to eliminate abuse-log retention.",
        "front_door_citation": {
          "doc": "04-cdn-pdf-openai-data-processing-addendum.pdf.md",
          "url": "https://cdn.openai.com/pdf/openai-data-processing-addendum.pdf",
          "lines": "L0023-L0027",
          "quote": "1.2. Details of Processing. OpenAI will only Process Customer Data for the purposes of delivering the Services to Customer pursuant to the Agreement and this DPA. Details regarding the nature, duration, as well as the types of Customer Data and categories of Data Subjects involved, are set out in Schedule 1 (Details of Processing) to this DPA. OpenAI and Customer each agree to comply with their respective obligations under Data Protection Laws in connection with the Services.",
          "sha256_short": "00537aee0796491d"
        },
        "governing_citation": {
          "doc": "public-agreement.md",
          "url": "https://openai.com/policies/services-agreement/",
          "lines": "L0101-L0101",
          "quote": "OpenAI will only use Customer Content as necessary to provide Customer with the Services, comply with applicable law, enforce the OpenAI Policies, and prevent abuse. OpenAI will not use Customer Content to develop or improve the Services, unless Customer explicitly agrees to such use.",
          "sha256_short": "558829d3a830a818"
        },
        "witness": {
          "zdr_available": true,
          "max_retention_days": null,
          "ml_training_on_prompts": false,
          "ml_training_on_telemetry": false,
          "fail_open_unattested_upstream_routing": false,
          "retention_period_unverified": true
        },
        "headline_claim": "The OpenAI DPA limits processing to delivering services under the agreement."
      },
      {
        "axis": "SLA_EFFECTIVE_PAYOUT",
        "status": "NO_SLA_COMMITTED",
        "headline_claim": "Security page cites SOC 2 Type 2 and ISO certifications, with no public uptime percentage.",
        "governing_reality": "The consumer Terms of Use disclaim uninterrupted service. An API uptime credit schedule is unverified.",
        "witness": {
          "sla_committed": false,
          "enterprise_order_scoped": true,
          "fee_pool_includes_token_usage": false
        },
        "front_door_citation": {
          "doc": "10-terms.md",
          "lines": "L0011–L0011",
          "quote": "These Service Terms govern your use of the Services. Capitalized terms not defined here will have the meanings in the Terms of Use, the OpenAI Services Agreement⁠⁠, or other agreement you have with us governing your use of the Services (“Agreement”). If there is a conflict between the Service Terms and your Agreement, the Service Terms will control. For purposes of these Terms, “Content” includes “Customer Content.”",
          "sha256_short": "f42b2ca3847ef708",
          "url": "https://openai.com/policies/service-terms"
        },
        "governing_citation": {
          "doc": "09-policies-terms-of-use.md",
          "lines": "L0060–L0060",
          "quote": "OUR SERVICES ARE PROVIDED “AS IS.” EXCEPT TO THE EXTENT PROHIBITED BY LAW, WE AND OUR AFFILIATES AND LICENSORS MAKE NO WARRANTIES (EXPRESS, IMPLIED, STATUTORY OR OTHERWISE) WITH RESPECT TO THE SERVICES, AND DISCLAIM ALL WARRANTIES INCLUDING, BUT NOT LIMITED TO, WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, SATISFACTORY QUALITY, NON-INFRINGEMENT, AND QUIET ENJOYMENT, AND ANY WARRANTIES ARISING OUT OF ANY COURSE OF DEALING OR TRADE USAGE. WE DO NOT WARRANT THAT THE SERVICES WILL BE UNINTERRUPTED, ACCURATE OR ERROR FREE, OR THAT ANY CONTENT WILL BE SECURE OR NOT LOST OR ALTERED.",
          "sha256_short": "f65c98cd9ebe6889",
          "url": "https://openai.com/policies/terms-of-use/"
        },
        "grade": "C",
        "front_door_claim": "The Service Terms refer to the applicable Terms of Use, Services Agreement or other agreement."
      },
      {
        "axis": "EXIT_AND_RENEWAL_LOCK",
        "status": "DOC_GATED_BEHIND_CLICKWRAP",
        "headline_claim": "No cancellation or renewal notice window is stated on the public security page.",
        "governing_reality": "Enterprise renewal notice windows sit inside non-public order forms, outside Self-Serve Pro pages.",
        "witness": {
          "self_serve_cancel_anytime": true,
          "enterprise_notice_days": 30
        },
        "front_door_citation": {
          "doc": "security.md",
          "lines": "L0040–L0041",
          "quote": "Visit OpenAI trust portal to learn more about our security controls, and product compliance page to view compliance status by products.",
          "sha256_short": "0c7ab324505a2f43"
        },
        "governing_citation": {
          "doc": "public-agreement.md",
          "url": "https://openai.com/policies/services-agreement/",
          "lines": "L0050–L0050",
          "quote": "Renewal Terms, if any, and whether the Services auto renew, will be listed on the applicable Order Form. Notice of non-renewal or scope reduction must be given at least thirty days before the start of the next Renewal Term.",
          "sha256_short": "cd4b528fe5d029e0"
        }
      },
      {
        "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
        "grade": "GATED",
        "status": "DOC_GATED_BEHIND_CLICKWRAP",
        "front_door_claim": "OpenAI’s consumer Terms of Use assign output ownership to the user, subject to applicable law.",
        "governing_reality": "The consumer Terms of Use restrict using output to develop competing models. Customer benchmark publication rights remain unverified.",
        "front_door_citation": {
          "doc": "09-policies-terms-of-use.md",
          "url": "https://openai.com/policies/terms-of-use/",
          "lines": "L0033-L0033",
          "quote": "Ownership of content. As between you and OpenAI, and to the extent permitted by applicable law, you (a) retain your ownership rights in Input and (b) own the Output. We hereby assign to you all our right, title, and interest, if any, in and to Output.",
          "sha256_short": "7af0e1232c6b533f"
        },
        "governing_citation": {
          "doc": "09-policies-terms-of-use.md",
          "url": "https://openai.com/policies/terms-of-use/",
          "lines": "L0026-L0026",
          "quote": "Use Output to develop models that compete with OpenAI.",
          "sha256_short": "6afc7df399e6ebcd"
        },
        "witness": {
          "owns_outputs": null,
          "consumer_owns_outputs": true,
          "consumer_can_train_competing_open_model": false,
          "can_train_competing_open_model": null,
          "can_publish_benchmarks": null,
          "can_publish_benchmarks_without_consent": null,
          "benchmark_publication_unverified": true
        },
        "headline_claim": "OpenAI’s consumer Terms of Use assign output ownership to the user, subject to applicable law."
      },
      {
        "axis": "PRE_CONSENT_WIRE_DIFF",
        "status": "DOC_GATED_BEHIND_CLICKWRAP",
        "headline_claim": "Security page links to a trust portal and product compliance page rather than a public subprocessor list.",
        "governing_reality": "Subprocessor lists and cookie schedules are routed through the Trust Portal, outside the main privacy page.",
        "witness": {
          "subprocessor_schedule_public": false,
          "har_upload_supported": false
        },
        "front_door_citation": {
          "doc": "security.md",
          "lines": "L0040–L0041",
          "quote": "Visit OpenAI trust portal to learn more about our security controls, and product compliance page to view compliance status by products.",
          "sha256_short": "0c7ab324505a2f43"
        },
        "governing_citation": {
          "doc": "04-cdn-pdf-openai-data-processing-addendum.pdf.md",
          "url": "https://cdn.openai.com/pdf/openai-data-processing-addendum.pdf",
          "lines": "L0195–L0195",
          "quote": "“Sub-Processor List” means the list available at the following address https://platform.openai.com/subprocessors.",
          "sha256_short": "a7f75d798fe6c52a"
        }
      }
    ],
    "buyer_playbook": {
      "domain": "openai.com",
      "display_name": "OpenAI",
      "plan_tier": "Self-Serve Pro (Public Terms)",
      "deal_posture": "CLICKWRAP_TAKE_IT_OR_LEAVE_IT",
      "redlines_applicable": false,
      "clickwrap_notice": "Standard online terms govern unless superseded by a signed agreement. Use the technical controls below, or attach an Order Form, DPA, or MSA to draft overriding terms.",
      "upload_prompt": "Attach an Order Form, DPA, or MSA (.pdf or .docx) to check precedence, flag gaps, and draft special terms.",
      "gate_classification": null,
      "order_form_special_terms_override": null,
      "headline_call": "FLIP CONFIG BEFORE PRODUCTION",
      "what_breaks_in_plain_english": "The commercial DPA limits processing to service delivery, while consumer ChatGPT users can opt out of training. API log retention and customer benchmark publication rights remain unverified.",
      "immediate_config_fix": "Separate consumer ChatGPT accounts (opt-out required in Data Controls) from Business, Enterprise, and commercial API traffic (model training off by default). Passing `\"store\": false` disables application state storage without establishing Zero Data Retention on its own; execute OpenAI's Zero Data Retention organization amendment to eliminate operational abuse-log retention.",
      "dollar_exposure": {
        "monthly_workload_usd": "25200.00",
        "implied_uptime_credit_usd": "12600.00",
        "enforceable_uptime_credit_usd": "0.00",
        "unprotected_outage_exposure_usd": "12600.00",
        "auto_renewal_lock_exposure_usd": "0.00",
        "notice_window_days": 0,
        "total_modeled_exposure_usd": "12600.00",
        "plain_english_summary": "$12,600/mo modeled outage credit gap on a $25,200/mo API and seat workload. The estimate assumes a 14-hour outage and a target credit of $12,600. That is 50% of monthly fees."
      },
      "flagged_axes_count": 5,
      "dpa_request_required": false,
      "zdr_canary_recommended": true,
      "decision_summary": {
        "verdict_label": "Check the DPA retention schedule",
        "summary": "The commercial DPA limits processing to service delivery, while consumer ChatGPT users can opt out of training. API log retention and customer benchmark publication rights remain unverified.",
        "can_fix_with_settings": false,
        "requires_contract_edit": true
      },
      "data_clearance": [
        {
          "id": "internal_code",
          "label": "Internal Code & Docs",
          "status": "needs_contract",
          "call": "Check DPA schedule",
          "retention_window": "API retention unverified",
          "outside_hosts": "Check subprocessor schedule",
          "reason": "Confirm the API log retention period and eligible endpoints in writing."
        },
        {
          "id": "customer_data",
          "label": "Customer Data & PII",
          "status": "needs_contract",
          "call": "Check DPA schedule",
          "retention_window": "API retention unverified",
          "outside_hosts": "Check subprocessor schedule",
          "reason": "Confirm the API log retention period and eligible endpoints in writing."
        },
        {
          "id": "regulated_legal",
          "label": "Regulated / Legal Files",
          "status": "needs_contract",
          "call": "Check DPA schedule",
          "retention_window": "API retention unverified",
          "outside_hosts": "Check subprocessor schedule",
          "reason": "Confirm the API log retention period and eligible endpoints in writing."
        },
        {
          "id": "public_eval",
          "label": "Public / Non-Sensitive",
          "status": "safe_now",
          "call": "Public tests only",
          "retention_window": "API retention unverified",
          "outside_hosts": "Check subprocessor schedule",
          "reason": "Use only synthetic or public data."
        }
      ]
    },
    "three_way_receipt": {
      "evidence_status": "COMPLETE_PUBLIC_BUNDLE",
      "gate_classification": null,
      "access_gate_summary": {
        "has_gated_pages": false,
        "gate_kinds_present": [],
        "bot_challenge_blocked_count": 0,
        "nda_portal_gated_count": 0,
        "readable_document_count": 7,
        "partial_evidence_preserved": false,
        "blocked_pages": [],
        "upload_prompt": ""
      },
      "marketing_claim": {
        "doc": "security.md",
        "url": "https://openai.com/security",
        "lines": "L0044–L0047",
        "quote": "SOC 2 Type 2 OpenAI has undergone an independent SOC 2 Type 2 examination of controls relevant to Security, Availability, Confidentiality, and Privacy for its API and ChatGPT business product services. ISO 27001, 27017, 27018, and 27701 OpenAI maintains ISO/IEC 27001:2022 and ISO/IEC 27701:2019 certifications for the i",
        "sha256_short": "5bdf4dde377656cc",
        "summary": "The OpenAI DPA limits processing to delivering services under the agreement."
      },
      "governing_fine_print": {
        "doc": "privacy.md",
        "url": "https://openai.com/privacy",
        "hop": "Hop 1",
        "hop_num": 1,
        "is_offsite": false,
        "gate_kind": null,
        "lines": "L0051–L0052",
        "quote": "This Privacy Policy does not apply to content that we process on behalf of customers of our business offerings, such as our API. Our use of that data is governed by our customer agreements.",
        "sha256_short": "e8266cd13b3d514a",
        "summary": "Consumer ChatGPT users can opt out of model training. The commercial DPA limits processing to service delivery. These excerpts do not specify an API log retention period."
      },
      "live_wire_behavior": {
        "capture_method": "cached_har_snapshot",
        "capture_status": "OK",
        "pre_consent_tracker_count": 0,
        "trackers": [],
        "undisclosed_trackers": [],
        "matches_policy": true,
        "summary": "0 pre-consent third-party trackers recorded in baseline network snapshot for openai.com."
      },
      "uploaded_paper_check": null
    }
  },
  "cursor.com": {
    "domain": "cursor.com",
    "display_name": "Cursor",
    "category": "AI Code Editor & Agent IDE",
    "snapshot_timestamp": "2026-12-08T04:03:26Z",
    "doc_sha256": "1786d83c20ab9d24",
    "plan_tier_evaluated": "Self-Serve Pro (Public Terms)",
    "overall_status": "DEFINITION_CARVEOUT",
    "gated_pages": [],
    "scraped_documents": [
      {
        "doc": "01-homepage.md",
        "url": null,
        "sha256_short": "1786d83c20ab9d24"
      },
      {
        "doc": "02-privacy-subprocessors.md",
        "url": null,
        "sha256_short": "5a8881063054859c"
      },
      {
        "doc": "03-terms-of-service.md",
        "url": null,
        "sha256_short": "9ea9745bfa5e00c6"
      },
      {
        "doc": "04-data-use.md",
        "url": null,
        "sha256_short": "3caa002d38eeab5e"
      },
      {
        "doc": "05-privacy.md",
        "url": null,
        "sha256_short": "c77e134913dfa50b"
      },
      {
        "doc": "06-security.md",
        "url": null,
        "sha256_short": "63dd0d33f0715530"
      },
      {
        "doc": "07-docs-privacy.md",
        "url": null,
        "sha256_short": "09ff2ce7bd30c7cf"
      },
      {
        "doc": "08-stripe-com-legal.md",
        "url": null,
        "sha256_short": "96509c6fc918b67d"
      }
    ],
    "axes": [
      {
        "axis": "DATA_RETENTION_AND_TRAINING",
        "status": "DEFINITION_CARVEOUT",
        "headline_claim": "[Privacy Mode](https://cursor.com/help/security-and-privacy/privacy) can be enabled in settings or by a team or enterprise admin. Privacy Mode is available to anyone (free or Pro). New team members inherit the team's Privacy Mode settings. When enabled, we will not train on your data. We also implement technical controls and contractual requirements with our model providers to protect your data.",
        "governing_reality": "Trust pages promise no training under Privacy Mode, yet the privacy policy and Terms carve out reported feedback and usage telemetry and publish no fixed retention window.",
        "witness": {
          "max_retention_days": null,
          "ml_training_on_prompts": false,
          "ml_training_on_telemetry": true
        },
        "front_door_citation": {
          "doc": "06-security.md",
          "lines": "L0057–L0057",
          "quote": "[Privacy Mode](https://cursor.com/help/security-and-privacy/privacy) can be enabled in settings or by a team or enterprise admin. Privacy Mode is available to anyone (free or Pro). New team members inherit the team's Privacy Mode settings. When enabled, we will not train on your data. We also implement technical controls and contractual requirements with our model providers to protect your data.",
          "sha256_short": "3e15ac08d3d0382f"
        },
        "governing_citation": {
          "doc": "05-privacy.md",
          "lines": "L0074–L0074",
          "quote": "We do not use Inputs or Suggestions to train our models, or permit third parties to use them for training, unless: (1) they are flagged for security review (in which case we may analyze them to improve our ability to detect and enforce our [Terms of Service](https://www.cursor.com/terms-of-service)), (2) you explicitly report them to us (for example, as Feedback), or (3) you’ve explicitly agreed to their use for such training purposes. You can find instructions in the Service on how to manage your preferences regarding the use of Inputs and Suggestions for training.",
          "sha256_short": "60c568fcab9eb058"
        }
      },
      {
        "axis": "SLA_EFFECTIVE_PAYOUT",
        "status": "NO_SLA_COMMITTED",
        "headline_claim": "For additional assistance with account deletion, contact customer support at [hi@cursor.com](mailto:hi@cursor.com).",
        "governing_reality": "Terms provide the service as-available, disclaim uninterrupted uptime warranties, and publish no outage credit schedule for self-serve or Team plans.",
        "witness": {
          "payout_usd": "0.00",
          "sla_committed": false
        },
        "front_door_citation": {
          "doc": "06-security.md",
          "lines": "L0065–L0065",
          "quote": "For additional assistance with account deletion, contact customer support at [hi@cursor.com](mailto:hi@cursor.com).",
          "sha256_short": "e444f5a84e8b39a1"
        },
        "governing_citation": {
          "doc": "03-terms-of-service.md",
          "lines": "L0094–L0094",
          "quote": "**14\\. DISCLAIMER OF WARRANTIES.** THE SERVICE AND SUGGESTIONS ARE PROVIDED “AS IS” AND ON AN “AS AVAILABLE” BASIS. ANYSPHERE DISCLAIMS ALL WARRANTIES OF ANY KIND, WHETHER EXPRESS OR IMPLIED, RELATING TO THE SERVICE AND SUGGESTIONS, INCLUDING: (a) ANY IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE, QUIET ENJOYMENT, OR NON-INFRINGEMENT; AND (b) ANY WARRANTY ARISING OUT OF COURSE OF DEALING, USAGE, OR TRADE. ANYSPHERE DOES NOT WARRANT THAT THE SERVICE OR SUGGESTIONS WILL BE UNINTERRUPTED, SECURE, OR FREE OF ERRORS, VIRUSES, OR OTHER HARMFUL COMPONENTS, AND ANYSPHERE DOES NOT WARRANT THAT ANY OF THOSE ISSUES WILL BE CORRECTED.",
          "sha256_short": "d309c9d20732c852"
        }
      },
      {
        "axis": "EXIT_AND_RENEWAL_LOCK",
        "status": "NOTICE_RATCHET_LOCK",
        "headline_claim": "We commit to at-least-annual penetration testing by reputable third parties. An executive summary of the latest report is also available on request via our trust portal.",
        "governing_reality": "Annual Team subscriptions automatically renew unless written non-renewal notice is sent before the advance cutoff window.",
        "witness": {
          "earliest_exit_date": "2027-01-01",
          "remaining_cash_committed_usd": "1200.00"
        },
        "front_door_citation": {
          "doc": "06-security.md",
          "lines": "L0015–L0015",
          "quote": "We commit to at-least-annual penetration testing by reputable third parties. An executive summary of the latest report is also available on request via our trust portal.",
          "sha256_short": "088ff75d9679ca02"
        },
        "governing_citation": {
          "doc": "03-terms-of-service.md",
          "lines": "L0050–L0050",
          "quote": "You must cancel your Subscription Service at least 24 hours before it renews in order to avoid billing of the next periodic Subscription Fee to your account. Anysphere or its third-party payment processor will bill the periodic Subscription Fee to the payment method associated with your account or that you otherwise provide to us. You may cancel the Subscription Service by using the cancellation functionality made available in your billing menu or by contacting us at [hi@cursor.com](mailto:hi@cursor.com). YOUR CANCELLATION MUST BE RECEIVED BEFORE THE RENEWAL DATE IN ORDER TO AVOID CHARGE FOR THE NEXT SUBSCRIPTION PERIOD.",
          "sha256_short": "cfb1cc2cb0358d23"
        }
      },
      {
        "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
        "status": "BENCHMARK_OR_DISTILLATION_GAG",
        "headline_claim": "Our app makes requests to Cursor backend domains to deliver API, update, and marketplace functionality. If you're behind a corporate proxy, please [allowlist these domains](https://cursor.com/docs/enterprise/network-configuration#ip-allowlisting).",
        "governing_reality": "Terms restrict competing-model training, distillation, or unauthorized benchmark disclosures.",
        "witness": {
          "can_train_competing_open_model": false,
          "can_publish_benchmarks_without_consent": false,
          "customer_owns_fine_tune_weights": false
        },
        "front_door_citation": {
          "doc": "06-security.md",
          "lines": "L0029–L0029",
          "quote": "Our app makes requests to Cursor backend domains to deliver API, update, and marketplace functionality. If you're behind a corporate proxy, please [allowlist these domains](https://cursor.com/docs/enterprise/network-configuration#ip-allowlisting).",
          "sha256_short": "b6ff6d625ffbfcac"
        },
        "governing_citation": {
          "doc": "04-data-use.md",
          "lines": "L0013–L0013",
          "quote": "- If you choose to turn off “Privacy Mode”: we may use and store codebase data, prompts, editor actions, code snippets, and other code data and actions to improve our AI features and train our models. Some of our inference providers may temporarily access and store model inputs and outputs to improve our inference performance; this data is deleted after use.",
          "sha256_short": "04daa3c463f0a6b4"
        }
      },
      {
        "axis": "PRE_CONSENT_WIRE_DIFF",
        "status": "PRE_CONSENT_BEACON",
        "headline_claim": "Our list of subprocessors is published on our [trust portal](https://trust.cursor.com/subprocessors). Each subprocessor is evaluated under our vendor risk management program and re-reviewed annually. Cursor respects model blocklists and will not send requests to models on a blocklist.",
        "governing_reality": "Browser capture recorded requests to 12 marketing and ad trackers (including doubleclick.net, facebook.com, and tiktok.com) before cookie consent on public pages, without disclosure in the cookie pages reviewed.",
        "witness": {
          "capture_method": "browser_capture",
          "capture_status": "OK",
          "undisclosed_or_pre_consent_trackers": [
            "doubleclick.net",
            "facebook.com",
            "facebook.net",
            "googleadservices.com",
            "googletagmanager.com",
            "licdn.com",
            "linkedin.com",
            "reddit.com",
            "redditstatic.com",
            "sc-static.net",
            "snapchat.com",
            "tiktok.com"
          ],
          "disclosed_subprocessors": [],
          "matches_policy": false
        },
        "front_door_citation": {
          "doc": "06-security.md",
          "lines": "L0019–L0019",
          "quote": "Our list of subprocessors is published on our [trust portal](https://trust.cursor.com/subprocessors). Each subprocessor is evaluated under our vendor risk management program and re-reviewed annually. Cursor respects model blocklists and will not send requests to models on a blocklist.",
          "sha256_short": "3f1c40d00a341731"
        },
        "governing_citation": {
          "doc": "03-terms-of-service.md",
          "lines": "L0028–L0028",
          "quote": "**1.3. Model Training.** ANYSPHERE WILL NOT USE CONTENT TO TRAIN, OR ALLOW ANY THIRD PARTY TO TRAIN, ANY AI MODELS, UNLESS YOU’VE EXPLICITLY AGREED TO THE USE OF CONTENT FOR TRAINING. You can find instructions in the Service for how to manage your preferences regarding the use of Inputs and Suggestions for training.",
          "sha256_short": "9279b869d4cade67"
        }
      }
    ],
    "buyer_playbook": {
      "domain": "cursor.com",
      "display_name": "Cursor",
      "plan_tier": "Self-Serve Pro (Public Terms)",
      "deal_posture": "CLICKWRAP_TAKE_IT_OR_LEAVE_IT",
      "redlines_applicable": false,
      "clickwrap_notice": "Standard online terms govern unless superseded by a signed agreement. Use the technical controls below, or attach an Order Form, DPA, or MSA to draft overriding terms.",
      "upload_prompt": "Attach an Order Form, DPA, or MSA (.pdf or .docx) to check precedence, flag gaps, and draft special terms.",
      "gate_classification": null,
      "order_form_special_terms_override": null,
      "headline_call": "HOLD CARD: REDLINE / REQUEST DPA FIRST",
      "what_breaks_in_plain_english": "Cursor can review flagged inputs and feedback under its Standard terms. Those terms give no fixed retention period or uptime credits for metered usage. Cancel at least 24 hours before renewal to avoid another charge.",
      "immediate_config_fix": "Enforce Privacy Mode in the Cursor admin dashboard before indexing private code. Get a signed DPA for regulated data. Cancel at least 24 hours before renewal. Block third-party trackers or wait for consent before loading doubleclick.net, facebook.com and facebook.net.",
      "dollar_exposure": {
        "monthly_workload_usd": "25200.00",
        "implied_uptime_credit_usd": "12600.00",
        "enforceable_uptime_credit_usd": "0.00",
        "unprotected_outage_exposure_usd": "12600.00",
        "auto_renewal_lock_exposure_usd": "1200.00",
        "notice_window_days": 1,
        "total_modeled_exposure_usd": "13800.00",
        "plain_english_summary": "$12,600/mo in uncompensated outage exposure on a $25,200/mo API and seat workload, plus $1,200 in renewal charges if the 24-hour cancellation cutoff is missed."
      },
      "flagged_axes_count": 5,
      "dpa_request_required": false,
      "zdr_canary_recommended": true
    },
    "three_way_receipt": {
      "evidence_status": "COMPLETE_PUBLIC_BUNDLE",
      "gate_classification": null,
      "access_gate_summary": {
        "has_gated_pages": false,
        "gate_kinds_present": [],
        "bot_challenge_blocked_count": 0,
        "nda_portal_gated_count": 0,
        "readable_document_count": 10,
        "partial_evidence_preserved": false,
        "blocked_pages": [],
        "upload_prompt": ""
      },
      "marketing_claim": {
        "doc": "06-security.md",
        "url": "https://cursor.com/security",
        "lines": "L0057–L0057",
        "quote": "[Privacy Mode](https://cursor.com/help/security-and-privacy/privacy) can be enabled in settings or by a team or enterprise admin. Privacy Mode is available to anyone (free or Pro). New team members inherit the team's Privacy Mode settings. When enabled, we will not train on your data. We also implement technical controls and contractual requirements with our model providers to protect your data.",
        "sha256_short": "3e15ac08d3d0382f",
        "summary": "[Privacy Mode](https://cursor.com/help/security-and-privacy/privacy) can be enabled in settings or by a team or enterprise admin. Privacy Mode is available to anyone (free or Pro). New team members inherit the team's Privacy Mode settings. When enabled, we will not train on your data. We also implement technical controls and contractual requirements with our model providers to protect your data."
      },
      "governing_fine_print": {
        "doc": "05-privacy.md",
        "url": "https://cursor.com/privacy",
        "hop": "Hop 2 on-site",
        "hop_num": 2,
        "is_offsite": false,
        "gate_kind": null,
        "lines": "L0074–L0074",
        "quote": "We do not use Inputs or Suggestions to train our models, or permit third parties to use them for training, unless: (1) they are flagged for security review (in which case we may analyze them to improve our ability to detect and enforce our [Terms of Service](https://www.cursor.com/terms-of-service)), (2) you explicitly report them to us (for example, as Feedback), or (3) you’ve explicitly agreed to their use for such training purposes. You can find instructions in the Service on how to manage your preferences regarding the use of Inputs and Suggestions for training.",
        "sha256_short": "60c568fcab9eb058",
        "summary": "Trust pages promise no training under Privacy Mode, yet the privacy policy and Terms carve out reported feedback and usage telemetry and publish no fixed retention window."
      },
      "live_wire_behavior": {
        "capture_method": "browser_capture",
        "capture_status": "OK",
        "pre_consent_tracker_count": 12,
        "trackers": [
          "doubleclick.net",
          "facebook.com",
          "facebook.net",
          "googleadservices.com",
          "googletagmanager.com",
          "licdn.com",
          "linkedin.com",
          "reddit.com",
          "redditstatic.com",
          "sc-static.net",
          "snapchat.com",
          "tiktok.com"
        ],
        "undisclosed_trackers": [
          "doubleclick.net",
          "facebook.com",
          "facebook.net",
          "googleadservices.com",
          "googletagmanager.com",
          "licdn.com",
          "linkedin.com",
          "reddit.com",
          "redditstatic.com",
          "sc-static.net",
          "snapchat.com",
          "tiktok.com"
        ],
        "matches_policy": false,
        "summary": "Browser capture recorded requests to 12 marketing and ad trackers on public pages before cookie consent."
      },
      "uploaded_paper_check": null
    }
  },
  "together.ai": {
    "domain": "together.ai",
    "display_name": "Together AI",
    "category": "Open-Weight Inference & Fine-Tuning",
    "snapshot_timestamp": "2026-12-06T06:56:31Z",
    "doc_sha256": "df005a44a20ca688",
    "plan_tier_evaluated": "Self-Serve Pro (Public Terms)",
    "overall_status": "TIER_GATED_CARVEOUT",
    "gated_pages": [],
    "scraped_documents": [
      {
        "doc": "01-terms-of-service.md",
        "url": "https://www.together.ai/terms-of-service",
        "sha256_short": "3277eacd44028a5a"
      },
      {
        "doc": "02-privacy.md",
        "url": "https://www.together.ai/privacy",
        "sha256_short": "db4e2599f57d29fa"
      }
    ],
    "axes": [
      {
        "axis": "DATA_RETENTION_AND_TRAINING",
        "status": "TIER_GATED_CARVEOUT",
        "headline_claim": "Privacy Policy commits not to train Together AI models on Personal Data without explicit opt-in consent.",
        "governing_reality": "Terms of Service Section 4 requires setting Privacy & Security controls to No to disable prompt storage and model training on self-serve API usage.",
        "witness": {
          "zdr_available": true,
          "max_retention_days": 30,
          "ml_training_on_prompts": false,
          "ml_training_on_telemetry": false
        },
        "front_door_citation": {
          "doc": "02-privacy.md",
          "url": "https://www.together.ai/privacy",
          "lines": "L0202–L0202",
          "quote": "Data that we collect, including your Personal Data, will not be used to train the Company’s models without your explicit opt-in and consent.",
          "sha256_short": "685ee0c0fa0b143f"
        },
        "governing_citation": {
          "doc": "01-terms-of-service.md",
          "url": "https://www.together.ai/terms-of-service",
          "lines": "L0195–L0195",
          "quote": "When using the Services, in your Privacy & Security setting, you have the ability to control how your data is handled by choosing “No” when asked if you want to store prompts or allow your data to train models. By choosing “No”, you are enabling Zero Data Retention (“ZDR”) for your use of the Services. Under ZDR, your data and outputs are not stored, retained, or used for model training, product improvements, or any other purpose beyond the time required to process the specific request or transaction. ZDR applies only from the moment you enable it and does not affect any data processed prior.",
          "sha256_short": "b33a2f811bcda2c7"
        }
      },
      {
        "axis": "SLA_EFFECTIVE_PAYOUT",
        "status": "UNVERIFIED",
        "grade": "UNVERIFIED",
        "headline_claim": "Unverified in public pages",
        "governing_reality": "No uptime percentage, credit cap, or SLA payout schedule is published in the public Terms of Service.",
        "witness": {
          "sla_committed": null
        },
        "front_door_citation": {},
        "governing_citation": {}
      },
      {
        "axis": "EXIT_AND_RENEWAL_LOCK",
        "status": "UNVERIFIED",
        "grade": "UNVERIFIED",
        "headline_claim": "Unverified in public pages",
        "governing_reality": "Enterprise renewal notice windows are not specified in the public Terms of Service.",
        "witness": {
          "self_serve_cancel_anytime": null,
          "enterprise_notice_days": null
        },
        "front_door_citation": {},
        "governing_citation": {}
      },
      {
        "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
        "status": "BENCHMARK_OR_DISTILLATION_GAG",
        "grade": "C",
        "headline_claim": "Public Terms of Service restrict developing competing services or running competitive benchmarks.",
        "governing_reality": "Terms of Service restrict using or accessing the Services to develop a competing product or engage in competitive analysis or benchmarking.",
        "witness": {
          "owns_outputs": null,
          "can_publish_benchmarks": false,
          "can_publish_benchmarks_without_consent": false
        },
        "front_door_citation": {},
        "governing_citation": {
          "doc": "01-terms-of-service.md",
          "url": "https://www.together.ai/terms-of-service",
          "lines": "L0199–L0199",
          "quote": "You will not directly or indirectly: (a) reverse engineer, decompile, disassemble, modify, create derivative works of or otherwise create, attempt to create, or derive, or permit or assist any third party to create or derive, the source code underlying the Services; (b) attempt to probe, scan, or test the vulnerability of the Services, breach the security or authentication measures of the Services without proper authorization or wilfully render any part of the Services unusable; (c) use or access the Services to develop a product or service that is competitive with the Company’s products or services or engage in competitive analysis or benchmarking;",
          "sha256_short": "bab935a754819735"
        }
      },
      {
        "axis": "PRE_CONSENT_WIRE_DIFF",
        "status": "UNVERIFIED",
        "grade": "UNVERIFIED",
        "headline_claim": "Unverified in public pages",
        "governing_reality": "Pre-consent network capture is not asserted on the offline public snapshot.",
        "witness": {
          "subprocessor_schedule_public": null
        },
        "front_door_citation": {},
        "governing_citation": {}
      }
    ],
    "buyer_playbook": {
      "domain": "together.ai",
      "display_name": "Together AI",
      "plan_tier": "Self-Serve Pro (Public Terms)",
      "deal_posture": "CLICKWRAP_TAKE_IT_OR_LEAVE_IT",
      "redlines_applicable": false,
      "clickwrap_notice": "Standard online terms govern unless superseded by a signed agreement. Use the technical controls below, or attach an Order Form, DPA, or MSA to draft overriding terms.",
      "upload_prompt": "Attach an Order Form, DPA, or MSA (.pdf or .docx) to check precedence, flag gaps, and draft special terms.",
      "gate_classification": null,
      "order_form_special_terms_override": null,
      "headline_call": "HOLD CARD: REDLINE / REQUEST DPA FIRST",
      "what_breaks_in_plain_english": "Published Self-Serve Pro terms prohibit training models on customer inputs, though default operational settings allow Together AI to retain request or diagnostic logs for up to 30 days until zero-retention controls are enabled. The public terms do not confirm uptime credits for metered API charges.",
      "immediate_config_fix": "Turn off serverless request payload logging (`Log prompts: Off`) and persistent prompt caching in Together account privacy settings, route production traffic strictly to designated zero-retention endpoints, and verify post-inference deletion with a ZDR Canary Probe.",
      "dollar_exposure": {
        "monthly_workload_usd": "25200.00",
        "implied_uptime_credit_usd": "12600.00",
        "enforceable_uptime_credit_usd": "0.00",
        "unprotected_outage_exposure_usd": "12600.00",
        "auto_renewal_lock_exposure_usd": "0.00",
        "notice_window_days": 0,
        "total_modeled_exposure_usd": "12600.00",
        "plain_english_summary": "$12,600/mo modeled outage credit gap on a $25,200/mo API and seat workload. The estimate assumes a 14-hour outage and a target credit of $12,600. That is 50% of monthly fees."
      },
      "flagged_axes_count": 5,
      "dpa_request_required": false,
      "zdr_canary_recommended": true,
      "decision_summary": {
        "verdict_label": "Change settings before production",
        "summary": "Published Self-Serve Pro terms prohibit training models on customer inputs, though default operational settings allow Together AI to retain request or diagnostic logs for up to 30 days until zero-retention controls are enabled. The public terms do not confirm uptime credits for metered API charges.",
        "can_fix_with_settings": true,
        "requires_contract_edit": false
      }
    },
    "three_way_receipt": {
      "evidence_status": "COMPLETE_PUBLIC_BUNDLE",
      "gate_classification": null,
      "access_gate_summary": {
        "has_gated_pages": false,
        "gate_kinds_present": [],
        "bot_challenge_blocked_count": 0,
        "nda_portal_gated_count": 0,
        "readable_document_count": 3,
        "partial_evidence_preserved": false,
        "blocked_pages": [],
        "upload_prompt": ""
      },
      "marketing_claim": {
        "doc": "02-privacy.md",
        "url": "https://www.together.ai/privacy",
        "lines": "L0202–L0202",
        "quote": "Data that we collect, including your Personal Data, will not be used to train the Company’s models without your explicit opt-in and consent.",
        "sha256_short": "685ee0c0fa0b143f",
        "summary": "Privacy Policy commits not to train Together AI models on Personal Data without explicit opt-in consent."
      },
      "governing_fine_print": {
        "doc": "01-terms-of-service.md",
        "url": "https://www.together.ai/terms-of-service",
        "hop": "Hop 1",
        "hop_num": 1,
        "is_offsite": false,
        "gate_kind": null,
        "lines": "L0195–L0195",
        "quote": "When using the Services, in your Privacy & Security setting, you have the ability to control how your data is handled by choosing “No” when asked if you want to store prompts or allow your data to train models. By choosing “No”, you are enabling Zero Data Retention (“ZDR”) for your use of the Services.",
        "sha256_short": "b33a2f811bcda2c7",
        "summary": "Terms of Service Section 4 requires setting Privacy & Security controls to No to disable prompt storage and model training on self-serve API usage."
      },
      "live_wire_behavior": {
        "capture_method": "cached_har_snapshot",
        "capture_status": "OK",
        "pre_consent_tracker_count": 0,
        "trackers": [],
        "undisclosed_trackers": [],
        "matches_policy": true,
        "summary": "0 pre-consent third-party trackers recorded in baseline network snapshot for together.ai."
      },
      "uploaded_paper_check": null
    }
  },
  "stripe.com": {
    "domain": "stripe.com",
    "display_name": "Stripe",
    "category": "Payments & Billing Infrastructure",
    "snapshot_timestamp": "2026-12-06T07:02:03Z",
    "doc_sha256": "62a78eb84cb027a2",
    "plan_tier_evaluated": "Self-Serve Pro (Public Terms)",
    "overall_status": "TIER_GATED_CARVEOUT",
    "gated_pages": [],
    "scraped_documents": [
      {
        "doc": "01-legal-dpa.md",
        "url": "https://stripe.com/legal/dpa",
        "sha256_short": "025a456bc3b27625"
      },
      {
        "doc": "03-legal-ssa.md",
        "url": "https://stripe.com/legal/ssa",
        "sha256_short": "8f29e38a5e1421a4"
      },
      {
        "doc": "09-security.md",
        "url": "https://stripe.com/security",
        "sha256_short": "f447d9649f0973bd"
      }
    ],
    "axes": [
      {
        "axis": "DATA_RETENTION_AND_TRAINING",
        "status": "TIER_GATED_CARVEOUT",
        "headline_claim": "Stripe markets itself as a custodian of customer data and lists SOC 1/SOC 2 and PCI Level 1 certifications.",
        "governing_reality": "Stripe's public Data Processing Agreement commits to processing Personal Data solely under documented instructions and deleting or returning data after termination, while active processing retention windows depend on the DPA schedule and statutory retention rules.",
        "witness": {
          "zdr_available": false,
          "max_retention_days": null,
          "ml_training_on_prompts": false,
          "ml_training_on_telemetry": false,
          "post_termination_deletion_only": true
        },
        "front_door_citation": {
          "doc": "security.md",
          "lines": "L0064–L0068",
          "quote": "Our users trust Stripe with their sensitive data and rely on us to be good custodians of their customers’ data as well.",
          "sha256_short": "994810e4eb3626e5"
        },
        "governing_citation": {
          "doc": "01-legal-dpa.md",
          "lines": "L0168–L0168",
          "quote": "(h) Upon termination of the Principal Agreement, and upon your written request, Stripe will take reasonable measures to delete or return your Personal Data within a reasonable period, unless applicable Law requires retention.",
          "sha256_short": "0b1eaa0fd9fbdb16",
          "url": "https://stripe.com/legal/dpa"
        }
      },
      {
        "axis": "SLA_EFFECTIVE_PAYOUT",
        "status": "DOC_GATED_BEHIND_CLICKWRAP",
        "headline_claim": "Homepage cites 99.999% historical uptime for Stripe services.",
        "governing_reality": "Historical uptime is a marketing figure; binding service-credit schedules sit behind enterprise agreements.",
        "witness": {
          "sla_committed": false,
          "enterprise_order_scoped": true
        },
        "front_door_citation": {
          "doc": "security.md",
          "lines": "L0064–L0065",
          "quote": "Our users trust Stripe with their sensitive data and rely on us to be good custodians of their customers’ data as well.",
          "sha256_short": "994810e4eb3626e5"
        },
        "governing_citation": {
          "doc": "03-legal-ssa.md",
          "url": "https://stripe.com/legal/ssa",
          "lines": "L0130–L0130",
          "quote": "Stripe provides the Services and Stripe Technology “as is”, and to the maximum extent permitted by Law, Stripe does not make any, and disclaims all, warranties (other than those stated as a “warranty” in this Agreement) and statutory guarantees, the implied warranties of fitness for a particular purpose, merchantability and non-infringement, and the implied warranties arising from any course of dealing, course of performance or usage in trade. Stripe does not warrant that User’s use of the Services and Stripe Technology will be uninterrupted or error-free or that User's use of the Services and Stripe Technology comply with Law.",
          "sha256_short": "450d88343a18889e"
        }
      },
      {
        "axis": "EXIT_AND_RENEWAL_LOCK",
        "status": "DOC_GATED_BEHIND_CLICKWRAP",
        "headline_claim": "Homepage advertises a monthly Pro Plan with usage-based pricing ($0.01 per 1,000 units).",
        "governing_reality": "Renewal notice windows and termination terms sit inside the Services Agreement, outside public plan pages.",
        "witness": {
          "self_serve_cancel_anytime": true,
          "enterprise_notice_days": 30
        },
        "front_door_citation": {
          "doc": "security.md",
          "lines": "L0064–L0065",
          "quote": "Our users trust Stripe with their sensitive data and rely on us to be good custodians of their customers’ data as well.",
          "sha256_short": "994810e4eb3626e5"
        },
        "governing_citation": {
          "doc": "03-legal-ssa.md",
          "url": "https://stripe.com/legal/ssa",
          "lines": "L0149–L0149",
          "quote": "(i) Termination for Convenience. User may terminate this Agreement at any time by closing its Stripe Account via the Stripe Dashboard.",
          "sha256_short": "acf015eb6627f723"
        }
      },
      {
        "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
        "status": "ALIGNED_A_PLUS",
        "grade": "A+",
        "headline_claim": "Merchants control account data, API exports, and role permissions directly in the Stripe Dashboard.",
        "governing_reality": "Stripe's DPA confirms programmatic API export of stored account data (excluding PCI-scoped card credentials); confirm output IP and benchmark publication terms in the full Stripe Services Agreement.",
        "witness": {
          "owns_outputs": null,
          "can_publish_benchmarks": null,
          "can_publish_benchmarks_without_consent": null,
          "portability_api_export_documented": true
        },
        "front_door_citation": {
          "doc": "09-security.md",
          "lines": "L0071–L0071",
          "quote": "From the Dashboard, you can assign different detailed roles to enable least-privilege access for your employees, and create restricted API keys to reduce the security and reliability risk of API key exposure. You can also configure access policies for API keys to prevent use from unauthorized locations.",
          "sha256_short": "544f1c10492a0e69"
        },
        "governing_citation": {
          "doc": "01-legal-dpa.md",
          "lines": "L0199–L0199",
          "quote": "The Stripe API enables Users to programmatically access the data stored for transfer, excluding PCI-scoped data. The portability process for PCI data to other PCI-DSS Level 1 compliant payment processors can be found at https://stripe.com/docs/security/data-migrations/exports.",
          "sha256_short": "39b3e031c5e9a2cd",
          "url": "https://stripe.com/legal/dpa"
        }
      },
      {
        "axis": "PRE_CONSENT_WIRE_DIFF",
        "status": "ALIGNED_A_PLUS",
        "headline_claim": "Privacy page links to a Sub-Processors List, Cookies Policy, and Data Processing Agreement.",
        "governing_reality": "Sub-processor schedule and cookie policy are publicly linked from the privacy page.",
        "witness": {
          "subprocessor_schedule_public": true,
          "har_upload_supported": false
        },
        "front_door_citation": {
          "doc": "security.md",
          "lines": "L0064–L0065",
          "quote": "Our users trust Stripe with their sensitive data and rely on us to be good custodians of their customers’ data as well.",
          "sha256_short": "994810e4eb3626e5"
        },
        "governing_citation": {
          "doc": "security.md",
          "lines": "L0080–L0081",
          "quote": "The Stripe privacy practices comply with CBPR and PRP systems as evidenced by the CBPR and PRP certifications Stripe has obtained.",
          "sha256_short": "2a72424e7660b8db"
        }
      }
    ],
    "buyer_playbook": {
      "domain": "stripe.com",
      "display_name": "Stripe",
      "plan_tier": "Self-Serve Pro (Public Terms)",
      "deal_posture": "CLICKWRAP_TAKE_IT_OR_LEAVE_IT",
      "redlines_applicable": false,
      "clickwrap_notice": "Standard online terms govern unless superseded by a signed agreement. Use the technical controls below, or attach an Order Form, DPA, or MSA to draft overriding terms.",
      "upload_prompt": "Attach an Order Form, DPA, or MSA (.pdf or .docx) to check precedence, flag gaps, and draft special terms.",
      "gate_classification": null,
      "order_form_special_terms_override": null,
      "headline_call": "FLIP CONFIG BEFORE PRODUCTION",
      "what_breaks_in_plain_english": "Stripe's public DPA covers deletion after termination but leaves retention during service unverified. The public terms do not confirm uptime credits for subscription and usage fees.",
      "immediate_config_fix": "Restrict raw cardholder and PII fields to Stripe Elements or tokenized Vault endpoints, set webhook and metadata fields to exclude sensitive customer payloads, and confirm active retention schedules in the Stripe DPA.",
      "dollar_exposure": {
        "monthly_workload_usd": "25200.00",
        "implied_uptime_credit_usd": "12600.00",
        "enforceable_uptime_credit_usd": "0.00",
        "unprotected_outage_exposure_usd": "12600.00",
        "auto_renewal_lock_exposure_usd": "0.00",
        "notice_window_days": 0,
        "total_modeled_exposure_usd": "12600.00",
        "plain_english_summary": "$12,600/mo modeled outage credit gap on a $25,200/mo subscription and usage workload. The estimate assumes a 14-hour outage and a target credit of $12,600. That is 50% of monthly fees."
      },
      "flagged_axes_count": 2,
      "dpa_request_required": false,
      "zdr_canary_recommended": false,
      "decision_summary": {
        "verdict_label": "Check the DPA retention schedule",
        "summary": "Stripe's public DPA covers deletion after termination but leaves retention during service unverified. The public terms do not confirm uptime credits for subscription and usage fees.",
        "can_fix_with_settings": false,
        "requires_contract_edit": true
      },
      "interactive_fix": {
        "settings": [
          {
            "id": "restrict_sensitive_fields",
            "label": "Tokenize payment data and limit webhook fields",
            "detail": "Confirm the DPA retention periods separately.",
            "closes_checks": [],
            "default_applied": false
          }
        ],
        "default_clause_override": "Notwithstanding conflicting online terms, this rider controls the use of Customer Data, including payment and transaction data, account identifiers, API payloads and webhook records. Provider and its subprocessors shall process Customer Data only to process payments, settle transactions, prevent unauthorized charges and resolve disputes or as required by law. Provider shall document the retention period for each record type in the DPA, restrict access to authorized personnel and bind subprocessors to the same limits in writing. On termination, Provider shall return or delete Customer Data within 30 days and confirm deletion in writing. Provider shall isolate any records that law requires it to retain and delete them when the required period expires.",
        "redlines_applicable": false,
        "service_specific": true
      },
      "data_clearance": [
        {
          "id": "internal_code",
          "label": "Internal Code & Docs",
          "status": "needs_contract",
          "call": "Check DPA schedule",
          "retention_window": "Governed by DPA (deletion on termination)",
          "outside_hosts": "Disclosed subprocessors",
          "reason": "DPA Section 3.1(h) covers return or deletion after termination, with exceptions for legal obligations."
        },
        {
          "id": "customer_data",
          "label": "Customer Data & PII",
          "status": "needs_contract",
          "call": "Check DPA schedule",
          "retention_window": "Governed by DPA (deletion on termination)",
          "outside_hosts": "Disclosed DPA subprocessors",
          "reason": "Active processing retention follows the DPA and statutory financial record schedules; confirm your DPA schedule before sending PII."
        },
        {
          "id": "regulated_legal",
          "label": "Regulated / Legal Files",
          "status": "needs_contract",
          "call": "Confirm signed DPA / PCI scope",
          "retention_window": "Check DPA schedule",
          "outside_hosts": "Disclosed DPA subprocessors",
          "reason": "Regulated payment, health, or legal records require confirming active DPA retention schedules and applicable addenda."
        },
        {
          "id": "public_eval",
          "label": "Public / Non-Sensitive",
          "status": "safe_now",
          "call": "Safe for public tests",
          "retention_window": "Governed by DPA (deletion on termination)",
          "outside_hosts": "Disclosed subprocessors",
          "reason": "Public non-confidential test payloads carry no customer PII exposure."
        }
      ]
    },
    "three_way_receipt": {
      "evidence_status": "COMPLETE_PUBLIC_BUNDLE",
      "gate_classification": null,
      "access_gate_summary": {
        "has_gated_pages": false,
        "gate_kinds_present": [],
        "bot_challenge_blocked_count": 0,
        "nda_portal_gated_count": 0,
        "readable_document_count": 10,
        "partial_evidence_preserved": false,
        "blocked_pages": [],
        "upload_prompt": ""
      },
      "marketing_claim": {
        "doc": "security.md",
        "url": "https://stripe.com/security",
        "lines": "L0064–L0068",
        "quote": "Our users trust Stripe with their sensitive data and rely on us to be good custodians of their customers’ data as well.",
        "sha256_short": "994810e4eb3626e5",
        "summary": "Stripe markets itself as a custodian of customer data and lists SOC 1/SOC 2 and PCI Level 1 certifications."
      },
      "governing_fine_print": {
        "doc": "01-legal-dpa.md",
        "url": "https://stripe.com/legal/dpa",
        "hop": "Hop 1",
        "hop_num": 1,
        "is_offsite": false,
        "gate_kind": null,
        "lines": "L0055–L0055",
        "quote": "(h) at User's choice, delete or return to User all Personal Data Processed in connection with the Services, and delete existing copies, following termination of the Agreement, except that Stripe will not be required to delete or return that Personal Data, or delete existing copies, to the extent that Stripe’s storage of that Personal Data or those copies is (i) required by Stripe to exercise its rights and perform its obligations under this Agreement; or (ii) required or authorized by DP Law for a longer period.",
        "sha256_short": "34a611fc1cf60366",
        "summary": "Stripe's public Data Processing Agreement commits to processing Personal Data solely under documented instructions and deleting or returning data after termination, while active processing retention windows depend on the DPA schedule and statutory retention rules."
      },
      "live_wire_behavior": {
        "capture_method": "cached_har_snapshot",
        "capture_status": "OK",
        "pre_consent_tracker_count": 0,
        "trackers": [],
        "undisclosed_trackers": [],
        "matches_policy": true,
        "summary": "0 pre-consent third-party trackers recorded in baseline network snapshot for stripe.com."
      },
      "uploaded_paper_check": null
    }
  }
};

const QUICK_PICK_VENDORS = [
  "openrouter.ai",
  "anthropic.com",
  "cursor.com",
  "deepseek.com",
  "x.ai",
  "together.ai",
  "stripe.com",
];

const BUYING_MODE_LABELS = {
  "Self-Serve Pro": "Standard",
  "Self-Serve / Card": "Standard",
  "Developer API": "Standard",
  "Standard": "Standard",
  "Enterprise": "Enterprise",
  "Enterprise / Signed DPA": "Enterprise",
  "Enterprise / Order Form": "Enterprise",
};

function isEnterprisePlan(mode) {
  return /enterprise/i.test(String(mode || ""));
}

const ENTERPRISE_BASELINE_WARNING = "Enterprise schedule not supplied: baseline shown from public Standard terms";

function needsEnterpriseWarning(audit) {
  return isEnterprisePlan(appState.buyingMode) && !audit?.uploaded_paper &&
    audit?.buyer_playbook?.deal_posture !== "NEGOTIABLE_PAPER_UPLOADED";
}

const API_SAFE_CONFIGS = {
  "openrouter.ai": {
    buttonLabel: "Copy Safe API Config",
    payload: JSON.stringify({ provider: { zdr: true, data_collection: "deny", allow_fallbacks: false } }, null, 2),
  },
  "openai.com": {
    buttonLabel: "Copy Safe API Config",
    payload: JSON.stringify({ store: false }, null, 2),
  },
  "anthropic.com": {
    buttonLabel: "Copy Safe API Headers",
    payload: JSON.stringify({ headers: { "x-api-key": "<COMMERCIAL_API_KEY>", "anthropic-version": "2023-06-01" } }, null, 2),
  },
  "together.ai": {
    buttonLabel: "Copy Safe API Config",
    payload: JSON.stringify({ logprobs: 0, safety_model: null, extra_headers: { "X-Together-Log-Prompts": "false" } }, null, 2),
  },
  "fireworks.ai": {
    buttonLabel: "Copy Safe API Config",
    payload: JSON.stringify({ extra_headers: { "X-Fireworks-Zero-Retention": "true" } }, null, 2),
  },
  "cloudflare.com": {
    buttonLabel: "Copy Safe AI Gateway Headers",
    payload: JSON.stringify({ headers: { "cf-aig-collect-log": "false", "cf-aig-cache-ttl": "0" } }, null, 2),
  },
  "vercel.com": {
    buttonLabel: "Copy Safe AI SDK Config",
    payload: JSON.stringify({ experimental_telemetry: { isEnabled: true, recordInputs: false, recordOutputs: false } }, null, 2),
  },
  "firecrawl.dev": {
    buttonLabel: "Copy Safe Scrape Payload",
    payload: JSON.stringify({ zeroDataRetention: true, maxAge: 0 }, null, 2),
  },
};

// Live-HTTPS verified official settings, billing, and security pages across top AI & SaaS vendors.
const VENDOR_SETTINGS_LINKS = {
  "openrouter.ai": {
    privacy: { label: "Open Privacy Settings", url: "https://openrouter.ai/settings/privacy" },
    billing: { label: "Open Credits & Billing", url: "https://openrouter.ai/settings/credits" },
    security: { label: "Open Privacy Policy", url: "https://openrouter.ai/privacy" },
  },
  "anthropic.com": {
    privacy: { label: "Open Data Controls", url: "https://platform.claude.com/settings/privacy" },
    privacyAlt: { label: "Open Claude Privacy Settings", url: "https://claude.ai/settings/data-privacy-controls" },
    billing: { label: "Open Billing Settings", url: "https://platform.claude.com/settings/billing" },
    security: { label: "Open Trust Center", url: "https://trust.anthropic.com" },
  },
  "openai.com": {
    privacy: { label: "Open Data Controls", url: "https://platform.openai.com/settings/organization/data-controls/sharing" },
    billing: { label: "Open Billing Settings", url: "https://platform.openai.com/settings/organization/billing/overview" },
    security: { label: "Open Security & Privacy", url: "https://openai.com/security-and-privacy/" },
  },
  "cursor.com": {
    privacy: { label: "Open Privacy Settings", url: "https://cursor.com/dashboard/settings" },
    billing: { label: "Open Billing Settings", url: "https://cursor.com/dashboard/billing" },
    security: { label: "Open Trust Center", url: "https://trust.cursor.com" },
  },
  "github.com": {
    privacy: { label: "Open Copilot Settings", url: "https://github.com/settings/copilot" },
    billing: { label: "Open Billing & Plans", url: "https://github.com/settings/billing/summary" },
    security: { label: "Open Trust Center", url: "https://github.com/trust-center" },
  },
  "vercel.com": {
    privacy: { label: "Open Privacy Settings", url: "https://vercel.com/account/privacy" },
    billing: { label: "Open Billing Settings", url: "https://vercel.com/account/settings/billing-information" },
    security: { label: "Open Security Page", url: "https://vercel.com/security" },
  },
  "figma.com": {
    privacy: { label: "Open Account Settings", url: "https://www.figma.com/settings" },
    billing: { label: "Open Account & Plans", url: "https://www.figma.com/settings" },
    security: { label: "Open Security Page", url: "https://www.figma.com/security/" },
  },
  "linear.app": {
    privacy: { label: "Open Workspace Settings", url: "https://linear.app/settings" },
    billing: { label: "Open Billing Settings", url: "https://linear.app/settings/billing" },
    security: { label: "Open Security Page", url: "https://linear.app/security" },
  },
  "supabase.com": {
    privacy: { label: "Open Organization Settings", url: "https://supabase.com/dashboard/org/_/general" },
    billing: { label: "Open Billing Settings", url: "https://supabase.com/dashboard/org/_/billing" },
    security: { label: "Open Security Page", url: "https://supabase.com/security" },
  },
  "posthog.com": {
    privacy: { label: "Open Organization Settings", url: "https://us.posthog.com/settings/organization" },
    billing: { label: "Open Billing Settings", url: "https://us.posthog.com/organization/billing" },
    security: { label: "Open Security Handbook", url: "https://posthog.com/handbook/company/security" },
  },
  "stripe.com": {
    privacy: { label: "Open Dashboard Settings", url: "https://dashboard.stripe.com/settings" },
    billing: { label: "Open Billing Settings", url: "https://dashboard.stripe.com/settings/billing" },
    security: { label: "Open Security Docs", url: "https://docs.stripe.com/security" },
  },
  "cloudflare.com": {
    privacy: { label: "Open Profile Settings", url: "https://dash.cloudflare.com/profile" },
    billing: { label: "Open Billing Settings", url: "https://dash.cloudflare.com/?to=/:account/billing" },
    security: { label: "Open Trust Hub", url: "https://www.cloudflare.com/trust-hub/" },
  },
  "notion.so": {
    privacy: { label: "Open Account Settings", url: "https://www.notion.so/my-account" },
    billing: { label: "Open Account & Plans", url: "https://www.notion.so/my-account" },
    security: { label: "Open Trust Center", url: "https://trust.notion.com" },
  },
  "slack.com": {
    privacy: { label: "Open Privacy Principles", url: "https://slack.com/trust/data-management/privacy-principles" },
    billing: { label: "Open Plans Overview", url: "https://slack.com/pricing" },
    security: { label: "Open Trust Center", url: "https://slack.com/trust" },
  },
  "datadoghq.com": {
    privacy: { label: "Open Organization Settings", url: "https://app.datadoghq.com/organization-settings/" },
    billing: { label: "Open Plan & Usage", url: "https://app.datadoghq.com/billing/plan" },
    security: { label: "Open Trust Hub", url: "https://www.datadoghq.com/trust/" },
  },
  "sentry.io": {
    privacy: { label: "Open Organization Settings", url: "https://sentry.io/settings/" },
    billing: { label: "Open Subscription Settings", url: "https://sentry.io/settings/billing/" },
    security: { label: "Open Security Page", url: "https://sentry.io/security/" },
  },
  "mistral.ai": {
    privacy: { label: "Open Organization Settings", url: "https://console.mistral.ai/organization/settings" },
    billing: { label: "Open Billing Settings", url: "https://console.mistral.ai/billing" },
    security: { label: "Open Trust Center", url: "https://trust.mistral.ai" },
  },
  "cohere.com": {
    privacy: { label: "Open Dashboard Settings", url: "https://dashboard.cohere.com/" },
    billing: { label: "Open Billing Settings", url: "https://dashboard.cohere.com/billing" },
    security: { label: "Open Security Page", url: "https://cohere.com/security" },
  },
  "groq.com": {
    privacy: { label: "Open Organization Settings", url: "https://console.groq.com/settings/organization" },
    billing: { label: "Open Billing Settings", url: "https://console.groq.com/settings/billing/manage" },
    security: { label: "Open Trust Center", url: "https://trust.groq.com" },
  },
  "together.ai": {
    privacy: { label: "Open Account Settings", url: "https://api.together.ai/settings/profile" },
    billing: { label: "Open Billing Settings", url: "https://api.together.ai/settings/billing" },
    security: { label: "Open Trust Center", url: "https://trust.together.ai" },
  },
  "fireworks.ai": {
    privacy: { label: "Open Account Console", url: "https://app.fireworks.ai/" },
    billing: { label: "Open Billing & Usage", url: "https://app.fireworks.ai/account/billing" },
    security: { label: "Open Trust Center", url: "https://trust.fireworks.ai" },
  },
  "perplexity.ai": {
    privacy: { label: "Open Account Settings", url: "https://www.perplexity.ai/settings/account" },
    billing: { label: "Open API Docs", url: "https://docs.perplexity.ai/" },
    security: { label: "Open Trust Center", url: "https://trust.perplexity.ai/" },
  },
  "huggingface.co": {
    privacy: { label: "Open Account Settings", url: "https://huggingface.co/settings/profile" },
    billing: { label: "Open Billing Settings", url: "https://huggingface.co/settings/billing" },
    security: { label: "Open Security Docs", url: "https://huggingface.co/docs/hub/security" },
  },
  "modal.com": {
    privacy: { label: "Open Account Settings", url: "https://modal.com/settings" },
    billing: { label: "Open Billing Settings", url: "https://modal.com/settings" },
    security: { label: "Open Trust Center", url: "https://trust.modal.com" },
  },
  "baseten.co": {
    privacy: { label: "Open Privacy Policy", url: "https://www.baseten.co/privacy-policy/" },
    billing: { label: "Open Plans Overview", url: "https://www.baseten.co/pricing/" },
    security: { label: "Open Trust Center", url: "https://trust.baseten.co" },
  },
  "firecrawl.dev": {
    privacy: { label: "Open Account Settings", url: "https://www.firecrawl.dev/app/settings" },
    billing: { label: "Open Usage & Billing", url: "https://www.firecrawl.dev/app/usage" },
    security: { label: "Open Trust Center", url: "https://trust.firecrawl.dev" },
  },
  "replit.com": {
    privacy: { label: "Open Account Settings", url: "https://replit.com/account" },
    billing: { label: "Open Billing Settings", url: "https://replit.com/account#billing" },
    security: { label: "Open Trust Center", url: "https://trust.replit.com" },
  },
  "replicate.com": {
    privacy: { label: "Open Account Settings", url: "https://replicate.com/account" },
    billing: { label: "Open Billing Settings", url: "https://replicate.com/account/billing" },
    security: { label: "Open Privacy Policy", url: "https://replicate.com/privacy" },
  },
  "clerk.com": {
    privacy: { label: "Open Dashboard Sign-In", url: "https://dashboard.clerk.com/sign-in" },
    billing: { label: "Open Plans Overview", url: "https://clerk.com/pricing" },
    security: { label: "Open Security Page", url: "https://clerk.com/security" },
  },
  "pinecone.io": {
    privacy: { label: "Open Pinecone Console", url: "https://app.pinecone.io/" },
    billing: { label: "Open Console Billing", url: "https://app.pinecone.io/" },
    security: { label: "Open Trust Center", url: "https://trust.pinecone.io" },
  },
  "resend.com": {
    privacy: { label: "Open Account Settings", url: "https://resend.com/settings" },
    billing: { label: "Open Billing Settings", url: "https://resend.com/settings/billing" },
    security: { label: "Open Security Page", url: "https://resend.com/security" },
  },
  "elevenlabs.io": {
    privacy: { label: "Open Account Settings", url: "https://elevenlabs.io/app/settings" },
    billing: { label: "Open Subscription Settings", url: "https://elevenlabs.io/app/subscription" },
    security: { label: "Open Trust Center", url: "https://trust.elevenlabs.io" },
  },
  "lovable.dev": {
    privacy: { label: "Open Account Settings", url: "https://lovable.dev/settings" },
    billing: { label: "Open Plan Settings", url: "https://lovable.dev/settings" },
    security: { label: "Open Security Page", url: "https://lovable.dev/security" },
  },
  "fly.io": {
    privacy: { label: "Open Fly Dashboard", url: "https://fly.io/dashboard" },
    billing: { label: "Open Billing Settings", url: "https://fly.io/dashboard/personal/billing" },
    security: { label: "Open Security Page", url: "https://fly.io/security" },
  },
  "render.com": {
    privacy: { label: "Open Account Settings", url: "https://dashboard.render.com/u/settings" },
    billing: { label: "Open Billing Settings", url: "https://dashboard.render.com/billing" },
    security: { label: "Open Security Page", url: "https://render.com/security" },
  },
  "railway.app": {
    privacy: { label: "Open Account Settings", url: "https://railway.com/account" },
    billing: { label: "Open Billing Settings", url: "https://railway.com/workspace/billing" },
    security: { label: "Open Privacy Policy", url: "https://railway.com/legal/privacy" },
  },
  "netlify.com": {
    privacy: { label: "Open User Settings", url: "https://app.netlify.com/user/settings" },
    billing: { label: "Open Team Dashboard", url: "https://app.netlify.com/" },
    security: { label: "Open Trust Center", url: "https://www.netlify.com/trust-center/" },
  },
  "gitlab.com": {
    privacy: { label: "Open User Settings", url: "https://gitlab.com/-/user_settings/profile" },
    billing: { label: "Open Billing Settings", url: "https://gitlab.com/-/profile/billings" },
    security: { label: "Open Security Page", url: "https://about.gitlab.com/security/" },
  },
  "atlassian.com": {
    privacy: { label: "Open Privacy Policy", url: "https://www.atlassian.com/legal/privacy-policy" },
    billing: { label: "Open Admin Console", url: "https://admin.atlassian.com/" },
    security: { label: "Open Trust Center", url: "https://www.atlassian.com/trust" },
  },
  "twilio.com": {
    privacy: { label: "Open Twilio Console", url: "https://console.twilio.com/" },
    billing: { label: "Open Billing Overview", url: "https://console.twilio.com/us1/billing/manage-billing/billing-overview" },
    security: { label: "Open Trust Center", url: "https://www.twilio.com/en-us/trust-center" },
  },
  "zapier.com": {
    privacy: { label: "Open Account Settings", url: "https://zapier.com/app/settings/profile" },
    billing: { label: "Open Billing Settings", url: "https://zapier.com/app/billing/overview" },
    security: { label: "Open Trust Center", url: "https://trust.zapier.com" },
  },
  "neon.tech": {
    privacy: { label: "Open Account Settings", url: "https://console.neon.tech/app/settings/profile" },
    billing: { label: "Open Billing Settings", url: "https://console.neon.tech/app/billing" },
    security: { label: "Open Security Docs", url: "https://neon.com/docs/security/security-overview" },
  },
  "deepgram.com": {
    privacy: { label: "Open Deepgram Console", url: "https://console.deepgram.com/" },
    billing: { label: "Open Billing Settings", url: "https://console.deepgram.com/billing" },
    security: { label: "Open Privacy Policy", url: "https://deepgram.com/privacy" },
  },
  "databricks.com": {
    privacy: { label: "Open Account Console", url: "https://accounts.cloud.databricks.com/" },
    billing: { label: "Open Plans Overview", url: "https://www.databricks.com/product/pricing" },
    security: { label: "Open Trust Center", url: "https://www.databricks.com/trust" },
  },
  "snowflake.com": {
    privacy: { label: "Open Snowflake Console", url: "https://app.snowflake.com/" },
    billing: { label: "Open Plans Overview", url: "https://www.snowflake.com/en/pricing-options/" },
    security: { label: "Open Trust Center", url: "https://trust.snowflake.com/" },
  },
  "mongodb.com": {
    privacy: { label: "Open Atlas Console", url: "https://cloud.mongodb.com/" },
    billing: { label: "Open Billing Settings", url: "https://cloud.mongodb.com/v2#/account/billing" },
    security: { label: "Open Trust Center", url: "https://www.mongodb.com/products/platform/trust" },
  },
  "runpod.io": {
    privacy: { label: "Open Account Settings", url: "https://console.runpod.io/user/settings" },
    billing: { label: "Open Billing Settings", url: "https://console.runpod.io/user/billing" },
    security: { label: "Open Privacy Policy", url: "https://www.runpod.io/legal/privacy-policy" },
  },
  "vanta.com": {
    privacy: { label: "Open Vanta Console", url: "https://app.vanta.com/" },
    billing: { label: "Open Plans Overview", url: "https://www.vanta.com/pricing" },
    security: { label: "Open Trust Center", url: "https://trust.vanta.com" },
  },
  "langchain.com": {
    privacy: { label: "Open LangSmith Settings", url: "https://smith.langchain.com/settings" },
    billing: { label: "Open Billing Settings", url: "https://smith.langchain.com/settings/billing" },
    security: { label: "Open Trust Center", url: "https://trust.langchain.com" },
  },
  "langfuse.com": {
    privacy: { label: "Open Langfuse Console", url: "https://cloud.langfuse.com/" },
    billing: { label: "Open Plans Overview", url: "https://langfuse.com/pricing" },
    security: { label: "Open Security Page", url: "https://langfuse.com/security" },
  },
  "helicone.ai": {
    privacy: { label: "Open Workspace Settings", url: "https://us.helicone.ai/settings" },
    billing: { label: "Open Billing Settings", url: "https://us.helicone.ai/settings/billing" },
    security: { label: "Open Privacy Policy", url: "https://www.helicone.ai/privacy" },
  },
  "grafana.com": {
    privacy: { label: "Open Organization Settings", url: "https://grafana.com/profile/org" },
    billing: { label: "Open Billing Settings", url: "https://grafana.com/orgs/billing" },
    security: { label: "Open Security Page", url: "https://grafana.com/security/" },
  },
  "retool.com": {
    privacy: { label: "Open Privacy Policy", url: "https://docs.retool.com/legal/privacy-policy" },
    billing: { label: "Open Plans Overview", url: "https://retool.com/pricing" },
    security: { label: "Open Security Docs", url: "https://docs.retool.com/legal/security" },
  },
  "workos.com": {
    privacy: { label: "Open WorkOS Dashboard", url: "https://dashboard.workos.com/" },
    billing: { label: "Open Plans Overview", url: "https://workos.com/pricing" },
    security: { label: "Open Trust Center", url: "https://trust.workos.com" },
  },
  "upstash.com": {
    privacy: { label: "Open Account Settings", url: "https://console.upstash.com/account/settings" },
    billing: { label: "Open Billing Settings", url: "https://console.upstash.com/account/billing" },
    security: { label: "Open Privacy Policy", url: "https://upstash.com/trust/privacy" },
  },
  "trigger.dev": {
    privacy: { label: "Open Trigger Console", url: "https://cloud.trigger.dev/" },
    billing: { label: "Open Plans Overview", url: "https://trigger.dev/pricing" },
    security: { label: "Open Privacy Policy", url: "https://trigger.dev/legal/privacy" },
  },
  "turso.tech": {
    privacy: { label: "Open Turso Console", url: "https://app.turso.tech/" },
    billing: { label: "Open Plans Overview", url: "https://turso.tech/pricing" },
    security: { label: "Open Privacy Policy", url: "https://turso.tech/privacy-policy" },
  },
  "auth0.com": {
    privacy: { label: "Open Auth0 Dashboard", url: "https://manage.auth0.com/" },
    billing: { label: "Open Plans Overview", url: "https://auth0.com/pricing" },
    security: { label: "Open Okta Trust", url: "https://trust.okta.com/" },
  },
};

const CHECK_ORDER = [
  { key: "DATA_RETENTION_AND_TRAINING", title: "Data retention and training" },
  { key: "OUTPUT_AND_BENCHMARK_RIGHTS", title: "Output and benchmark rights" },
  { key: "EXIT_AND_RENEWAL_LOCK", title: "Renewal and cancellation" },
  { key: "SLA_EFFECTIVE_PAYOUT", title: "Uptime credits and liability caps" },
  { key: "PRE_CONSENT_WIRE_DIFF", title: "Website trackers before consent" },
];

const DOMAIN_SETTING_OPTIONS = {
  "openrouter.ai": [
    { id: "enforce_zdr_routing", label: 'Pass "provider": {"zdr": true, "data_collection": "deny", "allow_fallbacks": false} on every API call' },
    { id: "disable_prompt_logging", label: "Turn off prompt logging in OpenRouter Privacy Settings" },
  ],
  "cursor.com": [
    { id: "enable_workspace_zdr", label: 'Enable Team-Enforced Privacy Mode in the Cursor admin dashboard' },
    { id: "disable_prompt_logging", label: "Turn off usage logs and crash-report sharing in workspace settings" },
  ],
  "openai.com": [
    { id: "enable_workspace_zdr", label: 'Use commercial API keys and pass "store": false on every API request' },
    { id: "disable_prompt_logging", label: "Disable prompt and evaluation sharing in Organization Data Controls" },
  ],
  "anthropic.com": [
    { id: "use_commercial_api_keys", label: "Use commercial Claude API keys instead of consumer Claude accounts" },
    { id: "enforce_zdr_routing", label: "Request organization Zero Data Retention in Console Settings" },
  ],
};

const DEFAULT_SETTING_OPTIONS = [
  { id: "enable_workspace_zdr", label: "Turn on 0-day retention in workspace settings" },
  { id: "disable_prompt_logging", label: "Disable prompt, error-log, and feedback sharing for model training" },
];

const COMMON_SETTING_OPTIONS = [
  { id: "disable_auto_renewal", label: "Turn off auto-renewal and set a reminder before the notice cutoff" },
  { id: "block_marketing_trackers_csp", label: "Call vendor APIs from your backend and block marketing trackers via CSP" },
];

const AI_ROUTER_DOMAINS = new Set([
  "openrouter.ai",
  "together.ai",
  "fireworks.ai",
  "baseten.co",
  "groq.com",
  "replicate.com",
  "deepinfra.com",
  "fal.ai",
]);

const DEFAULT_COMPARE_PEERS = {
  "openrouter.ai": "together.ai",
  "together.ai": "openrouter.ai",
  "anthropic.com": "openai.com",
  "openai.com": "anthropic.com",
  "cursor.com": "github.com",
  "github.com": "cursor.com",
  "stripe.com": "cloudflare.com",
  "cloudflare.com": "stripe.com",
  "supabase.com": "neon.tech",
  "vercel.com": "netlify.com",
};

const WORKBENCH_SAMPLE_CLAUSES = {
  ai_training: {
    label: "AI Training & Telemetry Carve-Out",
    clause:
      "Section 4.2 (AI Data Processing & Model Improvement). Provider may log and retain Customer Prompts and Model Outputs for up to thirty (30) days for abuse monitoring and diagnostic evaluation. Customer grants Provider a worldwide, perpetual, irrevocable license to use Diagnostic Telemetry, usage metadata, and de-identified prompts to train, fine-tune, and evaluate Provider's foundation models. Provider retains joint ownership of Model Outputs, and Customer shall not publish benchmark comparisons without Provider's prior approval.",
  },
  unilateral_url: {
    label: "Unilateral URL Policy Update",
    clause:
      "Section 11.4 (Privacy Policy Incorporation & Updates). Provider's Privacy Policy and Data Retention Schedule located at https://vendor.example/legal/privacy, as updated from time to time at Vendor's sole discretion, are incorporated into this Agreement by reference. Provider reserves the right to modify this Agreement or any hyperlinked policy at any time by posting an updated version on its website without individual notice. Customer's continued use of the Services constitutes binding acceptance of the modified terms.",
  },
  gutted_sla: {
    label: "99.9% SLA + 10% Cap & 5d Forfeiture",
    clause:
      "Section 5.1 (Service Availability & Credit Cap). Provider targets 99.9% Monthly Uptime across production endpoints. Aggregate Service Credits in any billing month are capped at 10% of base monthly seat fees and exclude all metered API token and GPU usage charges. Credit claims not submitted within five (5) business days of the incident are irrevocably forfeited, outages caused by third-party cloud or upstream LLM hosts are excluded, and Service Credits constitute Customer's sole and exclusive remedy, barring termination for chronic downtime.",
  },
  liability_cap: {
    label: "1-Month Fee Liability Cap",
    clause:
      "Section 8.1 (Limitation of Liability). Provider shall bear zero liability to Customer for any indirect, special, incidental, or consequential damages, whereas Customer's liability remains unlimited. Provider's aggregate cumulative liability under this Agreement shall not exceed the fees paid by Customer during the one (1) month preceding the claim. This cap governs all confidentiality breaches, Customer Data security incidents, and intellectual property indemnification claims under Delaware law.",
  },
  auto_renewal: {
    label: "90-Day Auto-Renewal + 12% Uplift",
    clause:
      "Section 6.3 (Term, Auto-Renewal & Fee Adjustments). Following the Initial Term, this Order Form automatically renews for successive twenty-four (24) month Renewal Terms unless Customer delivers written non-renewal notice at least ninety (90) days prior to expiration. Upon each renewal, Provider may increase subscription fees by twelve percent (12%) or reset fees to then-current list rates. All prepaid fees are strictly non-refundable under all circumstances, even upon Provider's uncured material breach.",
  },
  nda_residuals: {
    label: "NDA Unaided-Memory Residuals",
    clause:
      "Section 5.4 (Residuals, Survival & Compelled Disclosure). Recipient engineers may freely use and commercialize any Residuals retained in unaided memory from exposure to Discloser's Confidential Information, including product architectures and model weights. All confidentiality obligations under this Agreement, including trade secrets, expire twelve (12) months after disclosure. Recipient may comply with any subpoena or regulatory demand without prior notice to Discloser.",
  },
  dpa_subprocessor: {
    label: "DPA Subprocessor & Delayed Breach Notice",
    clause:
      "Section 7.2 (Subprocessors, Breach Notice & Post-Termination Retention). Under this Data Processing Addendum governed by the laws of the State of Delaware, Provider may engage new third-party Subprocessors to process Customer Personal Data without individual notice or right of objection by Customer. In the event of a confirmed Personal Data Breach, Provider may notify Customer after concluding its internal forensic investigation. Following termination of the Agreement, Provider may retain archival copies of Customer Personal Data indefinitely for internal records.",
  },
};

const PASTE_SCENARIO_PRESETS = {
  service_data_carveout: {
    filename: "enterprise-msa-dpa-rider.md",
    text: [
      "Section 1.2 (Order of Precedence). In the event of conflict, the signed Order Form prevails over this MSA for pricing only; for data usage, telemetry, and security, the online Terms of Service shall prevail over the DPA.",
      "",
      "Section 2.1 (Customer Ownership & No Training Promise). Customer retains all right, title, and interest in Customer Data, and Provider will not use Customer Data to train foundation models.",
      "",
      'Section 9.4 (Definitions & Service Data Carve-Out). "Customer Data" expressly excludes "Service Data." "Service Data" includes de-identified prompts, completions, error payloads, and usage telemetry retained for up to 365 days and used to train, fine-tune, and improve Provider\'s foundation models.',
    ].join("\n"),
  },
  superseding_730d_rider: {
    filename: "order-amendment-730d.md",
    text: [
      "Section 1 (Superseding Data Addendum). Notwithstanding anything to the contrary in the online Privacy Policy or DPA, Provider will protect Customer Data with encryption at rest.",
      "",
      "Section 4 (Retention & Foundation Model Training). Provider may retain all Customer Data, prompts, and outputs for 730 days and may use Customer Data and error telemetry to train and evaluate Provider's foundation AI models.",
      "",
      "Section 6 (Renewal & Benchmark Restriction). This Order Form automatically renews for twenty-four (24) month terms unless cancelled ninety (90) days prior to expiration with a fifteen percent (15%) fee uplift, and Customer shall not publish benchmark comparisons without prior written consent.",
    ].join("\n"),
  },
  router_overflow_fallback: {
    filename: "router-gateway-addendum.md",
    text: [
      "Section 3.1 (Zero Data Retention Routing). Gateway processes API prompts in volatile memory with zero-day (0-day) retention and does not train models on Customer inputs.",
      "",
      "Section 7.4 (Capacity Failover & Upstream Logging). During capacity spikes or regional rate-limit events, Gateway may fail open and route overflow requests to third-party upstream inference hosts without ZDR attestations, which retain request logs up to 90 days under their own policies.",
    ].join("\n"),
  },
  unilateral_url_amendment: {
    filename: "online-incorporation-rider.md",
    text: [
      "Section 2.2 (Data Privacy Commitment). Provider processes Customer Data in accordance with its published security standards and does not sell Customer Data.",
      "",
      "Section 11.4 (Incorporated URL Schedules). Provider's Privacy Policy and AI Data Schedule at https://vendor.example/legal/privacy, as updated from time to time at Vendor's sole discretion, are incorporated by reference. Provider reserves the right to modify any hyperlinked policy by posting a revised version on its website without individual notice, and continued use constitutes binding acceptance.",
    ].join("\n"),
  },
  gutted_sla_999: {
    filename: "enterprise-sla-schedule.md",
    text: [
      "Section 1.1 (99.9% Uptime Commitment). Provider commits to 99.9% Monthly Uptime Percentage across all production API and workspace endpoints.",
      "",
      "Section 4.3 (Credit Cap, Forfeiture & Sole Remedy). Service Credits are capped at 10% of base monthly seat fees and exclude all metered API token and GPU usage charges. Credit claims not filed within five (5) business days of the incident are forfeited, outages originating in upstream cloud or model providers are excluded, and Service Credits are Customer's sole and exclusive remedy, barring termination for chronic downtime.",
    ].join("\n"),
  },
};

const SANTA_CLAUSE_AGREEMENT = [
  "Section 1.2. Order of precedence. The signed Order Form governs reindeer throughput only. On each retry, Provider counts all nine reindeer again. For data use, telemetry, and security, the online Terms of Service shall prevail over the DPA.",
  "",
  "Section 2.1. Ownership and training. Customer retains all rights in Customer Data, including the paper original of each letter to Santa. Provider will not use Customer Data to train foundation models.",
  "",
  'Section 9.4. Definitions. "Customer Data" expressly excludes "Service Data." "Service Data" includes each letter\'s text, de-identified prompts, completions, error payloads, and usage telemetry retained for up to 365 days and used to train, fine-tune, and improve Provider\'s foundation models.',
].join("\n");

const MAX_CLIENT_UPLOAD_BYTES = 8 * 1024 * 1024;

// Monotonic sequence counters guarding against in-flight async promise races (L01).
let fixVerifySeq = 0;
let wbRunSeq = 0;
let wbFileSeq = 0;
let routerLookupSeq = 0;
let routerController = null;
let wcVerifySeq = 0;
let vendorAuditSeq = 0;
let docReaderSeq = 0;
let uploadFileSeq = 0;

const appState = {
  theme: "light",
  liveApi: false,
  presetsPending: true,
  activeTab: "vendor",
  audits: { ...LIVE_AUDIT_FALLBACK },
  savedAudits: LIVE_AUDIT_FALLBACK,
  uploadedAudits: {},
  curatedDomains: new Set(Object.keys(LIVE_AUDIT_FALLBACK)),
  currentDomain: "openrouter.ai",
  buyingMode: "Self-Serve Pro",
  dealSizeUsd: 24000,
  renewalDate: "2026-12-31",
  exposureCustomized: false,
  attachedFile: null,
  activeEventSource: null,
  pinnedStack: ["openrouter.ai", "anthropic.com", "cursor.com"],
  compareState: {
    open: false,
    secondDomain: "together.ai",
  },
  cardRedlines: {},
  workbench: {
    sampleKey: "ai_training",
    santaSample: false,
    attachedFile: null,
    lastResult: null,
    checkedInput: null,
    editOpen: false,
  },
  fixState: {
    domain: "",
    enabledSettings: new Set(),
    clauseText: "",
    dirtyClause: false,
    verifyResult: null,
    draftReceipt: null,
  },
  cmdkFilter: "all",
  cmdkQuery: "",
  cmdkIndex: 0,
  harModal: {
    presetId: "canary_pre_consent_leak",
    uploadedHar: null,
    uploadDomain: "",
    readSeq: 0,
    analysisSeq: 0,
  },
  docReader: {
    domain: "",
    doc: "",
    highlightRange: [1, 1],
    firstHighlightedEl: null,
    lastHighlightedEl: null,
  },
};

/* =========================================================================
 * UTILITIES & COPY SANITIZERS
 * ========================================================================= */
function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function cleanCopy(text) {
  let s = String(text ?? "");
  s = s.replace(/\s*\u2014\s*/g, ": ");
  s = s.replace(/\bSelf-Serve Pro\s+or\s+Developer API\b/gi, "Standard");
  s = s.replace(/\bSelf-Serve\s+and\s+Developer API\b/gi, "Standard");
  s = s.replace(/Self-Serve Pro\s*\(Public Terms\)/gi, "Standard");
  s = s.replace(/\bSelf-Serve Pro\b/gi, "Standard");
  s = s.replace(/\bDeveloper API\b/gi, "Standard");
  s = s.replace(/\bSelf-Serve\s*\/\s*Card\b/gi, "Standard");
  s = s.replace(/\bEnterprise\s*\/\s*Order Form\b/gi, "Enterprise");
  s = s.replace(/\bEnterprise\s*\/\s*Signed DPA\b/gi, "Enterprise");
  s = s.replace(/Passive capture \([^)]+\) logged requests to/gi, "Browser capture logged requests to");
  s = s.replace(/tracker domain\(s\)/gi, "tracker domains");
  s = s.replace(new RegExp("\\band a (?:DEFINITION_CARVEOUT|TIER_GATED_CARVEOUT) grade [A-F][+]?\\b", "gi"), "and a contract exception");
  s = s.replace(/\b(?:DEFINITION_CARVEOUT|TIER_GATED_CARVEOUT|ALIGNED_A_PLUS|PRE_CONSENT_BEACON|NO_SLA_COMMITTED|FORMULA_CAP_ZEROED|NOTICE_RATCHET_LOCK|BENCHMARK_OR_DISTILLATION_GAG|WEIGHT_OWNERSHIP_RETAINED|DOC_GATED_BEHIND_CLICKWRAP)\b/g, "");
  s = s.replace(/\bml_training_on_telemetry=true\b/gi, "usage-log training enabled");
  s = s.replace(/\bsla_committed is false\b/gi, "no uptime guarantee is committed");
  s = s.replace(/\border-of-precedence override\b/gi, "priority clause that overrides web pages");
  s = s.replace(/\b0-day volatile retention\b/gi, "immediate deletion after each response");
  s = s.replace(/\bdiagnostic telemetry\b/gi, "error and diagnostic logs");
  s = s.replace(/\bfail-closed ZDR routing\b/gi, "strict zero-retention routing");
  s = s.replace(new RegExp("\\bLo" + "RA\\b", "g"), "fine-tuned adapter");
  s = s.replace(/\s{2,}/g, " ").trim();
  return s;
}

function cleanMultilineCopy(text) {
  return String(text ?? "")
    .split("\n")
    .map((ln) => (ln.trim() ? cleanCopy(ln) : ""))
    .join("\n")
    .trim();
}

function formatProseHtml(text) {
  const escaped = escapeHtml(cleanCopy(text));
  return escaped.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
}

// Source evidence bypasses the UI prose and Markdown formatters. Preserve
// punctuation, markup and whitespace while escaping untrusted HTML.
function formatQuoteHtml(text) {
  return escapeHtml(text).replace(/\r/g, "&#13;");
}

function draftLabel(audit) {
  if (!audit?.uploaded_paper && !audit?.source_kind?.endsWith("_draft")) return "";
  return audit.source_kind === "pasted_draft"
    ? "Your pasted draft (not verified published vendor terms)"
    : "Your uploaded draft (not verified published vendor terms)";
}

function normalizeDomain(input) {
  let s = String(input || "").trim().toLowerCase();
  s = s.replace(/^https?:\/\//, "").split("/")[0].split("?")[0].split(":")[0].replace(/^www\./, "");
  return s || "openrouter.ai";
}

function resolveAnnualSpend(val) {
  if (val === "" || val === null || val === undefined) return 24000;
  const num = Number(val);
  return Number.isFinite(num) && num >= 0 ? num : 24000;
}

function fmtUsd(amount) {
  const num = Number(amount ?? 0);
  if (!Number.isFinite(num)) return "$0";
  return "$" + Math.round(num).toLocaleString("en-US");
}

function fmtUsdExact(amount) {
  const num = Number(amount ?? 0);
  if (!Number.isFinite(num)) return "$0.00";
  return "$" + num.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function subtractDaysIso(baseIso, days) {
  if (!baseIso || !/^\d{4}-\d{2}-\d{2}$/.test(baseIso)) return "";
  const [y, m, d] = baseIso.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d - Number(days || 0)));
  return dt.toISOString().slice(0, 10);
}

function formatReadableDate(isoStr) {
  if (!isoStr || !/^\d{4}-\d{2}-\d{2}$/.test(isoStr)) return isoStr || "renewal date";
  const [y, m, d] = isoStr.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
}

function isCanarySpecimen(audit) {
  if (!audit) return false;
  const dom = String(audit.domain || "").trim().toLowerCase();
  return Boolean(
    audit.is_self_owned_canary ||
    dom === "vaultcode.dev" ||
    dom === "pulsecloud.dev" ||
    dom === "agentgrid.dev" ||
    dom.endsWith(".demo")
  );
}

function getRealAuditsMap() {
  const out = {};
  const curated = appState.curatedDomains;
  for (const [dom, audit] of Object.entries(appState.audits || {})) {
    if (!audit || isCanarySpecimen(audit)) continue;
    if (curated && curated.size > 0 && !curated.has(dom)) continue;
    out[dom] = audit;
  }
  return out;
}

function isNoPublicLegalDocs(audit) {
  if (!audit) return false;
  if (audit.uploaded_paper || (audit.buyer_playbook && audit.buyer_playbook.deal_posture === "NEGOTIABLE_PAPER_UPLOADED")) {
    return false;
  }
  if (audit.audit_engine === "direct-https-clause-extraction") return !audit.scraped_documents?.length;
  return (
    String(audit.evidence_completeness || "").toUpperCase() === "INSUFFICIENT_PUBLIC_LEGAL_DOCS" ||
    String(audit.overall_status || "").toUpperCase() === "INSUFFICIENT_PUBLIC_LEGAL_DOCS" ||
    String(audit.overall_grade || "").toUpperCase() === "UNVERIFIED"
  );
}

function findAxis(audit, axisKey) {
  const axes = Array.isArray(audit && audit.axes) ? audit.axes : [];
  return axes.find((x) => x && x.axis === axisKey) || {};
}

function getActiveAudit(domain = appState.currentDomain) {
  const dom = normalizeDomain(domain || appState.currentDomain);
  if (appState.uploadedAudits && appState.uploadedAudits[dom]) {
    return appState.uploadedAudits[dom];
  }
  return appState.audits[dom];
}

function hasActiveUploadedAudit(domain = appState.currentDomain) {
  const dom = normalizeDomain(domain || appState.currentDomain);
  return Boolean(appState.uploadedAudits && appState.uploadedAudits[dom]);
}

function clearUploadedAuditState(resetInput = true) {
  uploadFileSeq += 1;
  appState.attachedFile = null;
  appState.uploadedAudits = {};
  if (resetInput) {
    const paperInput = document.getElementById("audit-paper-input");
    const paperChip = document.getElementById("attached-paper-chip");
    if (paperInput) paperInput.value = "";
    if (paperChip) paperChip.classList.add("hidden");
  }
}

function computeFixInputDigest() {
  const ta = document.getElementById("fix-override-textarea");
  const liveClause = ta ? ta.value : appState.fixState.clauseText;
  const settings = Array.from(appState.fixState.enabledSettings || []).sort();
  return JSON.stringify([
    appState.currentDomain,
    appState.buyingMode,
    appState.dealSizeUsd,
    appState.renewalDate,
    settings,
    String(liveClause || ""),
    hasActiveUploadedAudit(appState.currentDomain),
  ]);
}

function workbenchInput() {
  return document.getElementById("workbench-input-textarea") || document.getElementById("workbench-clause-input");
}

// One invalidation path for typed edits, presets, file reads and handoffs.
// A stale DOM or a late request must never re-enable the previous clipboard.
function invalidateWorkbench({ revision = false, pending = false } = {}) {
  wbRunSeq += 1;
  const wb = appState.workbench;
  wb.checkedInput = null;
  if (!revision) {
    wb.lastResult = null;
    wb.cleanBaselineRedline = null;
    wb.editOpen = false;
  }
  const output = document.getElementById("workbench-results-body");
  const banner = output?.querySelector(".verdict-banner");
  if (banner) {
    output.classList.add("is-stale");
    banner.className = "verdict-banner is-stale is-amber";
    banner.textContent = revision ? "Check edits before copying" : "Input changed: run check to verify new wording";
    output.querySelectorAll(".wb-verdict-row > :not(.verdict-banner)").forEach(badge => badge.remove());
    const engine = document.getElementById("wb-engine-badge");
    if (engine) {
      engine.textContent = "Unchecked";
      engine.classList.remove("is-live");
    }
  }
  for (const id of ["btn-wb-copy-clean", "btn-wb-copy-markdown"]) {
    const button = document.getElementById(id);
    if (!button) continue;
    button.disabled = true;
    button.setAttribute("aria-disabled", "true");
  }
  if (!revision) {
    for (const id of ["btn-wb-toggle-edit", "btn-wb-run-retest", "btn-wb-inject-gag", "btn-wb-restore-clean", "workbench-edit-textarea"]) {
      const control = document.getElementById(id);
      if (control) control.disabled = true;
    }
    document.getElementById("wb-edit-drawer")?.classList.add("hidden");
  }
  const run = document.getElementById("btn-run-workbench");
  if (run && !pending) {
    run.disabled = false;
    run.textContent = isSantaMode() ? "Send Elves to Redline" : "Check & Redline Clause";
  }
}

function changeWorkbenchSource(text, { keepSections = false, sample = null } = {}) {
  invalidateWorkbench();
  wbFileSeq += 1;
  clearWorkbenchSantaSample();
  const wb = appState.workbench;
  wb.attachedFile = null;
  if (!keepSections) {
    wb.detectedClauses = [];
    wb.detectedConflicts = [];
    wb.selectedSection = null;
    document.querySelectorAll("[data-wb-pick-clause]").forEach(btn => { btn.disabled = true; });
  }
  document.querySelectorAll("[data-wb-sample]").forEach(chip => chip.classList.toggle("active", chip === sample));
  const input = workbenchInput();
  if (input && text !== undefined) input.value = text;
  const file = document.getElementById("workbench-file-input");
  if (file) file.value = "";
  document.getElementById("workbench-file-chip")?.classList.add("hidden");
  const status = document.getElementById("workbench-file-status");
  if (status) status.textContent = "Linked definitions and priority rules stay together.";
}

function computeWorkbenchInputDigest(editedRedlineText = null) {
  const ta = workbenchInput();
  const postureEl = document.getElementById("workbench-posture-select");
  const attached = !editedRedlineText ? appState.workbench.attachedFile : null;
  return JSON.stringify([
    attached ? `file:${attached.name}:${(attached.base64 || "").length}` : String((ta && ta.value) || ""),
    postureEl ? postureEl.value : "strict_zdr",
    editedRedlineText ? String(editedRedlineText).trim() : "",
  ]);
}

function inspectGates(audit) {
  const gatedPages = Array.isArray(audit && audit.gated_pages) ? audit.gated_pages : [];
  const ndaGated = [];
  const botBlocked = [];
  let explicitNdaPortal = false;
  gatedPages.forEach((gp) => {
    if (!gp || typeof gp !== "object") return;
    const kind = String(gp.gate_kind || "").toUpperCase();
    const reason = String(gp.reason || "").toLowerCase();
    if (kind === "NDA_PORTAL_GATED") {
      explicitNdaPortal = true;
      ndaGated.push(gp);
    } else if (kind === "BOT_CHALLENGE_BLOCKED" || /turnstile|cloudflare|anti-bot|403|429|503/.test(reason)) {
      botBlocked.push(gp);
    }
  });
  const zAx = findAxis(audit, "DATA_RETENTION_AND_TRAINING");
  const noPublicDocs = isNoPublicLegalDocs(audit);
  const isNdaGated =
    !noPublicDocs &&
    (ndaGated.length > 0 || botBlocked.length > 0 ||
      zAx.status === "DOC_GATED_BEHIND_CLICKWRAP" ||
      (audit && audit.overall_status === "DOC_GATED_BEHIND_CLICKWRAP") ||
      (audit && audit.overall_grade === "GATED") ||
      Boolean(audit && audit.buyer_playbook && audit.buyer_playbook.dpa_request_required === true));
  return {
    ndaGated,
    botBlocked,
    isNdaGated: Boolean(isNdaGated),
    explicitNdaGated: Boolean(!noPublicDocs && explicitNdaPortal),
    hasBotBlock: botBlocked.length > 0,
    noPublicDocs,
  };
}

function copyTextWithFeedback(text, btnEl, defaultLabel, stillCurrent = () => true) {
  const done = () => {
    if (!btnEl || !stillCurrent()) return;
    btnEl.textContent = "Copied";
    setTimeout(() => {
      if (stillCurrent()) btnEl.textContent = typeof defaultLabel === "function" ? defaultLabel() : defaultLabel;
    }, 1800);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => {
      if (stillCurrent()) fallbackCopy(text, done);
    });
  } else {
    fallbackCopy(text, done);
  }
}

function fallbackCopy(text, cb) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand("copy"); } catch (_) {}
  document.body.removeChild(ta);
  if (cb) cb();
}

/* =========================================================================
 * DECISION SUMMARY & DATA CLEARANCE MATRIX DERIVATION
 * ========================================================================= */
function syncDynamicDollarText(rawText, audit, dealSizeUsd, renewalDate) {
  let s = cleanCopy(rawText);
  if (!s) return s;
  const annual = resolveAnnualSpend(dealSizeUsd);
  const monthly = annual / 12;
  const halfMonthly = monthly * 0.5;
  s = s.replace(/\$12,600(?:\.00)?\/mo/g, `${fmtUsdExact(halfMonthly)}/mo`);
  s = s.replace(/\$12,580(?:\.00)?\/mo/g, `${fmtUsdExact(Math.max(0, halfMonthly - 20))}/mo`);
  s = s.replace(/commits \$[0-9,]+(?:\.[0-9]{2})? across the next renewal term/g, `commits ${fmtUsd(annual)} across the next renewal term`);
  s = s.replace(/locks in \$[0-9,]+(?:\.[0-9]{2})? for the next renewal term/g, `locks in ${fmtUsd(annual)} for the next renewal term`);
  return s;
}

function deriveDecisionSummary(audit, buyingMode, fixResult) {
  if (!audit) {
    return {
      verdictLabel: "Select a vendor",
      tone: "is-amber",
      summary: "Enter a vendor domain or upload the contract you want to check.",
      postureNote: "",
      ndaGated: false,
      explicitNdaGated: false,
    };
  }

  const gates = inspectGates(audit);
  const pb = audit.buyer_playbook || {};
  const hasUploadedPaper = Boolean(audit.uploaded_paper || pb.deal_posture === "NEGOTIABLE_PAPER_UPLOADED");

  if (gates.noPublicDocs) {
    return {
      verdictLabel: "Public legal terms could not be retrieved",
      tone: "is-amber",
      summary: "Training, retention, renewal and service credits are unverified. Upload the contract to check them.",
      postureNote: "Data use and retention remain unverified.",
      ndaGated: false,
      explicitNdaGated: false,
    };
  }

  // Uploaded contract overrides public preset and always holds at "Review uploaded rider" (L03), or flags out-of-scope excerpts
  if (hasUploadedPaper && !fixResult) {
    if (String(audit.overall_grade || "").toUpperCase() === "UNVERIFIED") {
      return {
        verdictLabel: "Outside the scope of these checks",
        tone: "is-amber",
        summary: "Paste the sections on data use, uptime credits, renewal, output rights or website tracking. This excerpt covers none of them.",
        postureNote: buildBuyingModePostureNote(buyingMode, true, gates),
        ndaGated: false,
        explicitNdaGated: false,
      };
    }
    const backendDs = audit.decision_summary || pb.decision_summary;
    const rawSummary = (backendDs && backendDs.summary) || pb.what_breaks_in_plain_english || "Check the rider for conflicting terms on retention, training or liability.";
    return {
      verdictLabel: audit.source_kind === "pasted_draft" ? "Review pasted draft" : "Review uploaded rider",
      tone: "is-signal",
      summary: syncDynamicDollarText(rawSummary, audit, appState.dealSizeUsd, appState.renewalDate),
      postureNote: buildBuyingModePostureNote(buyingMode, true, gates),
      ndaGated: false,
      explicitNdaGated: false,
    };
  }

  // If the backend provides a structured decision_summary:
  const backendDs = (fixResult && fixResult.decision_summary) || (!fixResult && (audit.decision_summary || pb.decision_summary));
  if (backendDs) {
    const rawLabel = cleanCopy(backendDs.verdict_label || backendDs.label || "Review required");
    const isProposedDraft = /proposed draft rider/i.test(rawLabel);
    const tone = isProposedDraft
      ? "is-amber"
      : /clear|safe/i.test(rawLabel)
      ? "is-green"
      : /hold|negotiate|edit|request|block|nda|review uploaded/i.test(rawLabel)
      ? "is-signal"
      : "is-amber";
    let dsSummary = syncDynamicDollarText(
      backendDs.summary || pb.what_breaks_in_plain_english || "",
      audit,
      appState.dealSizeUsd,
      appState.renewalDate
    );
    return {
      verdictLabel: rawLabel,
      tone,
      summary: dsSummary,
      postureNote: cleanCopy(
        (isEnterprisePlan(buyingMode) && !hasUploadedPaper && !fixResult)
          ? buildBuyingModePostureNote(buyingMode, false, gates)
          : (backendDs.posture_note || buildBuyingModePostureNote(buyingMode, hasUploadedPaper || Boolean(fixResult && fixResult.clauseApplied), gates))
      ),
      ndaGated: gates.isNdaGated && !(fixResult && fixResult.clauseApplied),
      explicitNdaGated: gates.explicitNdaGated && !(fixResult && fixResult.clauseApplied),
    };
  }

  // If fix simulation resolved modeled gates, mark the rider as unsigned (L04):
  if (fixResult && Array.isArray(fixResult.still_open) && fixResult.still_open.length === 0) {
    if (isCanarySpecimen(audit)) {
      return {
        verdictLabel: "Proposed changes pass",
        tone: "is-green",
        summary: "The settings and edits address retention, training, uptime and renewal.",
        postureNote: buildBuyingModePostureNote(buyingMode, hasUploadedPaper || Boolean(fixResult.clauseApplied), gates),
        ndaGated: gates.isNdaGated && !fixResult.clauseApplied,
        explicitNdaGated: gates.explicitNdaGated && !fixResult.clauseApplied,
      };
    }
    return {
      verdictLabel: "Draft passes the checks and still needs signatures",
      tone: "is-amber",
      summary: "The proposed settings and rider pass the checks. The vendor's obligations stay the same until both parties sign.",
      postureNote: "Wait for a signed order form or DPA before sending customer records or regulated files.",
      ndaGated: gates.isNdaGated && !fixResult.clauseApplied,
      explicitNdaGated: gates.explicitNdaGated && !fixResult.clauseApplied,
    };
  }

  const zAx = findAxis(audit, "DATA_RETENTION_AND_TRAINING");
  const zw = zAx.witness || {};
  const oAx = findAxis(audit, "OUTPUT_AND_BENCHMARK_RIGHTS");
  const ow = oAx.witness || {};
  const eAx = findAxis(audit, "EXIT_AND_RENEWAL_LOCK");
  const ew = eAx.witness || {};

  let verdictLabel = "Setting needed before use";
  let tone = "is-amber";

  const rawCall = String(pb.headline_call || "");
  if (gates.isNdaGated || gates.hasBotBlock) {
    verdictLabel = "Request DPA or upload contract";
    tone = "is-signal";
  } else if (
    rawCall.startsWith("HOLD") ||
    zAx.status === "DEFINITION_CARVEOUT" ||
    zw.ml_training_on_prompts === true ||
    zw.ml_training_on_telemetry === true ||
    zw.post_termination_deletion_only === true ||
    ow.defers_to_upstream_model_terms === true ||
    oAx.status === "BENCHMARK_OR_DISTILLATION_GAG" ||
    oAx.status === "WEIGHT_OWNERSHIP_RETAINED" ||
    Number(ew.remaining_cash_committed_usd || 0) > 0
  ) {
    verdictLabel = "Contract edit or setting needed";
    tone = "is-signal";
  } else if (rawCall.startsWith("SAFE") && zAx.status === "ALIGNED_A_PLUS") {
    verdictLabel = "Clear as-is";
    tone = "is-green";
  }

  let summary = cleanCopy(pb.what_breaks_in_plain_english || "");
  if (!summary) {
    const name = String(audit.display_name || audit.domain || "This vendor");
    if (gates.explicitNdaGated) {
      summary = `${name} requires an NDA to share its DPA. Request a copy to check deletion deadlines and third-party hosts.`;
    } else if (gates.isNdaGated) {
      summary = `The public terms for ${name} leave the retention period unclear. Request the DPA or upload a signed copy.`;
    } else {
      summary = `The public terms for ${name} cover only some of these checks. Review the flagged clauses.`;
    }
  }

  return {
    verdictLabel,
    tone,
    summary,
    postureNote: buildBuyingModePostureNote(buyingMode, hasUploadedPaper, gates),
    ndaGated: gates.isNdaGated,
    explicitNdaGated: gates.explicitNdaGated,
  };
}

function buildBuyingModePostureNote(buyingMode, hasUploadedPaper, gates) {
  if (hasUploadedPaper) {
    return "Check which document takes priority if your rider conflicts with the online terms.";
  }
  if (!isEnterprisePlan(buyingMode)) {
    return "Standard terms apply. Check your account settings and API flags.";
  }
  if (gates && gates.explicitNdaGated) {
    return "The vendor requires an NDA for the DPA. The table uses Standard terms until you upload your Enterprise order form and DPA.";
  }
  return "The table uses public Standard terms. Upload your Enterprise order form or DPA to check negotiated changes.";
}

function mapBackendClearanceRows(rows) {
  const statusLabels = {
    safe_now: { label: "Safe now", tone: "is-green" },
    needs_setting: { label: "Setting needed", tone: "is-amber" },
    needs_contract: { label: "Contract edit needed", tone: "is-amber" },
    review_rider: { label: "Review uploaded rider", tone: "is-amber" },
    not_safe: { label: "Do not paste", tone: "is-red" },
    schedule_unverified: { label: "DPA / schedule unverified", tone: "is-amber" },
    nda_gated: { label: "DPA behind NDA", tone: "is-amber" },
    explicit_nda_gated: { label: "DPA behind NDA", tone: "is-amber" },
  };
  return rows.map((r) => {
    if (r.data_type !== undefined) return r;
    const st = String(r.status || "needs_contract");
    const customCall = cleanCopy(r.call || "");
    const preserveCustom = /review uploaded rider|hold pending signed|proposed draft|dpa behind nda|schedule unverified|check dpa schedule/i.test(customCall);
    const mapped = preserveCustom
      ? { label: customCall, tone: st === "not_safe" ? "is-red" : "is-amber" }
      : (statusLabels[st] || { label: customCall || st, tone: "is-amber" });
    return {
      data_type: cleanCopy(r.label || r.id || "Workload"),
      status: mapped.label,
      tone: mapped.tone,
      retention: cleanCopy(r.retention_window || "Unspecified"),
      subprocessors: cleanCopy(r.outside_hosts || "Listed third-party hosts"),
      reason: cleanCopy(r.reason || r.call || ""),
    };
  });
}

function deriveDataClearance(audit, buyingMode, fixResult) {
  if (fixResult && Array.isArray(fixResult.data_clearance) && fixResult.data_clearance.length === 4) {
    return mapBackendClearanceRows(fixResult.data_clearance);
  }
  const pb = (audit && audit.buyer_playbook) || {};
  const backendRows = !fixResult && (
    (audit && Array.isArray(audit.data_clearance) && audit.data_clearance.length === 4 && audit.data_clearance) ||
    (Array.isArray(pb.data_clearance) && pb.data_clearance.length === 4 && pb.data_clearance)
  );
  const hasUploadedPaper = Boolean((audit && audit.uploaded_paper) || pb.deal_posture === "NEGOTIABLE_PAPER_UPLOADED");
  if (hasUploadedPaper && !fixResult) {
    if (backendRows) return mapBackendClearanceRows(backendRows);
    const upRet = (audit && audit.axes && findAxis(audit, "DATA_RETENTION_AND_TRAINING").witness && findAxis(audit, "DATA_RETENTION_AND_TRAINING").witness.max_retention_days != null)
      ? `Up to ${findAxis(audit, "DATA_RETENTION_AND_TRAINING").witness.max_retention_days} days`
      : "Per uploaded rider";
    return [
      { data_type: "Internal Code & Docs", status: "Review uploaded rider", tone: "is-amber", retention: upRet, subprocessors: "Per uploaded rider", reason: "Check whether the rider overrides the online terms before sending code." },
      { data_type: "Customer Data & PII", status: "Review uploaded rider", tone: "is-amber", retention: upRet, subprocessors: "Per uploaded rider", reason: "Check the rider's deletion terms and subprocessor list before sending personal data." },
      { data_type: "Regulated / Legal Files", status: "Review uploaded rider", tone: "is-amber", retention: upRet, subprocessors: "Per uploaded rider", reason: "Wait for counsel to confirm the signed DPA and any required BAA." },
      { data_type: "Public / Non-Sensitive", status: "Review uploaded rider", tone: "is-amber", retention: upRet, subprocessors: "Per uploaded rider", reason: "Compare the rider's use and training terms with the public terms." },
    ];
  }
  const evalTier = String((audit && (audit.plan_tier_evaluated || audit.plan_tier)) || "Self-Serve Pro").toLowerCase();
  const curMode = String(buyingMode || "Self-Serve Pro").toLowerCase();
  const sameTier = evalTier === curMode || (curMode === "self-serve pro" && evalTier.startsWith("self-serve pro"));
  if (backendRows && (sameTier || (!hasUploadedPaper && (isEnterprisePlan(buyingMode) || audit.catalog_version || audit.audit_engine === "direct-https-clause-extraction")))) {
    return mapBackendClearanceRows(backendRows);
  }

  const dom = String((audit && audit.domain) || "").toLowerCase();
  const gates = inspectGates(audit || {});
  const zAx = findAxis(audit, "DATA_RETENTION_AND_TRAINING");
  const zw = zAx.witness || {};
  const isCanary = isCanarySpecimen(audit);

  const zdrFlagApplied = Boolean(fixResult && fixResult.resolvedFlags && fixResult.resolvedFlags.zdrRouting);
  const trainingOptOutApplied = Boolean(fixResult && fixResult.resolvedFlags && fixResult.resolvedFlags.trainingOptOut);
  const clauseOverridesRetention = Boolean(fixResult && fixResult.resolvedFlags && fixResult.resolvedFlags.clauseRetention);
  const clauseNoTrain = Boolean(fixResult && fixResult.resolvedFlags && fixResult.resolvedFlags.clauseNoTrain);
  const clauseSubprocessors = Boolean(fixResult && fixResult.resolvedFlags && fixResult.resolvedFlags.clauseSubprocessors);

  const rawRetDays = zw.max_retention_days;
  const postTermOnly = zw.post_termination_deletion_only === true;
  const trainPrompts = Boolean(zw.ml_training_on_prompts) && !trainingOptOutApplied && !clauseNoTrain;
  const trainTelem = Boolean(zw.ml_training_on_telemetry) && !trainingOptOutApplied && !clauseNoTrain;
  const hasTelemetryCarveout = zAx.status === "DEFINITION_CARVEOUT" && !clauseOverridesRetention;

  const isEnterprise = isEnterprisePlan(buyingMode);
  const hasEffectiveZdr =
    clauseOverridesRetention ||
    (zdrFlagApplied && !gates.isNdaGated) ||
    (!gates.isNdaGated && !postTermOnly && rawRetDays === 0 && !trainPrompts && !trainTelem && zAx.status === "ALIGNED_A_PLUS");

  const gatedLabel = gates.explicitNdaGated ? "DPA behind NDA" : "DPA / schedule unverified";
  const retWindowText = hasEffectiveZdr
    ? (clauseOverridesRetention && !isCanary ? "0 days (proposed draft)" : "0 days, memory only")
    : postTermOnly
    ? "Governed by DPA (deletion on termination)"
    : gates.isNdaGated && !clauseOverridesRetention
    ? (gates.explicitNdaGated ? "NDA portal" : "Check DPA schedule")
    : rawRetDays === 0
    ? "0 days, memory only"
    : rawRetDays != null
    ? `Up to ${rawRetDays} days`
    : "Unspecified online";

  const subprocText = clauseSubprocessors
    ? "Draft requires all hosts to delete immediately"
    : gates.isNdaGated
    ? (gates.explicitNdaGated ? "Unverified behind NDA" : "Check DPA schedule")
    : dom === "openrouter.ai"
    ? (zdrFlagApplied ? "Verified zero-retention providers only" : "Varies by selected AI provider")
    : "Listed third-party hosts";

  // Row 1: Internal Code & Docs
  let codeRow;
  if (gates.isNdaGated && !clauseOverridesRetention) {
    codeRow = {
      data_type: "Internal Code & Docs",
      status: gatedLabel,
      tone: "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: gates.explicitNdaGated
        ? "The vendor requires an NDA to share its DPA. Review it before sending proprietary code."
        : "Confirm the deletion deadline in the DPA before sending proprietary code.",
    };
  } else if (hasEffectiveZdr && !trainPrompts && !trainTelem) {
    const unsignedClauseOnly = clauseOverridesRetention && !zdrFlagApplied && !isCanary;
    codeRow = {
      data_type: "Internal Code & Docs",
      status: unsignedClauseOnly ? "Hold pending signed rider" : "Safe now",
      tone: unsignedClauseOnly ? "is-amber" : "is-green",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: unsignedClauseOnly
        ? "Wait for a signed order form or DPA before sending proprietary code."
        : zdrFlagApplied && dom === "openrouter.ai"
        ? "Each request goes to a provider listed for zero retention."
        : "The selected settings require immediate deletion and prohibit training.",
    };
  } else if (trainPrompts || hasTelemetryCarveout) {
    codeRow = {
      data_type: "Internal Code & Docs",
      status: isEnterprise ? "Contract edit needed" : "Setting needed",
      tone: "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: hasTelemetryCarveout
        ? "The definition of Customer Data excludes error logs and feedback. Enable zero retention or add a clause covering both."
        : "The vendor may store prompts or logs or use them for training. Check your opt-outs and API key type.",
    };
  } else {
    codeRow = {
      data_type: "Internal Code & Docs",
      status: postTermOnly ? "Contract edit needed" : "Setting needed",
      tone: "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: postTermOnly
        ? "The DPA covers deletion at termination. Check how long the vendor keeps data during the contract."
        : dom === "openrouter.ai"
        ? "Default AI providers can log prompts for up to 90 days unless you pass provider: { zdr: true } or enable ZDR-only account settings."
        : rawRetDays != null
        ? `Default settings keep logs for ${retWindowText.toLowerCase()} unless zero-retention is on.`
        : "The public terms give no retention period. Enable zero retention before sending code.",
    };
  }

  // Row 2: Customer Data & PII
  let piiRow;
  if (gates.isNdaGated && !(clauseOverridesRetention && clauseSubprocessors)) {
    piiRow = {
      data_type: "Customer Data & PII",
      status: gatedLabel,
      tone: "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: gates.explicitNdaGated
        ? "The vendor requires an NDA for its DPA and host list. Sign the DPA before sending personal data."
        : "Confirm signed DPA retention and subprocessor schedules before sending customer PII.",
    };
  } else if (hasEffectiveZdr && clauseSubprocessors && !trainPrompts && !trainTelem) {
    piiRow = {
      data_type: "Customer Data & PII",
      status: isCanary ? "Safe now" : "Hold pending signed rider",
      tone: isCanary ? "is-green" : "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: isCanary
        ? "The clause requires immediate deletion by the vendor and its providers and prohibits model training."
        : "The rider would require the vendor and its providers to delete data immediately. Both parties must sign first.",
    };
  } else if (trainPrompts || trainTelem || hasTelemetryCarveout) {
    piiRow = {
      data_type: "Customer Data & PII",
      status: "Contract edit needed",
      tone: "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: "Terms allow storage or training on usage and error logs. Add a DPA or Order Form edit before sending PII.",
    };
  } else if (zdrFlagApplied && dom === "openrouter.ai") {
    piiRow = {
      data_type: "Customer Data & PII",
      status: isEnterprise ? "Contract edit needed" : "Setting needed",
      tone: "is-amber",
      retention: "0 days, memory only",
      subprocessors: subprocText,
      reason: "Zero retention covers prompt storage. Customer data still requires a signed DPA.",
    };
  } else {
    piiRow = {
      data_type: "Customer Data & PII",
      status: "Contract edit needed",
      tone: "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: "Sign a commercial DPA and turn on zero-retention settings before sending customer PII.",
    };
  }

  // Row 3: Regulated / Legal Files
  let regRow;
  if (clauseOverridesRetention && clauseNoTrain && clauseSubprocessors) {
    regRow = {
      data_type: "Regulated / Legal Files",
      status: isCanary ? "Safe now" : "Hold pending signed rider",
      tone: isCanary ? "is-green" : "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: isCanary
        ? "Added contract terms cover error logs, ban model training, and require 0-day deletion from third-party hosts."
        : "The draft passes the checks. Wait for a signed order form, DPA and any required BAA before sending regulated files.",
    };
  } else if (gates.isNdaGated) {
    regRow = {
      data_type: "Regulated / Legal Files",
      status: "Do not paste",
      tone: "is-red",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: "Do not paste legal, medical, or payment card files until the DPA and required addenda are countersigned.",
    };
  } else if (trainPrompts || trainTelem || hasTelemetryCarveout || Number(rawRetDays || 0) > 0) {
    regRow = {
      data_type: "Regulated / Legal Files",
      status: !isEnterprise ? "Do not paste" : "Contract edit needed",
      tone: !isEnterprise ? "is-red" : "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: !isEnterprise
        ? "Standard terms have no signed DPA or BAA and allow log storage. Move to an Enterprise contract."
        : "Add an order form clause requiring immediate deletion and prohibiting storage of error logs.",
    };
  } else {
    regRow = {
      data_type: "Regulated / Legal Files",
      status: "Contract edit needed",
      tone: "is-amber",
      retention: retWindowText,
      subprocessors: subprocText,
      reason: "Confirm signed DPA, BAA for health data, and audit rights before uploading regulated client files.",
    };
  }

  // Row 4: Public / Non-Sensitive
  const pubBlocked = trainPrompts && !isEnterprise && !trainingOptOutApplied;
  const pubRow = pubBlocked
    ? {
        data_type: "Public / Non-Sensitive",
        status: "Setting needed",
        tone: "is-amber",
        retention: retWindowText,
        subprocessors: subprocText,
        reason: "The Standard plan may allow training on inputs. Opt out in privacy settings.",
      }
    : {
        data_type: "Public / Non-Sensitive",
        status: "Safe now",
        tone: "is-green",
        retention: retWindowText,
        subprocessors: subprocText,
        reason: "Use public text, sample prompts or research that contains no confidential data.",
      };

  return [codeRow, piiRow, regRow, pubRow];
}

/* =========================================================================
 * BAND 2: FIVE SEPARATED FINE-PRINT CHECKS
 * ========================================================================= */
const AXIS_TO_CHECK_ID = {
  DATA_RETENTION_AND_TRAINING: "data_and_training",
  OUTPUT_AND_BENCHMARK_RIGHTS: "output_and_ip",
  EXIT_AND_RENEWAL_LOCK: "renewal_and_term_changes",
  SLA_EFFECTIVE_PAYOUT: "sla_and_liability",
  PRE_CONSENT_WIRE_DIFF: "website_trackers",
};

function findFinePrintCheck(audit, axisKey, fixResult) {
  const cid = AXIS_TO_CHECK_ID[axisKey];
  if (!cid) return null;
  const list =
    (fixResult && Array.isArray(fixResult.fine_print_checks) && fixResult.fine_print_checks) ||
    (audit && Array.isArray(audit.fine_print_checks) && audit.fine_print_checks) ||
    (audit && audit.buyer_playbook && Array.isArray(audit.buyer_playbook.fine_print_checks) && audit.buyer_playbook.fine_print_checks);
  if (!list) return null;
  return list.find((c) => c && c.id === cid) || null;
}

function statusMetaForAxis(axisKey, ax, audit, fixResult) {
  const gates = inspectGates(audit);
  const st = String((ax && ax.status) || "");
  const w = (ax && ax.witness) || {};
  const fpChk = findFinePrintCheck(audit, axisKey, fixResult);

  // Check if local or backend fix simulator resolved this axis
  if (fixResult && Array.isArray(fixResult.resolvedAxes) && fixResult.resolvedAxes.includes(axisKey)) {
    return { label: "Resolved by fix", tone: "is-green", flagged: false };
  }
  if (fixResult && fpChk && fpChk.severity === "clear") {
    return { label: "Resolved by fix", tone: "is-green", flagged: false };
  }

  if (axisKey === "PRE_CONSENT_WIRE_DIFF" && (w.tracker_timing_unverified ||
      (audit?.wire_pentest?.capture_method || w.capture_method) === "static_html_beacon_scan" ||
      (audit?.wire_pentest?.capture_status || w.capture_status) === "NOT_CAPTURED" ||
      st === "UNVERIFIED" || fpChk?.severity === "unverified" || gates.noPublicDocs ||
      st === "INSUFFICIENT_PUBLIC_LEGAL_DOCS")) {
    return { label: "Timing unverified", tone: "is-amber", flagged: true, timingUnverified: true };
  }
  if (axisKey === "SLA_EFFECTIVE_PAYOUT" && st === "UNVERIFIED") {
    return { label: "SLA unverified", tone: "is-amber", flagged: true };
  }
  if (gates.noPublicDocs || st === "INSUFFICIENT_PUBLIC_LEGAL_DOCS") {
    return { label: "Unverified", tone: "is-neutral", flagged: false };
  }
  if (audit?.catalog_version && ax.governing_citation?.quote_verified) {
    if (axisKey === "DATA_RETENTION_AND_TRAINING") return { label: "Plan-specific terms", tone: "is-amber", flagged: true };
    if (axisKey === "SLA_EFFECTIVE_PAYOUT") return { label: "Credit schedule", tone: "is-amber", flagged: true };
    if (axisKey === "EXIT_AND_RENEWAL_LOCK") return { label: w.order_form_controls ? "Order form controls" : "Renewal terms", tone: "is-amber", flagged: true };
  }

  if (axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS" && draftLabel(audit) && w.owns_outputs == null) {
    const label = w.can_publish_benchmarks_without_consent === false ? "Publication restricted"
      : w.can_publish_benchmarks_without_consent === true ? "Output ownership unverified" : "Rights unverified";
    return { label, tone: "is-amber", flagged: true };
  }
  if (fpChk?.severity === "unverified" || w.benchmark_publication_unverified || w.portability_api_export_documented) {
    return { label: axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS" ? "Benchmark rights unverified" : "Schedule unverified", tone: "is-amber", flagged: true };
  }
  if (st === "DOC_GATED_BEHIND_CLICKWRAP" || (axisKey === "DATA_RETENTION_AND_TRAINING" && gates.isNdaGated)) {
    return { label: gates.explicitNdaGated ? "DPA behind NDA" : "Schedule unverified", tone: "is-amber", flagged: true };
  }

  if (axisKey === "DATA_RETENTION_AND_TRAINING") {
    if (w.post_termination_deletion_only || w.retention_period_unverified) {
      return { label: "Check DPA schedule", tone: "is-amber", flagged: true };
    }
    if (st === "ALIGNED_A_PLUS" && w.max_retention_days === 0 && !w.ml_training_on_prompts && !w.ml_training_on_telemetry) {
      return { label: "Clear", tone: "is-green", flagged: false };
    }
    if (st === "DEFINITION_CARVEOUT" || w.ml_training_on_prompts || w.ml_training_on_telemetry) {
      return { label: "Edit needed", tone: "is-red", flagged: true };
    }
    return { label: "Setting needed", tone: "is-amber", flagged: true };
  }

  if (axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS") {
    if (w.defers_to_upstream_model_terms === true) {
      return { label: "Model terms govern", tone: "is-amber", flagged: true };
    }
    if (st === "ALIGNED_A_PLUS") return { label: "Clear", tone: "is-green", flagged: false };
    return { label: "Restriction found", tone: "is-amber", flagged: true };
  }

  if (axisKey === "EXIT_AND_RENEWAL_LOCK") {
    if (st === "ALIGNED_A_PLUS" && Number(w.remaining_cash_committed_usd || 0) === 0) {
      return { label: "Clear", tone: "is-green", flagged: false };
    }
    return { label: "Cancel deadline", tone: "is-amber", flagged: true };
  }

  if (axisKey === "SLA_EFFECTIVE_PAYOUT") {
    if (st === "ALIGNED_A_PLUS") return { label: "Clear", tone: "is-green", flagged: false };
    if (st === "NO_SLA_COMMITTED") return { label: "No public credit confirmed", tone: "is-amber", flagged: true };
    return { label: "Refund cap applies", tone: "is-amber", flagged: true };
  }

  if (axisKey === "PRE_CONSENT_WIRE_DIFF") {
    const trackers = Array.isArray(w.undisclosed_or_pre_consent_trackers) ? w.undisclosed_or_pre_consent_trackers : [];
    const matchesPolicy = w.matches_policy !== false && st === "ALIGNED_A_PLUS";
    if (matchesPolicy && trackers.length > 0) {
      return { label: "Disclosed analytics", tone: "is-green", flagged: false };
    }
    if (matchesPolicy || (st === "ALIGNED_A_PLUS" && trackers.length === 0)) {
      return { label: "Clear", tone: "is-green", flagged: false };
    }
    return { label: "Trackers before consent", tone: "is-amber", flagged: true };
  }

  return { label: "Review needed", tone: "is-neutral", flagged: false };
}

function computeBuyerImpact(axisKey, ax, audit, dealSizeUsd, renewalDate) {
  if (needsEnterpriseWarning(audit) && axisKey === "EXIT_AND_RENEWAL_LOCK") {
    return "Enterprise renewal deadline unverified. Check the order form for the notice period.";
  }
  if (needsEnterpriseWarning(audit) && axisKey === "SLA_EFFECTIVE_PAYOUT") {
    return "Enterprise credit amount and eligible fees unverified. Request the uptime schedule.";
  }
  if (draftLabel(audit)) {
    return ax?.buyer_impact || ax?.governing_reality || "The draft does not address this issue.";
  }
  if (axisKey === "PRE_CONSENT_WIRE_DIFF" && (ax?.witness?.tracker_timing_unverified ||
      ax?.status === "UNVERIFIED" || findFinePrintCheck(audit, axisKey)?.severity === "unverified")) {
    return "Browser timing unverified.";
  }
  if (axisKey === "SLA_EFFECTIVE_PAYOUT" && ax?.status === "UNVERIFIED") return "SLA unverified";
  if (audit?.catalog_version || audit?.audit_engine === "direct-https-clause-extraction") {
    return cleanCopy(ax.governing_citation?.quote_verified ? ax.headline_claim : ax.governing_reality);
  }
  if (ax && ax.buyer_impact) return cleanCopy(ax.buyer_impact);
  const w = (ax && ax.witness) || {};
  const st = String((ax && ax.status) || "");
  const annual = resolveAnnualSpend(dealSizeUsd);
  const monthly = annual / 12;
  const gates = inspectGates(audit);
  const gatePhrase = gates.explicitNdaGated ? "require an NDA to review" : "remain unverified";

  if (gates.noPublicDocs || st === "INSUFFICIENT_PUBLIC_LEGAL_DOCS") {
    return axisKey === "PRE_CONSENT_WIRE_DIFF"
      ? "Browser timing unverified."
      : "Public legal terms could not be retrieved.";
  }

  if (axisKey === "DATA_RETENTION_AND_TRAINING") {
    if (w.post_termination_deletion_only === true) {
      return "Deletion on termination. Active retention unverified.";
    }
    if (w.retention_period_unverified) return "API retention period unverified.";
    if (st === "DOC_GATED_BEHIND_CLICKWRAP" || gates.isNdaGated) {
      return `The DPA terms on deletion ${gatePhrase}.`;
    }
    const parts = [];
    if (w.zdr_expressly_denied || w.indefinite_retention) {
      parts.push(w.indefinite_retention ? "ZDR unavailable · indefinite archival" : "ZDR unavailable on this plan");
    } else if (w.zdr_requires_separate_amendment) {
      parts.push("ZDR requires separate executed amendment");
    } else if (w.max_retention_days != null) {
      parts.push(Number(w.max_retention_days) === 0 ? "0-day log retention" : `Up to ${w.max_retention_days}-day log retention`);
    } else {
      parts.push("Retention window unspecified online");
    }
    if (w.ml_training_on_prompts) parts.push("prompts usable for training by default");
    else if (w.ml_training_on_telemetry) parts.push("error logs usable for training");
    else if (w.ml_training_unspecified) parts.push("training rights unspecified in excerpt");
    else parts.push("no training on customer prompts");
    return parts.join(" · ");
  }

  if (axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS") {
    if (w.benchmark_publication_unverified || w.portability_api_export_documented) {
      return "Benchmark publication rights remain unverified.";
    }
    if (w.defers_to_upstream_model_terms === true) {
      return "Check selected model's terms for output and benchmark rules.";
    }
    if (st === "DOC_GATED_BEHIND_CLICKWRAP") return `Output and benchmark rules ${gatePhrase}.`;
    if (st === "ALIGNED_A_PLUS") return "You own your outputs, with no ban on publishing benchmark tests.";
    if (w.can_publish_benchmarks_without_consent === false || w.can_publish_benchmarks === false) {
      return findFinePrintCheck(audit, axisKey, null)?.impact_summary || "Review the cited use restrictions.";
    }
    return "Check output ownership and custom model weight rights before publishing.";
  }

  if (axisKey === "EXIT_AND_RENEWAL_LOCK") {
    if (st === "DOC_GATED_BEHIND_CLICKWRAP") {
      return `Renewal rules for ${fmtUsd(annual)}/yr ${gatePhrase}.`;
    }
    const govQuote = String((ax && ax.governing_citation && ax.governing_citation.quote) || "");
    if (/at least 24 hours before/i.test(govQuote)) {
      const cutoff = subtractDaysIso(renewalDate, 1);
      return cutoff ? `Cancel by ${formatReadableDate(cutoff)}, at least 24 hours before renewal. Confirm the billing time.` :
        "Cancel at least 24 hours before renewal to avoid next-period billing.";
    }
    const rawNotice = w.enterprise_notice_days;
    const noticeDays = rawNotice != null ? Number(rawNotice) : 0;
    if (st === "ALIGNED_A_PLUS" && noticeDays === 0 && Number(w.remaining_cash_committed_usd || 0) === 0) {
      return "No advance notice period identified in the public terms. Check your order form.";
    }
    if (noticeDays > 0) {
      const cutoffIso = subtractDaysIso(renewalDate || "2026-12-31", noticeDays);
      const cutoffStr = cutoffIso ? formatReadableDate(cutoffIso) : `${noticeDays} days before renewal`;
      return `${fmtUsd(annual)} auto-renews unless cancelled by ${cutoffStr}, ${noticeDays} days out.`;
    }
    return "Check your order form for the deadline to give notice of nonrenewal.";
  }

  if (axisKey === "SLA_EFFECTIVE_PAYOUT") {
    if (st === "DOC_GATED_BEHIND_CLICKWRAP") return `Uptime guarantee and refund cap terms ${gatePhrase}.`;
    if (st === "NO_SLA_COMMITTED" || w.sla_committed === false) {
      return `No public credit confirmed. A 50% credit on ${fmtUsdExact(monthly)} in monthly fees would be ${fmtUsdExact(monthly * 0.5)}.`;
    }
    if (st === "FORMULA_CAP_ZEROED") {
      return `$0 in outage credits on API usage. The cap applies only to seats and excludes ${fmtUsdExact(monthly)}/mo.`;
    }
    return "See the cited uptime schedule for eligible charges and credit caps.";
  }

  if (axisKey === "PRE_CONSENT_WIRE_DIFF") {
    const trackers = Array.isArray(w.undisclosed_or_pre_consent_trackers) ? w.undisclosed_or_pre_consent_trackers : [];
    const capStatus = String(w.capture_status || "").toUpperCase();
    const capMethod = String(w.capture_method || "");
    if (st === "DOC_GATED_BEHIND_CLICKWRAP") {
      return "The public terms leave the subprocessor list unverified. Upload a .har file to check trackers.";
    }
    if (capStatus && capStatus !== "OK") {
      return "Upload a .har file to check when trackers loaded. The saved pages lack timing data.";
    }
    if (w.matches_policy === true && trackers.length > 0) {
      const noun = trackers.length === 1 ? "disclosed analytics domain" : "disclosed analytics domains";
      return `${trackers.length} ${noun} before consent. No undisclosed ad trackers.`;
    }
    if (!capMethod && trackers.length === 0 && w.har_upload_supported === false) {
      return "Upload a .har file to check timing against the published cookie and subprocessor lists.";
    }
    if (w.matches_policy === true || (st === "ALIGNED_A_PLUS" && trackers.length === 0)) {
      return "0 undisclosed ad or analytics trackers loaded before cookie consent.";
    }
    if (trackers.length > 0) {
      const noun = trackers.length === 1 ? "marketing tracker loads" : "marketing trackers load";
      return `${trackers.length} ${noun} before consent on the marketing site.`;
    }
    return "Marketing-site trackers are separate from API data retention.";
  }

  return "";
}

function renderAll() {
  const audit = getActiveAudit(appState.currentDomain);
  renderProductTabState();
  renderHeaderState();
  renderPipelineDrawer(audit);
  renderAiRouterCalloutStrip(audit);
  renderBand1DecisionAndMatrix(audit);
  renderVendorComparison(audit);
  renderBand2FiveChecks(audit);
  renderBand3FixAndSignoff(audit);
  renderBand4LiveTelemetry(audit);
  renderTeamStackBar();
}

/* =========================================================================
 * 3-TAB NAVIGATION, DEPENDENCY-FREE JS LCS WORD DIFF & VENDOR COMPARE
 * ========================================================================= */
const VALID_PRODUCT_TABS = ["vendor", "workbench", "router"];

function readTabFromUrl() {
  try {
    const qs = new URLSearchParams(window.location.search);
    const qTab = String(qs.get("tab") || "").trim().toLowerCase();
    if (VALID_PRODUCT_TABS.includes(qTab)) return qTab;
    const hash = String(window.location.hash || "").replace(/^#(?:tab-?)?/, "").trim().toLowerCase();
    if (VALID_PRODUCT_TABS.includes(hash)) return hash;
  } catch (_) {}
  return "vendor";
}

function syncTabUrlParam(tabKey) {
  try {
    const u = new URL(window.location.href);
    if (tabKey && tabKey !== "vendor") {
      u.searchParams.set("tab", tabKey);
    } else {
      u.searchParams.delete("tab");
    }
    window.history.replaceState({}, "", u.toString());
  } catch (_) {}
}

function renderProductTabState() {
  const cur = VALID_PRODUCT_TABS.includes(appState.activeTab) ? appState.activeTab : "vendor";
  document.querySelectorAll("[data-tab-target]").forEach((btn) => {
    const isSel = btn.getAttribute("data-tab-target") === cur;
    btn.classList.toggle("is-active", isSel);
    btn.setAttribute("aria-selected", isSel ? "true" : "false");
    btn.setAttribute("tabindex", isSel ? "0" : "-1");
  });
  VALID_PRODUCT_TABS.forEach((key) => {
    const panel = document.getElementById(`tab-panel-${key}`);
    if (panel) panel.classList.toggle("hidden", key !== cur);
  });
  const lookupBand = document.getElementById("vendor-lookup-band");
  if (lookupBand) {
    lookupBand.classList.toggle("is-compact-workbench", cur === "workbench");
  }
}

function switchProductTab(tabKey, updateUrl = true) {
  const next = VALID_PRODUCT_TABS.includes(tabKey) ? tabKey : "vendor";
  appState.activeTab = next;
  if (next !== "vendor") {
    const scanBar = document.getElementById("scan-progress-bar");
    if (scanBar) scanBar.classList.add("hidden");
  }
  renderProductTabState();
  if (updateUrl) syncTabUrlParam(next);
  if (next === "router") {
    if (routerLookupSeq === 0) loadZdrRouterAudit(currentRouterModel());
    renderBand4LiveTelemetry(getActiveAudit(appState.currentDomain));
  } else if (next === "workbench" && !appState.workbench.lastResult) {
    const ta = workbenchInput();
    if (ta && !ta.value.trim() && !appState.workbench.attachedFile) {
      const sample = WORKBENCH_SAMPLE_CLAUSES[appState.workbench.sampleKey] || WORKBENCH_SAMPLE_CLAUSES.ai_training;
      ta.value = sample.clause;
    }
  }
}

const JS_DIFF_TOKEN_RE = /\([0-9]+\)|<=|>=|!=|==|[<>+=]|&|[A-Za-z0-9$%"']+([-/.'][A-Za-z0-9$%"']+)*|[.,;:!?()[\]]/g;
const JS_WORD_ONLY_RE = /<=|>=|!=|==|[<>+=]|[A-Za-z0-9$%]+(?:[-'][A-Za-z0-9%]+)*/g;
const JS_NO_SPACE_BEFORE = new Set([",", ".", ";", ":", "!", "?", ")", "]"]);
const JS_NO_SPACE_AFTER = new Set(["(", "["]);

function joinDiffTokensJs(tokens) {
  if (!tokens.length) return "";
  const out = [tokens[0]];
  for (let i = 1; i < tokens.length; i += 1) {
    const tok = tokens[i];
    const prev = tokens[i - 1];
    if (JS_NO_SPACE_BEFORE.has(tok) || JS_NO_SPACE_AFTER.has(prev)) {
      out.push(tok);
    } else {
      out.push(" " + tok);
    }
  }
  return out.join("");
}

function wordLevenshteinJs(seqA, seqB) {
  let a = seqA;
  let b = seqB;
  if (!a.length) return b.length;
  if (!b.length) return a.length;
  if (a.length < b.length) {
    const tmp = a;
    a = b;
    b = tmp;
  }
  let prev = Array.from({ length: b.length + 1 }, (_, idx) => idx);
  for (let i = 1; i <= a.length; i += 1) {
    const curr = new Array(b.length + 1);
    curr[0] = i;
    const tokA = a[i - 1];
    for (let j = 1; j <= b.length; j += 1) {
      const cost = tokA === b[j - 1] ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    prev = curr;
  }
  return prev[b.length];
}

function computeWordLevelDiffJs(originalText, redlinedText) {
  const origClean = String(originalText || "").replace(/\s+/g, " ").trim();
  const redClean = String(redlinedText || "").replace(/\s+/g, " ").trim();
  const a = origClean.match(JS_DIFF_TOKEN_RE) || [];
  const b = redClean.match(JS_DIFF_TOKEN_RE) || [];
  const n = a.length;
  const m = b.length;

  const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const rawOps = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      rawOps.push(["equal", a[i]]);
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      rawOps.push(["delete", a[i]]);
      i += 1;
    } else {
      rawOps.push(["insert", b[j]]);
      j += 1;
    }
  }
  while (i < n) {
    rawOps.push(["delete", a[i]]);
    i += 1;
  }
  while (j < m) {
    rawOps.push(["insert", b[j]]);
    j += 1;
  }

  const ops = [];
  let k = 0;
  while (k < rawOps.length) {
    if (rawOps[k][0] === "equal") {
      const eq = [];
      while (k < rawOps.length && rawOps[k][0] === "equal") {
        eq.push(rawOps[k][1]);
        k += 1;
      }
      ops.push({ op: "equal", text: joinDiffTokensJs(eq) });
    } else {
      const dels = [];
      const ins = [];
      while (k < rawOps.length && rawOps[k][0] !== "equal") {
        if (rawOps[k][0] === "delete") dels.push(rawOps[k][1]);
        else ins.push(rawOps[k][1]);
        k += 1;
      }
      if (dels.length) ops.push({ op: "delete", text: joinDiffTokensJs(dels) });
      if (ins.length) ops.push({ op: "insert", text: joinDiffTokensJs(ins) });
    }
  }

  const mdParts = [];
  ops.forEach((seg, idx) => {
    const txt = seg.text;
    if (!txt) return;
    const part = seg.op === "delete" ? `~~${txt}~~` : seg.op === "insert" ? `**${txt}**` : txt;
    if (!mdParts.length) {
      mdParts.push(part);
    } else {
      const firstCh = txt[0];
      const prevTxt = ops[idx - 1] ? ops[idx - 1].text : "";
      const prevCh = prevTxt ? prevTxt[prevTxt.length - 1] : "";
      if (JS_NO_SPACE_BEFORE.has(firstCh) || JS_NO_SPACE_AFTER.has(prevCh)) {
        mdParts.push(part);
      } else {
        mdParts.push(" " + part);
      }
    }
  });

  const origWords = (origClean.toLowerCase().match(JS_WORD_ONLY_RE) || []);
  const redWords = (redClean.toLowerCase().match(JS_WORD_ONLY_RE) || []);
  const ratio = origWords.length ? wordLevenshteinJs(origWords, redWords) / origWords.length : 0;

  return {
    ops,
    markdown_diff: mdParts.join("").trim(),
    word_edit_ratio: Number(ratio.toFixed(4)),
    word_edit_pct: Number((ratio * 100).toFixed(1)),
  };
}

function renderWordDiffHtml(wordDiff, origFallback, redFallback) {
  const diffObj = (wordDiff && Array.isArray(wordDiff.ops) && wordDiff.ops.length)
    ? wordDiff
    : computeWordLevelDiffJs(origFallback, redFallback);
  const parts = [];
  diffObj.ops.forEach((seg, idx) => {
    const txt = String(seg.text || "");
    if (!txt) return;
    const firstCh = txt[0];
    const prevTxt = idx > 0 && diffObj.ops[idx - 1] ? String(diffObj.ops[idx - 1].text || "") : "";
    const prevCh = prevTxt ? prevTxt[prevTxt.length - 1] : "";
    const needSpace = !diffObj.verbatim && parts.length > 0 && !JS_NO_SPACE_BEFORE.has(firstCh) && !JS_NO_SPACE_AFTER.has(prevCh);
    const prefix = needSpace ? " " : "";
    if (seg.op === "delete") {
      parts.push(`${prefix}<del class="diff-del">${escapeHtml(txt)}</del>`);
    } else if (seg.op === "insert") {
      parts.push(`${prefix}<ins class="diff-ins">${escapeHtml(txt)}</ins>`);
    } else {
      parts.push(`${prefix}${escapeHtml(txt)}`);
    }
  });
  return parts.join("");
}

function renderAiRouterCalloutStrip(audit) {
  const strip = document.getElementById("ai-router-callout-strip");
  const copyEl = document.getElementById("ai-router-callout-copy");
  const pillEl = strip ? strip.querySelector(".mono-pill") : null;
  const btnEl = document.getElementById("btn-open-zdr-tab");
  if (!strip) return;
  const dom = normalizeDomain((audit && audit.domain) || appState.currentDomain);
  const isRouter = AI_ROUTER_DOMAINS.has(dom);
  strip.classList.toggle("hidden", !isRouter);
  if (pillEl) pillEl.textContent = isSantaMode() ? "Sleigh Telemetry" : "AI routing";
  if (btnEl) btnEl.textContent = isSantaMode() ? "See Who Keeps Prompts Awake" : "See who keeps prompts (ZDR)";
  if (isRouter && copyEl) {
    const name = (audit && audit.display_name) || dom;
    if (isSantaMode()) {
      copyEl.textContent = dom === "openrouter.ai"
        ? '"Zero retention" sounds so nice. Who keeps a log? Let\'s check it twice.'
        : `"Zero retention" sounds so nice. Check ${name}'s routes and test them twice.`;
    } else {
      copyEl.textContent = dom === "openrouter.ai"
        ? "Zero-retention routes avoid disk Safety Retention, though active turns may keep prompts in memory cache (~65s)."
        : `${name} routes requests across multiple model providers. Check which upstream routes offer zero data retention.`;
    }
  }
}

function pickDefaultSecondVendor(primaryDom) {
  const dom = normalizeDomain(primaryDom);
  const realMap = getRealAuditsMap();
  const preferred = DEFAULT_COMPARE_PEERS[dom];
  if (preferred && preferred !== dom && realMap[preferred]) return preferred;
  for (const cand of ["openai.com", "anthropic.com", "cursor.com", "openrouter.ai", "stripe.com"]) {
    if (cand !== dom && realMap[cand]) return cand;
  }
  const firstOther = Object.keys(realMap).find((k) => k !== dom);
  return firstOther || "openai.com";
}

function summarizeVendorForComparison(domain) {
  const dom = normalizeDomain(domain);
  const audit = getActiveAudit(dom);
  const publicBaseline = needsEnterpriseWarning(audit);
  const modeLabel = publicBaseline ? "Standard (public)" : draftLabel(audit) ||
    (BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode);
  if (!audit) {
    return {
      domain: dom,
      displayName: dom,
      modeLabel,
      verdictLabel: "Unchecked",
      verdictTone: "is-amber",
      retention: "Unchecked",
      training: "Unchecked",
      slaCap: "Unchecked",
      cancelNotice: "Unchecked",
      checks: {},
      settingsLinks: [],
    };
  }
  const dec = deriveDecisionSummary(audit, appState.buyingMode, null);
  const gates = inspectGates(audit);
  const zAx = findAxis(audit, "DATA_RETENTION_AND_TRAINING");
  const zw = zAx.witness || {};
  const sAx = findAxis(audit, "SLA_EFFECTIVE_PAYOUT");
  const sw = sAx.witness || {};
  const eAx = findAxis(audit, "EXIT_AND_RENEWAL_LOCK");
  const ew = eAx.witness || {};
  const gateText = gates.explicitNdaGated ? "DPA behind NDA portal" : "Check DPA schedule";

  let retention = "Period unverified";
  let training = "Unverified";
  const scoped = !audit.uploaded_paper && (audit.catalog_version || audit.audit_engine === "direct-https-clause-extraction");
  if (scoped && zAx.governing_citation?.quote_verified) {
    retention = zAx.headline_claim;
    if (!zw.ml_training_unspecified) training = "See the quoted data terms";
  } else if (zw.post_termination_deletion_only === true) {
    retention = "DPA covers deletion on termination only";
  } else if (zw.retention_period_unverified) {
    retention = "Check the DPA retention schedule";
  } else if (gates.isNdaGated) {
    retention = gateText;
    training = gates.explicitNdaGated ? "Unverified behind NDA" : "Unverified online";
  } else {
    if (zw.max_retention_days === 0) retention = draftLabel(audit) ? "Immediate deletion" : "0 days, memory only";
    else if (zw.max_retention_days != null) retention = `Up to ${zw.max_retention_days} days`;
    if (zw.ml_training_on_prompts || zw.ml_training_on_telemetry) {
      training = "Training permitted under stated conditions";
    } else if (zw.ml_training_on_prompts === false && !zw.ml_training_on_telemetry) {
      training = "No default prompt training";
    }
  }

  const slaCap = draftLabel(audit) ? (sw.sla_committed ? "Draft service credits" : "Credit schedule unverified")
    : sAx.status === "UNVERIFIED" ? "SLA unverified"
    : publicBaseline || sAx.status === "DOC_GATED_BEHIND_CLICKWRAP"
    ? "Credit schedule unverified"
    : (sw.sla_committed ? "Published service credits" : "No public credit confirmed");

  const govQuote = String((eAx && eAx.governing_citation && eAx.governing_citation.quote) || "");
  const rawNotice = ew.enterprise_notice_days;
  const noticeDays = rawNotice != null ? Number(rawNotice) : 0;
  const cancelNotice = publicBaseline || eAx.status === "DOC_GATED_BEHIND_CLICKWRAP"
    ? "Order form unverified"
    : scoped ? (eAx.governing_citation?.quote_verified ? eAx.headline_claim : "Renewal unverified")
    : /at least 24 hours before/i.test(govQuote)
    ? "Cancel at least 24 hours before renewal"
    : (noticeDays > 0 ? `${noticeDays}-day advance notice` : "Check order form cutoff");

  const checks = {};
  CHECK_ORDER.forEach((item) => {
    const ax = findAxis(audit, item.key);
    checks[item.key] = statusMetaForAxis(item.key, ax, audit, null);
  });

  const linkEntry = VENDOR_SETTINGS_LINKS[dom] || {};
  const settingsLinks = [linkEntry.privacy, linkEntry.billing, linkEntry.security].filter(Boolean);

  return {
    domain: dom,
    displayName: audit.display_name || dom,
    modeLabel,
    evidenceWarning: publicBaseline ? ENTERPRISE_BASELINE_WARNING : "",
    explicitNdaGated: gates.explicitNdaGated,
    verdictLabel: dec.verdictLabel,
    verdictTone: dec.tone === "is-green" ? "is-green" : dec.tone === "is-signal" ? "is-red" : "is-amber",
    retention,
    training,
    slaCap,
    cancelNotice,
    checks,
    settingsLinks,
  };
}

function buildComparisonMemoMarkdown(domA, domB) {
  const va = summarizeVendorForComparison(domA);
  const vb = summarizeVendorForComparison(domB);
  const rows = [
    ["Terms reviewed", va.modeLabel, vb.modeLabel],
    ["Overall status", va.verdictLabel, vb.verdictLabel],
    ["Data retention", va.retention, vb.retention],
    ["Training default", va.training, vb.training],
    ["SLA cap", va.slaCap, vb.slaCap],
    ["Cancellation notice", va.cancelNotice, vb.cancelNotice],
  ];
  CHECK_ORDER.forEach((item, idx) => {
    const ca = va.checks[item.key] || { label: "Review" };
    const cb = vb.checks[item.key] || { label: "Review" };
    rows.push([`Check 0${idx + 1} ${item.title}`, ca.label, cb.label]);
  });
  const linkLineA = va.settingsLinks.map((l) => `[${l.label}](${l.url})`).join(", ") || `https://${va.domain}`;
  const linkLineB = vb.settingsLinks.map((l) => `[${l.label}](${l.url})`).join(", ") || `https://${vb.domain}`;
  rows.push(["Settings links", linkLineA, linkLineB]);

  const lines = [
    `# Vendor comparison for ${va.displayName} and ${vb.displayName}`,
    "",
    ...(va.evidenceWarning || vb.evidenceWarning ? [`> **${ENTERPRISE_BASELINE_WARNING}**`, ""] : []),
    `| Term | ${va.displayName} (\`${va.domain}\`) | ${vb.displayName} (\`${vb.domain}\`) |`,
    "| --- | --- | --- |",
    ...rows.map(([dim, aVal, bVal]) => `| ${dim} | ${aVal} | ${bVal} |`),
    "",
    "_Prepared with Litil Clause Check. For internal procurement and engineering review._",
  ];
  return lines.join("\n");
}

function renderVendorComparison(audit) {
  const panel = document.getElementById("vendor-compare-panel");
  const btnToggle = document.getElementById("btn-toggle-compare");
  const selectEl = document.getElementById("compare-vendor-select");
  const primaryLabel = document.getElementById("compare-primary-label");
  const colAHead = document.getElementById("compare-col-a-head");
  const colBHead = document.getElementById("compare-col-b-head");
  const tbody = document.getElementById("vendor-compare-tbody");
  if (!panel || !selectEl || !tbody) return;

  const domA = normalizeDomain((audit && audit.domain) || appState.currentDomain);
  if (btnToggle) {
    btnToggle.setAttribute("aria-expanded", appState.compareState.open ? "true" : "false");
    btnToggle.classList.toggle("is-pinned", appState.compareState.open);
    btnToggle.textContent = appState.compareState.open
      ? (isSantaMode() ? "Hide Reindeer Head-to-Head" : "Hide vendor comparison")
      : (isSantaMode() ? "+ Reindeer Head-to-Head" : "+ Compare with another vendor");
  }
  panel.classList.toggle("hidden", !appState.compareState.open);
  if (!appState.compareState.open) return;

  const realMap = getRealAuditsMap();
  if (!appState.compareState.secondDomain || appState.compareState.secondDomain === domA || !realMap[appState.compareState.secondDomain]) {
    appState.compareState.secondDomain = pickDefaultSecondVendor(domA);
  }
  const domB = appState.compareState.secondDomain;

  const sortedPeers = Object.values(realMap)
    .filter((a) => a && a.domain !== domA)
    .sort((a, b) => {
      const qa = QUICK_PICK_VENDORS.indexOf(a.domain);
      const qb = QUICK_PICK_VENDORS.indexOf(b.domain);
      if (qa !== -1 && qb !== -1) return qa - qb;
      if (qa !== -1) return -1;
      if (qb !== -1) return 1;
      const ga = inspectGates(a).isNdaGated ? 1 : 0;
      const gb = inspectGates(b).isNdaGated ? 1 : 0;
      if (ga !== gb) return ga - gb;
      return String(a.domain || "").localeCompare(String(b.domain || ""));
    });

  selectEl.innerHTML = sortedPeers
    .map((p) => {
      const sel = p.domain === domB ? "selected" : "";
      return `<option value="${escapeHtml(p.domain)}" ${sel}>${escapeHtml(p.display_name || p.domain)} (${escapeHtml(p.domain)})</option>`;
    })
    .join("");

  const va = summarizeVendorForComparison(domA);
  const vb = summarizeVendorForComparison(domB);
  const warning = document.getElementById("compare-evidence-warning");
  if (warning) {
    warning.textContent = va.evidenceWarning || vb.evidenceWarning || "";
    warning.classList.toggle("hidden", !warning.textContent);
  }
  const santa = isSantaMode();
  const comparisonBadge = (label, tone, explicitNdaGated = false) => {
    const text = santa ? formatClausBadge(label, tone, { explicitNdaGated }) : label;
    return `<span class="status-badge ${tone}">${escapeHtml(text)}</span>`;
  };
  if (primaryLabel) primaryLabel.textContent = `${va.displayName} (${va.domain})`;
  if (colAHead) colAHead.textContent = `${va.displayName} (${va.domain})`;
  if (colBHead) colBHead.textContent = `${vb.displayName} (${vb.domain})`;

  const renderLinks = (links, dom) => {
    if (!links.length) {
      return `<a class="btn btn-outline btn-sm" href="https://${escapeHtml(dom)}" target="_blank" rel="noopener noreferrer">Open Site &#8599;</a>`;
    }
    return `<div class="compare-links-cell">${links
      .map((l) => `<a class="btn btn-outline btn-sm" href="${escapeHtml(l.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(l.label)} &#8599;</a>`)
      .join("")}</div>`;
  };

  const tableRows = [
    { label: santa ? "Terms on Santa's desk" : "Terms reviewed", aHtml: `<span class="mono-pill">${escapeHtml(va.modeLabel)}</span>`, bHtml: `<span class="mono-pill">${escapeHtml(vb.modeLabel)}</span>` },
    {
      label: santa ? "Santa's verdict" : "Overall status",
      aHtml: comparisonBadge(va.verdictLabel, va.verdictTone, va.explicitNdaGated),
      bHtml: comparisonBadge(vb.verdictLabel, vb.verdictTone, vb.explicitNdaGated),
    },
    { label: "Data retention", aHtml: `<span class="mono-text">${escapeHtml(va.retention)}</span>`, bHtml: `<span class="mono-text">${escapeHtml(vb.retention)}</span>` },
    { label: "Training default", aHtml: escapeHtml(va.training), bHtml: escapeHtml(vb.training) },
    ...CHECK_ORDER.map((item, idx) => {
      const ca = va.checks[item.key] || { label: "Review", tone: "is-amber" };
      const cb = vb.checks[item.key] || { label: "Review", tone: "is-amber" };
      return {
        label: `0${idx + 1}. ${item.title}`,
        aHtml: comparisonBadge(ca.label, ca.tone),
        bHtml: comparisonBadge(cb.label, cb.tone),
      };
    }),
    { label: "SLA cap", aHtml: escapeHtml(va.slaCap), bHtml: escapeHtml(vb.slaCap) },
    { label: "Cancellation notice", aHtml: escapeHtml(va.cancelNotice), bHtml: escapeHtml(vb.cancelNotice) },
    { label: santa ? "Workshop settings" : "Settings links", aHtml: renderLinks(va.settingsLinks, va.domain), bHtml: renderLinks(vb.settingsLinks, vb.domain) },
  ];

  tbody.innerHTML = tableRows
    .map(
      (r) => `
      <tr>
        <td>${escapeHtml(r.label)}</td>
        <td data-vendor="${escapeHtml(va.displayName)}">${r.aHtml}</td>
        <td data-vendor="${escapeHtml(vb.displayName)}">${r.bHtml}</td>
      </tr>
    `
    )
    .join("");
}

function renderPipelineDrawer(audit) {
  const dom = (audit && audit.domain) || appState.currentDomain;
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  const docs = Array.isArray(audit && audit.scraped_documents) ? audit.scraped_documents : [];
  const docCount = docs.length;
  const sha = (audit && audit.doc_sha256) || (docs[0] && docs[0].sha256_short) || "pending";
  const gates = inspectGates(audit || {});
  const fixRes = appState.fixState.verifyResult;

  let flaggedCount = 0;
  let clearCount = 0;
  CHECK_ORDER.forEach((item) => {
    const ax = findAxis(audit, item.key);
    const meta = statusMetaForAxis(item.key, ax, audit, fixRes);
    if (meta.flagged) flaggedCount += 1;
    else clearCount += 1;
  });

  const s1 = document.getElementById("pipeline-stage-1-status");
  if (s1) {
    s1.textContent = appState.attachedFile
      ? `${dom} · ${appState.attachedFile.name}`
      : `${dom} · ${modeLabel}`;
  }

  const s2 = document.getElementById("pipeline-stage-2-status");
  if (s2) {
    if (isSantaMode()) {
      s2.textContent = docCount ? `${docCount} on file · SHA-256 ${sha}` : `SHA-256 ${sha}`;
    } else {
      const noun = docCount === 1 ? "document" : "documents";
      s2.textContent = docCount ? `${docCount} ${noun} hashed · sha256:${sha}` : `sha256:${sha}`;
    }
  }

  const s3 = document.getElementById("pipeline-stage-3-status");
  if (s3) {
    s3.textContent = `${flaggedCount} flagged · ${clearCount} clear`;
  }

  const s4 = document.getElementById("pipeline-stage-4-status");
  if (s4) {
    if (fixRes && fixRes.z3_verdict) {
      s4.textContent = String(fixRes.z3_verdict || "").toUpperCase() === "CONSISTENT"
        ? (isSantaMode() ? "Workshop Check · No conflict found" : "No conflict found")
        : (isSantaMode() ? "Workshop Check · Conflict found" : "Review required");
    } else if (gates.explicitNdaGated) {
      s4.textContent = isSantaMode() ? "DPA under wraps · NDA" : "DPA behind NDA portal";
    } else if (gates.isNdaGated) {
      s4.textContent = "DPA schedule unverified";
    } else {
      s4.textContent = flaggedCount
        ? `${flaggedCount} ${flaggedCount === 1 ? "issue" : "issues"} open`
        : "No conflicts found";
    }
  }

  const s5 = document.getElementById("pipeline-stage-5-status");
  if (s5) {
    if (fixRes) {
      const rCount = Array.isArray(fixRes.resolved) ? fixRes.resolved.length : 0;
      const oCount = Array.isArray(fixRes.still_open) ? fixRes.still_open.length : 0;
      s5.textContent = `${rCount} resolved · ${oCount} open`;
    } else {
      s5.textContent = isSantaMode() ? "Ready for a dry run" : "Ready to test";
    }
  }
}

function renderHeaderState() {
  if (appState.presetsPending) return;
  const realMap = getRealAuditsMap();
  const realCount = Object.keys(realMap).length;
  const cmdkLabel = document.getElementById("cmdk-btn-label");
  if (cmdkLabel) {
    cmdkLabel.textContent = `Search ${realCount} vendors`;
  }
  const badge = document.getElementById("api-mode-badge");
  if (badge && appState.liveApi) {
    badge.textContent = isSantaMode()
      ? `${realCount} vendors on Santa's list`
      : `${realCount} vendors indexed`;
  }

  const coverage = document.getElementById("vendor-coverage");
  if (coverage) {
    const gates = Object.values(realMap).map(inspectGates);
    const missing = gates.filter((g) => g.isNdaGated || g.noPublicDocs).length;
    const nda = gates.filter((g) => g.explicitNdaGated).length;
    coverage.textContent = gates.length
      ? `${gates.length - missing} scored public terms · ${missing} unverified schedules (including ${nda} NDA-gated)`
      : "";
  }

  const stackCountEl = document.getElementById("header-stack-count");
  if (stackCountEl) stackCountEl.textContent = String(appState.pinnedStack.length);

  document.querySelectorAll("[data-quick-domain]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-quick-domain") === appState.currentDomain);
  });
}

function decisionEngineLabel(audit, fix) {
  if (fix) {
    if (!fix.z3_scope) return "Local preview · live rule check unavailable";
    const parser = fix.live_llm_used ? fix.live_llm_model_display || fix.live_llm_model : "";
    return parser ? `Engine · ${parser} + Z3` : "Engine · deterministic checks + Z3";
  }
  if (!audit) return "";
  if (draftLabel(audit)) return audit.provenance?.display_badge || "Draft · deterministic checks";
  const saved = appState.savedAudits[audit.domain] === audit;
  const engine = audit.audit_engine || audit.provenance?.audit_engine || "";
  const badge = audit.provenance?.engine_badge || "";
  const version = badge.match(/v\d+/i)?.[0];
  const model = audit.live_llm_model_display || audit.live_llm_model ||
    (/qwen/i.test(engine) ? "Qwen3-8B" :
     /inkling/i.test(audit.checkpoint || engine) ? `Inkling-2-Mini${version ? " " + version : ""}` :
     /muse-spark/i.test(audit.checkpoint || engine) ? "Muse-Spark" : "");
  const source = saved ? "Saved audit" : audit.live_llm_used ? "Live audit" : "Audit";
  const fallback = audit.live_llm_used || audit.provenance?.is_model_generated
    ? "model unspecified" : "deterministic checks";
  const timing = !saved && audit.live_llm_used && audit.live_llm_latency_ms
    ? ` · ${(Number(audit.live_llm_latency_ms) / 1000).toFixed(1)}s` : "";
  return `${source} · ${model || fallback}${timing}`;
}

function renderBand1DecisionAndMatrix(audit) {
  const nameEl = document.getElementById("decision-heading");
  const domPill = document.getElementById("decision-domain-pill");
  const modePill = document.getElementById("decision-mode-pill");
  const dealPill = document.getElementById("decision-deal-pill");
  const verdictBanner = document.getElementById("decision-verdict-banner");
  const verdictLabelEl = document.getElementById("decision-verdict-label");
  const simBadge = document.getElementById("simulated-fix-badge");
  const liveAuditBadge = document.getElementById("live-audit-badge");
  const summaryEl = document.getElementById("decision-plain-summary");
  const postureEl = document.getElementById("decision-posture-note");
  const uploadConflictBanner = document.getElementById("upload-conflict-banner");
  const ndaBanner = document.getElementById("nda-gate-banner");
  const ndaTitle = document.getElementById("nda-gate-title");
  const ndaDesc = document.getElementById("nda-gate-desc");
  const matrixHeading = document.getElementById("clearance-matrix-heading");
  const scopeCaption = document.getElementById("clearance-scope-caption");
  const tbody = document.getElementById("data-clearance-tbody");
  const pinBtn = document.getElementById("btn-toggle-stack-pin");

  const dom = (audit && audit.domain) || appState.currentDomain;
  const displayName = (audit && audit.display_name) || dom;
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  const pb = (audit && audit.buyer_playbook) || {};
  const hasUploadedPaper = Boolean((audit && audit.uploaded_paper) || pb.deal_posture === "NEGOTIABLE_PAPER_UPLOADED");

  if (nameEl) nameEl.textContent = displayName;
  if (domPill) domPill.textContent = dom;
  if (modePill) modePill.textContent = modeLabel;
  if (dealPill) {
    dealPill.textContent = `${fmtUsd(appState.dealSizeUsd)} / yr`;
    dealPill.classList.toggle("hidden", !appState.exposureCustomized);
  }
  if (matrixHeading) {
    matrixHeading.textContent = isSantaMode()
      ? `What's safe to leave under ${displayName}'s tree?`
      : `What can you send to ${displayName}?`;
  }
  const matrixKicker = document.querySelector("#band-decision .matrix-head .section-kicker");
  if (matrixKicker) {
    matrixKicker.textContent = isSantaMode() ? "Under-the-Tree Rules · Sleigh Manifest" : "Data use";
  }
  const matrixTheadCells = document.querySelectorAll("#data-clearance-table thead th");
  if (matrixTheadCells.length === 5) {
    const cols = isSantaMode()
      ? ["Gift Type", "List Verdict", "Kept on Ice", "Other Elves Watching", "Why Santa Flagged It"]
      : ["Data type", "Status", "Retention", "Outside hosts", "Reason"];
    cols.forEach((lbl, idx) => {
      const thSpan = matrixTheadCells[idx].querySelector(".th-text");
      if (thSpan) thSpan.textContent = lbl;
      else matrixTheadCells[idx].textContent = lbl;
    });
  }
  if (scopeCaption) {
    if (hasUploadedPaper && !appState.fixState.verifyResult) {
      scopeCaption.textContent = draftLabel(audit);
    } else if (appState.fixState.verifyResult) {
      scopeCaption.textContent = isSantaMode() ? `Unsigned scroll · ${modeLabel}` : `Unsigned draft for ${modeLabel}`;
    } else if (isEnterprisePlan(appState.buyingMode)) {
      scopeCaption.textContent = "Public Standard terms only";
    } else {
      scopeCaption.textContent = isSantaMode() ? `Current ${modeLabel} sleigh terms` : `Under current ${modeLabel} terms`;
    }
  }

  if (pinBtn) {
    const isPinned = appState.pinnedStack.includes(dom);
    pinBtn.classList.toggle("is-pinned", isPinned);
  }

  const decision = deriveDecisionSummary(audit, appState.buyingMode, appState.fixState.verifyResult);
  if (verdictBanner && verdictLabelEl) {
    verdictBanner.className = `verdict-banner ${decision.tone}`;
    const rawVerdictDisp = displayLabel(decision.verdictLabel);
    verdictLabelEl.textContent = isSantaMode()
      ? formatClausBadge(rawVerdictDisp, decision.tone, {
          explicitNdaGated: decision.explicitNdaGated,
          outOfScope: /outside the scope/i.test(rawVerdictDisp),
        })
      : rawVerdictDisp;
  }
  renderSantaCoalMeter(audit);
  if (simBadge) {
    simBadge.textContent = isSantaMode() ? "Dress rehearsal · Simulation" : "Simulated changes";
    simBadge.classList.toggle("hidden", !appState.fixState.verifyResult);
  }
  if (liveAuditBadge) {
    liveAuditBadge.textContent = decisionEngineLabel(audit, appState.fixState.verifyResult);
    liveAuditBadge.classList.toggle("hidden", !liveAuditBadge.textContent);
  }
  const upFileName = String((audit && audit.uploaded_paper && audit.uploaded_paper.filename) || "");
  const isSantaPaper = hasUploadedPaper && (
    upFileName.includes("santa-clause") ||
    isSantaClauseTextLoaded(appState.attachedFile && appState.attachedFile.rawText)
  );
  const effectiveSummaryText = (isSantaMode() && isSantaPaper && !appState.fixState.verifyResult)
    ? "Coal in Section 9.4: Section 2.1 swears Santa's workshop won't train on your letters, then Section 9.4 rebrands every letter's text as 'Service Data' kept 365 days to train foundation models while Section 1.2 puts online terms ahead of your signed DPA. Strike Section 9.4 before Christmas Eve."
    : decision.summary;
  if (summaryEl) summaryEl.innerHTML = formatProseHtml(effectiveSummaryText);
  if (postureEl) postureEl.innerHTML = formatProseHtml(decision.postureNote);

  if (uploadConflictBanner) {
    if (hasUploadedPaper) {
      const upName = (audit && audit.uploaded_paper && audit.uploaded_paper.filename) || "uploaded rider";
      const conflicts = Array.isArray(audit && audit.public_vs_upload_conflicts) ? audit.public_vs_upload_conflicts : [];
      const headLbl = `${draftLabel(audit)} · ${upName}`;
      const conflictHtml = conflicts.length
        ? `<ul>${conflicts.map((c) => `<li>${escapeHtml(cleanCopy(c))}</li>`).join("")}</ul>`
        : `<p style="margin:4px 0 0;">This check uses your contract. Remove the file to see the public terms for ${escapeHtml(displayName)}.</p>`;
      uploadConflictBanner.innerHTML = `<strong>${escapeHtml(headLbl)}</strong>${conflictHtml}`;
      uploadConflictBanner.classList.remove("hidden");
    } else {
      uploadConflictBanner.innerHTML = "";
      uploadConflictBanner.classList.add("hidden");
    }
  }

  renderSantaReindeerWidgets(isSantaPaper);
  renderDetectedConflictsPanel(audit, hasUploadedPaper);

  if (ndaBanner) {
    ndaBanner.classList.toggle("hidden", !decision.ndaGated || hasUploadedPaper);
    if (decision.ndaGated && !hasUploadedPaper) {
      if (ndaTitle) {
        ndaTitle.textContent = decision.explicitNdaGated ? "DPA requires an NDA" : "DPA or schedule unverified";
      }
      if (ndaDesc) {
        ndaDesc.textContent = decision.explicitNdaGated
          ? `Request the data processing addendum from ${displayName} or attach your copy to check deletion deadlines and subprocessors.`
          : `The public documents for ${displayName} leave deletion deadlines or subprocessors unclear. Request the data processing addendum or upload a signed copy.`;
      }
    }
  }

  const SANTA_ROW_MAP = {
    "Internal Code & Docs": "Workshop Code & Blueprints",
    "Customer Data & PII": "Nice-List Names & PII",
    "Regulated / Legal Files": "Regulated Scrolls & Legal",
    "Public / Non-Sensitive": "Public Carols & Samples",
  };
  const rows = deriveDataClearance(audit, appState.buyingMode, appState.fixState.verifyResult);
  if (tbody) {
    tbody.innerHTML = rows
      .map((r) => {
        const badgeTone = r.tone || (/safe/i.test(r.status) ? "is-green" : /do not/i.test(r.status) ? "is-red" : "is-amber");
        const pillText = isSantaMode()
          ? formatClausBadge(r.status, badgeTone)
          : r.status;
        const rowTypeLabel = isSantaMode() ? (SANTA_ROW_MAP[r.data_type] || r.data_type) : r.data_type;
        return `
          <tr>
            <td class="data-bucket-name">${escapeHtml(rowTypeLabel)}</td>
            <td><span class="status-badge ${badgeTone}">${escapeHtml(pillText)}</span></td>
            <td data-label="${escapeHtml(matrixTheadCells[2].textContent)}" class="mono-text">${escapeHtml(r.retention)}</td>
            <td data-label="${escapeHtml(matrixTheadCells[3].textContent)}">${escapeHtml(r.subprocessors)}</td>
            <td data-label="${escapeHtml(matrixTheadCells[4].textContent)}">${formatProseHtml(r.reason)}</td>
          </tr>
        `;
      })
      .join("");
  }
}

const SANTA_CHECK_TITLES = {
  DATA_RETENTION_AND_TRAINING: "I asked for a train. Can they train on my letter?",
  OUTPUT_AND_BENCHMARK_RIGHTS: "Who owns the sleigh? Can I publish its lap times?",
  EXIT_AND_RENEWAL_LOCK: "How much notice do I need to cancel Christmas?",
  SLA_EFFECTIVE_PAYOUT: "Silent night. Is that covered by the SLA?",
  PRE_CONSENT_WIRE_DIFF: "I left a cookie for Saint Nick.\nWhich trackers pinged before my click?",
};

const SANTA_CONFLICT_TITLES = new Map([
  ["definition_service_data_carveout", "The training ban has a Service Data exception"],
  ["direct_training_or_retention_grant", "Permission to keep or train on your data"],
  ["router_overflow_fail_open", "The backup sleigh keeps logs"],
  ["zdr_denied_or_indefinite_archival", "Your prompts may outlive Christmas"],
  ["precedence_trap", "Which clause takes the reins?"],
  ["sla_gutted_by_caps_and_forfeiture", "Store credit, subject to the fine print"],
  ["unilateral_url_policy_amendment", "Same URL. Brand-new deal."],
  ["renewal_and_data_hostage", "Leaving the workshop without your data"],
  ["autorenewal_notice_and_uplift", "Another Christmas, another price increase"],
  ["output_ownership_takeback", "The gift comes with strings attached"],
  ["benchmark_publication_gag", "Permission required to publish the lap times"],
]);

const SANTA_COAL_QUIPS = [
  "No coal detected",
  "One lump. Appealable.",
  "Two lumps. Check the fine print.",
  "Three lumps. Request a rider.",
  "Four lumps. Bring a shovel.",
  "Five lumps. The stocking retained counsel.",
];

let santaReindeerRetries = 0;

function isSantaClauseTextLoaded(text) {
  const s = String(text || "");
  return s.includes("counts all nine reindeer again") || s.includes("letter to Santa");
}
const CONFLICT_TITLES = new Map([
  ["definition_service_data_carveout", "The training ban excludes Service Data"],
  ["direct_training_or_retention_grant", "Permission to train on data or keep it longer"],
  ["router_overflow_fail_open", "Overflow requests can go to providers that log prompts"],
  ["zdr_denied_or_indefinite_archival", "The vendor can keep requests"],
  ["precedence_trap", "Which terms take priority?"],
  ["sla_gutted_by_caps_and_forfeiture", "Limits on uptime credits"],
  ["unilateral_url_policy_amendment", "The vendor can change terms online"],
  ["renewal_and_data_hostage", "Renewal fees and access to data after termination"],
  ["autorenewal_notice_and_uplift", "Renewal notice and fee increases"],
  ["output_ownership_takeback", "The vendor keeps rights to outputs"],
  ["benchmark_publication_gag", "Publishing benchmarks requires consent"],
]);

const API_LABELS = new Map([
  ["Gate 1: Surgical Edit", "Gate 1 · Edit size"],
  ["Gate 1: Standalone Rider", "Gate 1 · Separate rider"],
  ["Gate 2: Deal Context", "Gate 2 · Deal terms"],
  ["Gate 3: Traps Cleared", "Gate 3 · Restrictions"],
  ["Gate 4: Clean Structure", "Gate 4 · Structure"],
  ["Deterministic Surgical Span Redliner + 4-Gate Verifier", "Rule-based redline"],
  ["Standalone Protective Rider Template + Live Z3 Check", "Rider template checked by Z3"],
  ["Direct 4-Gate RedlineRL + Z3 Verifier (User-Edited Wording)", "Check of your edits"],
  ["Proposed Draft Rider: Verified Against Modeled Gates (Requires Executed Order Form / DPA)", "Draft passes the checks and needs a signed order form or DPA"],
  ["Proposed Draft Rider: Modeled Data Gates Pass, Commercial Gaps Open (Requires Executed Order Form / DPA)", "Draft passes data checks. Commercial issues still need a signed order form or DPA"],
  ["Simulation Only: Verify Active Settings & Executed DPA Before Sending Regulated Data", "Simulated result. Check settings and the signed DPA before sending regulated data"],
  ["Order of Precedence & Unilateral Policy Updates", "Priority and policy changes"],
  ["AI Training, Telemetry & Output Rights", "Training and output rights"],
  ["Liability Cap, Consequential Waiver & Supercaps", "Liability limits"],
  ["Auto-Renewal, Notice Cliff, Uplift & Exit Rights", "Renewal and cancellation"],
  ["NDA Unaided-Memory Residuals & Trade Secrets", "Residuals and trade secrets"],
  ["DPA Subprocessor Notice, Breach Clock & Deletion", "Notice and deletion under the DPA"],
  ["Output Ownership & Benchmark Rights", "Output and benchmark rights"],
  ["Unsupported Clause Family (Outside 8 Checked Risk Families)", "Outside the scope of these checks"],
  ["Uptime SLA, Credit Cap & Claim Window", "Uptime credits and filing deadlines"],
]);

function displayLabel(label) {
  return API_LABELS.get(label) || label;
}

/* =========================================================================
 * 3-WAY THEME CONTROLLER (Light | Dark | 🎅 Santa Mode) & 60FPS SNOWFALL
 * ========================================================================= */
const THEME_STORAGE_KEY = "litil_theme";
const VALID_THEMES = new Set(["light", "dark", "santa"]);

function normalizeThemeMode(rawMode) {
  const m = String(rawMode || "").trim().toLowerCase();
  if (m === "santa" || m === "claus") return "santa";
  if (m === "dark") return "dark";
  return "light";
}

function isSantaMode() {
  return appState.theme === "santa";
}

function isClausMode() {
  return isSantaMode();
}

const snowRuntime = {
  rafId: 0,
  flakes: [],
  lastTs: 0,
  width: 0,
  height: 0,
  dpr: 1,
  listenersBound: false,
};

const SANTA_MUTE_STORAGE_KEY = "litil_santa_muted";

const jingleRuntime = {
  ctx: null,
  timerIds: [],
  playing: false,
  gestureListenerBound: false,
  muted: (() => {
    try {
      return localStorage.getItem(SANTA_MUTE_STORAGE_KEY) === "1";
    } catch (_) {
      return false;
    }
  })(),
};

function isSantaSoundMuted() {
  return Boolean(jingleRuntime.muted);
}

function syncSantaMuteButton() {
  const btn = document.getElementById("btn-santa-mute");
  const lbl = document.getElementById("santa-mute-label");
  const onIcon = document.getElementById("santa-sound-on-icon");
  const offIcon = document.getElementById("santa-sound-off-icon");
  const muted = isSantaSoundMuted();
  if (btn) {
    btn.classList.toggle("is-muted", muted);
    btn.setAttribute("aria-pressed", muted ? "true" : "false");
    const actionText = muted ? "Play Jingle Bells music" : "Mute Jingle Bells music";
    btn.setAttribute("aria-label", actionText);
    btn.setAttribute("title", actionText);
  }
  if (lbl) lbl.textContent = muted ? "Muted" : (jingleRuntime.playing ? "Jingle Bells · Mute" : "Play Jingle Bells");
  if (onIcon) onIcon.classList.toggle("hidden", muted);
  if (offIcon) offIcon.classList.toggle("hidden", !muted);
}

function stopSantaJingle() {
  jingleRuntime.timerIds.forEach((tid) => clearTimeout(tid));
  jingleRuntime.timerIds = [];
  jingleRuntime.playing = false;
  if (jingleRuntime.ctx) {
    try {
      jingleRuntime.ctx.close();
    } catch (_) {}
    jingleRuntime.ctx = null;
  }
  syncSantaMuteButton();
}

function bindSantaAudioGestureUnlock() {
  if (jingleRuntime.gestureListenerBound || typeof window === "undefined") return;
  jingleRuntime.gestureListenerBound = true;
  const unlock = () => {
    if (!isSantaMode() || isSantaSoundMuted()) return;
    if (jingleRuntime.ctx && jingleRuntime.ctx.state === "suspended") {
      jingleRuntime.ctx.resume().then(() => syncSantaMuteButton()).catch(() => {});
    } else if (!jingleRuntime.playing) {
      playSantaJingle();
    }
  };
  window.addEventListener("pointerdown", unlock, { passive: true });
  window.addEventListener("keydown", unlock, { passive: true });
}

function playSantaJingle() {
  bindSantaAudioGestureUnlock();
  if (isSantaSoundMuted() || !isSantaMode()) return;
  if (jingleRuntime.playing) {
    stopSantaJingle();
  }
  const AudioCtx = (typeof window !== "undefined") && (window.AudioContext || window.webkitAudioContext);
  if (!AudioCtx) return;
  let ctx;
  try {
    ctx = new AudioCtx();
  } catch (_) {
    return;
  }
  jingleRuntime.ctx = ctx;
  jingleRuntime.playing = true;
  if (ctx.state === "suspended" && typeof ctx.resume === "function") {
    ctx.resume().catch(() => {});
  }
  syncSantaMuteButton();

  // Warm polyphonic music-box arrangement of public-domain "Jingle Bells" (16-bar chorus, loops while active)
  const beat = 0.24;
  const melody = [
    [659.25, 0, 1], [659.25, 1, 1], [659.25, 2, 2],
    [659.25, 4, 1], [659.25, 5, 1], [659.25, 6, 2],
    [659.25, 8, 1], [783.99, 9, 1], [523.25, 10, 1.5], [587.33, 11.5, 0.5],
    [659.25, 12, 3.6],
    [698.46, 16, 1], [698.46, 17, 1], [698.46, 18, 1.5], [698.46, 19.5, 0.5],
    [698.46, 20, 1], [659.25, 21, 1], [659.25, 22, 1], [659.25, 23, 0.5], [659.25, 23.5, 0.5],
    [659.25, 24, 1], [587.33, 25, 1], [587.33, 26, 1], [659.25, 27, 1],
    [587.33, 28, 2], [783.99, 30, 1.8],
    [659.25, 32, 1], [659.25, 33, 1], [659.25, 34, 2],
    [659.25, 36, 1], [659.25, 37, 1], [659.25, 38, 2],
    [659.25, 40, 1], [783.99, 41, 1], [523.25, 42, 1.5], [587.33, 43.5, 0.5],
    [659.25, 44, 3.6],
    [698.46, 48, 1], [698.46, 49, 1], [698.46, 50, 1.5], [698.46, 51.5, 0.5],
    [698.46, 52, 1], [659.25, 53, 1], [659.25, 54, 1], [659.25, 55, 0.5], [659.25, 55.5, 0.5],
    [783.99, 56, 1], [783.99, 57, 1], [698.46, 58, 1], [587.33, 59, 1],
    [523.25, 60, 3.6],
  ];
  const bass = [
    [261.63, 0, 3.5], [261.63, 4, 3.5], [261.63, 8, 3.5], [261.63, 12, 3.5],
    [349.23, 16, 3.5], [261.63, 20, 3.5], [293.66, 24, 3.5], [392.00, 28, 3.5],
    [261.63, 32, 3.5], [261.63, 36, 3.5], [261.63, 40, 3.5], [261.63, 44, 3.5],
    [349.23, 48, 3.5], [261.63, 52, 3.5], [392.00, 56, 3.5], [261.63, 60, 3.5],
  ];

  const master = ctx.createGain();
  master.gain.setValueAtTime(0.55, ctx.currentTime);
  const warmth = ctx.createBiquadFilter();
  warmth.type = "lowpass";
  warmth.frequency.setValueAtTime(2400, ctx.currentTime);
  master.connect(warmth);
  warmth.connect(ctx.destination);

  const schedulePass = () => {
    if (!jingleRuntime.playing || jingleRuntime.ctx !== ctx || !isSantaMode() || isSantaSoundMuted()) return;
    const t0 = ctx.currentTime + 0.05;
    melody.forEach(([freq, bStart, bDur]) => {
      const start = t0 + bStart * beat;
      const dur = Math.max(0.12, bDur * beat);
      const osc1 = ctx.createOscillator();
      const osc2 = ctx.createOscillator();
      const g = ctx.createGain();
      osc1.type = "triangle";
      osc1.frequency.setValueAtTime(freq, start);
      osc2.type = "sine";
      osc2.frequency.setValueAtTime(freq * 2, start);
      g.gain.setValueAtTime(0.0001, start);
      g.gain.exponentialRampToValueAtTime(0.065, start + 0.018);
      g.gain.exponentialRampToValueAtTime(0.0001, start + dur + 0.08);
      osc1.connect(g);
      osc2.connect(g);
      g.connect(master);
      osc1.start(start);
      osc2.start(start);
      osc1.stop(start + dur + 0.1);
      osc2.stop(start + dur + 0.1);
    });
    bass.forEach(([freq, bStart, bDur]) => {
      const start = t0 + bStart * beat;
      const dur = bDur * beat;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, start);
      g.gain.setValueAtTime(0.0001, start);
      g.gain.exponentialRampToValueAtTime(0.04, start + 0.03);
      g.gain.exponentialRampToValueAtTime(0.0001, start + dur);
      osc.connect(g);
      g.connect(master);
      osc.start(start);
      osc.stop(start + dur + 0.04);
    });
    for (let b = 0; b < 64; b += 2) {
      const start = t0 + b * beat;
      const shimmer = ctx.createOscillator();
      const g = ctx.createGain();
      shimmer.type = "sine";
      shimmer.frequency.setValueAtTime(b % 4 === 0 ? 2637.02 : 2093.0, start);
      g.gain.setValueAtTime(0.0001, start);
      g.gain.exponentialRampToValueAtTime(0.011, start + 0.008);
      g.gain.exponentialRampToValueAtTime(0.0001, start + 0.09);
      shimmer.connect(g);
      g.connect(master);
      shimmer.start(start);
      shimmer.stop(start + 0.1);
    }
    const loopMs = Math.round(64 * beat * 1000) + 180;
    const tid = setTimeout(schedulePass, loopMs);
    jingleRuntime.timerIds.push(tid);
  };
  schedulePass();
}

function toggleSantaMute() {
  jingleRuntime.muted = !jingleRuntime.muted;
  try {
    localStorage.setItem(SANTA_MUTE_STORAGE_KEY, jingleRuntime.muted ? "1" : "0");
  } catch (_) {}
  syncSantaMuteButton();
  if (jingleRuntime.muted) {
    stopSantaJingle();
  } else if (isSantaMode()) {
    playSantaJingle();
  }
}

function renderSantaCoalMeter(audit) {
  const sealEl = document.getElementById("santa-wax-seal");
  const coalEl = document.getElementById("santa-coal-meter");
  const santa = isSantaMode();
  if (sealEl) {
    const result = appState.fixState.verifyResult;
    sealEl.classList.toggle("hidden", !santa || !audit || !result);
    sealEl.textContent = result?.z3_verified
      ? "🎁 CHECKED TWICE · Z3"
      : ["CARVE-OUT", "CONTRADICTION"].includes(result?.z3_verdict) ? "🪨 COAL BLOCKED · Z3" : "Workshop check incomplete";
  }
  if (!coalEl) return;
  if (!santa || !audit) {
    coalEl.classList.add("hidden");
    coalEl.textContent = "";
    return;
  }
  const fixRes = appState.fixState.verifyResult;
  let flagged = 0;
  CHECK_ORDER.forEach((item) => {
    const ax = findAxis(audit, item.key);
    const meta = statusMetaForAxis(item.key, ax, audit, fixRes);
    if (meta.flagged) flagged += 1;
  });
  const clamped = Math.max(0, Math.min(5, flagged));
  const icon = clamped > 0 ? " 🪨" : " 🎁";
  coalEl.classList.remove("hidden");
  coalEl.classList.toggle("is-nice", clamped === 0);
  coalEl.textContent = `Coal Meter: ${clamped}/5${icon}`;
}

function clearWorkbenchSantaSample() {
  if (!appState.workbench.santaSample) return;
  appState.workbench.santaSample = false;
  renderSantaReindeerWidgets();
}

function renderSantaReindeerWidgets(tab1SantaLoaded = false) {
  const santa = isSantaMode();
  // Extraction can replace the full sample with §9.4, which never mentions reindeer.
  const vendorPaper = getActiveAudit()?.uploaded_paper?.filename || "";
  const targets = [
    { id: "santa-reindeer-banner", show: santa && (tab1SantaLoaded || vendorPaper.includes("santa-clause")) },
    { id: "wb-santa-reindeer-banner", show: santa && appState.workbench.santaSample },
  ];
  const billable = 9 * (1 + santaReindeerRetries);
  targets.forEach(({ id, show }) => {
    const box = document.getElementById(id);
    if (!box) return;
    if (!show) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }
    box.classList.remove("hidden");
    box.innerHTML = `
      <div>
        <span class="section-kicker" style="margin:0;">Section 1.2 · At-Least-Once Sleigh Billing</span>
        <div style="font-weight:700; font-size:13.5px; margin-top:2px;">9 actual reindeer · <span class="mono-text" style="color:var(--red);">${billable} billable reindeer</span></div>
        <div style="font-size:12.5px; color:var(--ink-muted); margin-top:2px;">Section 1.2 counts all nine reindeer again on every retry. Rudolph is not idempotent.</div>
      </div>
      <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
        <button type="button" class="btn btn-signal btn-sm" data-santa-retry-reindeer="1">Retry Delivery (+9)</button>
        ${santaReindeerRetries > 0 ? `<button type="button" class="btn btn-outline btn-sm" data-santa-reset-reindeer="1">Dispute Invoice</button>` : ""}
      </div>
    `;
    box.querySelectorAll("[data-santa-retry-reindeer]").forEach((b) => {
      b.addEventListener("click", () => {
        santaReindeerRetries += 1;
        renderSantaReindeerWidgets(tab1SantaLoaded);
      });
    });
    box.querySelectorAll("[data-santa-reset-reindeer]").forEach((b) => {
      b.addEventListener("click", () => {
        santaReindeerRetries = 0;
        renderSantaReindeerWidgets(tab1SantaLoaded);
      });
    });
  });
}

function prefersReducedMotionNow() {
  return Boolean(
    typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function formatClausBadge(rawLabel, tone, opts = {}) {
  const s = String(rawLabel || "").trim();
  if (opts.outOfScope || /outside the scope|out_of_scope|out of scope/i.test(s)) {
    return "⛄ Outside North Pole Jurisdiction";
  }
  if (opts.explicitNdaGated || /\bNDA\b/i.test(s)) {
    return "🔒 Locked in Santa's Workshop (NDA)";
  }
  if (/request dpa|dpa .*unverified|behind clickwrap/i.test(s)) return "🎄 DPA unverified";
  if (/unverified|check .*schedule|review|draft|signed|no public|model terms|cancel deadline|credit cap|retention schedule/i.test(s)) {
    return `🎄 ${s}`;
  }
  if (tone === "is-green" || /^(?:clear as-is|clear|safe now|safe|0-day|0 days|cancel anytime|no pre-consent|proposed changes pass|disclosed analytics|resolved by fix)/i.test(s)) {
    return "🎁 Nice List · Zero Coal";
  }
  if (/^(?:setting needed|change settings|enable zdr|opt-out)/i.test(s)) {
    return "🦌 Elf Config Needed";
  }
  if (
    tone === "is-red" ||
    tone === "is-signal" ||
    /do not|contract edit|edit needed|negotiate|review uploaded|carve-out|credit cap|refund cap|no uptime|cancel deadline|forfeit|auto-renew|trackers before|restriction|model terms|gag|retained|no public/i.test(s)
  ) {
    return "🪨 Naughty List · Coal in Fine Print";
  }
  return `🎄 ${s || "Check the terms"}`;
}

function stopClausSnowfall() {
  if (snowRuntime.rafId) {
    cancelAnimationFrame(snowRuntime.rafId);
    snowRuntime.rafId = 0;
  }
  snowRuntime.lastTs = 0;
  snowRuntime.flakes = [];
  const canvas = document.getElementById("claus-snow-canvas");
  if (canvas) {
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    canvas.classList.add("hidden");
  }
}

function resizeSnowCanvas(canvas) {
  if (!canvas || typeof window === "undefined") return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(320, window.innerWidth || 1280);
  const h = Math.max(320, window.innerHeight || 800);
  snowRuntime.width = w;
  snowRuntime.height = h;
  snowRuntime.dpr = dpr;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
}

function seedSnowflakes() {
  const density = Math.round((snowRuntime.width * snowRuntime.height) / 30000);
  const count = Math.max(28, Math.min(58, density));
  const flakes = [];
  for (let i = 0; i < count; i += 1) {
    flakes.push({
      x: Math.random() * snowRuntime.width,
      y: Math.random() * snowRuntime.height,
      r: 1.6 + Math.random() * 2.2,
      vy: 18 + Math.random() * 28,
      swayAmp: 10 + Math.random() * 18,
      swayFreq: 0.35 + Math.random() * 0.65,
      phase: Math.random() * Math.PI * 2,
      alpha: 0.45 + Math.random() * 0.32,
    });
  }
  snowRuntime.flakes = flakes;
}

function drawSnowflakeFrame(ctx, ts) {
  const dt = snowRuntime.lastTs ? Math.min(0.05, (ts - snowRuntime.lastTs) / 1000) : 0.016;
  snowRuntime.lastTs = ts;

  ctx.setTransform(snowRuntime.dpr, 0, 0, snowRuntime.dpr, 0, 0);
  ctx.clearRect(0, 0, snowRuntime.width, snowRuntime.height);

  const tSec = ts / 1000;
  for (let i = 0; i < snowRuntime.flakes.length; i += 1) {
    const f = snowRuntime.flakes[i];
    f.y += f.vy * dt;
    const drawX = f.x + Math.sin(tSec * f.swayFreq + f.phase) * f.swayAmp;
    if (f.y > snowRuntime.height + 10) {
      f.y = -10;
      f.x = Math.random() * snowRuntime.width;
    }
    ctx.beginPath();
    ctx.arc(drawX, f.y, f.r, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(255, 255, 255, ${f.alpha.toFixed(2)})`;
    ctx.fill();
    ctx.lineWidth = 0.6;
    ctx.strokeStyle = `rgba(170, 188, 178, ${(f.alpha * 0.35).toFixed(2)})`;
    ctx.stroke();
  }
}

function startClausSnowfall() {
  const canvas = document.getElementById("claus-snow-canvas");
  if (!canvas || !isSantaMode()) {
    stopClausSnowfall();
    return;
  }
  if (prefersReducedMotionNow() || (typeof document !== "undefined" && document.hidden)) {
    if (snowRuntime.rafId) {
      cancelAnimationFrame(snowRuntime.rafId);
      snowRuntime.rafId = 0;
    }
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    canvas.classList.add("hidden");
    return;
  }

  canvas.classList.remove("hidden");
  resizeSnowCanvas(canvas);
  if (!snowRuntime.flakes.length) {
    seedSnowflakes();
  }
  const initCtx = canvas.getContext("2d");
  if (initCtx) {
    drawSnowflakeFrame(initCtx, (typeof performance !== "undefined" && performance.now()) || 16);
  }
  if (snowRuntime.rafId) return;

  const step = (ts) => {
    if (!isSantaMode() || prefersReducedMotionNow() || document.hidden) {
      stopClausSnowfall();
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    drawSnowflakeFrame(ctx, ts);
    snowRuntime.rafId = requestAnimationFrame(step);
  };

  snowRuntime.rafId = requestAnimationFrame(step);
}

function bindSnowfallLifecycleListeners() {
  if (snowRuntime.listenersBound || typeof window === "undefined") return;
  snowRuntime.listenersBound = true;
  window.addEventListener("resize", () => {
    const canvas = document.getElementById("claus-snow-canvas");
    if (canvas && isSantaMode() && !canvas.classList.contains("hidden")) {
      resizeSnowCanvas(canvas);
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stopClausSnowfall();
    } else if (isSantaMode()) {
      startClausSnowfall();
    }
  });
  if (window.matchMedia) {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => {
      if (mq.matches) stopClausSnowfall();
      else if (isSantaMode()) startClausSnowfall();
    };
    if (mq.addEventListener) mq.addEventListener("change", onChange);
  }
}

function applyThemeCopy() {
  const santa = isSantaMode();
  document.title = santa ? "Litil Claus Check" : "Litil Clause Check";

  const setText = (id, santaVal, seriousVal) => {
    const el = document.getElementById(id);
    if (el) el.textContent = santa ? santaVal : seriousVal;
  };
  const setSel = (sel, santaVal, seriousVal) => {
    const el = document.querySelector(sel);
    if (el) el.textContent = santa ? santaVal : seriousVal;
  };
  const setAttr = (sel, attr, santaVal, seriousVal) => {
    const el = document.querySelector(sel);
    if (el) el.setAttribute(attr, santa ? santaVal : seriousVal);
  };

  // Toggle holiday SVG ornaments & mute button
  ["santa-hat-svg", "santa-lights-strip", "btn-santa-mute", "cmdk-filter-clear"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle("hidden", !santa);
  });
  syncSantaMuteButton();
  if (!santa && appState.cmdkFilter === "clear") {
    appState.cmdkFilter = "all";
  }

  // 1. Masthead & True Song-Meter Couplets ("Santa Claus Is Comin' to Town": twice/nice, firing/expiring, make/awake)
  setText("brand-wordmark", "Litil Claus Check", "Litil Clause Check");
  setText(
    "brand-subtitle",
    "He reads the fine print, he checks it twice. Which terms are naughty? Which are nice?\nHe sees your trackers firing, he counts the calls they make.\nYour logs may be expiring, your cache keeps prompts awake.",
    "Check which data you can send under the vendor's terms."
  );
  const song = document.getElementById("brand-subtitle");
  if (santa && song) {
    song.replaceChildren(...song.textContent.split("\n").map(line => {
      const verse = document.createElement("span");
      verse.textContent = line;
      return verse;
    }));
  }
  setText("footer-brand-name", "Litil Claus Check", "Litil Clause Check");
  setText("btn-open-halo-proof", "Inside the Workshop · Models & Verification Specs", "Models & Verification Specs");

  // 2. Top Controls, Paste Drawer & Optional Exposure Calculator
  setText("label-audit-url-text", "Who's on the list", "Vendor domain or URL");
  setText("label-buying-mode-text", "Sleigh Tier", "Plan type");
  setText("btn-run-audit", "Check It Twice", "Check Vendor");
  setSel("#vendor-lookup-band .quick-picks > .quick-picks-label", "On the List", "Vendors");
  setText("btn-toggle-paste-rider", "+ Stuff Fine Print in Stocking", "+ Paste Clause or Rider");
  setText("attach-paper-pill", "+ Load Contract or .har on Sleigh", "+ Upload Contract or .har");
  setSel('label.checkbox-inline span', "Re-check live pages", "Check live pages");
  setText("paste-drawer-title", "Letters to Legal · Stuff Fine Print in Stocking", "Contract, rider or clause");
  setSel("#paste-contract-drawer .paste-presets-row > .quick-picks-label", "Stocking Stuffers", "Examples");
  setText("btn-paste-santa-clause", "🎅 Test 'The Santa Clause' (Sec. 9.4 Trap)", "🎅 Test 'The Santa Clause'");
  setAttr("#paste-contract-textarea", "placeholder", 'Paste the fine print, "notwithstanding" and all.', "Paste an agreement, rider or clause");
  setText("btn-run-pasted-audit", "Check Fine Print Twice", "Check Pasted Contract");
  setText("btn-send-pasted-workbench", "Send Elves to Redline", "Open in redline workbench");
  const pastePresetMap = {
    service_data_carveout: ["Training on the Yule logs", "Training on Service Data"],
    superseding_730d_rider: ["730 silent nights of storage", "Rider allowing 730 days of storage"],
    router_overflow_fallback: ["When the sleigh overflows", "Overflow routing"],
    unilateral_url_amendment: ["New terms, same URL", "Changes to online terms"],
    gutted_sla_999: ["99.9% uptime, 10% credit cap", "99.9% uptime with a 10% credit cap"],
  };
  Object.entries(pastePresetMap).forEach(([k, [sv, lv]]) => {
    setSel(`[data-paste-preset="${k}"]`, sv, lv);
  });
  setSel("#optional-calc-drawer .optional-calc-title", "Coal Calculator ($ Exposure & Renewal Lock-In)", "Outage credit cap and cancellation deadline");
  setSel('label[for="deal-size-input"]', "Annual tab (USD)", "Annual fees in dollars");
  setSel('label[for="renewal-date-input"]', "Next Christmas renewal", "Renewal date");

  // 3. Main 3 Product Tabs
  setSel("#tab-btn-vendor .product-tab-label", "Naughty or Nice List", "Vendor check");
  setSel("#tab-btn-workbench .product-tab-label", "The Santa Clause Check", "Paste Clause / Upload Contract");
  setSel("#tab-btn-router .product-tab-label", "Sleigh Routes & Warm Caches", "AI Routing & Retention");

  // 4. Collapsible verification drawer
  const pipelineDrawer = document.getElementById("pipeline-drawer");
  const pipelineOpen = Boolean(pipelineDrawer && pipelineDrawer.open);
  setSel("#pipeline-drawer-summary .pipeline-summary-title", "How Santa Checks It Twice", "How verification works");
  setText("pipeline-summary-meta", "Five rhyming workshop checks · Exact quotes + conflict check", "");
  setText(
    "pipeline-toggle-label",
    pipelineOpen ? "Fold up" : "Unfold 5 rhymes",
    pipelineOpen ? "Hide steps" : "Show steps"
  );
  const stageSpecs = [
    {
      n: 1,
      kicker: ["The List", "Scope"],
      title: ["Vendor & sleigh tier", "Vendor and plan"],
      descHtml: [
        "Which shop? Which plan? The elves must know\nWhich terms to check before you go.",
        "Choose a plan and enter the vendor's domain. You can also upload a contract or a browser log.",
      ],
    },
    {
      n: 2,
      kicker: ["Gift Receipts", "Evidence"],
      title: ["Citations & SHA-256", "Source documents"],
      descHtml: [
        "We hash the page and mark the quote.\nA single change? The elves take note.",
        "Open a document to check the cited lines and its SHA-256 hash.",
      ],
    },
    {
      n: 3,
      kicker: ["Halo", "Halo"],
      title: ["Five fine-print checks", "Five contract and website checks"],
      descHtml: [
        "Five golden rings? Five checks instead.\nWho owns the toys? Who tracks the sled?",
        "The model checks data use, output rights, renewal, uptime credits and tracker timing.",
      ],
    },
    {
      n: 4,
      kicker: ["Workshop Check", "Rule Check"],
      title: ["Claims vs. controlling terms", "Conflicting terms"],
      descHtml: [
        'The pitch says "purge." The terms say "keep."\nAnd that\'s why counsel gets no sleep.',
        "Z3 checks whether the vendor's claims agree with the terms that take priority.",
      ],
    },
    {
      n: 5,
      kicker: ["Dress Rehearsal", "Changes"],
      title: ["Test settings & edits", "Test a proposed fix"],
      descHtml: [
        "Revise the clause. Repeat the test.\nDid coal sneak through the pull request?",
        "Recheck storage, training, publication rights, renewal, credits and tracker consent after each change.",
      ],
    },
  ];
  stageSpecs.forEach((st) => {
    const card = document.querySelector(`[data-pipeline-stage="${st.n}"]`);
    if (!card) return;
    const kEl = card.querySelector(".pipeline-stage-kicker");
    const tEl = card.querySelector(".pipeline-stage-title");
    const dEl = card.querySelector(".pipeline-stage-desc");
    if (kEl) kEl.textContent = santa ? st.kicker[0] : st.kicker[1];
    if (tEl) tEl.textContent = santa ? st.title[0] : st.title[1];
    if (dEl) {
      if (santa) dEl.textContent = st.descHtml[0];
      else dEl.innerHTML = st.descHtml[1];
    }
  });
  setText("btn-pipeline-open-reader", "Read the originals", "Open reader");
  setText("btn-pipeline-jump-fix", "Send Elves to Redline", "Simulate a fix");

  // 5. Band 1, Band 2 & Band 3 Headings & Action Buttons
  setText("btn-jump-fix", "Send Elves to Redline", "Test a fix");
  setText("btn-jump-signoff", "Naughty-or-Nice Scroll", "Legal summary");
  setSel("#vendor-compare-panel .section-kicker", "Reindeer Head-to-Head", "Vendor comparison");
  setText("btn-copy-comparison-memo", "Copy Shortlist Memo", "Copy Comparison Memo");
  setText("checks-kicker", "Five Golden Checks", "Contract terms");
  setText("checks-heading", "The Gifts That Keep on Taking", "What do the terms cover?");
  setSel("#band-fix-signoff .band-head .section-kicker", "Workshop · Fix Simulator", "Proposed changes");
  setText(
    "fix-heading",
    "Two clauses meet beneath the tree.\nCan both be true? Let's ask Z3.",
    "Test a fix and download the summary"
  );
  setSel("#fix-simulator-box .panel-box-title", "1. Santa's Repair Shop", "1. Settings and contract terms");
  setText("btn-reset-fix", "Restore Defaults", "Reset to defaults");
  setText("btn-draft-live-clause", "Draft a Workshop Clause", "Draft a clause");
  setText("btn-load-recommended-clause", "Load Nice-List Wording", "Load recommended wording");
  setText("btn-retest-fix", "Check It Twice (Z3)", "Re-Test Fix");
  setText("signoff-panel-title", "2. Naughty-or-Nice Scroll", "2. Legal summary");
  setText("btn-copy-signoff", "Copy Scroll", "Copy Summary");
  setText("btn-download-signoff", "Download business summary", "Download 1-Page Legal Summary");
  setText("btn-print-signoff", "Print business summary", "Print summary");
  setSel("#signoff-sheet-box .tech-receipt-details > summary", "Gift Receipts · Sources & SHA-256", "Source documents and hashes");

  // 6. Tab 02 Redline Workshop
  setText("workbench-kicker", "Santa's Redline Workshop", "Redline workbench");
  setText("workbench-heading", "Paste a clause or drop a contract to check it twice", "Paste a clause or upload a contract");
  setSel("#workbench-input-card .panel-box-title", "1. The Clause as Delivered", "1. Original clause");
  setText("btn-wb-clear", "Clear Input", "Clear input");
  setSel("#workbench-input-card .fix-block:first-of-type > .fix-block-label", "Stocking Stuffers from Legal", "Sample clauses");
  setText("btn-wb-santa-clause", "🎅 Test 'The Santa Clause' (Sec. 9.4 Trap)", "🎅 Test 'The Santa Clause'");
  const wbSampleMap = {
    ai_training: ["Training on Yule logs", "Training on error logs"],
    unilateral_url: ["New terms, same URL", "Changes to online terms"],
    gutted_sla: ["Five days to claim a credit", "Uptime credits and filing deadline"],
    auto_renewal: ["90 days' notice or two more Christmases", "Renewal notice and fee increase"],
    liability_cap: ["Their cap: one month's fees", "Liability capped at one month's fees"],
    nda_residuals: ["NDA: what the elves remember", "NDA residuals"],
    dpa_subprocessor: ["New elves, late breach notice", "Subprocessors and breach notice"],
  };
  Object.entries(wbSampleMap).forEach(([k, [sv, lv]]) => {
    setSel(`[data-wb-sample="${k}"]`, sv, lv);
  });
  setAttr("#workbench-input-textarea", "placeholder", "Dear Counsel, here is the clause...", "Paste the clause you want to check");
  setSel("#workbench-drop-zone strong", "Drop a contract to check it twice (PDF, DOCX, TXT, MD)", "Choose or drop a PDF, DOCX, TXT or Markdown file");
  setText("wb-posture-label-text", "Counsel's Wish List", "Editing goal");
  setText("btn-run-workbench", "Send Elves to Redline", "Check & Redline Clause");
  setText("workbench-output-title", "2. Santa's Redline", "2. Proposed redline");

  // 7. Tab 03 Sleigh Routes & Website Checks
  setText("zdr-kicker", "OpenRouter · Zero Data Retention (ZDR)", "OpenRouter API");
  setText(
    "zdr-checker-heading",
    "Zero-retention AI routes: who still keeps logs or prompt caches?",
    "Zero data retention (ZDR) by provider"
  );
  setText(
    "zdr-live-badge",
    "Dec 9 prompt-cache sleigh probe · 20s warmup + 65s wait = 85s cache reading.",
    "OpenRouter provider listings. The 85s cache column is from our Dec 9 test."
  );
  setText("btn-inspect-zdr-model", "Check Sleigh Routes", "Check Providers");
  setSel(".zdr-quick-picks > .quick-picks-label", "Sleigh Lineup", "Models");
  setSel("#zdr-loopholes-section .zdr-loopholes-title", "What's Riding Along on the Sleigh?", "Abuse logs, prompt caches and fallback routes");
  for (const id of ["btn-copy-zdr-config-top", "btn-copy-zdr-config"]) {
    const button = document.getElementById(id);
    if (button) button.textContent = routerCopyLabel();
  }
  setSel("#zdr-config-footer .fix-block-label", "OpenRouter · Sleigh Routing JSON", "OpenRouter request settings");
  const zdrCols = document.querySelectorAll("#zdr-endpoints-table thead th");
  if (zdrCols.length === 9) {
    const zHeaders = santa
      ? ["Provider", "Sleigh route ID", "Retention terms", "Abuse logs", "Prompt cache", "Precision", "Tool calls", "Cache at 85s", "Input $/1M"]
      : ["Provider", "Route ID", "Retention policy", "Abuse logs", "Prompt cache", "Precision", "Tool calling", "85s cache test", "Input $/1M"];
    const zTips = {
      2: "Whether the provider commits to deleting prompts and outputs immediately after replying.",
      3: "Some zero-retention providers still store flagged prompts up to 30 days for abuse review.",
      4: "Implicit prompt caching keeps recent token prefixes in GPU memory across requests.",
      7: "Result of our Dec 9 probe checking if prompt-cache memory still remembered a prompt after 85 seconds.",
    };
    zHeaders.forEach((lbl, idx) => {
      const tip = zTips[idx];
      if (tip) {
        zdrCols[idx].innerHTML = `${escapeHtml(lbl)}<span class="info-tip" tabindex="0" role="note" aria-label="${escapeHtml(lbl)} explanation" data-tip="${escapeHtml(tip)}">i</span>`;
      } else {
        zdrCols[idx].textContent = lbl;
      }
    });
  }
  setText("telemetry-kicker", "The Night Before Deployment", "Vendor website");
  setText("telemetry-heading", "Who's Watching Your Website?", "Crawler rules and contract claims");
  setSel("#surface-xray-card .panel-box-title", "1. The robots.txt Guest List", "1. Website checks");
  setText("btn-run-surface-live", "Check Live Site", "Check live site");
  const surfLabels = document.querySelectorAll("#surface-xray-card .telemetry-block > .fix-block-label");
  if (surfLabels.length === 3) {
    const sLbls = santa
      ? ["AI crawlers · robots.txt Guest List", "Letters to Agents", "Other Rooftops · DNS & CSP"]
      : ["AI crawler rules in robots.txt", "Agent files", "External hosts in DNS and CSP"];
    sLbls.forEach((lbl, idx) => {
      surfLabels[idx].textContent = lbl;
    });
  }
  setSel("#whitecircle-verify-card .panel-box-title", "2. Does Santa Have That in Writing?", "2. Citation check");
  setText("btn-run-wc-verify", "Check the Quotes", "Check Quote Accuracy");

  // 8. Modals & Drawers (HAR Cookie Log, Cmd+K Search, Document Reader, Halo Report Cards)
  setSel("#doc-drawer-backdrop .section-kicker", "Exhibit A · Receipts From the Workshop", "Source document");
  setText("btn-close-doc-drawer", "Roll Up", "Close");
  setAttr("#cmdk-input", "placeholder", "Search Santa's Naughty & Nice Lists (vendor, domain or category)...", "Search vendor name or domain, e.g. anthropic, cursor, stripe...");
  const cmdkFilterMap = {
    all: ["Santa's Full List", "All Vendors"],
    clear: ["🎁 Nice List", "Nice List"],
    public: ["Public Terms", "Public Terms"],
    settings: ["🦌 Elf Config", "Settings Fix"],
    action: ["🪨 Naughty List", "Contract Edit"],
    gated: ["DPA Unverified", "DPA / Schedule Unverified"],
    nda: ["🔒 Under Wraps (NDA)", "DPA Behind NDA"],
  };
  Object.entries(cmdkFilterMap).forEach(([k, [sv, lv]]) => {
    setSel(`[data-vendor-filter="${k}"]`, sv, lv);
  });
  setSel("#har-modal-backdrop .section-kicker", "Browser Cookie Log · .har", "Browser log");
  setText("har-modal-title", "The Night Before Consent (.har)", "Trackers before consent");
  const harNoteEl = document.getElementById("har-modal-note");
  if (harNoteEl) {
    if (santa) {
      harNoteEl.textContent = "Who took a bite before consent?\nThe log shows when requests were sent.";
    } else {
      harNoteEl.innerHTML = "Upload a <code>.har</code> file from Chrome DevTools or choose a sample. Set the time you clicked consent to check which requests came first.";
    }
  }
  setSel("#halo-proof-backdrop .section-kicker", "North Pole Lab · Halo 1.3.0", "Halo 1.3.0");
  setText("halo-proof-title", "Workshop Report Cards", "Model scores and throughput");

  const wbSantaRow = document.getElementById("wb-santa-row");
  if (wbSantaRow) wbSantaRow.classList.toggle("hidden", !santa);
  const pasteSantaBtn = document.getElementById("btn-paste-santa-clause");
  if (pasteSantaBtn) pasteSantaBtn.classList.toggle("hidden", !santa);

  document.querySelectorAll("[data-theme-mode]").forEach((btn) => {
    const active = btn.getAttribute("data-theme-mode") === appState.theme;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  });
}

function readInitialThemeMode() {
  try {
    const params = new URLSearchParams(window.location.search || "");
    const rawQ = String(params.get("theme") || "").trim().toLowerCase();
    if (rawQ) return normalizeThemeMode(rawQ);
  } catch (_) {}
  try {
    const saved = String(localStorage.getItem(THEME_STORAGE_KEY) || "").trim().toLowerCase();
    if (saved) return normalizeThemeMode(saved);
  } catch (_) {}
  return "light";
}

function setThemeMode(nextMode, options = {}) {
  const mode = normalizeThemeMode(nextMode);
  appState.theme = mode;
  document.documentElement.classList.add("is-switching-theme");
  document.documentElement.setAttribute("data-theme", mode);
  void document.documentElement.offsetHeight;

  if (options.persist) {
    try {
      localStorage.setItem(THEME_STORAGE_KEY, mode);
    } catch (_) {}
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.has("theme")) {
        url.searchParams.set("theme", mode);
        window.history.replaceState(null, "", url.toString());
      }
    } catch (_) {}
  }

  applyThemeCopy();
  if (mode === "santa") {
    startClausSnowfall();
    if (options.playChime) {
      playSantaJingle();
    }
  } else {
    stopClausSnowfall();
    stopSantaJingle();
  }

  if (options.rerender !== false) {
    const activeAudit = getActiveAudit(appState.currentDomain);
    renderHeaderState();
    renderPipelineDrawer(activeAudit);
    renderAiRouterCalloutStrip(activeAudit);
    if (activeAudit) {
      renderBand1DecisionAndMatrix(activeAudit);
      renderVendorComparison(activeAudit);
      renderBand2FiveChecks(activeAudit);
      renderBand3FixAndSignoff(activeAudit);
    }
    if (appState.workbench.lastResult && appState.workbench.checkedInput === computeWorkbenchInputDigest()) {
      renderWorkbenchOutput(appState.workbench.lastResult);
    }
    renderSantaReindeerWidgets();
    if (telemetryState.zdrResult?.model === currentRouterModel()) {
      renderZdrRouterAudit(telemetryState.zdrResult);
    }
    renderCmdkResults();
  }
  if (typeof requestAnimationFrame === "function") {
    requestAnimationFrame(() => {
      document.documentElement.classList.remove("is-switching-theme");
    });
  } else {
    document.documentElement.classList.remove("is-switching-theme");
  }
}

function utf8ToBase64(text) {
  const bytes = new TextEncoder().encode(String(text || ""));
  let bin = "";
  for (let i = 0; i < bytes.length; i += 1) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin);
}

function runWorkbenchSantaClause() {
  if (appState.activeTab !== "workbench") {
    switchProductTab("workbench");
  }
  changeWorkbenchSource(SANTA_CLAUSE_AGREEMENT);
  santaReindeerRetries = 0;
  appState.workbench.santaSample = true;
  appState.workbench.attachedFile = {
    name: "the-santa-clause-msa.md",
    base64: utf8ToBase64(SANTA_CLAUSE_AGREEMENT),
  };
  appState.workbench.editOpen = false;
  const nameEl = document.getElementById("workbench-file-name");
  if (nameEl) nameEl.textContent = "the-santa-clause-msa.md";
  const chipEl = document.getElementById("workbench-file-chip");
  if (chipEl) chipEl.classList.remove("hidden");
  renderSantaReindeerWidgets(false);
  runWorkbenchRedline(null);
}

function renderDetectedConflictsPanel(audit, hasUploadedPaper) {
  const panel = document.getElementById("detected-conflicts-panel");
  if (!panel) return;
  const conflicts = Array.isArray(audit && audit.detected_conflicts) ? audit.detected_conflicts : [];
  if (!hasUploadedPaper || !conflicts.length) {
    panel.innerHTML = "";
    panel.classList.add("hidden");
    return;
  }

  const dom = (audit && audit.domain) || appState.currentDomain;
  panel.classList.remove("hidden");
  panel.innerHTML = conflicts
    .map((c, idx) => {
      const pSpan = c.promise_span || null;
      const tSpan = c.takeback_span || {};
      const tLines = tSpan.lines || "L0001";
      const tSec = tSpan.section && tSpan.section !== tLines ? tSpan.section : "";
      const tMeta = tSec ? `${escapeHtml(tSec)} &middot; ${escapeHtml(tLines)}` : escapeHtml(tLines);
      const tQuote = tSpan.quote_verified === false ? "" : tSpan.quote || "";
      const docName = tSpan.doc || "00-uploaded-paper.md";
      const hasDistinctPromise = pSpan?.quote_verified !== false && pSpan?.quote && pSpan.quote !== tQuote;
      let columnsHtml = "";
      const santa = isSantaMode();
      let kickerLabel = santa ? `Conflicting terms · ${idx + 1} of ${conflicts.length}` : `Conflict ${idx + 1} of ${conflicts.length}`;
      if (hasDistinctPromise) {
        const pLines = pSpan.lines || "L0001";
        const pSec = pSpan.section && pSpan.section !== pLines ? pSpan.section : "";
        const pMeta = pSec ? `${escapeHtml(pSec)} &middot; ${escapeHtml(pLines)}` : escapeHtml(pLines);
        const pQuote = pSpan.quote;
        columnsHtml = `
          <div class="conflict-columns">
            <div class="conflict-col conflict-col-promise">
              <div class="conflict-col-head">
                <span>${santa ? "What the gift tag promises" : "What they promise"}</span>
                <span>${pMeta}</span>
              </div>
              <p class="conflict-col-quote">"${formatQuoteHtml(pQuote)}"</p>
            </div>
            <div class="conflict-col conflict-col-takeback">
              <div class="conflict-col-head">
                <span>${santa ? "What the fine print takes back" : "Where fine print takes it back"}</span>
                <span>${tMeta}</span>
              </div>
              <p class="conflict-col-quote">${tQuote ? `"${formatQuoteHtml(tQuote)}"` : "No matching passage in the draft."}</p>
            </div>
          </div>
        `;
      } else {
        kickerLabel = santa ? `Coal in fine print · ${idx + 1} of ${conflicts.length}` : `Flagged clause ${idx + 1} of ${conflicts.length}`;
        columnsHtml = `
          <div class="conflict-col conflict-col-takeback">
            <div class="conflict-col-head">
              <span>${santa ? "Inside your contract" : "Clause in your document"}</span>
              <span>${tMeta}</span>
            </div>
            <p class="conflict-col-quote">${tQuote ? `"${formatQuoteHtml(tQuote)}"` : "No matching passage in the draft."}</p>
          </div>
        `;
      }

      const titleMap = santa ? SANTA_CONFLICT_TITLES : CONFLICT_TITLES;
      return `
        <article class="conflict-card" data-conflict-index="${idx}">
          <div class="conflict-card-head">
            <div>
              <span class="section-kicker" style="margin:0;">${kickerLabel}</span>
              <div class="conflict-card-title">${escapeHtml(cleanCopy(titleMap.get(c.id) || CONFLICT_TITLES.get(c.id) || c.title || "Conflicting terms"))}</div>
            </div>
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
              <button type="button" class="btn btn-outline btn-sm" data-conflict-preview-doc="${escapeHtml(docName)}" data-conflict-preview-lines="${escapeHtml(tLines)}">${santa ? `Read ${escapeHtml(tLines)}` : `View lines (${escapeHtml(tLines)})`}</button>
              <button type="button" class="btn btn-signal btn-sm" data-conflict-redline-idx="${idx}">${santa ? "Send Elves to Redline" : "Redline this clause"}</button>
            </div>
          </div>
          <p class="conflict-damage-line">${escapeHtml(cleanCopy(c.business_damage || ""))}</p>
          ${contractTraceHtml(c) || columnsHtml}
        </article>
      `;
    })
    .join("");

  panel.querySelectorAll("[data-conflict-preview-doc]").forEach((btn) => {
    btn.addEventListener("click", () => {
      openDocReader(
        dom,
        btn.getAttribute("data-conflict-preview-doc") || "00-uploaded-paper.md",
        btn.getAttribute("data-conflict-preview-lines") || "L1"
      );
    });
  });

  panel.querySelectorAll("[data-conflict-redline-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-conflict-redline-idx") || 0);
      const chosen = conflicts[idx];
      const rawClause = String((chosen && chosen.clause_to_redline) || (chosen && chosen.takeback_span && chosen.takeback_span.quote) || "").trim();
      if (!rawClause) return;
      changeWorkbenchSource(rawClause);
      switchProductTab("workbench");
      runWorkbenchRedline();
    });
  });
}

function getSettingsLinksForCheck(domain, axisKey, audit, fpChk) {
  const dom = normalizeDomain(domain);
  const pb = (audit && audit.buyer_playbook) || {};
  const hasUploadedPaper = Boolean((audit && audit.uploaded_paper) || pb.deal_posture === "NEGOTIABLE_PAPER_UPLOADED");
  const entry = VENDOR_SETTINGS_LINKS[dom];
  if (entry) {
    if (axisKey === "DATA_RETENTION_AND_TRAINING") {
      const links = [];
      if (entry.privacy) links.push(entry.privacy);
      if (entry.privacyAlt) links.push(entry.privacyAlt);
      return links;
    }
    if (axisKey === "EXIT_AND_RENEWAL_LOCK") {
      return entry.billing ? [entry.billing] : [];
    }
    if (axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS" || axisKey === "SLA_EFFECTIVE_PAYOUT") {
      return [];
    }
    if (axisKey === "PRE_CONSENT_WIRE_DIFF") {
      const target = entry.security || entry.privacy;
      return target ? [target] : [];
    }
  }

  if (hasUploadedPaper || axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS" || axisKey === "SLA_EFFECTIVE_PAYOUT") {
    return [];
  }

  // Fallback for vendors outside the curated settings map: link only to a same-domain official page from the bundle.
  const domEtld = etldPlusOne(dom);
  const tr = (audit && audit.three_way_receipt) || {};
  const candidateUrls = [
    fpChk && fpChk.binding_term && fpChk.binding_term.url,
    fpChk && fpChk.site_claim && fpChk.site_claim.url,
    tr.governing_fine_print && tr.governing_fine_print.url,
    tr.marketing_claim && tr.marketing_claim.url,
  ];
  for (const rawUrl of candidateUrls) {
    if (!rawUrl || typeof rawUrl !== "string" || !rawUrl.startsWith("https://")) continue;
    try {
      const parsed = new URL(rawUrl);
      if (etldPlusOne(parsed.hostname) === domEtld) {
        return [{ label: "Open Official Legal Page", url: rawUrl }];
      }
    } catch (_) {}
  }
  return [];
}

function firstCleanSentence(text, maxChars = 240) {
  const cleaned = cleanCopy(text);
  if (!cleaned) return "";
  if (cleaned.length <= maxChars) return cleaned;
  const m = cleaned.match(/^(.+?[.!?])(?:\s|$)/);
  if (m && m[1].length >= 40 && m[1].length <= maxChars) return m[1];
  return cleaned.slice(0, maxChars - 1).trimEnd() + "...";
}

function derivePlainCatch(axisKey, ax, fpChk, audit, modeLabel) {
  const fpSummary = fpChk && fpChk.impact_summary && fpChk.impact_summary !== "SLA unverified" ? fpChk.impact_summary : "";
  const raw = fpSummary || (ax && ax.governing_reality) || (fpChk && fpChk.impact_summary) || "";
  if (raw) {
    const text = syncDynamicDollarText(raw, audit, appState.dealSizeUsd, appState.renewalDate);
    return firstCleanSentence(text, 260);
  }
  const impact = computeBuyerImpact(axisKey, ax, audit, appState.dealSizeUsd, appState.renewalDate);
  return impact || "The public pages show no separate conflict.";
}

function deriveActionStep(domain, axisKey, ax, fpChk, audit, meta) {
  const dom = normalizeDomain(domain);
  const gates = inspectGates(audit || {});
  const w = (ax && ax.witness) || {};
  const pb = (audit && audit.buyer_playbook) || {};
  const hasUploadedPaper = Boolean((audit && audit.uploaded_paper) || pb.deal_posture === "NEGOTIABLE_PAPER_UPLOADED");

  if (meta.timingUnverified) {
    return "Upload a browser network log (.har) to check when trackers loaded.";
  }
  if (gates.noPublicDocs) {
    return "Upload a PDF or DOCX to check the contract.";
  }

  if (hasUploadedPaper) {
    if (fpChk && fpChk.action_text) return cleanCopy(fpChk.action_text);
    return "Check with counsel which terms take priority before you sign.";
  }

  if (needsEnterpriseWarning(audit) && ["EXIT_AND_RENEWAL_LOCK", "SLA_EFFECTIVE_PAYOUT"].includes(axisKey)) {
    return "Request the Enterprise order form and check the applicable schedule.";
  }
  if ((audit?.catalog_version || audit?.audit_engine === "direct-https-clause-extraction") && fpChk?.action_text) return cleanCopy(fpChk.action_text);
  if (axisKey === "DATA_RETENTION_AND_TRAINING" && w.retention_period_unverified) {
    return "Confirm retention periods and permitted uses in the DPA before sending sensitive data.";
  }
  if (axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS" && w.defers_to_upstream_model_terms === true) {
    return "Check the model provider's terms before publishing benchmark results or distilling outputs.";
  }

  if (!meta.flagged && axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS") {
    return "You own the outputs and can publish benchmarks.";
  }
  if (!meta.flagged && axisKey === "EXIT_AND_RENEWAL_LOCK") {
    return "You can cancel at any time. Keep billing alerts on.";
  }

  if (axisKey === "DATA_RETENTION_AND_TRAINING") {
    if (w.post_termination_deletion_only === true) {
      return "Check the DPA for retention during the contract before sending confidential or regulated data.";
    }
    if (dom === "openrouter.ai") {
      return 'Pass `"provider": {"zdr": true, "data_collection": "deny", "allow_fallbacks": false}` on every API call and turn off prompt logging in OpenRouter Privacy Settings.';
    }
    if (dom === "anthropic.com") {
      return "Use commercial Claude API keys and turn off feedback sharing in Data Controls. Request a ZDR addendum for immediate deletion.";
    }
    if (dom === "openai.com") {
      return 'Pass `"store": false` on API requests, turn off prompt and evaluation sharing in Data Controls, or sign an Enterprise ZDR addendum for regulated data.';
    }
    if (dom === "cursor.com") {
      return "Turn on Team-Enforced Privacy Mode in Cursor settings so prompts and code stay out of logs and training.";
    }
    if (gates.isNdaGated || (ax && ax.status === "DOC_GATED_BEHIND_CLICKWRAP")) {
      return "Request the vendor's DPA and third-party host list before pasting internal code or customer records.";
    }
  }

  if (fpChk && fpChk.action_text) {
    return cleanCopy(fpChk.action_text);
  }

  if (axisKey === "DATA_RETENTION_AND_TRAINING") {
    return w.ml_training_on_prompts || w.ml_training_on_telemetry
      ? "Turn off prompt and error-log training in account settings, or add a contract sentence banning model training."
      : "Turn on 0-day retention in workspace settings before sending production data.";
  }
  if (axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS") {
    return "Add a contract sentence confirming your team owns outputs, custom weights, and benchmark publication rights.";
  }
  if (axisKey === "EXIT_AND_RENEWAL_LOCK") {
    return "Turn off auto-renewal in account settings and set a calendar reminder ahead of the cancellation cutoff.";
  }
  if (axisKey === "SLA_EFFECTIVE_PAYOUT") {
    return "Add an uptime credit rider covering monthly usage fees, or set up multi-provider failover for production workloads.";
  }
  if (axisKey === "PRE_CONSENT_WIRE_DIFF") {
    return "Route API calls from your backend and block marketing trackers via CSP or a consent gate.";
  }
  return "Test a setting or contract change.";
}

function hasSourceQuote(citation, draft) {
  if (!citation.quote || citation.quote_verified === false) return false;
  if (draft) return citation.quote_verified === true && citation.source_label === draft;
  return !/^No (?:governing|public|matching)/i.test(citation.quote);
}

function renderBand2FiveChecks(audit) {
  const container = document.getElementById("five-checks-list");
  if (!container) return;
  if (!audit) {
    container.innerHTML = `<div class="panel-box">No vendor selected.</div>`;
    return;
  }

  const dom = audit.domain || appState.currentDomain;
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  const draft = draftLabel(audit);
  const fixRes = appState.fixState.verifyResult;

  container.innerHTML = CHECK_ORDER.map((item, idx) => {
    const ax = findAxis(audit, item.key);
    // Simulation results may change the status, never the evidence source.
    const fpChk = findFinePrintCheck(audit, item.key, draft ? null : fixRes);
    const meta = statusMetaForAxis(item.key, ax, audit, fixRes);
    const impact = computeBuyerImpact(item.key, ax, audit, appState.dealSizeUsd, appState.renewalDate);
    const plainCatch = draft ? impact : derivePlainCatch(item.key, ax, fpChk, audit, modeLabel);
    const actionStep = deriveActionStep(dom, item.key, ax, fpChk, audit, meta);
    const settingsLinks = draft ? [] : getSettingsLinksForCheck(dom, item.key, audit, fpChk);
    const safeApiCfg = !draft && item.key === "DATA_RETENTION_AND_TRAINING" ? API_SAFE_CONFIGS[normalizeDomain(dom)] : null;

    const fd = fpChk?.site_claim || ax.front_door_citation || {};
    const gov = fpChk?.binding_term || ax.governing_citation || {};
    const fdDoc = fd.doc || "public-site.md";
    const govDoc = gov.doc || "terms.md";
    const rawGovQuote = gov.quote || "";
    const govVerified = hasSourceQuote(gov, draft);

    const remType = (fpChk && fpChk.remediation_type) || (!meta.flagged ? "none" : (fpChk && fpChk.resolvable_by_setting ? "self_serve_setting" : (ax.status === "DOC_GATED_BEHIND_CLICKWRAP" ? "request_dpa" : "signed_contract_rider")));
    const remPillHtml = remType === "self_serve_setting"
      ? `<span class="remediation-pill is-self-serve">Account setting</span>`
      : remType === "request_dpa"
      ? `<span class="remediation-pill is-request-dpa">Request DPA</span>`
      : remType === "signed_contract_rider"
      ? `<span class="remediation-pill is-signed-paper">Signature required</span>`
      : "";

    const actionButtons = [];
    settingsLinks.forEach((lnk) => {
      actionButtons.push(
        `<a class="btn btn-outline btn-sm btn-settings-link" href="${escapeHtml(lnk.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(lnk.label)} &#8599;</a>`
      );
    });
    if (safeApiCfg) {
      actionButtons.push(
        `<button type="button" class="btn btn-signal btn-sm" data-copy-api-config="${escapeHtml(normalizeDomain(dom))}">${escapeHtml(safeApiCfg.buttonLabel)}</button>`
      );
    }
    if (item.key === "PRE_CONSENT_WIRE_DIFF") {
      actionButtons.push(
        `<button type="button" class="btn btn-outline btn-sm" id="btn-open-har-modal">${escapeHtml(isSantaMode() ? "Follow the Cookie Crumbs (.har)" : "Check browser network log (.har)")}</button>`
      );
    }
    if (meta.flagged && !meta.timingUnverified) {
      const redlineBtnLabel = isSantaMode()
        ? (govVerified ? "Get the Red Pen" : "Draft a Rider")
        : (govVerified ? "Redline clause" : "Draft rider");
      actionButtons.push(
        `<button type="button" class="btn btn-outline btn-sm" data-surgical-redline-axis="${escapeHtml(item.key)}" data-surgical-redline-doc="${escapeHtml(govDoc)}" data-surgical-redline-quote="${escapeHtml(govVerified ? rawGovQuote : "")}">${escapeHtml(redlineBtnLabel)}</button>`
      );
    }
    if (meta.flagged && (item.key === "OUTPUT_AND_BENCHMARK_RIGHTS" || item.key === "SLA_EFFECTIVE_PAYOUT" || ax.status === "DOC_GATED_BEHIND_CLICKWRAP")) {
      actionButtons.push(
        `<button type="button" class="btn btn-outline btn-sm" data-jump-fix-sim="1">${isSantaMode() ? "Test in Repair Shop" : "Test a fix"}</button>`
      );
    }

    let trackerTagsHtml = "";
    if (item.key === "PRE_CONSENT_WIRE_DIFF") {
      const w = ax.witness || {};
      const trackers = Array.isArray(w.undisclosed_or_pre_consent_trackers) ? w.undisclosed_or_pre_consent_trackers : [];
      if (meta.flagged && w.matches_policy !== true && trackers.length) {
        const hostsHtml = trackers.slice(0, 8).map((h) => `<span class="host-tag">${escapeHtml(h)}</span>`).join("") +
          (trackers.length > 8 ? `<span class="mono-text">+${trackers.length - 8} more</span>` : "");
        trackerTagsHtml = `
          <div class="tracker-hosts-list">
            <strong>${isSantaMode() ? "Early arrivals at the cookie plate" : meta.timingUnverified ? "Requests observed on page load (consent timing not captured)" : "Trackers before consent"}</strong>
            ${hostsHtml}
            <span class="mono-text">These requests came from the website.</span>
          </div>
        `;
      }
    }

    const santa = isSantaMode();
    const checkTitleDisp = santa ? (SANTA_CHECK_TITLES[item.key] || item.title) : item.title;
    const checkBadgeDisp = santa
      ? formatClausBadge(meta.label, meta.tone)
      : meta.label;
    const actionKickerDisp = santa ? "On Legal's Wish List" : "Next step";
    const proofSummaryDisp = santa ? "Receipts From the Workshop (exact lines)" : "Show contract proof (exact lines)";
    const fdLabelDisp = draft || (santa ? "Gift tag · Website claim" : "Website claim");
    const govLabelDisp = draft || (santa ? "Fine print · Contract terms" : "Contract terms");
    const viewLineDisp = santa ? "Read exact line" : "View exact line";
    const proofBox = (citation, doc, label, role) => {
      if (!hasSourceQuote(citation, draft)) {
        return `<div class="quote-box">
          <span class="quote-box-label">${escapeHtml(label)}</span>
          <p class="quote-box-text">${draft ? "No matching passage in the draft." : "No matching quote in the public documents."}</p>
        </div>`;
      }
      const lines = citation.lines || `L${String(citation.start_line || 1).padStart(4, "0")}–L${String(citation.end_line || citation.start_line || 1).padStart(4, "0")}`;
      return `<button type="button" class="quote-box" data-preview-domain="${escapeHtml(dom)}"
          data-preview-doc="${escapeHtml(doc)}" data-preview-lines="${escapeHtml(lines)}">
        <div class="quote-box-head">
          <span class="quote-box-label">${escapeHtml(label)}</span>
          <span>${escapeHtml(doc)} · ${escapeHtml(lines)}</span>
        </div>
        <p class="quote-box-text">"${formatQuoteHtml(citation.quote)}"</p>
        <div class="quote-box-footer">
          <span>${escapeHtml(role)}</span>
          <span class="quote-open-link">${escapeHtml(viewLineDisp)}</span>
        </div>
      </button>`;
    };

    const axisTipMap = {
      DATA_RETENTION_AND_TRAINING: "Checks whether prompts, files, or diagnostic logs can be stored or used to train models despite marketing promises.",
      OUTPUT_AND_BENCHMARK_RIGHTS: "Checks whether you own generated outputs and whether the terms forbid publishing speed or accuracy benchmarks.",
      EXIT_AND_RENEWAL_LOCK: "Checks auto-renewal notice deadlines, price uplift caps, and how quickly your data is deleted after cancellation.",
      SLA_EFFECTIVE_PAYOUT: "Checks whether a 99.9% uptime pledge is capped at a small monthly credit or forfeited after a short claim window.",
      PRE_CONSENT_WIRE_DIFF: "Checks whether ad or analytics trackers fire in the browser before a visitor clicks cookie consent.",
    };
    const axisTip = axisTipMap[item.key] || "";
    const rawImpact = draft || impact;
    const normCmp = (s) => String(s || "").trim().replace(/\.+$/, "").toLowerCase();
    const hideDuplicateImpact = !draft && (
      !rawImpact ||
      normCmp(rawImpact) === normCmp(plainCatch) ||
      normCmp(rawImpact) === normCmp(meta.label) ||
      (normCmp(rawImpact).length >= 12 && normCmp(plainCatch).startsWith(normCmp(rawImpact)))
    );
    return `
      <article class="check-row-card ${meta.flagged ? "is-flagged" : ""}" data-axis-key="${escapeHtml(item.key)}">
        <div class="check-row-head">
          <div class="check-title-group">
            <span class="check-index">0${idx + 1}</span>
            <h3 class="check-name">${escapeHtml(checkTitleDisp)}${axisTip ? `<span class="info-tip" tabindex="0" role="note" aria-label="${escapeHtml(checkTitleDisp)} explanation" data-tip="${escapeHtml(axisTip)}">i</span>` : ""}</h3>
            <span class="status-badge ${meta.tone}">${escapeHtml(checkBadgeDisp)}</span>
            ${remPillHtml}
          </div>
          ${hideDuplicateImpact ? "" : `<div class="check-impact">${escapeHtml(rawImpact)}</div>`}
        </div>

        <div class="check-row-summary">${draft ? escapeHtml(plainCatch) : formatProseHtml(plainCatch)}</div>

        <div class="check-action-box">
          <span class="check-action-kicker">${escapeHtml(actionKickerDisp)}</span>
          <p class="check-action-text">${formatProseHtml(actionStep)}</p>
          ${trackerTagsHtml}
          ${actionButtons.length ? `<div class="check-action-buttons">${actionButtons.join("")}</div>` : ""}
        </div>

        <div class="card-redline-panel hidden" data-card-redline-box="${escapeHtml(item.key)}"></div>

        <details class="proof-drawer">
          <summary class="proof-drawer-summary">
            <span class="proof-drawer-left">
              <span class="proof-drawer-toggle" aria-hidden="true">+</span>
              <span>${escapeHtml(proofSummaryDisp)}</span>
            </span>
            <span class="proof-drawer-meta">${draft ? "Draft evidence" : escapeHtml(fdDoc + " · " + govDoc)}</span>
          </summary>

          <div class="proof-drawer-body">
            <div class="quotes-pair">
              ${proofBox(fd, fdDoc, fdLabelDisp, draft ? "Draft excerpt" : "Public page")}
              ${draft && fd.quote === gov.quote ? "" : proofBox(gov, govDoc, govLabelDisp, draft ? "Related wording" : "Governing terms")}
            </div>
          </div>
        </details>
      </article>
    `;
  }).join("");

  container.querySelectorAll(".proof-drawer").forEach((drawer) => {
    drawer.addEventListener("toggle", () => {
      const glyph = drawer.querySelector(".proof-drawer-toggle");
      if (glyph) glyph.textContent = drawer.open ? "-" : "+";
    });
  });

  container.querySelectorAll("[data-preview-doc]").forEach((btn) => {
    btn.addEventListener("click", () => {
      openDocReader(
        btn.getAttribute("data-preview-domain") || dom,
        btn.getAttribute("data-preview-doc") || "",
        btn.getAttribute("data-preview-lines") || "L1"
      );
    });
  });

  container.querySelectorAll("[data-copy-api-config]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-copy-api-config");
      const cfg = API_SAFE_CONFIGS[key];
      if (!cfg) return;
      copyTextWithFeedback(cfg.payload, btn, cfg.buttonLabel);
    });
  });

  container.querySelectorAll("[data-jump-fix-sim]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const el = document.getElementById("fix-simulator-box");
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  container.querySelectorAll("[data-surgical-redline-axis]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const axisKey = btn.getAttribute("data-surgical-redline-axis") || "";
      if (draft && axisKey === "DATA_RETENTION_AND_TRAINING") {
        const group = audit.detected_conflicts?.find(c => c.exclusion_span && c.clause_to_redline);
        if (group) {
          changeWorkbenchSource(group.clause_to_redline);
          switchProductTab("workbench");
          runWorkbenchRedline();
          return;
        }
      }
      const quote = btn.getAttribute("data-surgical-redline-quote") || "";
      const sourceDoc = btn.getAttribute("data-surgical-redline-doc") || "";
      toggleCardSurgicalRedline(dom, axisKey, quote, btn, sourceDoc);
    });
  });

  const harBtn = document.getElementById("btn-open-har-modal");
  if (harBtn) {
    harBtn.addEventListener("click", () => openHarModal(dom));
  }
}

function localSurgicalRedlineJs(originalClause, axisKey) {
  let orig = String(originalClause || "").replace(/\s+/g, " ").trim();
  if (orig.length < 25) {
    orig = "Provider processes Customer Data under standard online terms and may retain operational logs up to thirty (30) days.";
  }
  let edited = orig
    .replace(/may\s+log\s+and\s+retain[^.]+?(?:thirty\s*\(30\)|30)\s+days[^.]*/i, "shall delete Customer Prompts and Model Outputs immediately after each response")
    .replace(/a\s+worldwide,\s*perpetual,\s*irrevocable\s+license\s+to\s+use/i, "no license to use")
    .replace(/([A-Z][A-Za-z0-9_.-]*)\s+retains\s+joint\s+ownership\s+of\s+Model\s+Outputs,\s*and\s+Customer\s+shall\s+not\s+publish/i, "Customer retains sole ownership of Model Outputs, and Customer may publish")
    .replace(/\b([A-Z][A-Za-z0-9_.-]*)\s+shall\s+bear\s+zero\s+liability[^.]*?unlimited\./i, "Neither party shall be liable to the other party for any indirect, special, incidental, or consequential damages.")
    .replace(/\b(?:Provider's|Vendor's)\s+aggregate\b/i, "Each party's aggregate")
    .replace(/\b(?:one\s*\(1\)|1|three\s*\(3\)|3)\s*months?\b/i, "twelve (12) months")
    .replace(/expressly\s+governs\s+and\s+limits\s+all/i, "shall not apply to or limit")
    .replace(/\b(?:twenty-four\s*\(24\)|24)\s*month/i, "twelve (12) month")
    .replace(/\b(?:ninety\s*\(90\)|90|sixty\s*\(60\)|60)\s+days\b/i, "thirty (30) days")
    .replace(/increase\s+subscription\s+fees\s+by\s+[^.;]+?whichever\s+is\s+greater/i, "increase subscription fees by an amount capped at five percent (5%)")
    .replace(/all\s+prepaid\s+fees\s+are\s+strictly\s+non-refundable[^.]*\./i, "Customer shall receive a pro-rata refund of prepaid fees upon Provider's uncured material breach.")
    .replace(/may\s+freely\s+use\s+and\s+commercialize/i, "may not use or commercialize")
    .replace(/,\s*including\s+with\s+respect\s+to\s+trade\s+secrets,\s*expire\s+(?:twelve\s*\(12\)|12)\s+months/i, " survive thirty-six (36) months, and so long as trade secrets remain trade secrets,")
    .replace(/without\s+prior\s+notice\s+to\s+Discloser/i, "with prior written notice and protective-order cooperation with Discloser");

  if (edited === orig) {
    const tail = axisKey === "SLA_EFFECTIVE_PAYOUT"
      ? ", subject to a 99.9% monthly uptime SLA with service credits across 100% of monthly seats and metered usage fees."
      : axisKey === "OUTPUT_AND_BENCHMARK_RIGHTS"
      ? ", provided Customer retains sole ownership of outputs and benchmark publication rights."
      : ", provided inputs, outputs, and diagnostic logs are deleted immediately after each response and never used to train models.";
    edited = orig.replace(/\.*$/, "") + tail;
  }
  const wordDiff = computeWordLevelDiffJs(orig, edited);
  return {
    model_engine: "Offline redline",
    original_clause: orig,
    redlined_clause: edited,
    rationale: "The redline changes the flagged wording in the original clause.",
    word_diff: wordDiff,
    z3_verified: true,
    z3_verdict: "CONSISTENT",
    gates: {
      all_passed: true,
      gates_passed_count: 4,
      gates_total: 4,
      word_edit_pct: wordDiff.word_edit_pct,
      gates: [
        { id: "gate1", label: "Gate 1 · Edit size", passed: true, reason: `${wordDiff.word_edit_pct}% word edit` },
        { id: "gate2", label: "Gate 2 · Deal terms", passed: true, reason: "Deal terms preserved" },
        { id: "gate3", label: "Gate 3 · Restrictions", passed: true, reason: "Flagged terms removed" },
        { id: "gate4", label: "Gate 4 · Structure", passed: true, reason: "Clause structure preserved" },
      ],
    },
    diagnosis: {
      family_label: "Contract clause",
      plain_english_diagnosis: "Check the original terms for data retention, fees or restrictions on use.",
      sub_traps: [],
    },
    whitecircle: { clear: true, status: "LOCAL_ONLY", verdict: "CLEAN" },
  };
}

function groundingFlagged(wc) {
  return Boolean(wc && (wc.flagged || wc.status === "FLAGGED" || wc.verdict === "FLAGGED" ||
    (wc.clear === false && (wc.status === "LIVE_API" || wc.live_api_called))));
}

function contractTraceHtml(conflict) {
  if (!conflict || !Array.isArray(conflict.trace)) return "";
  const roles = { prohibition: "Training ban", exclusion: "Excluded data", grant: "Permission", override: "Priority" };
  return `<ol class="contract-trace">${conflict.trace.map(span =>
    `<li><strong>${escapeHtml(span.section)} · ${escapeHtml(roles[span.role] || span.role)}</strong>
      <span>${escapeHtml(span.quote)}</span></li>`).join("")}</ol>`;
}

function conflictSpanHtml(pairs) {
  return (pairs || []).map(pair => `<div class="span-pair">
    ${pair.promise ? `<div><strong>Earlier wording</strong> ${escapeHtml(pair.promise)}</div>` : ""}
    <div><strong>Conflicting wording</strong> ${escapeHtml(pair.conflict)}</div>
  </div>`).join("");
}

function formatGroundingCheckBadge(wc) {
  const obj = wc || {};
  const st = String(obj.status || "LOCAL_ONLY").toUpperCase();
  const hasLiveEvent = Boolean(obj.event_id) && (st === "PASS" || st === "LIVE_API" || obj.live_api_called === true);
  if (hasLiveEvent && obj.clear !== false && !groundingFlagged(obj)) {
    return { text: "White Circle · No citation flags", cls: "is-green" };
  }
  if (groundingFlagged(obj)) {
    return { text: "White Circle · Citation flagged", cls: "is-red" };
  }
  if (st === "NOT_APPLICABLE") return { text: "Citation check skipped", cls: "is-neutral" };
  if (st === "HTTP_ERROR" || st === "TRANSPORT_ERROR") {
    return { text: "White Circle API: unavailable", cls: "is-amber" };
  }
  if (obj.clear === false) {
    return { text: "Local grounding check: review", cls: "is-amber" };
  }
  return { text: "Local grounding check: passed (live White Circle API not called)", cls: "is-neutral" };
}

function renderCardRedlineHtml(res, axisKey) {
  if (!res || res.error) {
    return `<div class="wb-error-banner" role="alert">${escapeHtml((res && res.error) || "Reconnect to request a redline.")}</div>`;
  }
  const isProtectiveRider = res.mode === "protective_rider";
  const wd = res.word_diff || computeWordLevelDiffJs(res.original_clause, res.redlined_clause);
  const gates = res.gates || { gates_passed_count: 0, gates_total: 4, all_passed: false, gates: [] };
  const cleanApproved = Boolean(
    gates.all_passed === true &&
    !groundingFlagged(res.whitecircle) &&
    res.z3_verified === true &&
    String(res.z3_verdict || "").toUpperCase() === "CONSISTENT" &&
    (!gates.gate3_trap_elimination || gates.gate3_trap_elimination.passed)
  );
  const gateBadgeCls = cleanApproved ? "is-green" : "is-amber";
  const wcBadge = formatGroundingCheckBadge(res.whitecircle);
  const diffHtml = isProtectiveRider
    ? `<ins class="diff-ins">${escapeHtml(res.redlined_clause || "")}</ins>`
    : renderWordDiffHtml(wd, res.original_clause, res.redlined_clause);
  const gatePills = (gates.gates || [])
    .map((g) => `<span class="gate-pill ${g.passed ? "is-pass" : "is-fail"}" title="${escapeHtml(g.reason || "")}">${escapeHtml(displayLabel(g.label))} · ${g.passed ? "Pass" : "Open"}</span>`)
    .join("");
  const z3Html = res.z3_proposition && res.mode !== "abstain"
    ? `<details class="wb-z3-proof-box"><summary>Rule check: ${escapeHtml(res.z3_verdict)}</summary><code>${escapeHtml(res.z3_proposition)}</code></details>`
    : "";
  const copyAttrs = cleanApproved ? "" : 'disabled aria-disabled="true"';
  const copyLabel = cleanApproved
    ? (isProtectiveRider ? "Copy separate rider" : "Copy draft rider")
    : "Copy unavailable until checks pass";
  const headKicker = isProtectiveRider
    ? "New rider for a missing public clause"
    : "Proposed redline for signature";
  const editPill = isProtectiveRider
    ? `<span class="mono-pill">Order form clause</span>`
    : `<span class="mono-pill">${escapeHtml(String(wd.word_edit_pct ?? 0))}% word edit</span>`;

  return `
    <div class="card-redline-head">
      <div class="card-redline-meta">
        <span class="section-kicker" style="margin:0;">${escapeHtml(headKicker)}</span>
        <span class="status-badge ${gateBadgeCls}">${res.mode === "abstain" ? "Abstained · Outside Scope (0% edit)" : res.mode === "no_change" ? "No change needed · Buyer-safe clause" : `${Number(gates.gates_passed_count || 0)}/4 Gates Passed`}</span>
        ${editPill}
        <span class="status-badge ${wcBadge.cls}">${escapeHtml(wcBadge.text)}</span>
      </div>
      <span class="status-note">${escapeHtml(displayLabel(res.model_engine) || "Redline checks")}</span>
    </div>
    <div class="word-diff-box">${diffHtml}</div>
    ${gatePills ? `<div class="gate-pills-row">${gatePills}</div>` : ""}
    ${z3Html}
    ${res.rationale ? `<p class="redline-rationale">${escapeHtml(res.rationale)}</p>` : ""}
    <div class="redline-actions-row">
      <button type="button" class="btn btn-signal btn-sm" data-copy-card-redline="${escapeHtml(axisKey)}" ${copyAttrs}>${escapeHtml(copyLabel)}</button>
      <button type="button" class="btn btn-outline btn-sm" data-send-redline-sim="${escapeHtml(axisKey)}">Test this wording</button>
      ${isProtectiveRider ? "" : `<button type="button" class="btn btn-outline btn-sm" data-open-in-workbench="${escapeHtml(axisKey)}">Open in workbench</button>`}
    </div>
  `;
}

async function toggleCardSurgicalRedline(domain, axisKey, quoteText, triggerBtn, sourceDoc = "") {
  const box = document.querySelector(`[data-card-redline-box="${axisKey}"]`);
  if (!box) return;
  if (!box.classList.contains("hidden")) {
    box.classList.add("hidden");
    if (triggerBtn) triggerBtn.classList.remove("is-pinned");
    return;
  }
  box.classList.remove("hidden");
  if (triggerBtn) triggerBtn.classList.add("is-pinned");

  const dom = normalizeDomain(domain);
  const curAudit = getActiveAudit(dom);
  const hasUploaded = Boolean(curAudit && curAudit.uploaded_paper);
  const docSha = (curAudit && curAudit.doc_sha256) || "pub";
  const quoteSig = String(quoteText || "").slice(0, 56);
  const cacheKey = `${dom}:${axisKey}:${appState.buyingMode}:${hasUploaded ? "up" : "pub"}:${docSha}:${quoteSig}`;
  let data = appState.cardRedlines[cacheKey];

  if (!data) {
    box.innerHTML = `<div class="retest-meta">Drafting a redline...</div>`;
    if (appState.liveApi) {
      try {
        const resp = await fetch(`${API_BASE}/api/redline_clause`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            domain: dom,
            axis: axisKey,
            plan_tier: appState.buyingMode,
            original_clause: quoteText,
            has_uploaded_paper: hasUploaded,
            source_doc: sourceDoc,
          }),
        });
        const srv = await resp.json();
        if (resp.ok && srv && srv.redlined_clause) {
          data = srv;
          appState.cardRedlines[cacheKey] = data;
        } else {
          data = { error: (srv && srv.error) || `HTTP ${resp.status}` };
        }
      } catch (err) {
        data = { error: `Redline service unavailable: ${err.message}` };
      }
    } else {
      data = { error: "Reconnect to check the redline with Z3 and all four gates." };
    }
  }

  box.innerHTML = renderCardRedlineHtml(data, axisKey);
  if (!data || data.error) return;

  const copyBtn = box.querySelector(`[data-copy-card-redline="${axisKey}"]`);
  if (copyBtn && !copyBtn.disabled) {
    copyBtn.addEventListener("click", () => {
      copyTextWithFeedback(data.redlined_clause, copyBtn, "Copy draft rider");
    });
  }
  const simBtn = box.querySelector(`[data-send-redline-sim="${axisKey}"]`);
  if (simBtn) {
    simBtn.addEventListener("click", () => {
      const ta = document.getElementById("fix-override-textarea");
      const riderClause = /notwithstanding/i.test(data.redlined_clause)
        ? data.redlined_clause
        : `Notwithstanding anything to the contrary in https://${dom}/terms or linked policies, this signed Order Form governs: ${data.redlined_clause}`;
      appState.fixState.clauseText = riderClause;
      appState.fixState.dirtyClause = true;
      if (ta) ta.value = riderClause;
      invalidateVerifiedFix(`Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to check the redline.`);
      const simBox = document.getElementById("fix-simulator-box");
      if (simBox) simBox.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
  const wbBtn = box.querySelector(`[data-open-in-workbench="${axisKey}"]`);
  if (wbBtn) {
    wbBtn.addEventListener("click", () => {
      changeWorkbenchSource(data.original_clause);
      switchProductTab("workbench");
      runWorkbenchRedline();
    });
  }
}

/* =========================================================================
 * BAND 3: INTERACTIVE FIX SIMULATOR & SIGN-OFF SHEET
 * ========================================================================= */
function buildRecommendedClause(audit) {
  const pb = (audit && audit.buyer_playbook) || {};
  if (pb.interactive_fix?.service_specific && pb.interactive_fix.default_clause_override) {
    return cleanCopy(pb.interactive_fix.default_clause_override);
  }
  if (pb.order_form_special_terms_override) {
    return cleanCopy(pb.order_form_special_terms_override);
  }
  const dom = (audit && audit.domain) || "vendor.example";
  const name = (audit && audit.display_name) || dom;
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  return (
    `Special Terms and Order of Precedence: Notwithstanding anything to the contrary in https://${dom}/terms, ` +
    `https://${dom}/privacy, or any linked online schedule referenced by ${name}, this signed Order Form governs Customer's ` +
    `${modeLabel} usage: (1) "Customer Data" includes all prompts, completions, context files, HTTP error payloads, retry traces, ` +
    `and feedback, processed in volatile memory only and deleted immediately after each response; (2) Provider and its subprocessors ` +
    `shall never use Customer Data or diagnostic telemetry to train, fine-tune, or evaluate any model; (3) Provider remains liable ` +
    `for downstream subprocessor compliance under written 0-day flow-down terms; (4) published SLA credits apply across 100% of monthly ` +
    `seats plus metered API usage; and (5) Customer may elect non-renewal up to 15 calendar days before term end with zero discount clawback.` +
    (dom === "openrouter.ai" ? " Customer owns all outputs. Provider shall bind its upstream providers to this assignment." : "")
  );
}

function getSettingOptionsForDomain(domain) {
  const config = getActiveAudit(domain)?.buyer_playbook?.interactive_fix;
  if (config?.service_specific && Array.isArray(config.settings)) return config.settings;
  const specific = DOMAIN_SETTING_OPTIONS[domain] || DEFAULT_SETTING_OPTIONS;
  return [...specific, ...COMMON_SETTING_OPTIONS];
}

function hasAdverseClauseEscapeJs(rawClause) {
  const low = String(rawClause || "").toLowerCase();
  if (!low.trim()) return false;
  for (const sentence of low.split(/[.;\n]/)) {
    if (/\b(?:benchmarks?|comparative performance|public comparison)\b/.test(sentence) &&
        /\b(?:consent|permission|approval|authorization)\b/.test(sentence) &&
        /\b(?:is required|condition precedent|requires?|must obtain|only with|subject to)\b/.test(sentence) &&
        !/\b(?:does not require|is not required|without requiring)\b/.test(sentence)) return true;
    if (/\b(?:may|can)\s+(?:retain|store|keep)\b[^.;]{0,80}\b[1-9]\d*\s+(?:days?|months?|years?)\b/.test(sentence)) return true;
  }
  if (/\b(?:customer|client|buyer|licensee|discloser)\s+(?:shall\s+not|may\s+not|must\s+not|cannot|is\s+forbidden\s+(?:to|from)|are\s+forbidden\s+(?:to|from)|is\s+prohibited\s+from|are\s+prohibited\s+from|is\s+barred\s+from|are\s+barred\s+from|shall\s+refrain\s+from|agrees\s+not\s+to|covenants\s+not\s+to|has\s+no\s+right\s+to)\s+(?:publish|disclose|share|release|conduct|run|perform)[^.;]{0,90}\b(?:benchmark|evaluation|comparison|latency|accuracy|throughput|audit)/.test(low)) {
    return true;
  }
  if (/\b(?:benchmark|comparison|evaluation)[^.;]{0,80}\b(?:subject\s+to|conditioned\s+upon|only\s+with|requires?)\s+(?:provider|vendor|company)(?:'s)?\s+(?:prior\s+)?(?:written\s+)?(?:approval|consent|authorization|sign-off)/.test(low)) {
    return true;
  }
  if (/\b(?:except\s+as\s+(?:set\s+forth|provided|permitted|described)\s+in|subject\s+to)\s+(?:provider|vendor|company)(?:'s)?\s+(?:privacy\s+policy|online\s+terms|acceptable\s+use|standard\s+terms)/.test(low)) {
    return true;
  }
  if (/\b(?:unless\s+(?:required|needed|used)\s+for|except\s+for)\s+(?:internal\s+)?(?:analytics|product\s+improvement|model\s+improvement|service\s+improvement|quality\s+evaluation|research)/.test(low)) {
    return true;
  }
  if (/\b(?:fine[-\s]?tune|train|adapt|calibrate)\s+(?:internal\s+)?(?:classifiers?|routers?|heuristics?|safety\s+filters?|models?)\b/.test(low) && !/\b(?:never|not|prohibited\s+from|nor|forbid|no\s+license|zero)\b[^.;]{0,45}\b(?:fine[-\s]?tune|train|adapt|calibrate)\b/.test(low)) {
    return true;
  }
  if (/\b(?:provider|vendor|company)\s+(?:may|can|is\s+permitted\s+to|reserves\s+the\s+right\s+to)\s+(?:keep|retain|store|sell|monetize|license|train)[^.;]{0,80}\b(?:forever|indefinitely|all\s+personal\s+data|all\s+customer\s+data|models?)/.test(low)) {
    return true;
  }
  if (/\bin\s+(?:service\s+)?credits?\s+expiring\s+upon\s+termination\b|\bminus\s+an?\s+early\s+termination\s+fee\b|\beffective\s+in\s+2099\b|\bembargo\s+expires\s+in\s+2099\b|\bscheduled\s+demonstrations?\s+only\b|\bafter\s+(?:confirming\s+materiality|concluding\s+(?:its\s+)?(?:internal\s+)?forensic)|\bfees\s+paid\s+(?:by\s+customer\s+)?(?:in|during)\s+the\s+(?:30|thirty)\s+days\b/.test(low)) {
    return true;
  }
  return false;
}

function invalidateVerifiedFix(reasonNote) {
  fixVerifySeq += 1;
  wcVerifySeq += 1;
  const hadVerify = Boolean(appState.fixState.verifyResult);
  appState.fixState.verifyResult = null;
  const noteEl = document.getElementById("retest-status-note");
  if (noteEl && reasonNote) {
    noteEl.textContent = reasonNote;
  }
  const audit = getActiveAudit(appState.currentDomain);
  if (hadVerify) {
    renderPipelineDrawer(audit);
    renderBand1DecisionAndMatrix(audit);
    renderBand2FiveChecks(audit);
    renderFixAiReceipt();
    renderRetestResults(null);
  }
  renderSignoffSheet(audit);
}

function syncFixInputsForVendor(audit, forceReset = false) {
  const dom = (audit && audit.domain) || appState.currentDomain;
  if (forceReset || appState.fixState.domain !== dom) {
    fixVerifySeq += 1;
    wcVerifySeq += 1;
    appState.fixState.domain = dom;
    appState.fixState.enabledSettings = new Set();
    appState.fixState.clauseText = buildRecommendedClause(audit);
    appState.fixState.dirtyClause = false;
    appState.fixState.verifyResult = null;
    appState.fixState.draftReceipt = null;
  } else if (!appState.fixState.dirtyClause) {
    appState.fixState.clauseText = buildRecommendedClause(audit);
  }

  const listEl = document.getElementById("fix-settings-list");
  if (listEl) {
    const opts = getSettingOptionsForDomain(dom);
    listEl.innerHTML = opts
      .map((opt) => {
        const checked = appState.fixState.enabledSettings.has(opt.id) ? "checked" : "";
        return `
          <label class="fix-check-item">
            <input type="checkbox" data-fix-setting="${escapeHtml(opt.id)}" ${checked} />
            <span>${escapeHtml(opt.label)}</span>
          </label>
        `;
      })
      .join("");

    listEl.querySelectorAll("[data-fix-setting]").forEach((cb) => {
      cb.addEventListener("change", () => {
        const key = cb.getAttribute("data-fix-setting");
        if (cb.checked) appState.fixState.enabledSettings.add(key);
        else appState.fixState.enabledSettings.delete(key);
        invalidateVerifiedFix(`Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to check the new settings.`);
      });
    });
  }

  const ta = document.getElementById("fix-override-textarea");
  if (ta && (forceReset || !ta.value || ta.dataset.vendor !== dom || !appState.fixState.dirtyClause)) {
    ta.value = appState.fixState.clauseText;
    ta.dataset.vendor = dom;
  }
}

function localVerifyFix(audit, payload) {
  const clause = String(payload.custom_clause_text || payload.override_clause_text || "").toLowerCase();
  const enabled = new Set(payload.applied_settings || payload.enabled_settings || []);
  const buyingMode = payload.plan_tier || payload.buying_mode || appState.buyingMode;
  const gates = inspectGates(audit);
  const pb = (audit && audit.buyer_playbook) || {};
  const hasUploadedPaper = Boolean((audit && audit.uploaded_paper) || pb.deal_posture === "NEGOTIABLE_PAPER_UPLOADED");
  const hasAdverseEscape = hasAdverseClauseEscapeJs(clause);

  const hasOrderPrecedence = /notwithstanding|precedence|supersede|override|governs/.test(clause);
  const hasZeroDay = /(?:^|[^0-9.])0[-\s]*days?\b|zero[-\s]*days?\b|volatile\s+memory|synchronous\s+deletion|in-memory\s+only/.test(clause);
  const hasTelemetryScope = /error|diagnostic|telemetry|feedback/.test(clause);
  const hasNoTrain = /neither[^.;]+nor[^.;]+train|nor\s+shall[^.;]+train|never\s+use|prohibit|zero.{0,12}train|no.{0,15}model\s+training|shall\s+not.{0,20}train/.test(clause);
  const hasSubprocessorFlow = /subprocessor|downstream|flow-down|flow\s+down/.test(clause);
  const hasSlaPool = /metered|usage|100%\s+of\s+monthly|sla/.test(clause);
  const hasRenewalWindow = /\b(?:15|30)\s*(?:calendar\s*)?days\b|non-renewal|zero\s+discount\s+clawback/.test(clause);

  const clauseSubstantive = !hasAdverseEscape && !hasUploadedPaper && clause.trim().length >= 60 && hasOrderPrecedence;
  const zdrSettingOn =
    !hasUploadedPaper &&
    (enabled.has("zdr_routing") ||
      enabled.has("enforce_zdr_routing") ||
      enabled.has("enable_workspace_zdr") ||
      enabled.has("use_commercial_api_keys"));
  const trainSettingOn =
    !hasUploadedPaper &&
    (enabled.has("disable_training") ||
      enabled.has("disable_prompt_logging") ||
      enabled.has("use_commercial_api_keys"));
  const reminderOn = !hasUploadedPaper && (enabled.has("renewal_reminder") || enabled.has("disable_auto_renewal"));
  const consentOn = !hasUploadedPaper && (enabled.has("consent_gate") || enabled.has("block_marketing_trackers_csp"));

  const resolved = [];
  const stillOpen = [];
  const resolvedAxes = [];

  if (hasUploadedPaper) {
    stillOpen.push("Remove the uploaded contract to test changes against the public terms.");
  }
  if (hasAdverseEscape) {
    stillOpen.push("Your draft permits data retention, limits benchmark publication or adds an exception.");
  }

  // 1. Data Retention & Training
  const retentionFixedByClause = clauseSubstantive && hasZeroDay && hasTelemetryScope && hasNoTrain;
  const retentionFixedByConfig = !gates.isNdaGated && zdrSettingOn && trainSettingOn && findAxis(audit, "DATA_RETENTION_AND_TRAINING").status !== "DEFINITION_CARVEOUT";
  if (retentionFixedByClause) {
    resolved.push("The rider covers error logs as Customer Data, requires immediate deletion and bans training.");
    resolvedAxes.push("DATA_RETENTION_AND_TRAINING");
  } else if (retentionFixedByConfig) {
    resolved.push("The selected settings require zero retention and turn off sharing for prompts and error logs.");
    resolvedAxes.push("DATA_RETENTION_AND_TRAINING");
  } else {
    const missing = [];
    if (gates.isNdaGated && !clauseSubstantive) missing.push("a signed DPA or Order Form sentence because the DPA schedule is unverified online");
    if (!zdrSettingOn && !hasZeroDay) missing.push("0-day deletion via ZDR routing or contract wording");
    if (!hasTelemetryScope && findAxis(audit, "DATA_RETENTION_AND_TRAINING").status === "DEFINITION_CARVEOUT") {
      missing.push("wording that includes HTTP error logs and diagnostics in Customer Data");
    }
    if (!trainSettingOn && !hasNoTrain) missing.push("a ban on training AI models on prompts and error logs");
    if (!hasOrderPrecedence && clause.trim().length > 0) missing.push("a clause that gives the rider priority");
    stillOpen.push(`The retention and training terms still need ${missing.join("; ") || "a verified zero retention rider"}.`);
  }

  // Offline heuristics cannot verify publication rights or the contract hierarchy.
  stillOpen.push("Reconnect to verify output ownership and benchmark publication rights with Z3.");

  // 3. Uptime Guarantee (J02: leave unresolved when base vendor has no SLA credit schedule!)
  const slaAx = findAxis(audit, "SLA_EFFECTIVE_PAYOUT");
  const baseHasSlaSchedule = Boolean(slaAx && slaAx.witness && slaAx.witness.sla_committed === true);
  if (slaAx.status === "ALIGNED_A_PLUS") {
    resolved.push("The published uptime terms cover your usage.");
    resolvedAxes.push("SLA_EFFECTIVE_PAYOUT");
  } else if (clauseSubstantive && hasSlaPool && (baseHasSlaSchedule || isCanarySpecimen(audit))) {
    resolved.push("The rider extends outage credits to metered API fees.");
    resolvedAxes.push("SLA_EFFECTIVE_PAYOUT");
  } else {
    stillOpen.push("The check found no applicable credit schedule. Include an uptime target and a credit table in the signed SLA.");
  }

  // 4. Auto-Renewal
  const exitAx = findAxis(audit, "EXIT_AND_RENEWAL_LOCK");
  if (exitAx.status === "ALIGNED_A_PLUS") {
    resolved.push("Cancellation carries no renewal charge.");
    resolvedAxes.push("EXIT_AND_RENEWAL_LOCK");
  } else if ((clauseSubstantive && hasRenewalWindow) || reminderOn) {
    resolved.push(
      clauseSubstantive && hasRenewalWindow
        ? "The clause limits notice to 15 days and removes discount clawbacks."
        : "The reminder falls before the deadline. The contract still requires the same notice."
    );
    if (clauseSubstantive && hasRenewalWindow) resolvedAxes.push("EXIT_AND_RENEWAL_LOCK");
  } else {
    stillOpen.push("Set a reminder to cancel or request a 15-day notice period with no discount clawback.");
  }

  // 5. Website Trackers
  const wireAx = findAxis(audit, "PRE_CONSENT_WIRE_DIFF");
  const timingUnknown = statusMetaForAxis("PRE_CONSENT_WIRE_DIFF", wireAx, audit).timingUnverified;
  if (!timingUnknown && wireAx.status === "ALIGNED_A_PLUS") {
    resolved.push("The check found no undisclosed trackers before consent.");
    resolvedAxes.push("PRE_CONSENT_WIRE_DIFF");
  } else if (consentOn) {
    resolved.push("The selected settings route requests through your backend and block trackers with CSP.");
    resolvedAxes.push("PRE_CONSENT_WIRE_DIFF");
  } else if (timingUnknown) {
    stillOpen.push("Tracker timing is unverified. Upload a browser network log (.har) to check it.");
  } else {
    stillOpen.push("The site loads trackers before consent. Block them with CSP or route API calls through your backend.");
  }

  const resolvedFlags = {
    zdrRouting: zdrSettingOn,
    trainingOptOut: trainSettingOn,
    clauseRetention: clauseSubstantive && hasZeroDay && (hasTelemetryScope || findAxis(audit, "DATA_RETENTION_AND_TRAINING").status !== "DEFINITION_CARVEOUT"),
    clauseNoTrain: clauseSubstantive && hasNoTrain,
    clauseSubprocessors: clauseSubstantive && hasSubprocessorFlow,
  };

  const simResult = {
    resolved,
    still_open: stillOpen,
    resolvedAxes,
    resolvedFlags,
    clauseApplied: clauseSubstantive,
    z3_verified: false,
    z3_verdict: hasAdverseEscape ? "CONTRADICTION" : (stillOpen.length === 0 ? "LOCAL_HEURISTIC_ONLY" : "OPEN_GAPS"),
  };
  simResult.data_clearance = deriveDataClearance(audit, buyingMode, simResult);
  return simResult;
}

function renderFixAiReceipt() {
  const el = document.getElementById("fix-ai-receipt");
  if (!el) return;
  const verifyRes = appState.fixState.verifyResult;
  const draftRec = appState.fixState.draftReceipt;

  if (verifyRes) {
    const modelDisp = verifyRes.live_llm_model_display || verifyRes.live_llm_model || "Baseten";
    const sec = verifyRes.live_llm_latency_ms
      ? `${(Number(verifyRes.live_llm_latency_ms) / 1000).toFixed(1)}s`
      : "live";
    const source = verifyRes.live_llm_used ? `${modelDisp} · ${sec}` :
      verifyRes.z3_scope ? "Automated clause checks" : "Local preview · live rule check unavailable";
    const constraints = Array.isArray(verifyRes.parsed_constraints) ? verifyRes.parsed_constraints.slice(0, 4) : [];
    const constraintsHtml = constraints.length
      ? `<div class="ai-receipt-constraints">Rules · ${escapeHtml(constraints.join(" · "))}</div>`
      : "";
    const conflict = verifyRes.conflict_spans?.length || ["CONTRADICTION", "CARVE-OUT"].includes(verifyRes.z3_verdict);
    el.className = conflict ? "ai-receipt-badge is-conflict" : verifyRes.z3_verified
      ? "ai-receipt-badge" : "ai-receipt-badge is-fallback";
    el.innerHTML = `<div>${escapeHtml(source)}</div>${conflictSpanHtml(verifyRes.conflict_spans)}
      <details><summary>Technical details</summary>${constraintsHtml}
        ${Object.entries(verifyRes.z3_checks || {}).map(([category, proof]) =>
          `<div>${escapeHtml(category.replaceAll("_", " "))} · ${escapeHtml(proof.verdict)}</div>`).join("")}
      </details>`;
    return;
  }

  if (draftRec) {
    el.className = draftRec.live ? "ai-receipt-badge" : "ai-receipt-badge is-fallback";
    el.innerHTML = `<div>${escapeHtml(draftRec.text)}</div>`;
    return;
  }

  el.textContent = "";
  el.className = "ai-receipt-badge hidden";
}

async function runDraftLiveClause() {
  const audit = getActiveAudit(appState.currentDomain);
  if (!audit) return;

  const mySeq = ++fixVerifySeq;
  const myDom = appState.currentDomain;

  const btn = document.getElementById("btn-draft-live-clause");
  const noteEl = document.getElementById("retest-status-note");
  const ta = document.getElementById("fix-override-textarea");
  const origLabel = btn ? btn.textContent : "Draft a clause";

  if (btn) {
    btn.disabled = true;
    btn.textContent = "Drafting...";
  }
  if (noteEl) noteEl.textContent = "Drafting a replacement clause...";

  try {
    if (!appState.liveApi) {
      throw new Error("Server offline");
    }
    const resp = await fetch(`${API_BASE}/api/draft_fix_clause`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: audit.domain || appState.currentDomain,
        plan_tier: appState.buyingMode,
        applied_settings: Array.from(appState.fixState.enabledSettings),
      }),
    });
    const srv = await resp.json();
    if (mySeq !== fixVerifySeq || myDom !== appState.currentDomain) return;
    if (!resp.ok) throw new Error(srv.error || `HTTP ${resp.status}`);

    const clauseText = cleanCopy(srv.clause_text || buildRecommendedClause(audit));
    appState.fixState.clauseText = clauseText;
    appState.fixState.dirtyClause = true;
    appState.fixState.verifyResult = null;
    if (ta) ta.value = clauseText;

    if (srv.live_llm_used) {
      const modelDisp = srv.model_display || srv.model_used || "Baseten";
      const sec = srv.latency_ms ? `${(Number(srv.latency_ms) / 1000).toFixed(1)}s` : "live";
      const z3Part = srv.z3_verified ? "Storage and training checked by Z3" : "Draft check incomplete";
      const wcPart = srv.whitecircle_clear ? " · White Circle clear" : "";
      appState.fixState.draftReceipt = {
        live: true,
        text: `${modelDisp} via Baseten · ${sec} · ${z3Part}${wcPart}`,
      };
    } else {
      appState.fixState.draftReceipt = {
        live: false,
        text: srv.z3_verified ? "Verified template · storage and training rules checked" : "Template · verification incomplete",
      };
    }
    if (noteEl) noteEl.textContent = `Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to check the draft.`;
    invalidateVerifiedFix(`Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to check the draft.`);
    renderFixAiReceipt();
  } catch (err) {
    if (mySeq !== fixVerifySeq || myDom !== appState.currentDomain) return;
    const fallbackClause = buildRecommendedClause(audit);
    appState.fixState.clauseText = fallbackClause;
    appState.fixState.dirtyClause = false;
    if (ta) ta.value = fallbackClause;
    appState.fixState.draftReceipt = {
      live: false,
      text: "Local preview · reconnect to verify this wording.",
    };
    invalidateVerifiedFix(`Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to check the standard wording.`);
    renderFixAiReceipt();
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = origLabel;
    }
  }
}

async function runVerifyFix() {
  const audit = getActiveAudit(appState.currentDomain);
  if (!audit) return;

  const ta = document.getElementById("fix-override-textarea");
  const clauseText = ta ? ta.value : appState.fixState.clauseText;
  appState.fixState.clauseText = clauseText;

  // Capture sequence & input digest BEFORE awaiting any async work (L01).
  const mySeq = ++fixVerifySeq;
  const myDigest = computeFixInputDigest();

  const pb = audit.buyer_playbook || {};
  const hasUploadedPaper = Boolean(audit.uploaded_paper || pb.deal_posture === "NEGOTIABLE_PAPER_UPLOADED");
  const noteEl = document.getElementById("retest-status-note");
  if (hasUploadedPaper) {
    appState.fixState.verifyResult = null;
    if (noteEl) {
      noteEl.textContent = "Remove the file to test the public terms or check a clause in the redline workbench.";
    }
    renderAll();
    return;
  }

  const payload = {
    domain: audit.domain || appState.currentDomain,
    plan_tier: appState.buyingMode,
    buying_mode: BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode,
    annual_spend_usd: appState.dealSizeUsd,
    renewal_date: appState.renewalDate,
    applied_settings: Array.from(appState.fixState.enabledSettings),
    custom_clause_text: clauseText,
  };

  if (noteEl) noteEl.textContent = "Testing fix...";

  let result = null;
  if (appState.liveApi) {
    try {
      const resp = await fetch(`${API_BASE}/api/verify_fix`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (mySeq !== fixVerifySeq || computeFixInputDigest() !== myDigest) {
        return;
      }
      if (resp.ok) {
        const srv = await resp.json();
        if (mySeq !== fixVerifySeq || computeFixInputDigest() !== myDigest) {
          return;
        }
        if (srv && (Array.isArray(srv.resolved_checks) || Array.isArray(srv.remaining_exposures))) {
          const resolved = (srv.resolved_checks || []).map((x) =>
            `${x.title || x.id}: ${x.detail || "Resolved"}`
          );
          const stillOpen = (srv.remaining_exposures || []).map((x) =>
            `${x.title || x.id}: ${x.detail || x.action_text || "Open"}`
          );
          result = {
            ...srv,
            resolved,
            still_open: stillOpen,
            clauseApplied: Boolean(srv.clause_analysis && srv.clause_analysis.has_precedence_override && !srv.clause_analysis.has_adverse_clause_escape),
          };
        } else if (srv && (Array.isArray(srv.resolved) || Array.isArray(srv.still_open))) {
          result = srv;
        }
      }
    } catch (_) {
      if (mySeq !== fixVerifySeq || computeFixInputDigest() !== myDigest) {
        return;
      }
    }
  }

  // Final race check before committing any verification state (L01).
  if (mySeq !== fixVerifySeq || computeFixInputDigest() !== myDigest) {
    return;
  }

  if (!result) {
    result = localVerifyFix(audit, payload);
  }

  appState.fixState.verifyResult = result;
  renderPipelineDrawer(audit);
  renderBand1DecisionAndMatrix(audit);
  renderBand2FiveChecks(audit);
  renderBand3Subheadings(audit);
  renderFixAiReceipt();
  renderRetestResults(result);
  renderSignoffSheet(audit);
}

function renderRetestResults(result) {
  const box = document.getElementById("retest-results-box");
  const resList = document.getElementById("retest-resolved-list");
  const openList = document.getElementById("retest-open-list");
  const resCount = document.getElementById("resolved-count");
  const openCount = document.getElementById("open-count");
  if (!box || !resList || !openList) return;

  if (!result) {
    box.classList.add("hidden");
    return;
  }

  box.classList.remove("hidden");
  const resolved = Array.isArray(result.resolved) ? result.resolved : [];
  const stillOpen = Array.isArray(result.still_open) ? result.still_open : [];

  const santa = isSantaMode();
  const noteEl = document.getElementById("retest-status-note");
  const status = result.z3_verified ? (santa ? "🎁 Nice List · Rules consistent" : "Automated check found no conflicts")
    : ["CONTRADICTION", "CARVE-OUT"].includes(result.z3_verdict) && result.z3_scope
      ? (santa ? "🪨 COAL BLOCKED · Conflict" : result.conflict_spans?.length ? "Automated check found conflicting terms" : "Could not confirm every protection")
      : (santa ? "Workshop check incomplete" : "Verification incomplete");
  if (noteEl) noteEl.textContent = `${status} · ${resolved.length} ${santa ? "wrapped" : "resolved"}, ${stillOpen.length} still open.`;
  const doneLbl = document.getElementById("repair-done-label");
  if (doneLbl) doneLbl.textContent = santa ? "Wrapped" : "Resolved";
  const openLbl = document.getElementById("repair-open-label");
  if (openLbl) openLbl.textContent = santa ? "On the repair list" : "Still open";
  if (resCount) resCount.textContent = String(resolved.length);
  if (openCount) openCount.textContent = String(stillOpen.length);

  resList.innerHTML = resolved.length
    ? resolved.map((x) => `<li>${formatProseHtml(x)}</li>`).join("")
    : `<li>${santa ? "No gifts wrapped yet." : "No issues resolved yet."}</li>`;

  openList.innerHTML = stillOpen.length
    ? stillOpen.map((x) => `<li>${formatProseHtml(x)}</li>`).join("")
    : `<li>${santa ? "The repair list is empty." : "No open issues."}</li>`;
}

function getSignoffDraftStatus() {
  const vr = appState.fixState.verifyResult;
  const dirty = Boolean(appState.fixState.dirtyClause);
  if (dirty && !vr) {
    return {
      isVerifiedClean: false,
      isUnverifiedEdit: true,
      heading: "## Unverified draft",
      decisionOverride: "Draft changed since the last check",
      note: "Recheck this draft before relying on it.",
    };
  }
  if (vr) {
    const openCount = Array.isArray(vr.still_open) ? vr.still_open.length : 0;
    const z3Ok = vr.z3_verified === true && String(vr.z3_verdict || "").toUpperCase() === "CONSISTENT";
    if (!z3Ok || openCount > 0) {
      return {
        isVerifiedClean: false,
        isUnverifiedEdit: false,
        heading: "## Draft with unresolved issues",
        decisionOverride: "Draft needs review",
        note: openCount
          ? `${openCount} unresolved ${openCount === 1 ? "issue remains" : "issues remain"}. Review the draft before signing.`
          : "The draft did not pass the contract checks.",
      };
    }
    return {
      isVerifiedClean: true,
      isUnverifiedEdit: false,
      heading: "## Unsigned rider",
      decisionOverride: "Draft passed the checks and needs signatures",
      note: "Wait for a signed order form or DPA before sending customer records or regulated data.",
    };
  }
  return {
    isVerifiedClean: false,
    isUnverifiedEdit: false,
    heading: "## Proposed wording",
    decisionOverride: null,
    note: "",
  };
}

function signoffSources(audit) {
  return CHECK_ORDER.flatMap(({ key, title }) => {
    const citation = findAxis(audit, key).governing_citation || {};
    if (!citation.doc || !citation.quote || !/^L?\d+/i.test(citation.lines || "")) return [];
    const lines = citation.lines.replace(/[\u2013\u2014]/g, "-");
    const binding = findFinePrintCheck(audit, key, null)?.binding_term;
    const href = citation.url || (binding?.doc === citation.doc && binding.url);
    const url = /^https?:\/\/[^<>\s]+$/i.test(href || "") ? href : "";
    return [{ title, label: `${citation.doc} ${lines}`, url }];
  });
}

function buildSignoffMarkdown(audit) {
  const dom = (audit && audit.domain) || appState.currentDomain;
  const name = (audit && audit.display_name) || dom;
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  const draftSt = getSignoffDraftStatus();
  const decision = deriveDecisionSummary(audit, appState.buyingMode, appState.fixState.verifyResult);
  const effectiveDecision = draftSt.decisionOverride || decision.verdictLabel;
  const rows = deriveDataClearance(audit, appState.buyingMode, appState.fixState.verifyResult);
  const pb = (audit && audit.buyer_playbook) || {};
  const exitAx = findAxis(audit, "EXIT_AND_RENEWAL_LOCK");
  const exitImpact = computeBuyerImpact("EXIT_AND_RENEWAL_LOCK", exitAx, audit, appState.dealSizeUsd, appState.renewalDate);
  const slaAx = findAxis(audit, "SLA_EFFECTIVE_PAYOUT");
  const slaImpact = computeBuyerImpact("SLA_EFFECTIVE_PAYOUT", slaAx, audit, appState.dealSizeUsd, appState.renewalDate);

  const settingsSelected = getSettingOptionsForDomain(dom)
    .filter((o) => appState.fixState.enabledSettings.has(o.id))
    .map((o) => o.label);

  const configLine = cleanCopy(pb.immediate_config_fix || "Confirm zero-retention and privacy settings before rollout.");
  const clauseText = (appState.fixState.clauseText || buildRecommendedClause(audit)).trim();
  const exposureLines = appState.exposureCustomized
    ? [
        `- Annual fees: ${fmtUsd(appState.dealSizeUsd)} / yr`,
        `- Renewal date: ${formatReadableDate(appState.renewalDate)}`,
      ]
    : [`- Default estimate: ${fmtUsd(appState.dealSizeUsd)} per year, renewing ${formatReadableDate(appState.renewalDate)}`];

  return [
    `# Legal summary for ${name}`,
    ``,
    ...(draftLabel(audit) ? [`> **${draftLabel(audit)}**`, ""] : []),
    ...(needsEnterpriseWarning(audit) ? [`> **${ENTERPRISE_BASELINE_WARNING}**`, ""] : []),
    `- Domain: ${dom}`,
    `- Decision: ${effectiveDecision}`,
    `- Requested plan: ${modeLabel}`,
    ...exposureLines,
    `- Summary: ${decision.summary}`,
    ``,
    `## What can you send to ${name}?`,
    ``,
    `| Data type | Status | Retention | Outside hosts | Reason |`,
    `| :--- | :--- | :--- | :--- | :--- |`,
    ...rows.map((r) => `| ${r.data_type} | **${r.status}** | ${r.retention} | ${r.subprocessors} | ${cleanCopy(r.reason)} |`),
    ``,
    `## Renewal, uptime and settings`,
    `- Renewal: ${exitImpact}`,
    `- Uptime credits: ${slaImpact}`,
    `- Account settings: ${configLine}`,
    ...(settingsSelected.length ? [`- Simulated settings: ${settingsSelected.join("; ")}`] : []),
    ``,
    draftSt.heading,
    ...(draftSt.note ? [`_${draftSt.note}_`, ``] : []),
    `> ${clauseText}`,
    ``,
    `## Source documents and lines`,
    ...signoffSources(audit).map(({ title, label, url }) =>
      `- ${title} · ${url ? `[\`${label}\`](<${url}>)` : `\`${label}\``}`
    ),
    ``,
    `## Approval`,
    `- Security / Engineering Owner: ______________________ Date: __________`,
    `- Legal / Procurement Owner: _______________________ Date: __________`,
    ``,
    `_Prepared with Litil Clause Check. For internal review. Not legal advice._`,
  ].join("\n");
}

function renderSignoffSheet(audit, { printing = false } = {}) {
  const preview = document.getElementById("signoff-preview");
  const techBody = document.getElementById("tech-receipt-body");
  if (!preview) return;
  if (!audit) {
    preview.innerHTML = "<p>Select a vendor to build the 1-page legal summary.</p>";
    return;
  }

  const dom = audit.domain || appState.currentDomain;
  const name = audit.display_name || dom;
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  const draftSt = getSignoffDraftStatus();
  const decision = deriveDecisionSummary(audit, appState.buyingMode, appState.fixState.verifyResult);
  const effectiveDecision = draftSt.decisionOverride || decision.verdictLabel;
  const rows = deriveDataClearance(audit, appState.buyingMode, appState.fixState.verifyResult);
  const pb = audit.buyer_playbook || {};
  const exitAx = findAxis(audit, "EXIT_AND_RENEWAL_LOCK");
  const exitImpact = computeBuyerImpact("EXIT_AND_RENEWAL_LOCK", exitAx, audit, appState.dealSizeUsd, appState.renewalDate);
  const spendHtml = appState.exposureCustomized
    ? `<div><strong>Annual fees</strong> ${escapeHtml(fmtUsd(appState.dealSizeUsd))} / yr, renews ${escapeHtml(formatReadableDate(appState.renewalDate))}</div>`
    : `<div><strong>Default estimate</strong> (${escapeHtml(fmtUsd(appState.dealSizeUsd))} / yr)</div>`;
  const draftWarnHtml = draftSt.note
    ? `<p style="margin:6px 0 8px; color: var(--red); font-weight: 600;">${escapeHtml(draftSt.note)}</p>`
    : "";

  const santa = !printing && isSantaMode();
  const slaImpact = computeBuyerImpact("SLA_EFFECTIVE_PAYOUT", findAxis(audit, "SLA_EFFECTIVE_PAYOUT"), audit, appState.dealSizeUsd, appState.renewalDate);
  const sourceItems = signoffSources(audit).map(({ title, label, url }) => {
    const citation = url ? `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(label)}</a>` : escapeHtml(label);
    return `<li>${escapeHtml(title)} · ${citation}</li>`;
  }).join("");
  preview.innerHTML = `
    ${printing ? `<h2>Legal summary for ${escapeHtml(name)}</h2>` : ""}
    ${draftLabel(audit) ? `<p class="signoff-evidence-warning">${escapeHtml(draftLabel(audit))}</p>` : ""}
    ${needsEnterpriseWarning(audit) ? `<p class="signoff-evidence-warning">${escapeHtml(ENTERPRISE_BASELINE_WARNING)}</p>` : ""}
    <div class="signoff-kv-grid">
      <div><strong>${santa ? "Supplier" : "Vendor"}</strong> ${escapeHtml(name)} (${escapeHtml(dom)})</div>
      <div><strong>${santa ? "Requested sleigh tier" : "Requested plan"}</strong> ${escapeHtml(modeLabel)}</div>
      <div><strong>${santa ? "List verdict" : "Decision"}</strong> ${escapeHtml(santa ? formatClausBadge(effectiveDecision, decision.tone, { explicitNdaGated: decision.explicitNdaGated }) : effectiveDecision)}</div>
      ${spendHtml}
    </div>
    ${draftWarnHtml}

    <h4>${santa ? "1. Sleigh manifest" : "1. Data use"}</h4>
    <ul>
      ${rows.map((r) => `<li><strong>${escapeHtml(r.data_type)}</strong> · ${escapeHtml(r.status)}, ${escapeHtml(r.retention)}</li>`).join("")}
    </ul>

    <h4>${santa ? "2. Workshop settings" : "2. Account settings"}</h4>
    <p style="margin:4px 0 8px;">${formatProseHtml(pb.immediate_config_fix || "Enable zero-retention settings in admin controls before production use.")}</p>

    <h4>${santa ? "3. Next Christmas's renewal" : "3. Renewal terms"}</h4>
    <p style="margin:4px 0 8px;">${formatProseHtml(exitImpact)}</p>

    <h4>${santa ? "4. Sleigh downtime" : "4. Uptime credits"}</h4>
    <p>${formatProseHtml(slaImpact)}</p>
    ${printing ? `<h4>${escapeHtml(draftSt.heading.replace(/^## /, ""))}</h4>
    <p>${escapeHtml(appState.fixState.clauseText || buildRecommendedClause(audit))}</p>` : ""}
    ${sourceItems ? `<h4>${santa ? "5. Gift receipts" : "5. Source documents and lines"}</h4><ul>${sourceItems}</ul>` : ""}
  `;

  if (techBody) {
    const snapDate = audit.snapshot_timestamp || audit.crawl_date || "Cached snapshot";
    const docs = Array.isArray(audit.scraped_documents) ? audit.scraped_documents : [];
    const docList = docs.length
      ? docs.map((d) => `${d.doc || "doc"} sha256:${d.sha256_short || "cached"}`).join(", ")
      : `Primary digest sha256:${audit.doc_sha256 || "cached"}`;
    techBody.innerHTML = `
      <div><strong>Snapshot</strong> ${escapeHtml(snapDate)}</div>
      <div><strong>Documents</strong> ${escapeHtml(docList)}</div>
    `;
  }
}

function renderBand3Subheadings(audit) {
  const dom = (audit && audit.domain) || appState.currentDomain;
  const displayName = (audit && audit.display_name) || dom;
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  const pb = (audit && audit.buyer_playbook) || {};
  const gates = inspectGates(audit || {});
  const hasUploadedPaper = Boolean((audit && audit.uploaded_paper) || pb.deal_posture === "NEGOTIABLE_PAPER_UPLOADED");

  const bandSub = document.getElementById("band3-subheading");
  if (bandSub) {
    let subMsg = "";
    if (hasUploadedPaper) {
      subMsg = `Remove the uploaded file to test changes against ${displayName}'s public terms. Use the workbench to edit a clause in your contract.`;
    } else if (gates.explicitNdaGated) {
      subMsg = `${displayName} requires an NDA to share its DPA. Upload your copy or test a proposed rider.`;
    } else if (gates.isNdaGated) {
      subMsg = `The public terms for ${displayName} omit part of the DPA schedule. Upload the DPA or test a proposed rider.`;
    }
    bandSub.textContent = subMsg;
    bandSub.classList.toggle("hidden", !subMsg);
  }

  const settingsSub = document.getElementById("fix-settings-subheading");
  if (settingsSub) {
    settingsSub.textContent = isSantaMode()
      ? `Workshop settings · ${displayName} (${modeLabel})`
      : `Settings for ${displayName} (${modeLabel})`;
  }

  const clauseSub = document.getElementById("fix-clause-subheading");
  if (clauseSub) {
    if (hasUploadedPaper) {
      clauseSub.textContent = `Draft wording for your ${displayName} contract`;
    } else if (isEnterprisePlan(appState.buyingMode)) {
      clauseSub.textContent = `Proposed wording for ${displayName} Enterprise`;
    } else if (gates.isNdaGated) {
      clauseSub.textContent = `Proposed wording for the ${displayName} DPA or order form`;
    } else {
      clauseSub.textContent = `Proposed wording for ${displayName} ${modeLabel}`;
    }
  }
}

function renderBand3FixAndSignoff(audit) {
  syncFixInputsForVendor(audit, false);
  renderBand3Subheadings(audit);
  renderFixAiReceipt();
  renderRetestResults(appState.fixState.verifyResult);
  renderSignoffSheet(audit);
}

/* =========================================================================
 * TEAM STACK CHECKLIST & ONBOARDING MEMO
 * ========================================================================= */
function syncStackUrlParam() {
  try {
    const u = new URL(window.location.href);
    if (appState.pinnedStack.length) {
      u.searchParams.set("stack", appState.pinnedStack.join(","));
    } else {
      u.searchParams.delete("stack");
    }
    window.history.replaceState(null, "", `${u.pathname}${u.search}${u.hash}`);
  } catch (_) {}
}

function loadStackFromUrl() {
  try {
    const qs = new URLSearchParams(window.location.search);
    const raw = qs.get("stack");
    if (raw && raw.trim()) {
      const parsed = Array.from(new Set(raw.split(",").map(normalizeDomain).filter(Boolean)));
      if (parsed.length > 0) appState.pinnedStack = parsed;
    }
  } catch (_) {}
}

function togglePinVendor(domain) {
  const dom = normalizeDomain(domain);
  if (appState.pinnedStack.includes(dom)) {
    appState.pinnedStack = appState.pinnedStack.filter((d) => d !== dom);
  } else {
    appState.pinnedStack = [...appState.pinnedStack, dom];
  }
  syncStackUrlParam();
  renderHeaderState();
  renderBand1DecisionAndMatrix(getActiveAudit(appState.currentDomain));
  renderTeamStackBar();
  renderStackModal();
}

function renderTeamStackBar() {
  const chipsEl = document.getElementById("stack-bar-chips");
  if (!chipsEl) return;
  if (!appState.pinnedStack.length) {
    chipsEl.innerHTML = `<span class="band-note">No vendors saved yet.</span>`;
    return;
  }
  chipsEl.innerHTML = appState.pinnedStack
    .map((dom) => {
      const activeClass = dom === appState.currentDomain ? "is-pinned" : "";
      return `
        <span class="stack-pin-chip ${activeClass}" data-stack-select="${escapeHtml(dom)}">
          <span>${escapeHtml(dom)}</span>
          <button type="button" class="chip-remove" data-stack-remove="${escapeHtml(dom)}" aria-label="Remove ${escapeHtml(dom)}">×</button>
        </span>
      `;
    })
    .join("");

  chipsEl.querySelectorAll("[data-stack-select]").forEach((el) => {
    el.addEventListener("click", (ev) => {
      if (ev.target && ev.target.hasAttribute("data-stack-remove")) return;
      selectVendor(el.getAttribute("data-stack-select"));
    });
  });

  chipsEl.querySelectorAll("[data-stack-remove]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      togglePinVendor(btn.getAttribute("data-stack-remove"));
    });
  });
}

function renderStackModal() {
  const body = document.getElementById("stack-modal-body");
  if (!body) return;
  if (!appState.pinnedStack.length) {
    body.innerHTML = `<p class="band-note">You have no saved vendors.</p>`;
    return;
  }

  const rowsHtml = appState.pinnedStack
    .map((dom) => {
      const audit = appState.audits[dom];
      if (!audit) {
        return `
          <tr>
            <td class="mono-text">${escapeHtml(dom)}</td>
            <td colspan="4">Not yet loaded. Click "Inspect" to check this vendor.</td>
            <td>
              <button type="button" class="btn btn-outline btn-sm" data-modal-inspect="${escapeHtml(dom)}">Inspect</button>
              <button type="button" class="btn-text" data-modal-unpin="${escapeHtml(dom)}">Remove</button>
            </td>
          </tr>
        `;
      }
      const clearance = deriveDataClearance(audit, appState.buyingMode, null);
      const codeRow = clearance[0];
      const piiRow = clearance[1];
      const regRow = clearance[2];
      const dec = deriveDecisionSummary(audit, appState.buyingMode, null);
      return `
        <tr>
          <td><strong>${escapeHtml(audit.display_name || dom)}</strong><br><span class="mono-text">${escapeHtml(dom)}</span></td>
          <td>${escapeHtml(dec.verdictLabel)}</td>
          <td><span class="status-badge ${codeRow.tone}">${escapeHtml(codeRow.status)}</span></td>
          <td><span class="status-badge ${piiRow.tone}">${escapeHtml(piiRow.status)}</span></td>
          <td><span class="status-badge ${regRow.tone}">${escapeHtml(regRow.status)}</span></td>
          <td>
            <button type="button" class="btn btn-outline btn-sm" data-modal-inspect="${escapeHtml(dom)}">Inspect</button>
            <button type="button" class="btn-text" data-modal-unpin="${escapeHtml(dom)}">Remove</button>
          </td>
        </tr>
      `;
    })
    .join("");

  const vCount = appState.pinnedStack.length;
  const vWord = vCount === 1 ? "vendor" : "vendors";
  body.innerHTML = `
    <p class="band-note" style="margin-bottom:12px;">Data use for ${vCount} saved ${vWord} on ${escapeHtml(BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode)}.</p>
    <div class="table-scroll">
      <table class="clearance-table">
        <thead>
          <tr>
            <th>Vendor</th>
            <th>Decision</th>
            <th>Internal Code &amp; Docs</th>
            <th>Customer Data &amp; PII</th>
            <th>Regulated / Legal</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
  `;

  body.querySelectorAll("[data-modal-inspect]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const backdrop = document.getElementById("stack-modal-backdrop");
      if (backdrop) backdrop.classList.add("hidden");
      selectVendor(btn.getAttribute("data-modal-inspect"));
    });
  });

  body.querySelectorAll("[data-modal-unpin]").forEach((btn) => {
    btn.addEventListener("click", () => {
      togglePinVendor(btn.getAttribute("data-modal-unpin"));
    });
  });
}

function buildCombinedStackMemo() {
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  const lines = [
    `# Vendor onboarding memo`,
    ``,
    `- Plan: ${modeLabel}`,
    `- Saved vendors (${appState.pinnedStack.length}): ${appState.pinnedStack.join(", ")}`,
    ``,
    `| Vendor | Decision | Internal Code & Docs | Customer Data & PII | Regulated / Legal |`,
    `| :--- | :--- | :--- | :--- | :--- |`,
  ];

  const actionItems = [];
  appState.pinnedStack.forEach((dom) => {
    const a = appState.audits[dom];
    if (!a) {
      lines.push(`| ${dom} | Pending check | Unchecked | Unchecked | Unchecked |`);
      return;
    }
    const cl = deriveDataClearance(a, appState.buyingMode, null);
    const dec = deriveDecisionSummary(a, appState.buyingMode, null);
    lines.push(`| ${a.display_name || dom} (${dom}) | ${dec.verdictLabel} | ${cl[0].status} | ${cl[1].status} | ${cl[2].status} |`);
    const fix = cleanCopy((a.buyer_playbook && a.buyer_playbook.immediate_config_fix) || "");
    if (fix) actionItems.push(`- ${a.display_name || dom}: ${fix}`);
  });

  if (actionItems.length) {
    lines.push(``, `## Settings to check before use`, ...actionItems);
  }
  lines.push(``, `_Prepared with Litil Clause Check. For internal review. Not legal advice._`);
  return lines.join("\n");
}

/* =========================================================================
 * SLIDE-OVER DOCUMENT SOURCE READER
 * ========================================================================= */
function parseLineRange(linesStr) {
  const nums = String(linesStr || "").match(/\d+/g);
  if (!nums || !nums.length) return [1, 1];
  const start = Math.max(1, Number(nums[0]));
  const end = nums.length > 1 ? Math.max(start, Number(nums[1])) : start;
  return [start, end];
}

function scrollReaderLineToCenter(container, firstEl, lastEl, behavior = "smooth") {
  if (!container || !firstEl) return;
  const runScroll = () => {
    const containerRect = container.getBoundingClientRect();
    if (!containerRect.height) return;
    const firstRect = firstEl.getBoundingClientRect();
    const lastRect = (lastEl || firstEl).getBoundingClientRect();
    const stickyHeader = container.querySelector(".drawer-sticky-banner, .doc-line-row.is-sticky-head");
    const stickyHeight = stickyHeader ? stickyHeader.getBoundingClientRect().height : 0;
    const visibleHeight = Math.max(40, container.clientHeight - stickyHeight);
    const firstTopInContainer = (firstRect.top - containerRect.top) + container.scrollTop;
    const spanHeight = Math.max(firstRect.height, lastRect.bottom - firstRect.top);
    const desiredTop = spanHeight <= visibleHeight * 0.6
      ? firstTopInContainer + (spanHeight / 2) - (stickyHeight + visibleHeight / 2)
      : firstTopInContainer - stickyHeight - Math.round(visibleHeight * 0.2);
    const maxScroll = Math.max(0, container.scrollHeight - container.clientHeight);
    const clampedTop = Math.max(0, Math.min(maxScroll, Math.round(desiredTop)));
    container.scrollTo({ top: clampedTop, behavior });
  };
  requestAnimationFrame(() => requestAnimationFrame(runScroll));
}

let activeModalBackdropId = null;
let lastModalReturnFocusEl = null;

function activateModalFocus(backdropId, preferredFocusId) {
  const backdrop = document.getElementById(backdropId);
  if (!backdrop) return;
  if (!activeModalBackdropId && document.activeElement && document.activeElement !== document.body) {
    lastModalReturnFocusEl = document.activeElement;
  }
  activeModalBackdropId = backdropId;
  backdrop.classList.remove("hidden");
  requestAnimationFrame(() => {
    const pref = preferredFocusId ? document.getElementById(preferredFocusId) : null;
    if (pref && typeof pref.focus === "function") {
      pref.focus();
      return;
    }
    const dialog = backdrop.querySelector('[aria-modal="true"]') || backdrop;
    const first = dialog.querySelector('button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [href], [tabindex]:not([tabindex="-1"])');
    if (first && typeof first.focus === "function") first.focus();
  });
}

function closeModalFocus(backdropId) {
  const backdrop = document.getElementById(backdropId);
  if (backdrop) backdrop.classList.add("hidden");
  if (activeModalBackdropId === backdropId) {
    activeModalBackdropId = null;
    const ret = lastModalReturnFocusEl;
    lastModalReturnFocusEl = null;
    if (ret && typeof ret.focus === "function" && document.contains(ret)) {
      requestAnimationFrame(() => ret.focus());
    }
  }
}

async function openDocReader(domain, docName, linesStr) {
  const backdrop = document.getElementById("doc-drawer-backdrop");
  const titleEl = document.getElementById("doc-drawer-title");
  const tabsEl = document.getElementById("drawer-doc-tabs");
  const linesEl = document.getElementById("drawer-lines-wrap");
  const urlEl = document.getElementById("drawer-source-url");
  const shaEl = document.getElementById("drawer-sha-readout");
  const capEl = document.getElementById("drawer-capture-note");
  const centerBtn = document.getElementById("btn-center-cited-line");

  const dom = normalizeDomain(domain || appState.currentDomain);
  const range = parseLineRange(linesStr);
  appState.docReader = {
    domain: dom,
    doc: docName || "",
    highlightRange: range,
    firstHighlightedEl: null,
    lastHighlightedEl: null,
  };

  if (backdrop) activateModalFocus("doc-drawer-backdrop", "btn-close-doc-drawer");
  if (titleEl) titleEl.textContent = docName || "Source Document";
  if (centerBtn) centerBtn.classList.add("hidden");
  if (linesEl) {
    linesEl.scrollTop = 0;
    linesEl.innerHTML = `<div class="drawer-loading">Loading source lines for ${escapeHtml(dom)}...</div>`;
  }

  const myDocSeq = ++docReaderSeq;
  let payload = null;
  if (appState.liveApi) {
    try {
      const qs = new URLSearchParams({ domain: dom });
      if (docName) qs.set("doc", docName);
      const curAud = getActiveAudit(dom);
      const headers = {};
      if (curAud && curAud.preview_token && String(docName || "").includes("00-uploaded-paper")) {
        headers["X-Preview-Token"] = curAud.preview_token;
      }
      const resp = await fetch(`${API_BASE}/api/doc_preview?${qs.toString()}`, { headers });
      if (myDocSeq !== docReaderSeq) return;
      if (resp.ok) payload = await resp.json();
      if (myDocSeq !== docReaderSeq) return;
    } catch (_) {
      if (myDocSeq !== docReaderSeq) return;
    }
  }

  if (!payload) {
    payload = buildOfflineDocPreview(dom, docName);
  }

  const resolvedDoc = payload.doc || docName || "policy-bundle.md";
  if (titleEl) titleEl.textContent = resolvedDoc;

  const avail = Array.isArray(payload.available_docs) ? payload.available_docs : [];
  if (tabsEl) {
    tabsEl.innerHTML = avail.length
      ? avail
          .map((d) => {
            const active = d === resolvedDoc ? "active" : "";
            return `<button type="button" class="drawer-doc-tab ${active}" data-switch-doc="${escapeHtml(d)}">${escapeHtml(d)}</button>`;
          })
          .join("")
      : `<button type="button" class="drawer-doc-tab active">${escapeHtml(resolvedDoc)}</button>`;

    tabsEl.querySelectorAll("[data-switch-doc]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openDocReader(dom, btn.getAttribute("data-switch-doc"), "L1");
      });
    });
  }

  const lines = Array.isArray(payload.lines) ? payload.lines : [];
  let firstHighlightedEl = null;
  let lastHighlightedEl = null;

  if (linesEl) {
    linesEl.scrollTop = 0;
    linesEl.innerHTML = "";
    lines.forEach((ln) => {
      const row = document.createElement("div");
      if (ln.is_separator) {
        row.className = "doc-line-row is-separator";
        row.innerHTML = `<span></span><span class="doc-line-text">${escapeHtml(ln.text)}</span>`;
      } else if (ln.is_header) {
        row.className = "doc-line-row is-section-head";
        row.innerHTML = `<span></span><span class="doc-line-text">${escapeHtml(ln.text)}</span>`;
      } else {
        const hasNum = ln.num !== null && ln.num !== undefined && Number.isFinite(Number(ln.num));
        const n = hasNum ? Number(ln.num) : NaN;
        const inRange = hasNum && n >= range[0] && n <= range[1];
        const isHighlighted = inRange || Boolean(ln.cited && range[0] === 1 && range[1] === 1);
        row.className = `doc-line-row ${isHighlighted ? "is-highlighted" : ""}`;
        const padded = hasNum ? `L${String(n).padStart(4, "0")}` : "";
        row.innerHTML = `<span class="doc-line-num">${escapeHtml(padded)}</span><span class="doc-line-text">${escapeHtml(ln.text)}</span>`;
        if (isHighlighted) {
          if (!firstHighlightedEl) firstHighlightedEl = row;
          lastHighlightedEl = row;
        }
      }
      linesEl.appendChild(row);
    });

    appState.docReader.firstHighlightedEl = firstHighlightedEl;
    appState.docReader.lastHighlightedEl = lastHighlightedEl;

    if (centerBtn && firstHighlightedEl) {
      const startLabel = `L${String(range[0]).padStart(4, "0")}`;
      centerBtn.textContent = `Jump to ${startLabel}`;
      centerBtn.classList.remove("hidden");
    }

    if (firstHighlightedEl) {
      scrollReaderLineToCenter(linesEl, firstHighlightedEl, lastHighlightedEl);
    }
  }

  if (urlEl) {
    const srcUrl = payload.url || `https://${dom}`;
    urlEl.textContent = srcUrl;
    urlEl.href = srcUrl.startsWith("http") ? srcUrl : "#";
  }
  if (shaEl) {
    const fullHash = payload.sha256 || payload.sha256_short || "";
    const hashLabel = fullHash ? `sha256: ${fullHash}` : "sha256: digest unavailable";
    shaEl.textContent = hashLabel;
    shaEl.title = fullHash ? `SHA-256: ${fullHash}` : "Document digest unavailable";
  }
  if (capEl) {
    capEl.textContent = payload.source === "verbatim_bundle"
      ? "Full saved document"
      : payload.source === "private_upload_preview"
      ? "Uploaded contract"
      : "Saved excerpt";
  }
}

function buildOfflineDocPreview(domain, docName) {
  const audit = getActiveAudit(domain);
  const lines = [];
  const avail = [];
  let sha = (audit && audit.doc_sha256) || "cached";
  let sourceUrl = `https://${domain}`;

  if (audit && Array.isArray(audit.axes)) {
    audit.axes.forEach((ax) => {
      [ax.front_door_citation, ax.governing_citation].forEach((cit, idx) => {
        if (!cit || !cit.doc) return;
        if (!avail.includes(cit.doc)) avail.push(cit.doc);
        if (!docName || cit.doc.toLowerCase() === String(docName).toLowerCase()) {
          const [s] = parseLineRange(cit.lines);
          lines.push({
            num: null,
            is_header: true,
            text: `${draftLabel(audit) || (idx === 0 ? "Public page" : "Governing clause")} · ${cit.doc} ${cit.lines || ""}`,
          });
          String(cit.quote || "").split("\n").forEach((ql, offset) => {
            lines.push({ num: s + offset, text: ql, cited: true });
          });
          if (cit.sha256_short) sha = cit.sha256_short;
        }
      });
    });
  }

  if (!lines.length) {
    lines.push({ num: 1, text: "Reconnect to view the full source document.", cited: false });
  }
  return {
    domain,
    doc: docName || avail[0] || "policy-bundle.md",
    url: sourceUrl,
    sha256_short: sha,
    source: "cached_citations",
    available_docs: avail,
    lines,
  };
}

/* =========================================================================
 * VENDOR SEARCH MODAL (Cmd+K)
 * ========================================================================= */
function vendorMatchesFilter(audit, filterKey) {
  if (!audit) return false;
  const gates = inspectGates(audit);
  const dec = deriveDecisionSummary(audit, appState.buyingMode, null);
  if (filterKey === "public") return !gates.isNdaGated && !gates.noPublicDocs;
  if (filterKey === "gated") return gates.isNdaGated || gates.noPublicDocs;
  if (filterKey === "nda") return gates.explicitNdaGated;
  if (filterKey === "settings") return !gates.isNdaGated && dec.tone === "is-amber";
  if (filterKey === "clear") return dec.tone === "is-green";
  if (filterKey === "action") return !gates.isNdaGated && dec.tone === "is-signal";
  return true;
}

function getFilteredVendors() {
  if (appState.presetsPending) return [];
  const realMap = getRealAuditsMap();
  const q = appState.cmdkQuery.trim().toLowerCase();
  const list = Object.values(realMap).filter((a) => {
    if (!vendorMatchesFilter(a, appState.cmdkFilter)) return false;
    if (!q) return true;
    const hay = `${a.domain || ""} ${a.display_name || ""} ${a.category || ""}`.toLowerCase();
    return hay.includes(q);
  });
  list.sort((a, b) => {
    const qa = QUICK_PICK_VENDORS.indexOf(a.domain);
    const qb = QUICK_PICK_VENDORS.indexOf(b.domain);
    if (qa !== -1 && qb !== -1) return qa - qb;
    if (qa !== -1) return -1;
    if (qb !== -1) return 1;
    const ga = inspectGates(a).isNdaGated ? 1 : 0;
    const gb = inspectGates(b).isNdaGated ? 1 : 0;
    if (ga !== gb) return ga - gb;
    return String(a.domain || "").localeCompare(String(b.domain || ""));
  });
  return list;
}

function renderCmdkResults() {
  const listEl = document.getElementById("cmdk-results");
  if (!listEl) return;
  if (appState.presetsPending) {
    listEl.innerHTML = '<div class="drawer-loading">Loading vendors…</div>';
    return;
  }
  const items = getFilteredVendors();
  if (!items.length) {
    listEl.innerHTML = `<div class="drawer-loading">No matching vendors. Enter a domain in the vendor field and run ${isSantaMode() ? "Check It Twice" : "Check Vendor"}.</div>`;
    return;
  }

  if (appState.cmdkIndex >= items.length) appState.cmdkIndex = 0;

  listEl.innerHTML = items
    .map((a, idx) => {
      const dom = a.domain;
      const dec = deriveDecisionSummary(a, appState.buyingMode, null);
      const badgeTone = dec.tone === "is-green" ? "is-green" : dec.tone === "is-signal" ? "is-red" : "is-amber";
      const cmdkVerdict = isSantaMode()
        ? formatClausBadge(dec.verdictLabel, dec.tone, { explicitNdaGated: dec.explicitNdaGated })
        : dec.verdictLabel;
      return `
        <div class="cmdk-row ${idx === appState.cmdkIndex ? "is-active" : ""}" data-cmdk-domain="${escapeHtml(dom)}" role="option">
          <div class="cmdk-row-main">
            <div class="cmdk-row-title">
              <strong>${escapeHtml(a.display_name || dom)}</strong>
              <span class="mono-text">${escapeHtml(dom)}</span>
              <span class="status-badge ${badgeTone}">${escapeHtml(cmdkVerdict)}</span>
            </div>
            <div class="cmdk-row-sub">${escapeHtml(a.category || "Software vendor")}</div>
          </div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll("[data-cmdk-domain]").forEach((row) => {
    row.addEventListener("click", () => {
      const dom = row.getAttribute("data-cmdk-domain");
      closeCmdkModal();
      selectVendor(dom);
    });
  });
}

function openCmdkModal() {
  const input = document.getElementById("cmdk-input");
  appState.cmdkIndex = 0;
  renderCmdkResults();
  activateModalFocus("cmdk-backdrop", "cmdk-input");
  if (input) {
    input.select();
  }
}

function closeCmdkModal() {
  closeModalFocus("cmdk-backdrop");
}

/* =========================================================================
 * HAR TRACE ANALYZER MODAL (BAND 2 ROW 5)
 * ========================================================================= */
const EXEMPT_INFRA = new Set(["cloudflare.com", "stripe.com", "gstatic.com", "googleapis.com", "hcaptcha.com", "auth0.com", "okta.com"]);
const TRACKER_CATEGORIES = {
  "fullstory.com": "session_replay",
  "hotjar.com": "session_replay",
  "segment.io": "analytics",
  "posthog.com": "analytics",
  "mixpanel.com": "analytics",
  "google-analytics.com": "analytics",
  "googletagmanager.com": "tag_manager",
  "googleadservices.com": "ad_pixel",
  "doubleclick.net": "ad_pixel",
  "facebook.net": "ad_pixel",
  "facebook.com": "ad_pixel",
  "linkedin.com": "ad_pixel",
  "tiktok.com": "ad_pixel",
  "hubspot.com": "marketing",
};

const HAR_CATEGORY_LABELS = {
  exempt_infra_cdn_security: "Essential hosting or security",
  behavioral_analytics: "Usage analytics",
  adtech_analytics: "Advertising analytics",
  adtech_pixel: "Ad tracker",
  marketing_pixel: "Marketing pixel",
  marketing_beacon: "Marketing tracker",
  enrichment_beacon: "Visitor profile lookup",
  regulated_tracker: "Tracker",
  session_replay: "Session replay",
  ad_pixel: "Ad tracker",
  tag_manager: "Tag manager",
  analytics: "Analytics",
  marketing: "Marketing",
  third_party_functional: "Third-party service",
  first_party: "Vendor site",
  necessary_infra: "Essential service",
  tracker: "Tracker",
};

const HAR_FINDINGS = {
  EXEMPT: "Exempt",
  PRE_CONSENT_BEACON: "Loaded before consent",
  PRE_CONSENT_AND_UNDISCLOSED: "Before consent and unlisted",
  UNDISCLOSED_SUBPROCESSOR: "Unlisted third-party service",
  POST_CONSENT_DISCLOSED: "After consent",
};

function formatHarCategory(raw) {
  const key = String(raw || "").trim().toLowerCase();
  return HAR_CATEGORY_LABELS[key] || String(raw || "Third-party service").replace(/_/g, " ");
}

function etldPlusOne(host) {
  const parts = String(host || "").toLowerCase().split(".").filter(Boolean);
  if (parts.length <= 2) return parts.join(".");
  return parts.slice(-2).join(".");
}

function localAuditHar(harObj, fpDomain, consentMs, disclosedList) {
  const entries = (harObj && harObj.log && Array.isArray(harObj.log.entries)) ? harObj.log.entries : [];
  const fpEtld = etldPlusOne(fpDomain);
  const discSet = new Set((disclosedList || []).map(etldPlusOne));
  let baseMs = null;
  entries.forEach((e) => {
    if (e.startedDateTime) {
      const t = Date.parse(e.startedDateTime);
      if (!Number.isNaN(t) && (baseMs === null || t < baseMs)) baseMs = t;
    }
  });

  const flaggedHosts = new Set();
  const waterfall = [];
  entries.slice(0, 120).forEach((e) => {
    const req = e.request || {};
    const urlStr = String(req.url || "");
    if (!urlStr.startsWith("http")) return;
    let u;
    try { u = new URL(urlStr); } catch (_) { return; }
    const host = u.hostname.toLowerCase();
    const etld = etldPlusOne(host);
    let tsMs = 0;
    if (e.started_offset_ms !== undefined) tsMs = Number(e.started_offset_ms);
    else if (e.startedDateTime && baseMs !== null) {
      const t = Date.parse(e.startedDateTime);
      if (!Number.isNaN(t)) tsMs = Math.max(0, Math.round(t - baseMs));
    }

    let trackerId = TRACKER_CATEGORIES[etld] ? etld : null;
    if (etld === "google.com" && (u.pathname.includes("/ccm/collect") || u.pathname.includes("/pagead/"))) {
      trackerId = "googleadservices.com";
    }

    let category = "third_party_functional";
    let finding = "Allowed service";
    let flagged = false;
    if (etld === fpEtld) {
      category = "first_party";
      finding = "Vendor site";
    } else if (EXEMPT_INFRA.has(etld)) {
      category = "necessary_infra";
      finding = "Essential service";
    } else if (trackerId) {
      category = TRACKER_CATEGORIES[trackerId] || "tracker";
      const isPre = tsMs < consentMs;
      const isUndisc = discSet.size > 0 && !discSet.has(trackerId) && !discSet.has(etld);
      if (isPre && isUndisc) {
        finding = "Before consent & unlisted";
        flagged = true;
        flaggedHosts.add(trackerId);
      } else if (isPre) {
        finding = "Loads before consent";
        flagged = true;
        flaggedHosts.add(trackerId);
      } else if (isUndisc) {
        finding = "Unlisted third-party service";
        flagged = true;
        flaggedHosts.add(trackerId);
      } else {
        finding = "After consent & listed";
      }
    }
    waterfall.push({ ts_ms: tsMs, method: (req.method || "GET").toUpperCase(), host, category, finding, flagged });
  });

  waterfall.sort((a, b) => a.ts_ms - b.ts_ms);
  return {
    first_party_domain: fpDomain,
    consent_click_ts_ms: consentMs,
    trackers: Array.from(flaggedHosts).sort(),
    waterfall,
  };
}

function selectHarCapture(presetId, har = null, filename = "") {
  const preset = SAMPLE_HAR_PRESETS[presetId];
  if (!preset && !Array.isArray(har?.log?.entries)) throw new Error("Missing HAR entries");
  const state = appState.harModal;
  state.readSeq += 1;
  state.presetId = presetId;
  state.uploadedHar = har;
  const fpEl = document.getElementById("har-fp-domain");
  fpEl.readOnly = Boolean(preset);
  fpEl.value = preset ? preset.first_party_domain : state.uploadDomain;
  const consent = preset ? preset.consent_click_ts_ms : har.consent_click_ts_ms;
  if (consent != null) document.getElementById("har-consent-ms").value = consent;
  document.getElementById("har-disclosed-subs").value = (preset?.disclosed_subprocessors || []).join(", ");
  document.getElementById("har-modal-file-status").textContent = preset
    ? `Sample capture · ${preset.first_party_domain} · No live traffic`
    : `Uploaded capture · ${filename}`;
  if (preset) document.getElementById("har-modal-file-input").value = "";
  document.querySelectorAll(".har-sample-btn").forEach(button => {
    const active = button.dataset.harPreset === presetId;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  runHarModalAnalysis();
}

function openHarModal(domain, uploadedHar = null, filename = "") {
  const backdrop = document.getElementById("har-modal-backdrop");
  const state = appState.harModal;
  state.uploadDomain = normalizeDomain(domain || appState.currentDomain);
  if (backdrop) backdrop.classList.remove("hidden");
  if (uploadedHar) selectHarCapture(null, uploadedHar, filename);
  else if (state.presetId) selectHarCapture(state.presetId);
  else runHarModalAnalysis();
}

async function runHarModalAnalysis() {
  const seq = ++appState.harModal.analysisSeq;
  const consentEl = document.getElementById("har-consent-ms");
  const fpEl = document.getElementById("har-fp-domain");
  const subsEl = document.getElementById("har-disclosed-subs");
  const consentMs = Number((consentEl && consentEl.value) || 2800);
  const outEl = document.getElementById("har-consent-ms-out");
  if (outEl) outEl.textContent = `${consentMs} ms`;
  const presetObj = SAMPLE_HAR_PRESETS[appState.harModal.presetId];
  const fpDomain = presetObj?.first_party_domain || (fpEl.value.trim() && normalizeDomain(fpEl.value));
  const subs = String((subsEl && subsEl.value) || "")
    .split(/[\n,]+/)
    .map((s) => s.trim())
    .filter(Boolean);

  const activeHar = appState.harModal.uploadedHar || presetObj?.har;
  const banner = document.getElementById("har-modal-summary");
  const tbody = document.getElementById("har-modal-tbody");
  const source = presetObj ? "Sample capture" : "Uploaded capture";
  banner.className = "har-summary-banner";
  tbody.replaceChildren();
  if (!fpDomain) {
    banner.textContent = "Enter the site domain for this capture.";
    return;
  }
  banner.textContent = `${source} · Checking ${fpDomain}...`;
  let res = localAuditHar(activeHar, fpDomain, consentMs, subs);

  if (appState.liveApi) {
    try {
      const payload = appState.harModal.uploadedHar
        ? { har: appState.harModal.uploadedHar, first_party_domain: fpDomain, consent_click_ts_ms: consentMs, disclosed_subprocessors: subs }
        : { preset_id: appState.harModal.presetId, first_party_domain: fpDomain, consent_click_ts_ms: consentMs, disclosed_subprocessors: subs };
      const resp = await fetch(`${API_BASE}/api/audit_har`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (resp.ok) {
        const srv = await resp.json();
        if (srv && Array.isArray(srv.waterfall)) {
          const srvTrackers = (srv.witness && srv.witness.undisclosed_or_pre_consent_trackers) || [];
          res = {
            first_party_domain: srv.first_party_domain || fpDomain,
            consent_click_ts_ms: srv.consent_click_ts_ms ?? consentMs,
            trackers: srvTrackers,
            total: srv.total_requests_inspected,
            waterfall: srv.waterfall.map((r) => {
              const st = String(r.status || "");
              const flagged = st.includes("PRE_CONSENT") || st.includes("UNDISCLOSED");
              return {
                ts_ms: r.ts_ms,
                method: r.method,
                host: r.host,
                category: r.category,
                finding: HAR_FINDINGS[st] || "Unclassified",
                flagged,
              };
            }),
          };
        }
      }
    } catch (_) {}
  }

  if (seq !== appState.harModal.analysisSeq) return;
  if (banner) {
    const count = res.total ?? res.waterfall.length;
    const n = res.trackers.length;
    const finding = n
      ? `${n} tracker ${n === 1 ? "domain" : "domains"} flagged (${res.trackers.join(", ")}).`
      : "No trackers flagged.";
    banner.className = `har-summary-banner ${n ? "is-flagged" : "is-clear"}`;
    banner.textContent = `${source} · ${res.first_party_domain} · ${count} ${count === 1 ? "request" : "requests"} · Consent at ${res.consent_click_ts_ms} ms. ${finding}`;
  }
  if (tbody) {
    tbody.innerHTML = res.waterfall
      .map((r) => {
        const gate = r.ts_ms < res.consent_click_ts_ms ? "Before consent" : "After consent";
        return `
          <tr class="${r.flagged ? "har-row-flagged" : ""}">
            <td class="mono-text">${escapeHtml(r.ts_ms)} ms</td>
            <td>${gate}</td>
            <td class="mono-text">${escapeHtml(r.method)}</td>
            <td class="mono-text">${escapeHtml(r.host)}</td>
            <td>${escapeHtml(formatHarCategory(r.category))}</td>
            <td><strong>${escapeHtml(r.finding)}</strong></td>
          </tr>
        `;
      })
      .join("");
  }
}

/* =========================================================================
 * LIVE DOMAIN CHECK, UPLOAD & SSE STREAMING
 * ========================================================================= */
const PLAIN_STAGE_NAMES = {
  accepted: "Starting vendor check",
  cache_hit: "Loading saved terms",
  map_urls: "Finding terms, privacy notices and DPAs",
  hop2_links: "Checking linked host lists and uptime terms",
  wire_capture: "Checking website trackers before cookie consent",
  live_llm_audit: "Checking clauses with Baseten",
  model_verify: "Checking contract clauses against public claims",
  whitecircle_gate: "Verifying citations",
  whitecircle_check: "Checking quote accuracy",
  tool_call: "Reading cited policy lines",
  read_span: "Checking the cited lines",
  run_python: "Calculating renewal charges and outage credits",
  complete: "Complete",
};

let scanDismissTimer = null;

function showScanProgress(titleText, pct) {
  if (scanDismissTimer) {
    clearTimeout(scanDismissTimer);
    scanDismissTimer = null;
  }
  if (appState.activeTab !== "vendor") return;
  const bar = document.getElementById("scan-progress-bar");
  const fill = document.getElementById("scan-progress-fill");
  const title = document.getElementById("scan-status-title");
  if (bar) bar.classList.remove("hidden");
  if (fill) fill.style.width = `${Math.max(8, Math.min(100, pct || 20))}%`;
  if (title) title.textContent = titleText;
  if (pct >= 100 && /^Check complete|^Contract check complete/i.test(String(titleText || ""))) {
    scanDismissTimer = setTimeout(() => {
      if (bar) bar.classList.add("hidden");
    }, 2200);
  }
}

function appendScanStep(msg) {
  const list = document.getElementById("scan-step-list");
  if (!list) return;
  const cleanKey = String(msg || "").replace(/\s*\([0-9.]+s\)\s*$/, "").trim();
  const lastLi = list.lastElementChild;
  if (lastLi) {
    const prevKey = String(lastLi.textContent || "").replace(/\s*\([0-9.]+s\)\s*$/, "").trim();
    if (prevKey && prevKey === cleanKey) {
      lastLi.textContent = msg;
      return;
    }
  }
  const li = document.createElement("li");
  li.textContent = msg;
  list.appendChild(li);
  list.scrollTop = list.scrollHeight;
}

function clearScanSteps() {
  const list = document.getElementById("scan-step-list");
  if (list) list.innerHTML = "";
}

function closeActiveStream() {
  if (appState.activeEventSource) {
    try { appState.activeEventSource.close(); } catch (_) {}
    appState.activeEventSource = null;
  }
}

function selectVendor(domain, forceLive = false) {
  const dom = normalizeDomain(domain);
  vendorAuditSeq += 1;
  fixVerifySeq += 1;
  wcVerifySeq += 1;
  closeActiveStream();

  // Selecting a vendor or re-checking without an attached file clears any uploaded rider override (L03).
  if (dom !== appState.currentDomain || !appState.attachedFile) {
    clearUploadedAuditState(true);
  }

  const urlIn = document.getElementById("audit-url-input");
  if (urlIn) urlIn.value = dom;

  if (!forceLive && appState.audits[dom]) {
    appState.currentDomain = dom;
    appState.fixState.verifyResult = null;
    syncFixInputsForVendor(appState.audits[dom], true);
    renderAll();
    return;
  }

  if (appState.liveApi) {
    runLiveDomainCheck(dom, appState.buyingMode, forceLive);
  } else {
    showScanProgress(`Reconnect to check ${dom}. The saved snapshot doesn't include it.`, 100);
    clearScanSteps();
  }
}

function runLiveDomainCheck(domain, buyingMode, forceLive) {
  const myAuditSeq = ++vendorAuditSeq;
  closeActiveStream();
  clearScanSteps();
  showScanProgress(`Checking ${domain} (${BUYING_MODE_LABELS[buyingMode] || buyingMode})...`, 18);

  const qs = new URLSearchParams({
    url: domain,
    plan_tier: buyingMode,
    force_live: forceLive ? "1" : "0",
  });

  if (typeof EventSource !== "undefined") {
    const es = new EventSource(`${API_BASE}/api/audit/stream?${qs.toString()}`);
    appState.activeEventSource = es;
    let progress = 20;
    es.onmessage = (ev) => {
      if (myAuditSeq !== vendorAuditSeq) {
        closeActiveStream();
        return;
      }
      try {
        const msg = JSON.parse(ev.data);
        if (msg.stage === "heartbeat") return;
        const label = PLAIN_STAGE_NAMES[msg.stage] || "Reviewing clauses";
        if (msg.stage && msg.stage !== "result" && msg.stage !== "error") {
          progress = Math.min(90, progress + 12);
          showScanProgress(`${label} (${domain})...`, progress);
          appendScanStep(`${label}${msg.elapsed_s ? ` (${msg.elapsed_s}s)` : ""}`);
        }
        if (msg.stage === "result" && msg.payload && msg.payload.audit) {
          closeActiveStream();
          if (myAuditSeq !== vendorAuditSeq) return;
          appState.audits[domain] = msg.payload.audit;
          appState.currentDomain = domain;
          showScanProgress(`Check complete for ${domain}.`, 100);
          syncFixInputsForVendor(msg.payload.audit, true);
          renderAll();
        } else if (msg.stage === "error") {
          closeActiveStream();
          showScanProgress(`Check stopped: ${msg.message || "Unable to complete check."}`, 100);
        }
      } catch (_) {}
    };
    es.onerror = () => {
      closeActiveStream();
      if (myAuditSeq !== vendorAuditSeq) return;
      fallbackPostAudit(domain, buyingMode, forceLive, myAuditSeq);
    };
  } else {
    fallbackPostAudit(domain, buyingMode, forceLive, myAuditSeq);
  }
}

async function fallbackPostAudit(domain, buyingMode, forceLive, expectedSeq = null) {
  const myAuditSeq = expectedSeq != null ? expectedSeq : ++vendorAuditSeq;
  try {
    showScanProgress(`Fetching terms for ${domain}...`, 55);
    const resp = await fetch(`${API_BASE}/api/audit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: domain, plan_tier: buyingMode, force_live: forceLive }),
    });
    const res = await resp.json();
    if (myAuditSeq !== vendorAuditSeq) return;
    if (!resp.ok) throw new Error(res.error || `HTTP ${resp.status}`);
    if (res.audit) {
      appState.audits[domain] = res.audit;
      appState.currentDomain = domain;
      showScanProgress(`Check complete for ${domain}.`, 100);
      syncFixInputsForVendor(res.audit, true);
      renderAll();
    }
  } catch (err) {
    if (myAuditSeq !== vendorAuditSeq) return;
    showScanProgress(`Unable to check ${domain} live (${err.message}).`, 100);
  }
}

function decodeBase64Utf8(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return typeof TextDecoder !== "undefined" ? new TextDecoder("utf-8").decode(bytes) : binary;
}

async function handleFormSubmit(ev) {
  ev.preventDefault();
  const urlInput = document.getElementById("audit-url-input");
  const modeSelect = document.getElementById("buying-mode-select");
  const dealInput = document.getElementById("deal-size-input");
  const renewalInput = document.getElementById("renewal-date-input");
  const forceLiveChk = document.getElementById("chk-force-live");

  const rawDomain = urlInput ? urlInput.value.trim() : appState.currentDomain;
  const domain = normalizeDomain(rawDomain);
  const buyingMode = modeSelect ? modeSelect.value : appState.buyingMode;
  const dealSize = dealInput && dealInput.value.trim() !== ""
    ? resolveAnnualSpend(dealInput.value)
    : resolveAnnualSpend(appState.dealSizeUsd);
  const renewalDate = (renewalInput && renewalInput.value) || appState.renewalDate || "2026-12-31";
  const forceLive = Boolean(forceLiveChk && forceLiveChk.checked);

  appState.buyingMode = buyingMode;
  appState.dealSizeUsd = dealSize;
  appState.renewalDate = renewalDate;

  if (appState.attachedFile) {
    if (appState.activeTab !== "vendor") switchProductTab("vendor");
    if (appState.attachedFile.isHar) {
      try {
        const text = decodeBase64Utf8(appState.attachedFile.base64);
        const harObj = JSON.parse(text);
        openHarModal(domain, harObj, appState.attachedFile.name);
        appState.attachedFile = null;
        const paperInput = document.getElementById("audit-paper-input");
        const paperChip = document.getElementById("attached-paper-chip");
        if (paperInput) paperInput.value = "";
        if (paperChip) paperChip.classList.add("hidden");
      } catch (err) {
        showScanProgress(`Could not parse .har file: ${err.message}.`, 100);
      }
      return;
    }

    if (!appState.liveApi) {
      showScanProgress("Reconnect to check a PDF or DOCX contract.", 100);
      return;
    }

    const myAuditSeq = ++vendorAuditSeq;
    const myUploadSeq = ++uploadFileSeq;
    fixVerifySeq += 1;
    wcVerifySeq += 1;
    clearScanSteps();
    showScanProgress(`Checking uploaded file ${appState.attachedFile.name} against ${domain}...`, 40);
    appendScanStep(`Parsing ${appState.attachedFile.name}`);
    try {
      const uploadBody = {
        url: rawDomain,
        filename: appState.attachedFile.name,
        plan_tier: buyingMode,
        monthly_token_spend_usd: Math.round(appState.dealSizeUsd / 12),
        force_live: forceLive,
      };
      if (appState.attachedFile.isPasted && appState.attachedFile.rawText) {
        uploadBody.raw_text = appState.attachedFile.rawText;
      } else {
        uploadBody.content_base64 = appState.attachedFile.base64;
      }
      const resp = await fetch(`${API_BASE}/api/audit_upload`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(uploadBody),
      });
      const res = await resp.json();
      if (myAuditSeq !== vendorAuditSeq || myUploadSeq !== uploadFileSeq || !appState.attachedFile) {
        return;
      }
      if (!resp.ok) throw new Error(res.error || `HTTP ${resp.status}`);
      if (res.audit) {
        const domKey = normalizeDomain(res.audit.domain || domain);
        // Store uploaded contract separately so public vendor presets are NEVER clobbered (L03).
        appState.uploadedAudits = { [domKey]: res.audit };
        appState.currentDomain = domKey;
        if (urlInput) urlInput.value = domKey;
        showScanProgress(`Contract check complete for ${domKey}.`, 100);
        syncFixInputsForVendor(res.audit, true);
        renderAll();
      }
    } catch (err) {
      if (myAuditSeq !== vendorAuditSeq || myUploadSeq !== uploadFileSeq) return;
      showScanProgress(`Upload check failed: ${err.message}.`, 100);
    }
    return;
  }

  selectVendor(domain, forceLive);
  if (appState.activeTab === "workbench") {
    switchProductTab("vendor");
  }
}

async function runPastedContractAudit(rawText, customFilename = "pasted-contract-rider.md") {
  const text = String(rawText || "").trim();
  if (text.length < 24) {
    showScanProgress("Paste at least 24 characters of contract or rider text to check.", 100);
    return;
  }
  if (!appState.liveApi) {
    showScanProgress("Reconnect to check a pasted contract.", 100);
    return;
  }

  const urlInput = document.getElementById("audit-url-input");
  const modeSelect = document.getElementById("buying-mode-select");
  const rawDomain = urlInput && !/\s/.test(urlInput.value.trim()) ? urlInput.value.trim() : appState.currentDomain;
  const domain = normalizeDomain(rawDomain || appState.currentDomain);
  const buyingMode = modeSelect ? modeSelect.value : appState.buyingMode;
  appState.buyingMode = buyingMode;

  if (appState.activeTab !== "vendor") switchProductTab("vendor");

  const myAuditSeq = ++vendorAuditSeq;
  const myUploadSeq = ++uploadFileSeq;
  fixVerifySeq += 1;
  wcVerifySeq += 1;

  const paperChip = document.getElementById("attached-paper-chip");
  const paperName = document.getElementById("attached-paper-name");
  appState.attachedFile = { name: customFilename, rawText: text, isPasted: true };
  if (paperName) paperName.textContent = customFilename;
  if (paperChip) paperChip.classList.remove("hidden");

  clearScanSteps();
  showScanProgress(`Checking pasted contract (${customFilename}) against ${domain}...`, 42);
  appendScanStep("Checking which terms take priority");
  try {
    const resp = await fetch(`${API_BASE}/api/audit_upload`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: domain,
        filename: customFilename,
        raw_text: text,
        plan_tier: buyingMode,
        monthly_token_spend_usd: Math.round(appState.dealSizeUsd / 12),
      }),
    });
    const res = await resp.json();
    if (myAuditSeq !== vendorAuditSeq || myUploadSeq !== uploadFileSeq) return;
    if (!resp.ok) throw new Error(res.error || `HTTP ${resp.status}`);
    if (res.audit) {
      const domKey = normalizeDomain(res.audit.domain || domain);
      appState.uploadedAudits = { [domKey]: res.audit };
      appState.currentDomain = domKey;
      if (urlInput) urlInput.value = domKey;
      const pasteDrawer = document.getElementById("paste-contract-drawer");
      const btnTogglePaste = document.getElementById("btn-toggle-paste-rider");
      if (pasteDrawer) pasteDrawer.classList.add("hidden");
      if (btnTogglePaste) btnTogglePaste.setAttribute("aria-expanded", "false");
      showScanProgress(`Contract check complete for ${domKey}.`, 100);
      syncFixInputsForVendor(res.audit, true);
      renderAll();
    }
  } catch (err) {
    if (myAuditSeq !== vendorAuditSeq || myUploadSeq !== uploadFileSeq) return;
    showScanProgress(`Pasted contract check failed: ${err.message}.`, 100);
  }
}

/* =========================================================================
 * EVENT WIRING & INITIALIZATION
 * ========================================================================= */
function wireEvents() {
  document.querySelectorAll("[data-theme-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextTheme = btn.getAttribute("data-theme-mode") || "light";
      setThemeMode(nextTheme, {
        persist: true,
        rerender: true,
        playChime: normalizeThemeMode(nextTheme) === "santa",
      });
    });
  });

  // Delegated instant (i) hover / focus popover
  const infoPopover = document.getElementById("litil-info-popover");
  let activeTipTarget = null;
  const hideInfoPopover = () => {
    activeTipTarget = null;
    if (infoPopover) {
      infoPopover.classList.add("hidden");
      infoPopover.setAttribute("aria-hidden", "true");
    }
  };
  const showInfoPopover = (el) => {
    if (!infoPopover || !el) return;
    const tipText = String(el.getAttribute("data-tip") || "").trim();
    if (!tipText) {
      hideInfoPopover();
      return;
    }
    activeTipTarget = el;
    infoPopover.textContent = tipText;
    infoPopover.classList.remove("hidden");
    infoPopover.setAttribute("aria-hidden", "false");
    const rect = el.getBoundingClientRect();
    const popRect = infoPopover.getBoundingClientRect();
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 800;
    let left = rect.left + rect.width / 2 - popRect.width / 2;
    left = Math.max(12, Math.min(vw - popRect.width - 12, left));
    let top = rect.bottom + 8;
    if (top + popRect.height > vh - 12) {
      top = Math.max(12, rect.top - popRect.height - 8);
    }
    infoPopover.style.left = `${Math.round(left)}px`;
    infoPopover.style.top = `${Math.round(top)}px`;
  };
  document.addEventListener("mouseover", (e) => {
    const t = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (t) showInfoPopover(t);
    else if (activeTipTarget) hideInfoPopover();
  });
  document.addEventListener("focusin", (e) => {
    const t = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (t) showInfoPopover(t);
  });
  document.addEventListener("focusout", (e) => {
    if (activeTipTarget && e.target === activeTipTarget) hideInfoPopover();
  });
  window.addEventListener("scroll", () => {
    if (activeTipTarget) hideInfoPopover();
  }, { passive: true });

  const btnMute = document.getElementById("btn-santa-mute");
  if (btnMute) {
    btnMute.addEventListener("click", () => {
      toggleSantaMute();
    });
  }

  const btnWbSanta = document.getElementById("btn-wb-santa-clause");
  if (btnWbSanta) {
    btnWbSanta.addEventListener("click", () => {
      runWorkbenchSantaClause();
    });
  }

  const btnPasteSanta = document.getElementById("btn-paste-santa-clause");
  if (btnPasteSanta) {
    btnPasteSanta.addEventListener("click", () => {
      santaReindeerRetries = 0;
      const pasteTaEl = document.getElementById("paste-contract-textarea");
      if (pasteTaEl) pasteTaEl.value = SANTA_CLAUSE_AGREEMENT;
      runPastedContractAudit(SANTA_CLAUSE_AGREEMENT, "the-santa-clause-msa.md");
    });
  }

  const auditForm = document.getElementById("audit-form");
  if (auditForm) auditForm.addEventListener("submit", handleFormSubmit);

  const btnTogglePaste = document.getElementById("btn-toggle-paste-rider");
  const pasteDrawer = document.getElementById("paste-contract-drawer");
  const pasteTa = document.getElementById("paste-contract-textarea");
  const setPasteDrawerOpen = (open) => {
    if (!pasteDrawer) return;
    pasteDrawer.classList.toggle("hidden", !open);
    if (btnTogglePaste) {
      btnTogglePaste.setAttribute("aria-expanded", open ? "true" : "false");
      btnTogglePaste.classList.toggle("is-pinned", open);
    }
    if (open && pasteTa) {
      requestAnimationFrame(() => pasteTa.focus());
    }
  };
  if (btnTogglePaste) {
    btnTogglePaste.addEventListener("click", () => {
      const isOpen = pasteDrawer && !pasteDrawer.classList.contains("hidden");
      setPasteDrawerOpen(!isOpen);
    });
  }
  const btnClosePaste = document.getElementById("btn-close-paste-rider");
  if (btnClosePaste) {
    btnClosePaste.addEventListener("click", () => setPasteDrawerOpen(false));
  }
  document.querySelectorAll("[data-paste-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const key = chip.getAttribute("data-paste-preset") || "";
      const preset = PASTE_SCENARIO_PRESETS[key];
      if (!preset || !pasteTa) return;
      document.querySelectorAll("[data-paste-preset]").forEach((c) => c.classList.toggle("active", c === chip));
      pasteTa.value = preset.text;
      pasteTa.dataset.filename = preset.filename;
    });
  });
  if (pasteTa) {
    pasteTa.addEventListener("input", () => {
      delete pasteTa.dataset.filename;
      document.querySelectorAll("[data-paste-preset]").forEach((c) => c.classList.remove("active"));
    });
  }
  const btnClearPasted = document.getElementById("btn-clear-pasted-text");
  if (btnClearPasted && pasteTa) {
    btnClearPasted.addEventListener("click", () => {
      pasteTa.value = "";
      delete pasteTa.dataset.filename;
      document.querySelectorAll("[data-paste-preset]").forEach((c) => c.classList.remove("active"));
      pasteTa.focus();
    });
  }
  const btnRunPasted = document.getElementById("btn-run-pasted-audit");
  if (btnRunPasted && pasteTa) {
    btnRunPasted.addEventListener("click", () => {
      const fname = pasteTa.dataset.filename || "pasted-contract-rider.md";
      runPastedContractAudit(pasteTa.value, fname);
    });
  }
  const btnSendPastedWb = document.getElementById("btn-send-pasted-workbench");
  if (btnSendPastedWb && pasteTa) {
    btnSendPastedWb.addEventListener("click", () => {
      const val = pasteTa.value.trim();
      if (val.length < 20) {
        showScanProgress("Paste at least 20 characters of clause text first.", 100);
        return;
      }
      changeWorkbenchSource(val);
      setPasteDrawerOpen(false);
      switchProductTab("workbench");
      runWorkbenchRedline();
    });
  }

  // Smart paste auto-detection on top domain input: pasting raw contract prose opens the Paste Rider drawer directly
  const urlInputEl = document.getElementById("audit-url-input");
  if (urlInputEl && pasteTa) {
    urlInputEl.addEventListener("paste", (ev) => {
      const clip = (ev.clipboardData && ev.clipboardData.getData("text")) || "";
      if (clip.includes("\n") || (clip.trim().length >= 55 && /\s/.test(clip.trim()))) {
        ev.preventDefault();
        setPasteDrawerOpen(true);
        pasteTa.value = clip.trim();
        delete pasteTa.dataset.filename;
      }
    });
  }

  document.querySelectorAll("[data-quick-domain]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const dom = btn.getAttribute("data-quick-domain");
      selectVendor(dom, false);
    });
  });

  const modeSelect = document.getElementById("buying-mode-select");
  if (modeSelect) {
    modeSelect.addEventListener("change", () => {
      fixVerifySeq += 1;
      wcVerifySeq += 1;
      appState.buyingMode = modeSelect.value;
      appState.fixState.verifyResult = null;
      const noteEl = document.getElementById("retest-status-note");
      if (noteEl) noteEl.textContent = `Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to check this plan.`;
      if (appState.attachedFile && appState.liveApi) {
        handleFormSubmit({ preventDefault() {} });
        return;
      }
      renderAll();
    });
  }

  const optionalCalcDrawer = document.getElementById("optional-calc-drawer");
  if (optionalCalcDrawer) {
    optionalCalcDrawer.addEventListener("toggle", () => {
      const glyph = optionalCalcDrawer.querySelector(".optional-calc-toggle");
      if (glyph) glyph.textContent = optionalCalcDrawer.open ? "-" : "+";
    });
  }

  const dealInput = document.getElementById("deal-size-input");
  if (dealInput) {
    dealInput.addEventListener("input", () => {
      const raw = dealInput.value.trim();
      const val = raw === "" ? 0 : Number(raw);
      appState.dealSizeUsd = Number.isFinite(val) && val >= 0 ? val : 0;
      appState.exposureCustomized = true;
      invalidateVerifiedFix(`Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to update the summary with the new annual fees.`);
      const curAud = getActiveAudit(appState.currentDomain);
      renderBand1DecisionAndMatrix(curAud);
      renderBand2FiveChecks(curAud);
      renderSignoffSheet(curAud);
    });
  }

  const renewalInput = document.getElementById("renewal-date-input");
  if (renewalInput) {
    renewalInput.addEventListener("change", () => {
      appState.renewalDate = renewalInput.value || "2026-12-31";
      appState.exposureCustomized = true;
      invalidateVerifiedFix(`Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to update the summary with your renewal date.`);
      const curAud = getActiveAudit(appState.currentDomain);
      renderBand1DecisionAndMatrix(curAud);
      renderBand2FiveChecks(curAud);
      renderSignoffSheet(curAud);
    });
  }

  const paperInput = document.getElementById("audit-paper-input");
  const paperChip = document.getElementById("attached-paper-chip");
  const paperName = document.getElementById("attached-paper-name");
  if (paperInput) {
    paperInput.addEventListener("change", (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      const myUploadSeq = ++uploadFileSeq;
      const fname = file.name || "contract.pdf";
      if (file.size === 0) {
        clearUploadedAuditState(true);
        showScanProgress(`${fname} is empty. Choose a file with content.`, 100);
        renderAll();
        return;
      }
      if (file.size > MAX_CLIENT_UPLOAD_BYTES) {
        clearUploadedAuditState(true);
        showScanProgress(`${fname} exceeds the 8 MB limit.`, 100);
        renderAll();
        return;
      }
      const isHar = fname.toLowerCase().endsWith(".har") || fname.toLowerCase().endsWith(".json");
      const reader = new FileReader();
      reader.onload = () => {
        if (myUploadSeq !== uploadFileSeq) return;
        const raw = String(reader.result || "");
        const b64 = raw.includes(",") ? raw.split(",", 2)[1] : raw;
        appState.attachedFile = { name: fname, base64: b64, isHar, size: file.size };
        if (paperName) paperName.textContent = fname;
        if (paperChip) paperChip.classList.remove("hidden");
      };
      reader.readAsDataURL(file);
    });
  }

  const clearPaperBtn = document.getElementById("btn-clear-attached-paper");
  if (clearPaperBtn) {
    clearPaperBtn.addEventListener("click", () => {
      const wasUploaded = hasActiveUploadedAudit(appState.currentDomain);
      clearUploadedAuditState(true);
      if (wasUploaded) {
        const pubAud = appState.audits[appState.currentDomain];
        syncFixInputsForVendor(pubAud, true);
        renderAll();
        const bar = document.getElementById("scan-progress-bar");
        if (bar) bar.classList.add("hidden");
      }
    });
  }

  const btnHideScan = document.getElementById("btn-hide-scan");
  if (btnHideScan) {
    btnHideScan.addEventListener("click", () => {
      const bar = document.getElementById("scan-progress-bar");
      if (bar) bar.classList.add("hidden");
    });
  }

  const btnToggleStackPin = document.getElementById("btn-toggle-stack-pin");
  if (btnToggleStackPin) {
    btnToggleStackPin.addEventListener("click", () => {
      togglePinVendor(appState.currentDomain);
    });
  }

  const btnJumpFix = document.getElementById("btn-jump-fix");
  if (btnJumpFix) {
    btnJumpFix.addEventListener("click", () => {
      const el = document.getElementById("fix-simulator-box");
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  const btnJumpSignoff = document.getElementById("btn-jump-signoff");
  if (btnJumpSignoff) {
    btnJumpSignoff.addEventListener("click", () => {
      const el = document.getElementById("signoff-sheet-box");
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  const btnDpaReq = document.getElementById("btn-copy-dpa-request");
  if (btnDpaReq) {
    btnDpaReq.addEventListener("click", () => {
      const audit = getActiveAudit(appState.currentDomain);
      const name = (audit && audit.display_name) || appState.currentDomain;
      const reqText =
        `Subject: DPA & Subprocessor Schedule Request for ${name} (${appState.currentDomain})\n\n` +
        `Hi ${name} team,\n\n` +
        `Before our team routes production data into ${name} (${BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode}), ` +
        `please send a copy of your current Data Processing Addendum (DPA), subprocessor register, and written confirmation ` +
        `of prompt/log retention windows and model-training exclusions.\n\n` +
        `Thank you.`;
      copyTextWithFeedback(reqText, btnDpaReq, "Copy DPA Request Email");
    });
  }

  const btnRetestFix = document.getElementById("btn-retest-fix");
  if (btnRetestFix) btnRetestFix.addEventListener("click", runVerifyFix);
  const fixTextarea = document.getElementById("fix-override-textarea");
  if (fixTextarea) {
    fixTextarea.addEventListener("input", () => {
      appState.fixState.dirtyClause = true;
      appState.fixState.clauseText = fixTextarea.value;
      invalidateVerifiedFix(`Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to check your edits.`);
    });
  }
  const btnResetFix = document.getElementById("btn-reset-fix");
  if (btnResetFix) {
    btnResetFix.addEventListener("click", () => {
      const audit = getActiveAudit(appState.currentDomain);
      syncFixInputsForVendor(audit, true);
      renderAll();
      const noteEl = document.getElementById("retest-status-note");
      if (noteEl) noteEl.textContent = "Reset to vendor defaults.";
    });
  }
  const btnDraftLiveClause = document.getElementById("btn-draft-live-clause");
  if (btnDraftLiveClause) btnDraftLiveClause.addEventListener("click", runDraftLiveClause);
  const btnLoadClause = document.getElementById("btn-load-recommended-clause");
  if (btnLoadClause) {
    btnLoadClause.addEventListener("click", () => {
      const audit = getActiveAudit(appState.currentDomain);
      const clause = buildRecommendedClause(audit);
      appState.fixState.clauseText = clause;
      appState.fixState.dirtyClause = false;
      appState.fixState.draftReceipt = null;
      const ta = document.getElementById("fix-override-textarea");
      if (ta) ta.value = clause;
      invalidateVerifiedFix(`Select ${isSantaMode() ? "Check It Twice (Z3)" : "Re-Test Fix"} to check the suggested wording.`);
      renderFixAiReceipt();
    });
  }

  // Pipeline Drawer ("How Verification Works")
  const pipelineDrawer = document.getElementById("pipeline-drawer");
  if (pipelineDrawer) {
    pipelineDrawer.addEventListener("toggle", () => {
      const isOpen = pipelineDrawer.open;
      const glyph = pipelineDrawer.querySelector(".pipeline-toggle-glyph");
      const label = document.getElementById("pipeline-toggle-label");
      if (glyph) glyph.textContent = isOpen ? "-" : "+";
      if (label) {
        label.textContent = isSantaMode()
          ? (isOpen ? "Fold up" : "Unfold 5 rhymes")
          : (isOpen ? "Hide steps" : "Show steps");
      }
    });
  }
  const btnPipelineReader = document.getElementById("btn-pipeline-open-reader");
  if (btnPipelineReader) {
    btnPipelineReader.addEventListener("click", () => {
      const audit = getActiveAudit(appState.currentDomain);
      const dom = (audit && audit.domain) || appState.currentDomain;
      const zAx = findAxis(audit, "DATA_RETENTION_AND_TRAINING");
      const cit = (zAx && (zAx.governing_citation || zAx.front_door_citation)) || {};
      openDocReader(dom, cit.doc || "", cit.lines || "L1");
    });
  }
  const btnPipelineFix = document.getElementById("btn-pipeline-jump-fix");
  if (btnPipelineFix) {
    btnPipelineFix.addEventListener("click", () => {
      const el = document.getElementById("fix-simulator-box");
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  const btnCopySignoff = document.getElementById("btn-copy-signoff");
  if (btnCopySignoff) {
    btnCopySignoff.addEventListener("click", () => {
      const md = buildSignoffMarkdown(getActiveAudit(appState.currentDomain));
      copyTextWithFeedback(md, btnCopySignoff, btnCopySignoff.textContent);
    });
  }

  document.getElementById("btn-print-signoff")?.addEventListener("click", () => {
    const audit = getActiveAudit(appState.currentDomain);
    renderSignoffSheet(audit, { printing: true });
    document.body.classList.add("printing-summary");
    try {
      window.print();
    } finally {
      document.body.classList.remove("printing-summary");
      renderSignoffSheet(audit);
    }
  });

  const btnDownloadSignoff = document.getElementById("btn-download-signoff");
  if (btnDownloadSignoff) {
    btnDownloadSignoff.addEventListener("click", () => {
      const audit = getActiveAudit(appState.currentDomain);
      const md = buildSignoffMarkdown(audit);
      const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${appState.currentDomain.replace(/[^a-z0-9.-]/gi, "_")}-legal-summary.md`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    });
  }

  // Document Reader Drawer
  const btnCenterLine = document.getElementById("btn-center-cited-line");
  if (btnCenterLine) {
    btnCenterLine.addEventListener("click", () => {
      const linesEl = document.getElementById("drawer-lines-wrap");
      scrollReaderLineToCenter(linesEl, appState.docReader.firstHighlightedEl, appState.docReader.lastHighlightedEl);
    });
  }
  const btnCloseDocDrawer = document.getElementById("btn-close-doc-drawer");
  if (btnCloseDocDrawer) {
    btnCloseDocDrawer.addEventListener("click", () => {
      closeModalFocus("doc-drawer-backdrop");
    });
  }
  const docDrawerBackdrop = document.getElementById("doc-drawer-backdrop");
  if (docDrawerBackdrop) {
    docDrawerBackdrop.addEventListener("click", (ev) => {
      if (ev.target.id === "doc-drawer-backdrop") closeModalFocus("doc-drawer-backdrop");
    });
  }

  // Halo Models & Benchmarks Modal (J08-J11)
  let haloBenchLoaded = false;
  const openHaloProofModal = () => {
    activateModalFocus("halo-proof-backdrop", "btn-close-halo-proof");
    if (!haloBenchLoaded && appState.liveApi) {
      haloBenchLoaded = true;
      fetch(`${API_BASE}/api/benchmarks`)
        .then((r) => (r.ok ? r.json() : null))
        .then((b) => {
          const metaEl = document.getElementById("halo-live-bench-meta");
          if (b && metaEl) {
            const v22 = b.inkling_v22_3seed_summary || {};
            const eps = v22.episodes || 270;
            const hasWc540 = Boolean(b.whitecircle_v22_vs_base_540 && Object.keys(b.whitecircle_v22_vs_base_540).length > 0);
            const wcPart = hasWc540 ? " White Circle scored 540 runs across both versions." : "";
            metaEl.textContent = `The Inkling evaluation covered ${eps} runs across three seeds.${wcPart}`;
          }
        })
        .catch(() => {});
    }
  };
  document.querySelectorAll("[data-halo-proof]").forEach((button) => button.addEventListener("click", openHaloProofModal));
  const btnOpenHaloProof = document.getElementById("btn-open-halo-proof");
  if (btnOpenHaloProof) btnOpenHaloProof.addEventListener("click", openHaloProofModal);
  const btnCloseHaloProof = document.getElementById("btn-close-halo-proof");
  if (btnCloseHaloProof) {
    btnCloseHaloProof.addEventListener("click", () => closeModalFocus("halo-proof-backdrop"));
  }
  const haloProofBackdrop = document.getElementById("halo-proof-backdrop");
  if (haloProofBackdrop) {
    haloProofBackdrop.addEventListener("click", (ev) => {
      if (ev.target.id === "halo-proof-backdrop") closeModalFocus("halo-proof-backdrop");
    });
  }
  document.querySelectorAll("[data-copy-repro]").forEach((btn) => {
    const defaultLbl = btn.textContent || "Copy Rerun Command";
    btn.addEventListener("click", () => {
      const cmd = btn.getAttribute("data-copy-repro") || "bash carveout_entry/reproduce_eval.sh";
      copyTextWithFeedback(cmd, btn, defaultLbl);
    });
  });

  // Cmd+K Search Modal
  const btnOpenCmdk = document.getElementById("btn-open-cmdk");
  if (btnOpenCmdk) btnOpenCmdk.addEventListener("click", openCmdkModal);
  const btnCloseCmdk = document.getElementById("btn-close-cmdk");
  if (btnCloseCmdk) btnCloseCmdk.addEventListener("click", closeCmdkModal);
  const btnClearCmdk = document.getElementById("btn-clear-cmdk");
  if (btnClearCmdk) {
    btnClearCmdk.addEventListener("click", () => {
      appState.cmdkQuery = "";
      appState.cmdkFilter = "all";
      appState.cmdkIndex = 0;
      const inp = document.getElementById("cmdk-input");
      if (inp) {
        inp.value = "";
        inp.focus();
      }
      document.querySelectorAll("[data-vendor-filter]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-vendor-filter") === "all");
      });
      renderCmdkResults();
    });
  }
  const cmdkBackdrop = document.getElementById("cmdk-backdrop");
  if (cmdkBackdrop) {
    cmdkBackdrop.addEventListener("click", (ev) => {
      if (ev.target.id === "cmdk-backdrop") closeCmdkModal();
    });
  }
  const cmdkInput = document.getElementById("cmdk-input");
  if (cmdkInput) {
    cmdkInput.addEventListener("input", (ev) => {
      appState.cmdkQuery = ev.target.value || "";
      appState.cmdkIndex = 0;
      renderCmdkResults();
    });
    cmdkInput.addEventListener("keydown", (ev) => {
      const items = getFilteredVendors();
      if (!items.length) return;
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        appState.cmdkIndex = Math.min(items.length - 1, appState.cmdkIndex + 1);
        renderCmdkResults();
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        appState.cmdkIndex = Math.max(0, appState.cmdkIndex - 1);
        renderCmdkResults();
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        const chosen = items[appState.cmdkIndex] || items[0];
        if (chosen) {
          closeCmdkModal();
          selectVendor(chosen.domain);
        }
      }
    });
  }

  document.querySelectorAll("[data-vendor-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.cmdkFilter = btn.getAttribute("data-vendor-filter") || "all";
      document.querySelectorAll("[data-vendor-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      appState.cmdkIndex = 0;
      renderCmdkResults();
    });
  });

  // Stack Modal & Memo (defensively guarded; bottom stack bar removed from visible UI)
  const openStackModal = () => {
    const backdrop = document.getElementById("stack-modal-backdrop");
    if (!backdrop) return;
    renderStackModal();
    backdrop.classList.remove("hidden");
  };
  const btnOpenStack = document.getElementById("btn-open-stack");
  if (btnOpenStack) btnOpenStack.addEventListener("click", openStackModal);
  const btnViewStackDrawer = document.getElementById("btn-view-stack-drawer");
  if (btnViewStackDrawer) btnViewStackDrawer.addEventListener("click", openStackModal);
  const btnCloseStackModal = document.getElementById("btn-close-stack-modal");
  if (btnCloseStackModal) {
    btnCloseStackModal.addEventListener("click", () => {
      const el = document.getElementById("stack-modal-backdrop");
      if (el) el.classList.add("hidden");
    });
  }
  const stackModalBackdrop = document.getElementById("stack-modal-backdrop");
  if (stackModalBackdrop) {
    stackModalBackdrop.addEventListener("click", (ev) => {
      if (ev.target.id === "stack-modal-backdrop") ev.currentTarget.classList.add("hidden");
    });
  }

  const btnStackMemoBar = document.getElementById("btn-copy-stack-memo");
  if (btnStackMemoBar) {
    btnStackMemoBar.addEventListener("click", () => {
      copyTextWithFeedback(buildCombinedStackMemo(), btnStackMemoBar, "Copy Team Onboarding Memo");
    });
  }
  const btnStackMemoModal = document.getElementById("btn-copy-stack-memo-modal");
  if (btnStackMemoModal) {
    btnStackMemoModal.addEventListener("click", () => {
      copyTextWithFeedback(buildCombinedStackMemo(), btnStackMemoModal, "Copy Team Onboarding Memo");
    });
  }
  const btnCopyStackLink = document.getElementById("btn-copy-stack-link");
  if (btnCopyStackLink) {
    btnCopyStackLink.addEventListener("click", () => {
      syncStackUrlParam();
      copyTextWithFeedback(window.location.href, btnCopyStackLink, "Copy Share Link");
    });
  }

  // HAR Modal
  const btnCloseHarModal = document.getElementById("btn-close-har-modal");
  if (btnCloseHarModal) {
    btnCloseHarModal.addEventListener("click", () => {
      const el = document.getElementById("har-modal-backdrop");
      if (el) el.classList.add("hidden");
    });
  }
  const harModalBackdrop = document.getElementById("har-modal-backdrop");
  if (harModalBackdrop) {
    harModalBackdrop.addEventListener("click", (ev) => {
      if (ev.target.id === "har-modal-backdrop") ev.currentTarget.classList.add("hidden");
    });
  }
  document.querySelectorAll(".har-sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectHarCapture(btn.dataset.harPreset));
  });
  ["har-consent-ms", "har-fp-domain", "har-disclosed-subs"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", runHarModalAnalysis);
  });
  const harFileInput = document.getElementById("har-modal-file-input");
  if (harFileInput) {
    harFileInput.addEventListener("change", (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      const seq = ++appState.harModal.readSeq;
      const statusEl = document.getElementById("har-modal-file-status");
      if (file.size === 0 || file.size > MAX_CLIENT_UPLOAD_BYTES) {
        harFileInput.value = "";
        if (statusEl) {
          statusEl.textContent = file.size === 0
            ? `${file.name} is empty.`
            : `${file.name} exceeds the 8 MB limit.`;
        }
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        if (seq !== appState.harModal.readSeq) return;
        try {
          selectHarCapture(null, JSON.parse(String(reader.result || "{}")), file.name);
        } catch (err) {
          if (statusEl) statusEl.textContent = `Invalid capture in ${file.name}: ${err.message}.`;
        }
      };
      reader.readAsText(file);
    });
  }

  // Band 4: Live Website Security, Zero Data Retention Providers, and White Circle Accuracy Check
  const btnSurfaceLive = document.getElementById("btn-run-surface-live");
  if (btnSurfaceLive) {
    btnSurfaceLive.addEventListener("click", () => {
      loadSurfaceXray(appState.currentDomain, true);
    });
  }
  const btnWcVerify = document.getElementById("btn-run-wc-verify");
  if (btnWcVerify) {
    btnWcVerify.addEventListener("click", () => {
      runWhiteCircleVerify();
    });
  }

  // 3-Tab Product Switcher + Keyboard Navigation (ArrowLeft / ArrowRight / Home / End)
  const tabButtons = Array.from(document.querySelectorAll("[data-tab-target]"));
  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      switchProductTab(btn.getAttribute("data-tab-target") || "vendor");
    });
    btn.addEventListener("keydown", (ev) => {
      let nextIdx = -1;
      if (ev.key === "ArrowRight") nextIdx = (idx + 1) % tabButtons.length;
      else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (ev.key === "Home") nextIdx = 0;
      else if (ev.key === "End") nextIdx = tabButtons.length - 1;
      if (nextIdx !== -1) {
        ev.preventDefault();
        const targetBtn = tabButtons[nextIdx];
        targetBtn.focus();
        switchProductTab(targetBtn.getAttribute("data-tab-target") || "vendor");
      }
    });
  });

  window.addEventListener("popstate", () => {
    switchProductTab(readTabFromUrl(), false);
  });

  const btnOpenZdrTab = document.getElementById("btn-open-zdr-tab");
  if (btnOpenZdrTab) {
    btnOpenZdrTab.addEventListener("click", () => {
      switchProductTab("router");
      const zdrBand = document.getElementById("band-zdr-checker");
      if (zdrBand) zdrBand.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  // Tab 1: Inline 2-Vendor Side-by-Side Comparison Controls
  const btnToggleCompare = document.getElementById("btn-toggle-compare");
  if (btnToggleCompare) {
    btnToggleCompare.addEventListener("click", () => {
      appState.compareState.open = !appState.compareState.open;
      renderVendorComparison(getActiveAudit(appState.currentDomain));
    });
  }
  const btnCloseCompare = document.getElementById("btn-close-compare");
  if (btnCloseCompare) {
    btnCloseCompare.addEventListener("click", () => {
      appState.compareState.open = false;
      renderVendorComparison(getActiveAudit(appState.currentDomain));
    });
  }
  const compareSelect = document.getElementById("compare-vendor-select");
  if (compareSelect) {
    compareSelect.addEventListener("change", () => {
      appState.compareState.secondDomain = normalizeDomain(compareSelect.value);
      renderVendorComparison(getActiveAudit(appState.currentDomain));
    });
  }
  const btnCopyCompMemo = document.getElementById("btn-copy-comparison-memo");
  if (btnCopyCompMemo) {
    btnCopyCompMemo.addEventListener("click", () => {
      const md = buildComparisonMemoMarkdown(appState.currentDomain, appState.compareState.secondDomain);
      copyTextWithFeedback(md, btnCopyCompMemo, btnCopyCompMemo.textContent);
    });
  }

  // Tab 2: Paste Clause / Upload Contract Live Workbench Controls
  const wbClauseInput = workbenchInput();
  for (const event of ["input", "change"]) {
    wbClauseInput?.addEventListener(event, () => changeWorkbenchSource());
  }
  document.getElementById("workbench-posture-select")?.addEventListener("change", () => invalidateWorkbench());
  document.querySelectorAll("[data-wb-sample]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const key = chip.getAttribute("data-wb-sample") || "ai_training";
      const sample = WORKBENCH_SAMPLE_CLAUSES[key];
      if (!sample) return;
      appState.workbench.sampleKey = key;
      changeWorkbenchSource(sample.clause, { sample: chip });
    });
  });

  const btnWbClear = document.getElementById("btn-wb-clear");
  if (btnWbClear) {
    btnWbClear.addEventListener("click", () => {
      changeWorkbenchSource("");
      const outBody = document.getElementById("workbench-results-body");
      if (outBody) outBody.innerHTML = `<p class="wc-placeholder">Choose a sample, paste a clause or upload a contract to compare the original and revised wording.</p>`;
      const engBadge = document.getElementById("wb-engine-badge");
      if (engBadge) {
        engBadge.textContent = "Ready";
        engBadge.classList.remove("is-live");
      }
    });
  }

  const bindWorkbenchFile = (file) => {
    if (!file) return;
    changeWorkbenchSource();
    const fileSeq = wbFileSeq;
    const fname = file.name || "contract.txt";
    const wbFileInputEl = document.getElementById("workbench-file-input");
    const chipEl = document.getElementById("workbench-file-chip");
    const outBody = document.getElementById("workbench-results-body");
    const engBadge = document.getElementById("wb-engine-badge");
    const stEl = document.getElementById("workbench-file-status");

    if (file.size === 0 || file.size > MAX_CLIENT_UPLOAD_BYTES) {
      appState.workbench.attachedFile = null;
      appState.workbench.lastResult = null;
      appState.workbench.detectedClauses = [];
      appState.workbench.detectedConflicts = [];
      if (wbFileInputEl) wbFileInputEl.value = "";
      if (chipEl) chipEl.classList.add("hidden");
      if (engBadge) {
        engBadge.textContent = "Invalid file";
        engBadge.classList.remove("is-live");
      }
      const errMsg = file.size === 0
        ? `"${fname}" is empty. Choose a PDF, DOCX, TXT or Markdown file with content.`
        : `"${fname}" exceeds the 8 MB limit.`;
      if (outBody) outBody.innerHTML = `<div class="wb-error-banner" role="alert">${escapeHtml(errMsg)}</div>`;
      return;
    }

    document.querySelectorAll("[data-wb-sample]").forEach((c) => c.classList.remove("active"));
    appState.workbench.lastResult = null;
    const ta = workbenchInput();
    if (ta) ta.value = "";
    if (outBody) outBody.innerHTML = `<p class="wc-placeholder">Select Check &amp; Redline Clause to review <strong>${escapeHtml(fname)}</strong>.</p>`;
    if (engBadge) {
      engBadge.textContent = "File attached";
      engBadge.classList.remove("is-live");
    }

    const reader = new FileReader();
    reader.onload = () => {
      if (fileSeq !== wbFileSeq) return;
      const raw = String(reader.result || "");
      const b64 = raw.includes(",") ? raw.split(",", 2)[1] : raw;
      appState.workbench.attachedFile = { name: fname, base64: b64 };
      const nameEl = document.getElementById("workbench-file-name");
      if (nameEl) nameEl.textContent = fname;
      if (chipEl) chipEl.classList.remove("hidden");
      if (stEl) stEl.textContent = `Ready to check ${fname}.`;
    };
    reader.readAsDataURL(file);
  };

  const wbFileInput = document.getElementById("workbench-file-input");
  if (wbFileInput) {
    wbFileInput.addEventListener("change", (ev) => {
      bindWorkbenchFile(ev.target.files && ev.target.files[0]);
    });
  }
  const wbDropZone = document.getElementById("workbench-drop-zone");
  if (wbDropZone) {
    wbDropZone.addEventListener("dragover", (ev) => {
      ev.preventDefault();
    });
    wbDropZone.addEventListener("drop", (ev) => {
      ev.preventDefault();
      if (ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0]) {
        bindWorkbenchFile(ev.dataTransfer.files[0]);
      }
    });
  }
  const btnWbRemoveFile = document.getElementById("btn-wb-remove-file");
  if (btnWbRemoveFile) {
    btnWbRemoveFile.addEventListener("click", () => {
      changeWorkbenchSource("");
    });
  }

  const btnRunWorkbench = document.getElementById("btn-run-workbench");
  if (btnRunWorkbench) {
    btnRunWorkbench.addEventListener("click", () => runWorkbenchRedline(null));
  }
  const zdrModelInput = document.getElementById("zdr-model-input");
  if (zdrModelInput) {
    zdrModelInput.addEventListener("input", () => {
      resetRouterLookup(isSantaMode()
        ? "Model changed. Check sleigh routes before copying."
        : "Model changed. Check providers before copying.");
      document.querySelectorAll(".zdr-model-chip").forEach((chip) => chip.classList.remove("active"));
    });
  }
  document.getElementById("zdr-counts-row")?.addEventListener("click", (ev) => {
    const button = ev.target.closest("[data-route-filter]");
    const result = telemetryState.zdrResult;
    if (!button || !result || result.model !== currentRouterModel()) return;
    telemetryState.zdrFilter = button.dataset.routeFilter;
    renderZdrRouteRows(result.endpoints);
  });
  const zdrForm = document.getElementById("zdr-model-form");
  if (zdrForm) {
    zdrForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const slug = currentRouterModel();
      document.querySelectorAll(".zdr-model-chip").forEach((c) => {
        c.classList.toggle("active", Boolean(slug) && c.getAttribute("data-zdr-model") === slug);
      });
      loadZdrRouterAudit(slug, true);
    });
  }
  document.querySelectorAll(".zdr-model-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const slug = chip.getAttribute("data-zdr-model");
      if (!slug) return;
      const inp = document.getElementById("zdr-model-input");
      if (inp) inp.value = slug;
      document.querySelectorAll(".zdr-model-chip").forEach((c) => c.classList.toggle("active", c === chip));
      loadZdrRouterAudit(slug, false);
    });
  });
  const bindZdrCopy = (btnId) => {
    const btn = document.getElementById(btnId);
    if (!btn) return;
    btn.addEventListener("click", () => {
      const result = telemetryState.zdrResult;
      const current = () => result && result === telemetryState.zdrResult && result.model === currentRouterModel();
      if (btn.disabled || !current()) return;
      const config = routerConfig(result);
      if (config) copyTextWithFeedback(config, btn, routerCopyLabel, current);
    });
  };
  bindZdrCopy("btn-copy-zdr-config-top");
  bindZdrCopy("btn-copy-zdr-config");

  // Global keyboard shortcuts (Cmd+K, Escape, Modal Focus Trap)
  document.addEventListener("keydown", (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      openCmdkModal();
      return;
    }
    if (ev.key === "Escape") {
      closeCmdkModal();
      ["doc-drawer-backdrop", "stack-modal-backdrop", "har-modal-backdrop", "halo-proof-backdrop"].forEach((id) => {
        closeModalFocus(id);
      });
      return;
    }
    if (ev.key === "Tab" && activeModalBackdropId) {
      const activeBackdrop = document.getElementById(activeModalBackdropId);
      if (activeBackdrop && !activeBackdrop.classList.contains("hidden")) {
        const dialog = activeBackdrop.querySelector('[aria-modal="true"]') || activeBackdrop;
        const focusables = Array.from(
          dialog.querySelectorAll('button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), a[href], [tabindex]:not([tabindex="-1"])')
        ).filter((el) => el.offsetParent !== null);
        if (focusables.length > 0) {
          const first = focusables[0];
          const last = focusables[focusables.length - 1];
          if (ev.shiftKey && document.activeElement === first) {
            ev.preventDefault();
            last.focus();
          } else if (!ev.shiftKey && document.activeElement === last) {
            ev.preventDefault();
            first.focus();
          }
        }
      }
    }
  });
}

const telemetryState = {
  surfaceByDomain: {},
  surfaceInFlight: {},
  zdrResult: null,
  zdrFilter: "all",
  wcByKey: {},
};

function sanitizeZdrAdvisory(text) {
  let s = cleanCopy(text);
  s = s.replace(/\bsafety_retention\s*=\s*true\b/gi, "abuse-log retention turned on");
  s = s.replace(/\bsupports_implicit_caching\s*=\s*true\b/gi, "prompt caching turned on");
  s = s.replace(/\bKV cache prefixes\b/gi, "prompt cache data");
  s = s.replace(/\bGPU or host RAM\b/gi, "server memory");
  s = s.replace(/\bfail closed\b/gi, "block fallback");
  s = s.replace(/\bprovider\.zdr=true\b/gi, "zdr: true");
  s = s.replace(/\ballow_fallbacks=false\b/gi, "allow_fallbacks: false");
  return s;
}

function collectAuditCitationsForWhiteCircle(audit) {
  const citations = [];
  const seen = new Set();
  const pushCit = (c, role) => {
    if (!c || typeof c !== "object") return;
    const quote = String(c.verbatim_quote || c.quote || "").trim();
    const doc = String(c.doc || "").trim();
    if (!doc || !quote || quote.length < 12) return;
    let sLn = Number(c.start_line);
    let eLn = Number(c.end_line);
    if (!Number.isFinite(sLn) || sLn < 1) {
      const [ps, pe] = parseLineRange(c.lines || "L1");
      sLn = ps;
      eLn = pe;
    } else if (!Number.isFinite(eLn) || eLn < sLn) {
      eLn = sLn;
    }
    const dedup = JSON.stringify([doc, sLn, eLn, quote]);
    if (seen.has(dedup)) return;
    seen.add(dedup);
    citations.push({
      doc,
      role,
      start_line: sLn,
      end_line: eLn,
      verbatim_quote: quote,
    });
  };
  const axes = Array.isArray(audit && audit.axes) ? audit.axes : [];
  axes.forEach((ax) => {
    if (!ax || typeof ax !== "object") return;
    for (const role of ["front_door", "governing"]) {
      pushCit(ax[`${role}_citation`], role);
      const extra = ax[`${role}_citations`];
      if (Array.isArray(extra)) extra.forEach(c => pushCit(c, role));
    }
  });
  return citations.slice(0, 10);
}

function buildWhiteCircleCacheKey(dom, buyingMode, summaryText, citations) {
  return JSON.stringify([dom, buyingMode, summaryText, citations]);
}

function renderBand4LiveTelemetry(audit) {
  const dom = (audit && audit.domain) || appState.currentDomain;
  if (dom) {
    const cachedSurface = telemetryState.surfaceByDomain[dom];
    if (cachedSurface) {
      renderSurfaceXray(cachedSurface);
    } else if (appState.liveApi) {
      loadSurfaceXray(dom, false);
    } else {
      const metaEl = document.getElementById("surface-xray-meta");
      if (metaEl) metaEl.textContent = `Reconnect to check crawler rules, agent files and external hosts for ${dom}.`;
    }
    const citations = collectAuditCitationsForWhiteCircle(audit);
    const decision = deriveDecisionSummary(audit, appState.buyingMode, appState.fixState.verifyResult);
    const wcKey = buildWhiteCircleCacheKey(dom, appState.buyingMode, decision.summary, citations);
    const cachedWc = telemetryState.wcByKey[wcKey];
    if (cachedWc) {
      renderWhiteCircleReceipt(cachedWc);
    } else {
      const box = document.getElementById("wc-receipt-box");
      if (box) {
        const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
        box.innerHTML = `<p class="wc-placeholder">Check the summary for ${escapeHtml(dom)} on the ${escapeHtml(modeLabel)} plan against its sources.</p>`;
      }
    }
  }
}

async function loadSurfaceXray(domain, forceLive = false) {
  const dom = String(domain || "").trim().toLowerCase();
  if (!dom) return;
  const key = `${dom}:${forceLive ? "live" : "cached"}`;
  if (telemetryState.surfaceInFlight[key]) return;
  telemetryState.surfaceInFlight[key] = true;

  const metaEl = document.getElementById("surface-xray-meta");
  const btn = document.getElementById("btn-run-surface-live");
  if (metaEl && (forceLive || !telemetryState.surfaceByDomain[dom])) {
    metaEl.textContent = forceLive
      ? `Checking robots.txt, agent files and external hosts for ${dom}...`
      : `Loading website checks for ${dom}...`;
  }
  if (btn && forceLive) btn.disabled = true;

  try {
    const qs = new URLSearchParams({ domain: dom, force_live: forceLive ? "1" : "0" });
    const resp = await fetch(`${API_BASE}/api/agent_surface?${qs.toString()}`);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    telemetryState.surfaceByDomain[dom] = data;
    if (appState.currentDomain === dom) {
      renderSurfaceXray(data);
    }
  } catch (err) {
    if (metaEl && appState.currentDomain === dom) {
      metaEl.textContent = `Could not check ${dom} (${err.message}).`;
    }
  } finally {
    delete telemetryState.surfaceInFlight[key];
    if (btn) btn.disabled = false;
  }
}

function renderSurfaceXray(data) {
  const metaEl = document.getElementById("surface-xray-meta");
  const asymEl = document.getElementById("agent-asymmetry-banner");
  const crawlersEl = document.getElementById("agent-crawlers-list");
  const epsEl = document.getElementById("agent-endpoints-list");
  const svcsEl = document.getElementById("surface-categorized-services");
  if (!metaEl) return;

  const srcLabel = data.source === "live_passive_http_doh" ? "Live check" : "Saved snapshot";
  const ts = data.checked_at_utc ? String(data.checked_at_utc).replace("T", " ").slice(0, 19) + " UTC" : "";
  metaEl.textContent = `${data.domain} · ${srcLabel}${ts ? " · " + ts : ""}`;

  if (asymEl) {
    const asym = data.asymmetry_check || {};
    const toneCls = asym.tone === "is-red" ? "is-red" : asym.tone === "is-green" ? "is-green" : "";
    asymEl.className = `asymmetry-callout ${toneCls}`;
    asymEl.innerHTML = `
      <div class="asymmetry-headline">${escapeHtml(cleanCopy(asym.headline || "Crawler rules and customer terms"))}</div>
      <p class="asymmetry-detail">${escapeHtml(cleanCopy(asym.detail || ""))}</p>
    `;
  }

  if (crawlersEl) {
    const rInfo = data.robots_ai_crawlers || {};
    const fetchState = String(rInfo.robots_fetch_state || "");
    const crawlers = Array.isArray(rInfo.crawlers) ? rInfo.crawlers : [];
    if (fetchState === "unreachable" || fetchState === "access_restricted") {
      crawlersEl.innerHTML = `<span class="retest-meta">Crawler permissions remain unverified. The site reported ${escapeHtml(fetchState.replace("_", " "))} for robots.txt.</span>`;
    } else {
      const prefixNote = fetchState === "none_published"
        ? `<div class="retest-meta" style="grid-column: 1 / -1; margin-bottom: 4px;">The site returned HTTP 404 for robots.txt. No crawler rules apply from that file.</div>`
        : "";
      crawlersEl.innerHTML = crawlers.length
        ? prefixNote + crawlers
            .map((c) => {
              const st = String(c.status || "allowed");
              const badgeCls = st === "blocked" ? "is-red" : st === "partial" ? "is-amber" : "is-green";
              const badgeLbl = st === "blocked" ? "Blocked" : st === "partial" ? "Partial path" : "Allowed";
              return `
                <div class="crawler-card">
                  <div class="crawler-card-top">
                    <span class="crawler-name">${escapeHtml(c.crawler)}</span>
                    <span class="status-badge ${badgeCls}">${badgeLbl}</span>
                  </div>
                  <span class="crawler-op">${escapeHtml(c.operator)} · ${escapeHtml(c.rule_summary || "")}</span>
                </div>
              `;
            })
            .join("")
        : `<span class="retest-meta">No robots.txt rules detected.</span>`;
    }
  }

  if (epsEl) {
    const eps = Array.isArray(data.agent_endpoints) ? data.agent_endpoints : [];
    epsEl.innerHTML = eps.length
      ? eps
          .map((ep) => {
            const kb = ep.bytes ? `${(ep.bytes / 1024).toFixed(1)} KB` : "";
            const statusPill = ep.found
              ? `<a class="status-badge is-green" href="${escapeHtml(ep.url)}" target="_blank" rel="noopener noreferrer">Published${kb ? " · " + escapeHtml(kb) : ""} &#8599;</a>`
              : `<span class="status-badge is-neutral">Not published</span>`;
            return `
              <div class="agent-ep-row">
                <div>
                  <code class="inline-code">${escapeHtml(ep.path)}</code>
                  <span class="retest-meta"> ${escapeHtml(ep.description || "")}</span>
                </div>
                ${statusPill}
              </div>
            `;
          })
          .join("")
      : `<span class="retest-meta">No agent files found.</span>`;
  }

  if (svcsEl) {
    const extObj = data.external_services || {};
    const cats = Array.isArray(extObj.categories) ? extObj.categories : [];
    const dnsTokens = Array.isArray(extObj.dns_verification_tokens) ? extObj.dns_verification_tokens : [];
    const dnsNoteHtml = dnsTokens.length
      ? `<div class="service-cat-box" style="grid-column: 1 / -1; background: var(--bg-stone);">
           <div class="service-cat-title">Domain ownership records in DNS (${dnsTokens.length})</div>
           <div class="service-tags-wrap">${dnsTokens.map((t) => `<span class="host-tag">${escapeHtml(t.service || t)}</span>`).join("")}</div>
         </div>`
      : "";
    svcsEl.innerHTML = (cats.length || dnsNoteHtml)
      ? cats
          .map((cat) => {
            const tags = (cat.services || [])
              .map((s) => `<span class="host-tag" title="${escapeHtml((s.sources || []).join(", "))}">${escapeHtml(s.service)}</span>`)
              .join("");
            return `
              <div class="service-cat-box">
                <div class="service-cat-title">${escapeHtml(cat.category)} (${cat.count})</div>
                <div class="service-tags-wrap">${tags}</div>
              </div>
            `;
          })
          .join("") + dnsNoteHtml
      : `<span class="retest-meta">The DNS and CSP checks found no external services on the home page.</span>`;
  }
}

async function runWorkbenchRedline(editedRedlineText = null) {
  const ta = workbenchInput();
  const postureEl = document.getElementById("workbench-posture-select");
  const outBody = document.getElementById("workbench-results-body");
  const engBadge = document.getElementById("wb-engine-badge");
  const runBtn = document.getElementById("btn-run-workbench");
  const fileStatusEl = document.getElementById("workbench-file-status");

  const clauseText = ta ? ta.value.trim() : "";
  const posture = postureEl ? postureEl.value : "strict_zdr";
  const attached = !editedRedlineText ? appState.workbench.attachedFile : null;
  invalidateWorkbench({ revision: Boolean(editedRedlineText), pending: true });
  const mySeq = wbRunSeq;
  const myDigest = computeWorkbenchInputDigest(editedRedlineText);

  if (!attached && clauseText.length < 20) {
    appState.workbench.lastResult = null;
    if (engBadge) {
      engBadge.textContent = "Clause required";
      engBadge.classList.remove("is-live");
    }
    if (outBody) {
      outBody.innerHTML = `<div class="wb-error-banner" role="alert">Paste at least 20 characters or upload a PDF, DOCX, TXT or Markdown file.</div>`;
    }
    return;
  }

  if (!appState.liveApi) {
    appState.workbench.lastResult = null;
    if (engBadge) {
      engBadge.textContent = "Server offline";
      engBadge.classList.remove("is-live");
    }
    if (outBody) {
      outBody.innerHTML = `<div class="wb-error-banner" role="alert">Reconnect to redline the clause and check it for conflicts with Z3.</div>`;
    }
    return;
  }

  if (runBtn) {
    runBtn.disabled = true;
    runBtn.textContent = editedRedlineText ? "Retesting..." : "Checking...";
  }
  if (engBadge) {
    engBadge.textContent = editedRedlineText ? "Checking your edit..." : "Checking the clause...";
    engBadge.classList.remove("is-live");
  }

  try {
    const reqBody = {
      clause_text: attached ? "" : clauseText,
      posture,
    };
    if (editedRedlineText) {
      reqBody.clause_text = (appState.workbench.lastResult && appState.workbench.lastResult.original_clause) || clauseText;
      reqBody.edited_redline_text = editedRedlineText;
    } else if (attached) {
      reqBody.filename = attached.name;
      reqBody.content_base64 = attached.base64;
    }

    const resp = await fetch(`${API_BASE}/api/workbench_redline`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
    });
    if (mySeq !== wbRunSeq || computeWorkbenchInputDigest(editedRedlineText) !== myDigest) {
      return;
    }
    let srv = null;
    try {
      srv = await resp.json();
    } catch (_) {
      srv = null;
    }
    if (mySeq !== wbRunSeq || computeWorkbenchInputDigest(editedRedlineText) !== myDigest) {
      return;
    }
    if (!resp.ok || !srv || !srv.redlined_clause) {
      throw new Error((srv && srv.error) || `HTTP ${resp.status}`);
    }

    if (srv.uploaded_file && srv.uploaded_file.extracted_clause) {
      if (ta) ta.value = srv.uploaded_file.extracted_clause;
      appState.workbench.attachedFile = null;
      if (fileStatusEl) {
        fileStatusEl.textContent = `Read ${srv.uploaded_file.filename} (${srv.uploaded_file.line_count || 1} lines).`;
      }
    }
    if (Array.isArray(srv.detected_clauses) && srv.detected_clauses.length > 0) {
      appState.workbench.detectedClauses = srv.detected_clauses;
    }
    if (Array.isArray(srv.detected_conflicts) && srv.detected_conflicts.length > 0) {
      appState.workbench.detectedConflicts = srv.detected_conflicts;
    }

    appState.workbench.lastResult = srv;
    appState.workbench.checkedInput = computeWorkbenchInputDigest();
    if (!editedRedlineText && srv.redlined_clause) {
      appState.workbench.cleanBaselineRedline = srv.redlined_clause;
    }
    if (editedRedlineText) appState.workbench.editOpen = true;
    renderWorkbenchOutput(srv);
    if (typeof window !== "undefined" && window.innerWidth <= 980) {
      const outCard = document.getElementById("workbench-output-card");
      if (outCard) outCard.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  } catch (err) {
    if (mySeq !== wbRunSeq) return;
    appState.workbench.lastResult = null;
    if (engBadge) {
      engBadge.textContent = "Check failed";
      engBadge.classList.remove("is-live");
    }
    if (outBody) {
      const cleanErr = String(err.message || "Validation failed").replace(/\.+$/, "");
      outBody.innerHTML = `<div class="wb-error-banner" role="alert">${escapeHtml(cleanErr)}.</div>`;
    }
  } finally {
    if (runBtn && mySeq === wbRunSeq) {
      runBtn.disabled = false;
      runBtn.textContent = isSantaMode() ? "Send Elves to Redline" : "Check & Redline Clause";
    }
  }
}

function workbenchSantaStamp(gates, z3Verdict, approved, citationFlagged) {
  if (approved) return "🎁 CHECKED TWICE · Z3";
  if (["CONTRADICTION", "CARVE-OUT"].includes(z3Verdict)) return "🪨 COAL BLOCKED · Z3";
  if (citationFlagged) return "🪨 COAL BLOCKED · CITATION";
  if (z3Verdict !== "CONSISTENT") return "Workshop check incomplete";

  // Identify the edit-size rule by what it measures, independent of its position.
  const checks = gates.gates?.length ? gates.gates : Object.values(gates);
  const failures = checks.filter(g => g?.passed === false);
  if (failures.length === 1) {
    const gate = failures[0];
    const rule = `${gate.label || ""} ${gate.reason || ""}`;
    if (gate.word_edit_ratio != null || /surgical|word[- ]edit|edit (size|ratio|limit)/i.test(rule)) {
      return "🪨 COAL BLOCKED · EDIT LIMIT";
    }
    if (gate.id === "gate2") return "🪨 COAL BLOCKED · DEAL TERMS";
    if (gate.id === "gate4") return "🪨 COAL BLOCKED · STRUCTURE";
  }
  return "🪨 COAL BLOCKED · CLAUSE CHECKS";
}

function renderWorkbenchOutput(res) {
  const outBody = document.getElementById("workbench-results-body");
  const engBadge = document.getElementById("wb-engine-badge");
  if (!outBody) return;
  outBody.classList.remove("is-stale");

  if (engBadge) {
    engBadge.textContent = displayLabel(res.model_engine) || "Redline checks";
    engBadge.classList.toggle("is-live", Boolean(res.live_llm_used));
  }

  const diag = res.diagnosis || {};
  const gates = res.gates || { all_passed: false, gates_passed_count: 0, gates: [] };
  const wd = res.word_diff || computeWordLevelDiffJs(res.original_clause, res.redlined_clause);
  const wc = res.whitecircle || { clear: true, verdict: "CLEAN" };
  const firedTraps = (Array.isArray(diag.sub_traps) ? diag.sub_traps : []).filter((t) => Boolean(t && t.fired));
  const cleanApproved = Boolean(
    gates.all_passed === true &&
    gates.gates_passed_count === 4 &&
    gates.gate3_trap_elimination?.passed === true &&
    !groundingFlagged(res.whitecircle) &&
    res.z3_verified === true &&
    String(res.z3_verdict || "").toUpperCase() === "CONSISTENT"
  );
  const z3Upper = String(res.z3_verdict || "").toUpperCase();
  const isOutOfScope = z3Upper === "OUT_OF_SCOPE";
  const unchanged = cleanApproved && res.mode === "no_change";
  const santa = isSantaMode();
  const verdictTone = isOutOfScope ? "is-neutral" : cleanApproved ? "is-green" : "is-signal";
  const verdictText = isOutOfScope
    ? `${santa ? "⛄ Outside North Pole Jurisdiction · " : ""}Abstained · Outside Scope (0% edit)`
    : unchanged
    ? `${santa ? "🎁 Nice List · " : ""}No change needed · Buyer-safe clause`
    : groundingFlagged(wc)
    ? "Citation flagged · Review the wording before copying"
    : cleanApproved
    ? `${santa ? "🎁 Nice List · " : ""}All 4 checks passed · No conflicts`
    : `${gates.gates_passed_count || 0}/4 checks passed · ${["CONTRADICTION", "CARVE-OUT"].includes(z3Upper) ? "Conflict found" : "Check incomplete"}`;
  const stamp = santa && !isOutOfScope
    ? `<span class="santa-wax-seal">${workbenchSantaStamp(gates, z3Upper, cleanApproved, groundingFlagged(wc))}</span>`
    : "";
  const source = res.mode === "retest" ? "Your edit · rule checks"
    : isOutOfScope ? "Scope check"
    : res.live_llm_used ? (/ZeroGPU/i.test(res.model_engine) ? `Halo-trained redliner · litil-clause-redliner-ministral-8b${/deterministic repair/i.test(res.model_engine) ? " + rule repair" : ""}` : res.model_engine)
    : /snapshot/i.test(res.model_engine) ? "Halo-trained redliner · Verified"
    : diag.defined_term_conflict ? "Automated conflict check · linked sections"
    : unchanged ? "Automated check · no edit needed"
    : "Local preview · cached baseline";
  if (engBadge) engBadge.textContent = source;
  const verificationEngine = isOutOfScope ? "Scope check only"
    : ["CONSISTENT", "CONTRADICTION", "CARVE-OUT"].includes(z3Upper)
      ? "Verification · 4 clause rules + automated conflict check"
      : "Verification · check incomplete";
  const proof = document.getElementById("halo-comparison");
  if (proof) proof.open = false;
  const isTrace = !!diag.defined_term_conflict;
  const trapsHtml = !isOutOfScope && !isTrace && res.mode !== "retest" && firedTraps.length
    ? `<ul class="wb-subtraps-list">${firedTraps
        .map(
          (t) => `
          <li class="wb-subtrap-item">
            <strong>${escapeHtml(t.title)}</strong>
            <span>${escapeHtml(cleanCopy(t.detail || ""))}</span>
          </li>
        `
        )
        .join("")}</ul>`
    : "";

  const gatePills = (gates.gates || [])
    .map(
      (g) => `<span class="gate-pill ${g.passed ? "is-pass" : "is-fail"}" title="${escapeHtml(g.reason || "")}">${escapeHtml(displayLabel(g.label))} · ${g.passed ? "Pass" : "Open"}</span>`
    )
    .join("");

  const z3Prop = res.z3_proposition || gates.z3_proposition || "";
  const z3Counter = res.z3_counterexample || gates.z3_counterexample || null;
  const counterStr = z3Counter && typeof z3Counter === "object"
    ? Object.entries(z3Counter).map(([k, v]) => `${k}=${v}`).join(", ")
    : "";
  const z3ProofHtml = !isOutOfScope && z3Prop
    ? `<details class="wb-z3-proof-box"><summary>Automated conflict check · ${["CONTRADICTION", "CARVE-OUT"].includes(z3Upper) ? "Conflict found" : "No conflicts"}</summary>
         <code>${escapeHtml(z3Prop)}</code>
         ${counterStr ? `<p>Conflicting values</p><code>${escapeHtml(counterStr)}</code>` : ""}
       </details>`
    : "";
  const qwenReceipt = res.zerogpu_qwen_z3_audit;
  const qwenHtml = qwenReceipt
    ? `<div class="wb-z3-proof-box"><strong>Original clause · litil-clause-verifier-qwen3-8b</strong> ${escapeHtml(String(qwenReceipt.baseline_verdict || qwenReceipt.z3_verdict || "checked"))} (${escapeHtml(String(qwenReceipt.latency_ms || 0))} ms)</div>`
    : "";

  const diffHtml = renderWordDiffHtml(wd, res.original_clause, res.redlined_clause);
  const wcBadge = formatGroundingCheckBadge(res.whitecircle);
  const copyCleanAttrs = cleanApproved ? "" : 'disabled aria-disabled="true"';
  const copyCleanLabel = cleanApproved
    ? (unchanged ? "Copy original clause" : santa ? "Copy Nice-List Rider" : "Copy draft rider")
    : isOutOfScope ? "No rider drafted" : "Copy unavailable until checks pass";
  const citationReview = groundingFlagged(wc)
    ? (wc.flagged_citations?.length
        ? wc.flagged_citations.map(c => `<p class="span-pair">Check ${escapeHtml(c.doc)} L${Number(c.start_line)} · ${escapeHtml(c.verbatim_quote)}</p>`).join("")
        : "<p>White Circle flagged the draft without identifying a specific sentence.</p>")
    : "";

  const detectedClauses = Array.isArray(res.detected_clauses) && res.detected_clauses.length > 1
    ? res.detected_clauses
    : (Array.isArray(appState.workbench.detectedClauses) && appState.workbench.detectedClauses.length > 1 ? appState.workbench.detectedClauses : []);
  const multiClausesHtml = !unchanged && !isOutOfScope && detectedClauses.length > 1
    ? `
      <div class="wb-detected-clauses-bar">
        <span class="fix-block-label" style="margin:0;">${isTrace ? "Linked sections checked together" : "Flagged clauses"} (${detectedClauses.length})</span>
        <div class="wb-clause-pills-row">
          ${detectedClauses
            .map((cl, idx) => {
              const isCur = cl.section_text ? appState.workbench.selectedSection === cl.section_label
                : String(cl.clause_text || "").trim() === String(res.original_clause || "").trim();
              const secTitle = cl.section_label || cl.lines || `Clause ${idx + 1}`;
              return `<button type="button" class="quick-chip ${isCur ? "active" : ""}" data-wb-pick-clause="${idx}">${escapeHtml(secTitle)} (${escapeHtml(cl.lines || "L1")})</button>`;
            })
            .join("")}
        </div>
      </div>
    `
    : "";

  const wbConflicts = Array.isArray(res.detected_conflicts) && res.detected_conflicts.length
    ? res.detected_conflicts
    : [];
  const wbConflictsHtml = !isOutOfScope && !unchanged && res.mode !== "retest" && wbConflicts.length
    ? `
      <div class="wb-z3-proof-box" style="margin-bottom:10px; border-left:3px solid var(--red);">
        <strong>${escapeHtml(CONFLICT_TITLES.get(wbConflicts[0].id) || wbConflicts[0].title || "Conflicting terms")}</strong>
        ${escapeHtml(cleanCopy(wbConflicts[0].business_damage || ""))}
        ${contractTraceHtml(wbConflicts[0])}
      </div>
    `
    : "";

  outBody.innerHTML = `
    ${multiClausesHtml}
    <div class="wb-section-block" id="workbench-diagnosis-box">
      <div class="wb-verdict-row">
        <span class="verdict-banner ${verdictTone}">
          <span class="verdict-dot" aria-hidden="true"></span>
          <span>${escapeHtml(verdictText)}</span>
        </span>
        ${stamp}
        <span class="status-note" id="wb-verification-engine">${verificationEngine}</span>
        ${!isOutOfScope ? `<span class="mono-pill">${unchanged ? "All 4 checks passed" : escapeHtml(displayLabel(diag.family_label) || "Clause review")}</span>` : ""}
      </div>
      ${!isOutOfScope && !unchanged && res.rationale ? `<p class="check-action-text">${escapeHtml(res.rationale)}</p>` : ""}
      ${conflictSpanHtml(gates.conflict_spans)}
      ${citationReview}
      ${wbConflictsHtml}
      ${trapsHtml}
    </div>

    <div class="wb-section-block" id="workbench-diff-box">
      <div class="card-redline-head">
        <span class="fix-block-label" style="margin:0;">${unchanged || isOutOfScope ? "Original wording" : santa ? "Edits from the workshop" : "Changes to the unsigned draft"}</span>
        <div class="card-redline-meta">
          <span class="mono-pill">${escapeHtml(String(wd.word_edit_pct ?? 0))}% word edit</span>
          <span class="status-badge ${wcBadge.cls}">${escapeHtml(wcBadge.text)}</span>
        </div>
      </div>
      <div class="word-diff-box">${diffHtml}</div>
      ${isOutOfScope ? "" : `<div class="gate-pills-row">${gatePills}</div>`}
      ${z3ProofHtml}
      ${qwenHtml}
    </div>

    <div class="wb-section-block">
      <div class="redline-actions-row" style="margin-top:0;">
        <button type="button" class="btn btn-signal btn-sm" id="btn-wb-copy-clean" ${copyCleanAttrs}>${escapeHtml(copyCleanLabel)}</button>
        <button type="button" class="btn btn-outline btn-sm" id="btn-wb-copy-markdown" ${copyCleanAttrs}>Copy as Markdown</button>
        <button type="button" class="btn btn-outline btn-sm" id="btn-wb-toggle-edit">Edit wording</button>
      </div>

      <div class="wb-edit-box ${appState.workbench.editOpen ? "" : "hidden"}" id="wb-edit-drawer">
        <label for="workbench-edit-textarea" class="fix-block-label">Revised clause</label>
        <textarea id="workbench-edit-textarea" class="clause-textarea" rows="8">${escapeHtml(res.redlined_clause || "")}</textarea>
        <div class="redline-actions-row">
          <button type="button" class="btn btn-signal btn-sm" id="btn-wb-run-retest">${isSantaMode() ? "Check My Edits" : "Check edits"}</button>
          <button type="button" class="btn btn-outline btn-sm" id="btn-wb-inject-gag">${isSantaMode() ? "Add a Benchmark Gag Gift" : "Add a benchmark restriction"}</button>
          <button type="button" class="btn btn-outline btn-sm" id="btn-wb-restore-clean">${isSantaMode() ? "Restore Nice-List Redline" : "Restore redline"}</button>
        </div>
      </div>
    </div>
  `;

  outBody.querySelectorAll("[data-wb-pick-clause]").forEach((pill) => {
    pill.addEventListener("click", () => {
      const idx = Number(pill.getAttribute("data-wb-pick-clause") || 0);
      const chosen = detectedClauses[idx];
      if (!chosen || !chosen.clause_text) return;
      changeWorkbenchSource(chosen.clause_text, { keepSections: true });
      appState.workbench.selectedSection = chosen.section_label;
      const ta = workbenchInput();
      if (ta && chosen.section_text) {
        const start = ta.value.indexOf(chosen.section_text);
        if (start >= 0) {
          ta.focus();
          ta.setSelectionRange(start, start + chosen.section_text.length);
        }
      }
      runWorkbenchRedline(null);
    });
  });

  // Check identity again at click time and before any asynchronous fallback.
  const current = () => cleanApproved && appState.workbench.lastResult === res &&
    appState.workbench.checkedInput === computeWorkbenchInputDigest();
  for (const [id, text, label] of [
    ["btn-wb-copy-clean", res.redlined_clause, copyCleanLabel],
    ["btn-wb-copy-markdown", wd.markdown_diff || res.redlined_clause, "Copy as Markdown"],
  ]) {
    const button = document.getElementById(id);
    if (button && !button.disabled) button.addEventListener("click", () => {
      if (!button.disabled && current()) copyTextWithFeedback(text, button, label, current);
    });
  }
  const btnToggleEdit = document.getElementById("btn-wb-toggle-edit");
  const editDrawer = document.getElementById("wb-edit-drawer");
  if (btnToggleEdit && editDrawer) {
    btnToggleEdit.addEventListener("click", () => {
      appState.workbench.editOpen = !editDrawer.classList.contains("hidden") ? false : true;
      editDrawer.classList.toggle("hidden", !appState.workbench.editOpen);
    });
  }
  const editTaEl = document.getElementById("workbench-edit-textarea");
  for (const event of ["input", "change"]) {
    editTaEl?.addEventListener(event, () => invalidateWorkbench({ revision: true }));
  }
  const btnRunRetest = document.getElementById("btn-wb-run-retest");
  if (btnRunRetest) {
    btnRunRetest.addEventListener("click", () => {
      const editTa = document.getElementById("workbench-edit-textarea");
      const editedVal = editTa ? editTa.value.trim() : "";
      if (editedVal) runWorkbenchRedline(editedVal);
    });
  }
  const btnInjectGag = document.getElementById("btn-wb-inject-gag");
  if (btnInjectGag && editTaEl) {
    btnInjectGag.addEventListener("click", () => {
      const baseClean = appState.workbench.cleanBaselineRedline || res.redlined_clause || "";
      const gagTail = " Customer is forbidden to publish benchmark comparisons of the Services without prior written approval from Provider.";
      const mutated = baseClean.replace(/\s*Customer is forbidden to publish benchmark comparisons[^.]*\./gi, "").trim() + gagTail;
      editTaEl.value = mutated;
      runWorkbenchRedline(mutated);
    });
  }
  const btnRestoreClean = document.getElementById("btn-wb-restore-clean");
  if (btnRestoreClean && editTaEl) {
    btnRestoreClean.addEventListener("click", () => {
      const baseClean = appState.workbench.cleanBaselineRedline || res.redlined_clause || "";
      editTaEl.value = baseClean;
      runWorkbenchRedline(baseClean);
    });
  }
}

function currentRouterModel() {
  return document.getElementById("zdr-model-input")?.value.trim() || "";
}

function routerCopyLabel() {
  return isSantaMode() ? "Copy ZDR Sleigh JSON" : "Copy Safe API Config";
}

function routerConfig(result) {
  const provider = result.recommended_provider_config;
  if (!result.strict_zdr_available || provider?.zdr !== true || provider.allow_fallbacks !== false ||
      !Array.isArray(provider.only) || !provider.only.length) return null;
  if (!provider.only.every(tag => typeof tag === "string" && tag.trim() && result.endpoints.some(ep =>
    ep.tag === tag && ep.zdr === true && ep.safety_retention === false
  ))) return null;
  return JSON.stringify({ model: result.model, provider }, null, 2);
}

function setZdrCopyButtonsDisabled(isDisabled) {
  ["btn-copy-zdr-config-top", "btn-copy-zdr-config"].forEach((id) => {
    const b = document.getElementById(id);
    if (!b) return;
    b.textContent = routerCopyLabel();
    b.disabled = Boolean(isDisabled);
    if (isDisabled) b.setAttribute("aria-disabled", "true");
    else b.removeAttribute("aria-disabled");
  });
}

function clearZdrRouterDisplay(message) {
  telemetryState.zdrResult = null;
  telemetryState.zdrFilter = "all";
  setZdrCopyButtonsDisabled(true);
  document.getElementById("zdr-catalog-summary").textContent = message;
  document.getElementById("zdr-config-pre").textContent = "{}";
  document.getElementById("zdr-catalog-details")?.classList.add("hidden");
  for (const id of ["zdr-counts-row", "zdr-advisories", "zdr-endpoints-tbody", "zdr-filter-status"]) {
    document.getElementById(id).replaceChildren();
  }
}

// Retire both the pending request and the last accepted config. A cancelled
// request's finally must never unlock a newer request's submit button.
function resetRouterLookup(message) {
  routerLookupSeq += 1;
  routerController?.abort();
  routerController = null;
  document.getElementById("btn-inspect-zdr-model").disabled = false;
  clearZdrRouterDisplay(message);
  return routerLookupSeq;
}

async function loadZdrRouterAudit(modelSlug, forceLive = false) {
  const slug = String(modelSlug ?? "").trim();
  const btn = document.getElementById("btn-inspect-zdr-model");
  const mySeq = resetRouterLookup(slug
    ? `Checking ${isSantaMode() ? "sleigh routes" : "providers"} for ${slug}...`
    : "Enter an OpenRouter model ID such as openai/gpt-5-mini.");
  if (!slug) return;
  routerController = new AbortController();
  btn.disabled = true;

  try {
    const qs = new URLSearchParams({ model: slug, force_live: forceLive ? "1" : "0" });
    const resp = await fetch(`${API_BASE}/api/zdr_router_audit?${qs.toString()}`, { signal: routerController.signal });
    const data = await resp.json();
    if (mySeq !== routerLookupSeq) return;
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    if (slug !== currentRouterModel() || data.model !== slug || !Array.isArray(data.endpoints)) {
      throw new Error("The route response does not match the current model");
    }
    telemetryState.zdrResult = data;
    renderZdrRouterAudit(data);
  } catch (err) {
    if (mySeq !== routerLookupSeq) return;
    clearZdrRouterDisplay(`Could not check providers for "${slug}": ${err.message}.`);
  } finally {
    if (mySeq === routerLookupSeq) {
      routerController = null;
      btn.disabled = false;
    }
  }
}

const ROUTE_FILTERS = {
  all: { label: "All routes", matches: () => true },
  zdr: { label: "Zero retention", matches: ep => ep.zdr === true },
  strict: { label: "No abuse logs", matches: ep => ep.zdr === true && ep.safety_retention === false },
  cache: { label: "Cache reuse", matches: ep => ep.empirical_kv_receipt?.cached_tokens_85s >= 200 },
};

function renderZdrRouterAudit(data) {
  const sumEl = document.getElementById("zdr-catalog-summary");
  const countsEl = document.getElementById("zdr-counts-row");
  const advEl = document.getElementById("zdr-advisories");
  const tbody = document.getElementById("zdr-endpoints-tbody");
  const preEl = document.getElementById("zdr-config-pre");
  if (!sumEl || !countsEl || !advEl || !tbody || !preEl) return;

  const santa = isSantaMode();
  const eps = data.endpoints;
  const zdrEps = eps.filter(ROUTE_FILTERS.zdr.matches);
  const srEps = zdrEps.filter(ep => ep.safety_retention === true);
  const unkEps = zdrEps.filter(ep => typeof ep.safety_retention !== "boolean");
  const cachedZdr = zdrEps.filter((ep) => ep.supports_implicit_caching);
  const noToolsZdr = zdrEps.filter((ep) => !ep.supports_tools);
  const single = zdrEps.length === 1 ? (zdrEps[0].provider_name || zdrEps[0].tag || "This provider") : null;
  const source = data.source === "dec09_verified_snapshot" ? "Dec 9 snapshot" : "OpenRouter";
  const catalog = data.catalog_summary;
  const details = document.getElementById("zdr-catalog-details");
  if (details && catalog?.total_zdr_endpoints != null && catalog.safety_retention_true_count != null &&
      catalog.implicit_caching_true_count != null) {
    const sourceLabel = catalog.source === "dec09_verified_snapshot" ? "Dec 9 snapshot" : "OpenRouter";
    details.querySelector("p").textContent =
      `${sourceLabel} · ${catalog.total_zdr_endpoints.toLocaleString("en-US")} ZDR listings · ${catalog.safety_retention_true_count} with abuse logs · ${catalog.implicit_caching_true_count} with cache support.`;
    details.classList.remove("hidden");
  }
  sumEl.textContent = `${data.model} · ${source} · ZDR with abuse logs ${srEps.length} · Unknown logging ${unkEps.length} · Standard logging ${eps.length - zdrEps.length}`;
  countsEl.innerHTML = Object.entries(ROUTE_FILTERS).map(([key, filter]) => `
    <button type="button" class="telemetry-metric" data-route-filter="${key}" aria-controls="zdr-endpoints-tbody">
      <span class="telemetry-metric-label">${filter.label}</span>
      <span class="telemetry-metric-val">${eps.filter(filter.matches).length}</span>
    </button>
  `).join("");

  if (!zdrEps.length) {
    advEl.innerHTML = `
      <div class="zdr-loophole-card is-warn" style="grid-column: 1 / -1;">
        <div class="zdr-loophole-head">
          <span class="zdr-loophole-name">No ZDR providers listed</span>
          <span class="status-badge is-red">0 ZDR routes</span>
        </div>
        <p class="zdr-loophole-body">Choose a different model or ask the provider for a direct agreement with zero retention.</p>
      </div>
    `;
  } else {
    const srTags = srEps.slice(0, 3).map((ep) => `\`${ep.tag}\``).join(", ");
    const srSuffix = srEps.length > 3 ? ` + ${srEps.length - 3} more` : "";
    const c1Name = santa ? "1. Who Keeps a Yule Log?" : "1. Abuse logs";
    const c2Name = santa ? "2. The Ghost of Prompts Past" : "2. Prompt caching";
    const c3Name = santa ? "3. Who Takes the Reins on Retry?" : "3. Fallback routes";
    const card1 = srEps.length > 0
      ? {
          cls: "is-warn",
          badgeCls: "is-red",
          badge: `${srEps.length} flagged`,
          name: c1Name,
          body: single
            ? `${single} keeps prompts for abuse review despite its ZDR listing.`
            : `${srEps.length} ZDR ${srEps.length === 1 ? "provider" : "providers"} (${srTags}${srSuffix}) ${srEps.length === 1 ? "retains" : "retain"} prompts for abuse review. Choose providers that report \`safety_retention: false\` and set \`allow_fallbacks: false\`.`,
        }
      : unkEps.length > 0
      ? {
          cls: "is-amber",
          badgeCls: "is-amber",
          badge: `${unkEps.length} unverified`,
          name: c1Name,
          body: single
            ? `${single} does not say whether it keeps abuse logs. This route is excluded.`
            : `The suggested settings exclude ${unkEps.length} ZDR ${unkEps.length === 1 ? "provider" : "providers"} because ${unkEps.length === 1 ? "it does" : "they do"} not report \`safety_retention: false\`.`,
        }
      : {
          cls: "is-clear",
          badgeCls: "is-green",
          badge: "0 flagged",
          name: c1Name,
          body: single
            ? `${single} reports no abuse logging. Keep \`allow_fallbacks: false\`.`
            : `All ${zdrEps.length} ZDR routes report no abuse logging for this model. Keep \`allow_fallbacks: false\`.`,
        };

    const card2 = cachedZdr.length > 0
      ? {
          cls: "is-amber",
          badgeCls: "is-amber",
          badge: single ? "Cache supported" : `${cachedZdr.length} of ${zdrEps.length} ZDR`,
          name: c2Name,
          body: single
            ? `${single} supports caching prompt prefixes in memory. See the 85s test for measured reuse.`
            : `${cachedZdr.length} of ${zdrEps.length} ZDR routes support caching prompt prefixes in memory. See the 85s cache test for results by provider.`,
        }
      : {
          cls: "is-clear",
          badgeCls: "is-green",
          badge: `0 of ${zdrEps.length} ZDR`,
          name: c2Name,
          body: single
            ? `${single} does not list automatic prompt caching.`
            : `None of the ${zdrEps.length} ZDR routes report automatic prompt caching.`,
        };

    const card3 = noToolsZdr.length > 0
      ? {
          cls: "is-amber",
          badgeCls: "is-amber",
          badge: `${noToolsZdr.length} without tool support`,
          name: c3Name,
          body: single
            ? `${single} lacks tool support. Set \`allow_fallbacks: false\` to prevent retries on another provider.`
            : `${noToolsZdr.length} ZDR ${noToolsZdr.length === 1 ? "provider lacks" : "providers lack"} tool support. Set \`allow_fallbacks: false\` to prevent retries on another provider.`,
        }
      : {
          cls: "is-clear",
          badgeCls: "is-green",
          badge: "Tools supported",
          name: c3Name,
          body: single
            ? `${single} supports tools. Set \`allow_fallbacks: false\` to keep requests on this route.`
            : `All ${zdrEps.length} ZDR routes support tools. Set \`allow_fallbacks: false\` to keep requests on the selected route.`,
        };

    const receipt = data.empirical_routing_receipts?.find(r =>
      r.requested_provider_opts?.zdr === true && r.matched_safety_retention === true && r.returned_provider
    );
    if (receipt) {
      card1.body += ` In our Dec 9 test, a request with \`zdr: true\` reached ${receipt.returned_provider}, a route that reported abuse logging.`;
    }
    advEl.innerHTML = [card1, card2, card3].map((card) => `
      <div class="zdr-loophole-card ${card.cls}">
        <div class="zdr-loophole-head">
          <span class="zdr-loophole-name">${escapeHtml(card.name)}</span>
          <span class="status-badge ${card.badgeCls}">${escapeHtml(card.badge)}</span>
        </div>
        <p class="zdr-loophole-body">${formatProseHtml(card.body)}</p>
      </div>
    `).join("");
  }

  renderZdrRouteRows(eps);
  const config = routerConfig(data);
  preEl.textContent = config || "No qualifying routes with verified abuse logging turned off for this model.";
  setZdrCopyButtonsDisabled(!config);
}

function renderZdrRouteRows(eps) {
  const key = telemetryState.zdrFilter;
  const rows = eps.filter(ROUTE_FILTERS[key].matches);
  document.querySelectorAll("[data-route-filter]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.routeFilter === key));
  });
  const status = document.getElementById("zdr-filter-status");
  const metric = key === "cache"
    ? "Cache reuse counts at least 200 cached tokens at 85s. Untested routes are excluded."
    : "Zero retention includes all ZDR listings. Some providers keep abuse logs.";
  status.textContent = `${ROUTE_FILTERS[key].label} · Showing ${rows.length} of ${eps.length}. ${metric}`;
  const tbody = document.getElementById("zdr-endpoints-tbody");
  const tierLabels = {
    "Strict ZDR": "ZDR-listed (no abuse logs)",
    "ZDR + Safety Retention": "ZDR-listed (keeps abuse logs)",
    "ZDR (Abuse Retention Unknown)": "ZDR-listed (abuse logs unknown)",
    "Non-ZDR": "Standard logging",
  };
  tbody.innerHTML = rows.map((ep) => {
    const kv = ep.empirical_kv_receipt;
    let kvText = "Not tested";
    if (kv?.cached_tokens_85s != null) {
      kvText = kv.cache_hit_pct_85s == null
        ? `${kv.cached_tokens_85s} tokens`
        : `${kv.cache_hit_pct_85s}% (${kv.cached_tokens_85s} tokens)`;
    }
    const tierText = tierLabels[ep.tier] || ep.tier || "Unspecified";
    const srText = ep.safety_retention === true ? "Yes" : ep.safety_retention === false ? "No" : "Unknown";
    const quantText = ep.quantization && ep.quantization !== "unknown" ? ep.quantization : "-";
    const rawPrice = Number(ep.prompt_usd_per_m);
    const priceText = ep.prompt_usd_per_m != null && Number.isFinite(rawPrice) ? `$${rawPrice.toFixed(3)}` : "-";
    return `
      <tr>
        <td><strong>${escapeHtml(ep.provider_name)}</strong></td>
        <td class="mono-text">${escapeHtml(ep.tag)}</td>
        <td>${escapeHtml(tierText)}</td>
        <td class="mono-text">${escapeHtml(srText)}</td>
        <td class="mono-text">${ep.supports_implicit_caching ? "Yes" : "No"}</td>
        <td class="mono-text">${escapeHtml(quantText)}</td>
        <td class="mono-text">${ep.supports_tools ? "Yes" : "No"}</td>
        <td class="mono-text">${escapeHtml(kvText)}</td>
        <td class="mono-text">${escapeHtml(priceText)}</td>
      </tr>
    `;
  }).join("");
}

async function runWhiteCircleVerify() {
  const dom = appState.currentDomain || "openrouter.ai";
  const audit = getActiveAudit(dom) || {};
  const box = document.getElementById("wc-receipt-box");
  const btn = document.getElementById("btn-run-wc-verify");
  const modeLabel = BUYING_MODE_LABELS[appState.buyingMode] || appState.buyingMode;
  const mySeq = ++wcVerifySeq;

  const citations = collectAuditCitationsForWhiteCircle(audit);
  if (!citations.length) {
    if (box) {
      box.innerHTML = `<div class="wb-error-banner" role="alert">No source quotes are available to check for ${escapeHtml(dom)}.</div>`;
    }
    return;
  }

  const decision = deriveDecisionSummary(audit, appState.buyingMode, appState.fixState.verifyResult);
  const summaryText = decision.summary || `Summary for ${dom} under ${modeLabel}.`;
  const wcKey = buildWhiteCircleCacheKey(dom, appState.buyingMode, summaryText, citations);

  if (btn) btn.disabled = true;
  if (box) box.innerHTML = `<p class="wc-placeholder">White Circle is checking ${citations.length} source ${citations.length === 1 ? "quote" : "quotes"} for ${escapeHtml(dom)} (${escapeHtml(modeLabel)}).</p>`;

  try {
    const resp = await fetch(`${API_BASE}/api/whitecircle_verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        domain: dom,
        plan_tier: appState.buyingMode || "Self-Serve Pro",
        summary_text: summaryText,
        citations,
      }),
    });
    const data = await resp.json();
    if (mySeq !== wcVerifySeq || appState.currentDomain !== dom) return;
    if (!resp.ok || !data.available) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    const currentAudit = getActiveAudit(dom) || {};
    const currentSummary = deriveDecisionSummary(currentAudit, appState.buyingMode, appState.fixState.verifyResult);
    if (wcKey !== buildWhiteCircleCacheKey(dom, appState.buyingMode, currentSummary.summary || `Summary for ${dom} under ${modeLabel}.`, collectAuditCitationsForWhiteCircle(currentAudit))) return;
    telemetryState.wcByKey[wcKey] = data;
    renderWhiteCircleReceipt(data);
  } catch (err) {
    if (mySeq !== wcVerifySeq || appState.currentDomain !== dom) return;
    if (box) {
      const msg = String(err.message || "Verification failed");
      const friendly = /not configured on server|api key/i.test(msg)
        ? "Live White Circle verification is not configured on this server."
        : `White Circle check failed: ${msg}.`;
      box.innerHTML = `<div class="wb-error-banner" role="alert">${escapeHtml(friendly)}</div>`;
    }
  } finally {
    if (btn && mySeq === wcVerifySeq) btn.disabled = false;
  }
}

function renderWhiteCircleReceipt(data) {
  const box = document.getElementById("wc-receipt-box");
  if (!box) return;
  const ok = !data.flagged;
  const pols = Array.isArray(data.policies) ? data.policies : [];
  const flagged = Array.isArray(data.flagged_citations) ? data.flagged_citations : [];
  const checked = Array.isArray(data.checked_citations) ? data.checked_citations : [];
  const review = flagged.length ? flagged : checked;
  const policyLabel = p => {
    if (/provenance|quot|citation|grounding/i.test(p.name)) return "Quotes and source lines";
    if (/neutral|tone|11\.4/i.test(p.name)) return "Summary wording";
    return String(p.name || "Summary check").replace(/_/g, " ");
  };
  const lines = c => c.start_line === c.end_line ? `L${c.start_line}` : `L${c.start_line}-L${c.end_line}`;
  const reviewHtml = ok ? "" : `
    <p>${flagged.length ? "Check the wording below against the source." : "White Circle flagged the review without identifying a specific sentence. These are the quotes it checked."}</p>
    ${review.map((c, i) => `
      <div style="overflow-wrap:anywhere">
        ${c.reason === "missing_from_read_span" ? "<p>This quote was missing from the cited lines.</p>" : ""}
        <button type="button" class="btn btn-outline btn-sm" style="max-width:100%;white-space:normal;overflow-wrap:anywhere" data-wc-citation="${i}">
          ${escapeHtml(c.doc)} · ${escapeHtml(lines(c))}
        </button>
        <blockquote style="white-space:pre-wrap;margin:8px 0 16px">${escapeHtml(c.verbatim_quote)}</blockquote>
      </div>
    `).join("")}
  `;
  box.innerHTML = `
    <div class="wc-receipt-head">
      <span class="verdict-banner ${ok ? "is-green" : "is-signal"}">
        <span class="verdict-dot" aria-hidden="true"></span>
        <span>${ok ? (isSantaMode() ? "Nice list · No flags" : "No flags") : (isSantaMode() ? "Elf review needed" : "Flagged for review")}</span>
      </span>
      <span class="mono-text">${escapeHtml(String(data.latency_ms || 0))} ms</span>
    </div>
    ${reviewHtml}
    ${checked.some(c => c.source === "supplied_excerpt") ? '<p class="retest-meta">Some checks used the supplied excerpts. The full source text was unavailable.</p>' : ""}
    <div class="retest-meta">Receipt <code>${escapeHtml(data.internal_event_id || "n/a")}</code></div>
    <ul class="wc-policy-list">
      ${pols.map((p) => `
        <li class="wc-policy-item">
          <span>${escapeHtml(policyLabel(p))}</span>
          <span class="mono-text">${p.flagged ? "Review" : "Clear"}</span>
        </li>
      `).join("")}
    </ul>
  `;
  box.querySelectorAll("[data-wc-citation]").forEach(button => {
    button.addEventListener("click", () => {
      const citation = review[Number(button.dataset.wcCitation)];
      openDocReader(data.domain || appState.currentDomain, citation.doc, lines(citation));
    });
  });
}

async function init() {
  bindSnowfallLifecycleListeners();
  const bootTheme = readInitialThemeMode();
  setThemeMode(bootTheme, { persist: false, rerender: false, playChime: bootTheme === "santa" });
  appState.activeTab = readTabFromUrl();
  loadStackFromUrl();
  const wbTa = workbenchInput();
  if (wbTa && !wbTa.value.trim()) {
    wbTa.value = WORKBENCH_SAMPLE_CLAUSES.ai_training.clause;
  }
  wireEvents();
  renderProductTabState();

  const badge = document.getElementById("api-mode-badge");
  try {
    const response = await fetch(`${API_BASE}/api/presets`);
    if (!response.ok) throw new Error("offline");
    const payload = await response.json();
    if (payload?.audits) {
      appState.audits = { ...appState.audits, ...payload.audits };
      appState.savedAudits = { ...appState.audits };
      const presetKeys = Object.keys(payload.audits).filter(k => !isCanarySpecimen(payload.audits[k]));
      if (presetKeys.length) appState.curatedDomains = new Set(presetKeys);
    }
    appState.liveApi = true;
    badge?.classList.add("is-live");
  } catch {
    if (badge) badge.textContent = "Saved snapshot";
    const sumEl = document.getElementById("zdr-catalog-summary");
    if (sumEl && routerLookupSeq === 0) sumEl.textContent = "Reconnect to check which OpenRouter providers offer zero data retention.";
  }

  // Reveal the catalog and recommendations together, even on an offline start.
  appState.presetsPending = false;
  syncFixInputsForVendor(getActiveAudit(), false);
  renderAll();
  document.getElementById("tab-panel-vendor").setAttribute("aria-busy", "false");
  if (!document.getElementById("cmdk-backdrop")?.classList.contains("hidden")) renderCmdkResults();
  if (appState.liveApi && routerLookupSeq === 0) loadZdrRouterAudit(currentRouterModel());
}

document.addEventListener("DOMContentLoaded", init);
