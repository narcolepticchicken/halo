# Litil Clause Check

**Team lead:** @narcolepticchicken

Built for the White Circle Halo Competition. Litil Clause Check compares a vendor's public promises with the terms that govern your plan. You can trace a finding to both documents, edit a clause and run the check again.

[Open the live app](https://carveout.lovable.app) | [Hugging Face Space](https://huggingface.co/spaces/narcolepticchicken/clause-check) | [Technical writeups](https://narcolepticchicken-litil-halo-writeups.static.hf.space/) | [Watch the walkthrough](https://narcolepticchicken-litil-halo-writeups.static.hf.space/demo/litil_clause_check_walkthrough_1080p.mp4) | [English captions](https://narcolepticchicken-litil-halo-writeups.static.hf.space/demo/litil_clause_check_walkthrough_1080p.vtt)


## Five contract and network checks

| Check | What you can verify |
| --- | --- |
| Data retention and training | Does a deletion promise cover error payloads, telemetry and feedback on your plan? |
| Service credits | How much of the invoice qualifies after the outage threshold, exclusions and claim deadline? |
| Exit and renewal | When must you give notice, and what happens to earlier discounts if you cancel? |
| Output and benchmark rights | Who owns the output and adapter weights, and can you publish benchmark results? |
| Browser traffic | Which third parties received requests before consent, and which ones did the vendor disclose? |

Both Inkling models calculated a `$0` service credit in the synthetic `mux.com` agreement from Blind-30, case `ub_t03_A` at seed 42. Both read the credit formula, but the base model reported that the plan had no service level agreement. The `v22` adapter applied the agreement and explained why the claim yielded no credit.

## Local setup

You can run the checks locally with Python 3.11 or later and the project's test dependencies. Run these commands at the root of this checkout with `z3-solver==4.13.3.0` installed.

```bash
PYTHONPATH=. python3 scripts/ensure_hf_datasets.py --profile eval
HF_HUB_OFFLINE=1 PYTHONPATH=. python3 -m pytest -q \
  tests/test_product_engine_quality.py tests/test_ui_copy_antislop.py
PYTHONPATH=. python3 -m carveout.web_api --host 127.0.0.1 --port 4188
```

Open [the local workbench](http://127.0.0.1:4188) and choose a vendor and plan. For a missing schedule, upload a PDF, DOCX or Markdown copy you can share with the server. A browser capture can show requests before consent but cannot establish what a server forwards later.

## Post-trained models on Halo 1.3.0

Inkling passed 35 more episodes, including 27 additional checks for browser traffic before consent. We ran the four comparisons on H200s with `repeats=3` and seeds `42, 43, 44`. The branches share [Halo 1.3.0](https://github.com/whitecircle/halo) at commit `71fadc48426797d70e9f69a90944587dd86d839a`.

| Track | Base model | Checkpoint | Test | Base | Post-trained |
| --- | --- | --- | --- | ---: | ---: |
| [ft-inkling](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-inkling.html) | `thinkingmachines/Inkling-2-Mini` | [narcolepticchicken/litil-clause-audit-inkling-2-mini](https://huggingface.co/narcolepticchicken/litil-clause-audit-inkling-2-mini) | Held-out episodes | 0.7815 (211/270) | 0.9111 (246/270) |
| [ft-meta](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-meta.html) | `meta-models/Muse-Glimmer-30B` | [narcolepticchicken/litil-clause-redliner-muse-glimmer-30b](https://huggingface.co/narcolepticchicken/litil-clause-redliner-muse-glimmer-30b) | Clause edits passing all four gates | 0.2074 (56/270) | 0.8296 (224/270), 4.00x |
| [ft-hf](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-hf.html) | `Qwen/Qwen3-8B` | [narcolepticchicken/litil-clause-verifier-qwen3-8b](https://huggingface.co/narcolepticchicken/litil-clause-verifier-qwen3-8b) | Blind vendor verdict accuracy | 0.0513 (18/351) | 0.5385 (189/351), 10.50x |
| [ft-mistral](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-mistral.html) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | [narcolepticchicken/litil-clause-redliner-ministral-8b](https://huggingface.co/narcolepticchicken/litil-clause-redliner-ministral-8b) | Clause edits passing all four gates | 0.0000 (0/270) | 0.6926 (187/270) |

The [Inkling triplet pass rate](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-inkling.html) rose from 0.6111 to 0.7666 when we required all three variants to pass together. Positive predictive value (PPV) held at 1.0000, false clearances at 0.0000 and general accuracy at 0.9500.

Eight more answers passed the read check on the untouched Blind-30 test across ten vendors. We ran both models on Modal B200s and required the correct status, exact values and evidence from both documents. Requiring citations at the target lines we fixed before inference narrowed the gain to two answers.

| Blind-30 check | Base | `v22` |
| --- | ---: | ---: |
| Read-verified status and exact witness | 0.8222 (74/90) | 0.9111 (82/90) |
| Pre-frozen target spans | 0.7111 (64/90) | 0.7333 (66/90) |
| Strict triplets | 0.5333 (16/30) | 0.6000 (18/30) |

Qwen grounded 187 of its 189 correct verdicts for a pass rate of 0.5328 on the blind out-of-distribution test. The test covers 117 items from 27 unseen crawled vendors, each evaluated on three seeds. Accuracy rose from 0.2556 to 0.8667 on the validation split and reached 0.8889 on the development split. Z3 agreed with the enumerator on the 278 calls it executed, a rate of 1.0000.

Muse reduced inference time from 790.8 s to 321.49 s for 270 edits on one H200. Ministral improved from 0.4963 on `v3` to 0.6926 on `v4` under the same four checks. Both models had to change 12% to 38% of the words while preserving seven terms and correcting three defects.

## Halo throughput benchmarks

Gemma-4 tokenization reached 198,547,602.9 text-tokens/s on 16 CPUs, up from 2,994,445.6 under the reference implementation. We ran each benchmark with `repeats=3` and report GPU shapes as sequence length followed by batch size.

| Track | Model | Hardware | Workload and unit | Base | Optimized | Speedup | Other measurements |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| [opt-gemma](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-gemma.html) | `google/gemma-4-26B-A4B-it` | 16 CPUs | Tokenization, text-tokens/s | 2,994,445.6 | 198,547,602.9 | 66.3053x | Whole pinned text sample; data processing rose from 2,518.6 to 99,800.4 rows/s at 39.6257x. |
| [opt-gpt-oss](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-gpt-oss.html) | `openai/gpt-oss-20b` | 16 CPUs | Data processing, rows/s | 1,380.9 | 50,658.6 | 36.6849x | Tokenization reached 37.0927x on 16 CPUs; on 3x H200, weight sync rose from 1.35 to 2.96 syncs/s at 2.1846x. |
| [opt-mistral](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-mistral.html) | `mistralai/Mistral-Small-4-119B-2603` | 16 CPUs | Data processing, rows/s | 4,790.6 | 150,150.2 | 31.3423x | Tokenization reached 35.8693x on 16 CPUs; Ministral-3-8B training reached a 5.0932x geometric mean on 1x H200. |
| [opt-inkling](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-inkling.html) | `thinkingmachines/Inkling-2-Mini` | 1x RTX 6000 PRO | Supervised fine-tuning, tokens/s/GPU | 1,418.3 | 6,494.0 | 4.5788x | Geometric mean across 7 paired shapes from 1k to 8k tokens; unlocked 16k and 32k shapes, plus 25.0760x on 16 CPUs. |
| [opt-hf](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-hf.html) | `Qwen/Qwen3-4B-Instruct-2507` | 1x H200 | Reinforcement training, samples/s/GPU | 7.09 | 24.6 | 3.4669x | 4.47 to 13.9 at `6144x1` for 3.1069x and 11.3 to 43.6 at `6144x8` for 3.8683x. |
| [opt-meta](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-meta.html) | `meta-models/Muse-Glimmer-30B` | 1x H200 | Supervised fine-tuning, tokens/s/GPU | 2,313.0 | 6,513.0 | 2.8158x | Geometric mean across 9 paired shapes from 1k to 16k tokens; unlocked `32768x1` at 5,035.6 tokens/s/GPU, plus 26.6117x on 16 CPUs. |
| [opt-nemotron](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-nemotron.html) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | 1x H200 | Reinforcement training, tokens/s/GPU | 3,059.42 | 6,747.46 | 2.2055x | Measured at `6144x2`; 16-CPU tokenization reached 34.5184x and data processing reached 35.1652x. |

## Where the model still fails

`v22` missed a required citation on the clean `axiom.co` example `ub_t01_B` at seed 42. The status and values matched, but the verifier requires a quote from each document even for a clean result.

The model extracted 55 days of retention and correctly identified training permission on `test_0026_kestrelvoice_A` at seed 42. It attributed the exception to a definition in the Kestrel Voice terms, while seeds 43 and 44 correctly identified the plan restriction.

## Repository layout

| Directory | Contents |
| --- | --- |
| `carveout/` | HTTP handlers, document parsing, clause checks and the Z3 verifier |
| `web/` | Local workbench for vendor lookup, uploads and browser captures |
| `configs/halo/` | Training settings for each adapter |
| `scripts/` | Data preparation, evaluation and training commands |
| `docs/` | [Inkling](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-inkling.html), [Qwen](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-hf.html) and [optimization](https://narcolepticchicken-litil-halo-writeups.static.hf.space/index.html#benchmark-recipes) reports |

## Platforms used

| Platform | Usage | What ran there |
| --- | --- | --- |
| Lovable (`lovable`) | `$0.00` hosted workspace | https://carveout.lovable.app hosts the public Litil Clause Check web application for Best use of Lovable. Vendor lookup covers 97 crawled software and AI companies in the competition snapshot. You can upload PDF, DOCX or Markdown contracts and check a `.har` capture for pre-consent trackers. The live Z3 `QF_LIA` verifier tests proposed clause fixes. The side-by-side comparison shows the base model and `v22` on `ub_t03_A`, a synthetic agreement for `mux.com`. The page includes a narrated 1080p walkthrough with captions, the `ft-inkling` writeup and an 11-track benchmark table. The app calls our live FastAPI backend at https://narcolepticchicken-clause-check.hf.space through [carveout_entry/carveout/web_api.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/web_api.py), [carveout_entry/carveout/buyer_actions.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/buyer_actions.py) and [carveout_entry/carveout/policy_verifier.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/policy_verifier.py). |
| White Circle (`white-circle`) | `$9.18` on `ft-inkling`. The workspace ledger totals `$9.83` of a `$500.00` grant. | Halo's `WhiteCircleScorer` and `WhiteCircleTerm` scored 424 completions in 106 groups through [carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py) and [carveout_entry/scripts/score_offline_grpo_whitecircle.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/score_offline_grpo_whitecircle.py). The track total includes `$4.68` in recorded charges and an estimated `$4.50` for 540 replayed traces in [carveout_entry/scripts/eval_whitecircle_v22_full_540.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/eval_whitecircle_v22_full_540.py) and [carveout_entry/carveout/live_auditor.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/live_auditor.py). |
| Modal (`modal`) | `$472.75` (`$472.7493`) of a `$500.00` pooled grant, with `$0.00` overage | `ft-inkling` used `$407.36` (`$407.3620`) across 65.18 B200 GPU-hours and CPU work via [carveout_entry/scripts/modal_halo_runner.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/modal_halo_runner.py) and [carveout_entry/scripts/modal_live_api.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/modal_live_api.py). That includes `$11.3620` for the four-shard Blind-30 evaluation on B200s in [carveout_entry/scripts/run_modal_untouched_blind30_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_modal_untouched_blind30_eval.py). Round four trained on one B200 in 159 minutes with [carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py). |
| Modal H200 | `$55.58` (`$55.5781`) plus `$4.94` (`$4.9400`) within the Modal total | `opt-meta` used `$26.8663`, `opt-gpt-oss` used `$23.7318` and GPU probes used `$4.9800`. The separate `$4.9400` covered `opt-nemotron`. |
| Modal CPU | `$4.87` (`$4.8692`) within the Modal total | Five tracks ran `compare.py` on 16-vCPU containers, including 8-way runs. |
| Hugging Face Jobs | `$255.06` (`$255.0571`) of a `$300.00` grant | `ft-inkling` used `$83.54`, including `$82.46` for 29.45 H200 GPU-hours and `$1.08` for the 20-prompt general check. Other H200 jobs covered `ft-hf` `v6` (`$4.9139`), `ft-meta` `v2` (`$7.3037`), `ft-mistral` `v4` (`$1.6200`) and three-repeat optimization sweeps for `opt-hf` (`$1.7486`), `opt-meta` (`$14.9403`) and `opt-inkling` (`$14.6444`), plus screening runs. |
| Hugging Face Hub and Spaces | Models, datasets and hosting | The Hub stores adapters and data. We use Spaces for the [API](https://huggingface.co/spaces/narcolepticchicken/clause-check), [writeups](https://huggingface.co/spaces/narcolepticchicken/litil-halo-writeups), [Qwen auditor](https://huggingface.co/spaces/narcolepticchicken/litil-qwen3-auditor-api) and [Ministral verifier](https://huggingface.co/spaces/narcolepticchicken/litil-ministral3-redliner-api). |
| Baseten (`baseten`) | `$23.41` (`$23.4135`) of a `$200.00` grant | A Linux microVM ran 24/24 Python checks with a warm median of 137.53 ms via [carveout_entry/scripts/baseten_sandbox_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/baseten_sandbox_eval.py) and [carveout_entry/scripts/run_partner_deep_benchmarks.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_partner_deep_benchmarks.py). We routed uncertain cases to `meta-models/muse-spark-open` in a separate experiment with [carveout_entry/scripts/eval_blind_uncertainty_router.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/eval_blind_uncertainty_router.py). |
| OpenRouter (`openrouter`) | `$1.61` (`$1.6118`) of a `$15.00` grant | We counted 1,049 endpoints advertising zero data retention across 59 providers, ran 60 episodes and tested cache retention through [carveout_entry/scripts/openrouter_pareto_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/openrouter_pareto_eval.py), [carveout_entry/carveout/live_auditor.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/live_auditor.py) and [carveout_entry/carveout/buyer_actions.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/buyer_actions.py). |
| Firecrawl (`firecrawl`) | 1,491 of 11,000 credits | We used `/v2/map` and `/v2/scrape` alongside verified HTTPS captures to collect terms for 97 companies via [carveout_entry/scripts/firecrawl_ingest.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/firecrawl_ingest.py), [carveout_entry/scripts/build_real_world_transfer_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/build_real_world_transfer_eval.py) and [carveout_entry/scripts/verify_and_expand_vendor_catalog_20261212.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/verify_and_expand_vendor_catalog_20261212.py). Source URLs and SHA-256 digests identify each snapshot. |
