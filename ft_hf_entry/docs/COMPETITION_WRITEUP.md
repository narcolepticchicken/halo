# Leak-Free Real-Web Z3-Verified Two-Stage Halo SFT and Contrastive Offline DAPO LoRA on Qwen3-8B for Five-Category Vendor Policy Auditing (`v6`)

**Team lead:** @narcolepticchicken
- Competition: White Circle Halo Competition track `ft-hf`
- Base model: `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218`
- Post-trained checkpoint: `narcolepticchicken/litil-clause-verifier-qwen3-8b` at `r=80` and `lora_alpha=160` BF16 LoRA
- Training and evaluation dataset: `narcolepticchicken/litil-clause-verifier-data`
- Code branch: `ft-hf` on `whitecircle/halo` `1.3.0`, base commit `71fadc48426797d70e9f69a90944587dd86d839a`

Engineering and procurement teams review a SaaS or AI vendor's public trust center against its governing Master Services Agreement, Data Processing Addendum, and Service Level Agreement. They also inspect browser network traffic before sending source code or customer payloads. Untrained `Qwen/Qwen3-8B` fails that audit under a formal verifier. We ran `351` three-seed rollouts across `117` held-out `real_world_blind` excerpts from `27` unseen crawled vendors. Untrained `Qwen/Qwen3-8B` scored `0.0513` verdict accuracy, `0.0057` grounded pass rate, `0.1538` span grounding and Z3 agreement, and a `1.0000` false-unknown abstention rate.

We post-trained `Qwen/Qwen3-8B` inside `whitecircle/halo` `1.3.0` on `1` NVIDIA H200 GPU with a unified two-stage leak-free exact-quote SFT and 1-to-1 length-matched contrastive Offline DAPO curriculum (`v6`). Closed-form rank-additive block-matrix composition merges Stage 1 (`r=64`, `lora_alpha=128`) and Stage 2 (`r=16`, `lora_alpha=32`) into a standalone `r=80`, `lora_alpha=160` BF16 LoRA adapter with `max_fp32_relative_error=4.35e-07`. Evaluations ran across seeds `42`, `43`, and `44` at `temperature=0.6` with local Z3 `QF_LIA` re-verification (`--require-z3`).

On `real_world_blind`, `v6` lifts out-of-distribution verdict accuracy `10.50x` from `0.0513` on Base and `0.4188` on `v5` to `0.5385`. That adds `+48.72` percentage points over Base at paired McNemar `p=1.874e-42` and `+11.97` percentage points over `v5` at `p=8.247e-04`. Grounded pass rate climbs from `0.0057` on Base and `0.4046` on `v5` to `0.5328` (`+12.82` percentage points over `v5`, `p=3.124e-04`). Span grounding and Z3 agreement reaches `0.8746`, Z3 executed agreement holds at `1.0000`, risk-flag PPV reaches `0.7608`, and false-unknown abstention drops from `1.0000` on Base and `0.3484` on `v5` to `0.1922`.

On sanitized unseen `val` across `60` items and `180` rollouts, three-seed verdict accuracy and grounded pass rate both climb to `0.8667` at `p=7.513e-07`, with `1.0000` clean-twin specificity and `0.9345` clean-twin PPV. On sanitized `dev` across `60` items and `180` rollouts, verdict accuracy and grounded pass rate both reach `0.8889` at `p=6.974e-08`, with `1.0000` clean-twin specificity and `0.9361` clean-twin PPV.

## Dual Z3 `QF_LIA` and Finite-State Verifier Architecture

Language-model compliance summaries fail when they paraphrase clauses, invert document hierarchy, or invent line spans. `ft_hf_entry/carveout/policy_verifier.py` routes every prediction through a fail-closed two-engine verification pipeline across five commercial risk categories: `data_retention_and_training`, `output_and_ip_rights`, `renewal_and_term_changes`, `sla_and_liability`, and `website_pre_consent_trackers`.

1. Cryptographic SHA-256 and exact-quote line resolution: Each candidate predicate must cite a source filename, matching document SHA-256 digest, and a complete `verbatim_quote` substring without `...` truncation. `find_verbatim_quote_span_in_lines` in `ft_hf_entry/scripts/eval_5axis_qwen3.py` deterministically resolves single-line and multi-line verbatim quotes to exact 1-indexed `[start_line, end_line]` spans and rejects paraphrased or ungrounded strings.
2. Independent dual verification: Extracted `front_claims` from trust pages, pricing summaries, and product docs and `gov_obligations` from binding DPAs, MSAs, SLAs, order forms, and `.har` captures run simultaneously through two independent checkers. Those checkers are a Python Cartesian finite-state enumerator (`enumerate_clause_discrepancy`) and an SMT-LIB2 `QF_LIA` encoding solved by `Z3Prover/z3` (`z3_verify_clause_discrepancy`).
3. Precedence-aware fail-closed semantics: When a higher-rank governing schedule weakens a front-page commitment or asserts an explicit `Notwithstanding` override, both checkers derive `CARVE-OUT`. Silent conflicts at equal rank without explicit override resolve to `CONTRADICTION`. Compatible commitments resolve to `CONSISTENT`, while any ungrounded quote, external NDA deferral gate, vacuous predicate, or checker disagreement forces `UNKNOWN`.

## Failure Diagnosis on `v5` and Unified Leak-Free `v6` Curriculum

Auditing `v5`'s primary rollout logs across `real_world_blind` and `val` exposed four concrete defects that `v6` fixes:

1. Two-stage curriculum mismatch and real-web false-unknown bias: In `v5`, Stage 1 SFT still trained on `v4` (`242` items with `0` real-vendor `CARVE-OUT` examples in `sla_and_liability` or `output_and_ip_rights` and `22.3%` real-web `UNKNOWN` items), while Stage 2 GRPO at `lr=3.5e-6` moved log-probabilities by only `0.003` nats and included `0` false-unknown negative pairs. On `real_world_blind`, `56` of `57` grounded false-unknown failures emitted all-null governing fields. Version `v6` trains Stage 1 SFT and Stage 2 Offline DAPO on a unified leak-free dataset spanning all five categories, reserves `UNKNOWN` strictly for explicit NDA, portal, or blocked-probe deferral gates, and adds `60` false-unknown contrastive losers in Stage 2.
2. Synthetic bracket watermark removal and peer-rank `CONTRADICTION` calibration: On sanitized `val`, `36` of `57` `v5` errors inflated peer-rank `CONTRADICTION` boxes (`front_rank == gov_rank`) into `CARVE-OUT` because `v4` synthetic anchors contained artificial `[V4TR...]` bracket tags absent at evaluation time. Version `v6` strips every synthetic watermark tag, adds blocked-probe `website_pre_consent_trackers` gates, and pairs `45` peer-contradiction winners against rank-inflated `CARVE-OUT` losers, lifting `val` accuracy from `0.6833` to `0.8667`.
3. RFC-8259 JSON escaping and single-sentence quote discipline: All `22` invalid-JSON blind rollouts in `v5` terminated with `}` yet failed `json.loads` on unescaped Firecrawl backslashes (`\.`) or inner quotes (`"AS IS"`). Version `v6` trains on crisp single-sentence verbatim substrings extracted from raw markdown lines with strict RFC-8259 JSON escaping and explicit polarity-comparison `<think>` traces, lifting blind grounding from `0.8177` to `0.8746`.
4. Two-stage Halo `1.3.0` LoRA and closed-form rank-additive combination:
   - Stage 1 SFT in `ft_hf_entry/configs/halo/sft_qwen3_8b_5axis_v6_lora.yaml` trains BF16 LoRA at `r=64`, `lora_alpha=128`, and `lora_dropout=0.0` across `252` linear projections for `3.0` epochs and `129` steps over `651,978` unmasked output tokens to `eval_loss=0.0102` at `learning_rate=8.0e-5` and `max_length=8192`. Training covers `370` Z3-verified boxes across `74` vendors with `0.0` vendor or word 5-gram Jaccard overlap against every held-out split, then merges into BF16 base weights.
   - Stage 2 Offline DAPO in `ft_hf_entry/configs/halo/offline_grpo_qwen3_8b_5axis_v6_lora.yaml` trains `2.0` epochs and `86` steps over `652,302` unmasked output tokens (`eval_negative/kl_mean=0.0021`) of delta BF16 LoRA at `r=16` and `lora_alpha=32` using `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.06`, `learning_rate=1.2e-5`, and `min_log_prob=-3.0` across `268` White-Circle-filtered 1-to-1 groups totaling `536` completions across `70` vendors (`median neg_to_pos_token_ratio=0.9913`, `mean_group_reward_std=0.5022`).
   - `ft_hf_entry/scripts/combine_peft_lora_adapters.py` composes Stage 1 and Stage 2 LoRA factors into standalone `r=80`, `lora_alpha=160` checkpoint `narcolepticchicken/litil-clause-verifier-qwen3-8b` with `max_fp32_relative_error=4.35e-07`.

## Three-Seed Before/After Results and Non-Regression Guardrails

All evaluations ran on `1` NVIDIA H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` across seeds `42`, `43`, and `44` (`repeats=3`) at `temperature=0.6`, `max_tokens=2048`, and `--require-z3`:

| Split and Checkpoint | Items | 3-Seed Verdict Mean | Seed 42 / 43 / 44 | Grounded Pass | Grounding and Z3 | False Unknown | Clean-Twin Spec / PPV | Wall Time (s) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `real_world_blind` Base | 117 | `0.0513` | `0.0513` / `0.0513` / `0.0513` | `0.0057` | `0.1538` | `1.0000` | `1.0000` / `0.0000` | `718.7` |
| `real_world_blind` `v5` | 117 | `0.4188` | `0.4359` / `0.4274` / `0.3932` | `0.4046` | `0.8177` | `0.3484` | `0.8621` / `0.4238` | `417.2` |
| `real_world_blind` `v6` | 117 | `0.5385` | `0.5470` / `0.5470` / `0.5214` | `0.5328` | `0.8746` | `0.1922` | `0.5287` / `0.4203` | `484.0` |
| Sanitized `val` Base | 60 | `0.2556` | `0.2500` / `0.2667` / `0.2500` | `0.1111` | `0.3500` | `0.9926` | `1.0000` / `0.3333` | `217.5` |
| Sanitized `val` `v5` | 60 | `0.6833` | `0.7000` / `0.7000` / `0.6500` | `0.6611` | `0.9556` | `0.0296` | `1.0000` / `0.8566` | `131.4` |
| Sanitized `val` `v6` | 60 | `0.8667` | `0.8833` / `0.9000` / `0.8167` | `0.8667` | `0.9889` | `0.0222` | `1.0000` / `0.9345` | `179.1` |
| Sanitized `dev` Base | 60 | `0.2611` | `0.2667` / `0.2500` / `0.2667` | `0.0944` | `0.3945` | `0.9852` | `1.0000` / `0.6667` | `229.0` |
| Sanitized `dev` `v5` | 60 | `0.6833` | `0.6833` / `0.6667` / `0.7000` | `0.6778` | `0.9833` | `0.0148` | `1.0000` / `0.8660` | `162.4` |
| Sanitized `dev` `v6` | 60 | `0.8889` | `0.9333` / `0.8333` / `0.9000` | `0.8889` | `0.9944` | `0.0074` | `1.0000` / `0.9361` | `214.5` |

Per-category three-seed verdict accuracy across `real_world_blind`, sanitized `val`, and sanitized `dev`:

| Audit Category | Blind Items | `blind` Base | `blind` `v5` | `blind` `v6` | `val` `v5` | `val` `v6` | `dev` `v5` | `dev` `v6` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `data_retention_and_training` | 19 | `0.0000` | `0.2632` | `0.3333` | `0.7500` | `0.8611` | `0.7222` | `0.8611` |
| `output_and_ip_rights` | 25 | `0.1200` | `0.5333` | `0.3733` | `0.6389` | `0.8889` | `0.6667` | `0.9167` |
| `renewal_and_term_changes` | 27 | `0.0370` | `0.3457` | `0.6667` | `0.7500` | `0.8611` | `0.7500` | `0.8889` |
| `sla_and_liability` | 21 | `0.0952` | `0.4445` | `0.6349` | `0.7222` | `0.8889` | `0.7500` | `1.0000` |
| `website_pre_consent_trackers` | 25 | `0.0000` | `0.4800` | `0.6400` | `0.5555` | `0.8333` | `0.5278` | `0.7778` |

On the `20`-prompt general capability non-regression check (`ft_hf_entry/artifacts/eval_general_qwen3_v6.json`), prompts run under the standard Qwen3 chat template at `enable_thinking=false`, `temperature=0.0`, `max_new_tokens=1024`, and `seed=42`. Both Base and `v6` pass `18` of `20` prompts at `0.9000` with `0.0000` delta in `23.90` seconds Base and `24.26` seconds `v6`.

## Exact Reproduction Commands

```bash
# 1. End-to-end two-stage v6 training + rank-additive LoRA combination (27 min on 1x H200)
bash ft_hf_entry/scripts/reproduce_train.sh

# 2. Full 3-seed Base vs v6 evaluation + local Z3 re-verification (22s CPU Z3 preflight)
bash ft_hf_entry/reproduce_eval.sh --full

# 3. Judge CLI overrides for custom base model, adapter repo/directory, or seeds
bash ft_hf_entry/reproduce_eval.sh \
  --base-model=Qwen/Qwen3-8B \
  --adapter-repo=narcolepticchicken/litil-clause-verifier-qwen3-8b \
  --seeds=42,43,44
```

`ft_hf_entry/reproduce_eval.sh` bootstraps pinned `z3-solver==4.13.3.0` if absent inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, resolves missing evaluation splits from `narcolepticchicken/litil-clause-verifier-data` into `${TMPDIR:-/tmp}/carveout_ft_hf_reproduce/eval_data`, fails closed (`exit 1`) on missing inputs, and writes all outputs outside the repository tree. `ft_hf_entry/scripts/reproduce_train.sh` hydrates `narcolepticchicken/litil-clause-verifier-data` if local JSONLs are absent and passes `--report_to=none` to every Halo trainer invocation.

## Third-Party Models, Datasets, and Versions

- Base model: `Qwen/Qwen3-8B` at commit `b968826d9c46dd6066d109eabc6255188de91218` under `apache-2.0` license
- Training framework: `whitecircle/halo` `1.3.0` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` at base commit `71fadc48426797d70e9f69a90944587dd86d839a`
- Formal solver: `Z3Prover/z3` (`z3-solver==4.13.3.0`, MIT license)
- Submitted model and datasets under `apache-2.0`: `narcolepticchicken/litil-clause-verifier-qwen3-8b`, `narcolepticchicken/litil-clause-verifier-data`, and
- Public vendor URL pointers: non-blind training domains and `27` unseen `real_world_blind` domains indexed by URL and SHA-256 in `ft_hf_entry/data/public_vendor_url_pointers.json`

## Limitations

On `real_world_blind`, leak-free `v6` reaches `0.8746` span grounding and Z3 execution alongside `0.5385` verdict accuracy and `0.5328` grounded pass. Reducing false-unknown over-abstention from `0.3484` on `v5` to `0.1922` on `v6` lifts risk-flag PPV to `0.7608` and adds `+12.82` percentage points of blind grounded pass. That calibration lowers blind `clean_twin_specificity` from `0.8621` to `0.5287` with `clean_twin_ppv=0.4203` and `unknown_recall=0.5000` when broad legal disclaimers co-occur with plan promises on multi-section web pages. On sanitized `val` and `dev`, `clean_twin_specificity` holds at `1.0000` with `clean_twin_ppv` at `0.9345` and `0.9361`. Checkpoint and dataset repositories stay private until `final_review: true`.

## Platforms used

- **Hugging Face Jobs:** Executed leak-free `v6` two-stage training, BF16 base merge, and rank-additive LoRA combination on `1x NVIDIA H200` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in HF Job `6b1ca1a9cc12545d6563c28e` in `1,619.71` training seconds (`27` minutes, `$2.2496` USD), followed by `real_world_blind` and `val` 3-seed evaluations inside the same `2,398`-second job (`$3.3306` USD total). Completed `dev` 3-seed and `20`-prompt general non-regression evaluations on `1x NVIDIA H200` in HF Job `6b1cd36683f78225c49ff6e4` over `896` running seconds (`$1.2444` USD) following a `244`-second startup retry `6b1cd22683f78225c49ff36c` (`$0.3389` USD), alongside Base 3-seed evaluations in HF Jobs `6b1b9e977e960a4a633765d0`, `6b1ba3407e960a4a63377ec5`, and `6b1ba3401d2c2e31c0b5695f`.
- **Hugging Face Hub:** Hosts private LoRA checkpoint `narcolepticchicken/litil-clause-verifier-qwen3-8b` and private dataset `narcolepticchicken/litil-clause-verifier-data` with zero idle GPU time.
- **Firecrawl and White Circle API for offline dataset preparation:** Used offline prior to training to crawl public Markdown policy URLs and audit `120` `v6` contrastive RL groups totaling `240` completions in `53.51` seconds at `$0.6000` USD (`12` flagged winners vetoed, `18` flagged losers penalized); `partner_tracks: []` on `ft-hf`, and `reproduce_train.sh` and `reproduce_eval.sh` make zero live partner API calls.
