# Five-axis Z3-verified Qwen3-8B policy and wire auditor (`v6`)

Team lead: `@narcolepticchicken`
Model checkpoint: `narcolepticchicken/litil-clause-verifier-qwen3-8b`
Training and evaluation dataset: `narcolepticchicken/litil-clause-verifier-data`
Code branch: `ft-hf` on `whitecircle/halo` 1.3.0, base commit `71fadc48426797d70e9f69a90944587dd86d839a`

We post-trained `Qwen/Qwen3-8B` inside Halo 1.3.0 to extract structured policy predicates and verbatim SHA-256 line-span citations across five SaaS and AI contract risk categories. `carveout/policy_verifier.py` checks every prediction against a deterministic Python finite-state enumerator and a Z3 `QF_LIA` SMT solver. Across seeds 42, 43, and 44 at `temperature=0.6` with `--require-z3`, leak-free `v6` lifts out-of-distribution `real_world_blind` verdict accuracy across 117 items from 27 unseen crawled vendors `10.50x` from `0.0513` on Base and `0.4188` on `v5` to `0.5385`. Grounded pass rises to `0.5328` at paired McNemar `p=3.124e-04` versus `v5`. On sanitized unseen `val` across 60 items, `v6` lifts accuracy and grounded pass from `0.2556` on Base and `0.6833` on `v5` to `0.8667` at `p=7.513e-07`. On sanitized `dev` across 60 items, `v6` reaches `0.8889` at `p=6.974e-08`, while holding 20-prompt general capability non-regression at `0.9000` across 18 of 20 prompts with `0.0000` delta.

## What changed and why

Synthetic-only `v2` scored `0.0684` on `real_world_blind`, `v3` scored `0.1852` due to `...`-truncated `<think>` quote previews, and `v5` reached `0.4188` accuracy and `0.4046` grounded pass alongside `0.6833` on `val` and `dev`. Auditing `v5` rollout logs showed that Stage 1 SFT still used `v4` data with `0` real-web `sla_and_liability` or `output_and_ip_rights` carve-outs and frequent `UNKNOWN` abstentions. Synthetic bracket watermarks also drove peer-rank `CONTRADICTION` inflation on `val`. Version `v6` unifies Stage 1 SFT and Stage 2 Offline DAPO with `0.0` vendor or word 5-gram Jaccard overlap against all held-out splits. It strips every synthetic watermark tag, enforces crisp single-sentence RFC-8259 JSON escaping, and replaces raw third-party web bundles in git with `public_vendor_url_pointers.json` and `rebuild_from_public_urls.py` under FAQ 95.

1. Stage 1 SFT trains BF16 LoRA at `r=64` and `alpha=128` for 3 epochs across `129` steps and `651,978` unmasked tokens to `eval_loss=0.0102` over 252 linear projections on 370 exact-quote boxes across 74 vendors (`110` crawled vendor boxes across 19 domains, `140` URL-slug multi-clause boxes across 30 domains, and `120` watermark-free canonical anchors across 25 domains), then merges into `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218`.
2. Stage 2 Offline DAPO trains 2 epochs across `86` steps and `652,302` unmasked tokens of delta BF16 LoRA at `r=16` and `alpha=32` with `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.06`, `lr=1.2e-5`, and `min_log_prob=-3.0` over 268 White-Circle-filtered 1-to-1 contrastive groups totaling `536` completions across 70 vendors at median token ratio `0.9913`.
3. `combine_peft_lora_adapters.py` composes both stages into standalone `r=80`, `alpha=160` checkpoint `narcolepticchicken/litil-clause-verifier-qwen3-8b` with `max_fp32_relative_error=4.35e-07` in 27 minutes on 1 NVIDIA H200.

## Three-seed evaluation results

| Split and model | Items | Verdict accuracy | Std and range | Grounded pass | Grounding and Z3 | False unknown | Clean-twin spec / PPV |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `real_world_blind` Base | 117 | 0.0513 | 0.0000, 0.0513..0.0513 | 0.0057 | 0.1538 | 1.0000 | 1.0000 / 0.0000 |
| `real_world_blind` `v5` | 117 | 0.4188 | 0.0185, 0.3932..0.4359 | 0.4046 | 0.8177 | 0.3484 | 0.8621 / 0.4238 |
| `real_world_blind` `v6` | 117 | 0.5385 | 0.0121, 0.5214..0.5470 | 0.5328 | 0.8746 | 0.1922 | 0.5287 / 0.4203 |
| Sanitized `val` Base | 60 | 0.2556 | 0.0079, 0.2500..0.2667 | 0.1111 | 0.3500 | 0.9926 | 1.0000 / 0.3333 |
| Sanitized `val` `v5` | 60 | 0.6833 | 0.0236, 0.6500..0.7000 | 0.6611 | 0.9556 | 0.0296 | 1.0000 / 0.8566 |
| Sanitized `val` `v6` | 60 | 0.8667 | 0.0360, 0.8167..0.9000 | 0.8667 | 0.9889 | 0.0222 | 1.0000 / 0.9345 |
| Sanitized `dev` Base | 60 | 0.2611 | 0.0079, 0.2500..0.2667 | 0.0944 | 0.3945 | 0.9852 | 1.0000 / 0.6667 |
| Sanitized `dev` `v5` | 60 | 0.6833 | 0.0136, 0.6667..0.7000 | 0.6778 | 0.9833 | 0.0148 | 1.0000 / 0.8660 |
| Sanitized `dev` `v6` | 60 | 0.8889 | 0.0416, 0.8333..0.9333 | 0.8889 | 0.9944 | 0.0074 | 1.0000 / 0.9361 |

## How to reproduce

```bash
bash ft_hf_entry/scripts/reproduce_train.sh
bash ft_hf_entry/reproduce_eval.sh --full
```

## Third-party materials

- `Qwen/Qwen3-8B`: https://huggingface.co/Qwen/Qwen3-8B
- `whitecircle/halo`: https://github.com/whitecircle/halo
- `Z3Prover/z3`: https://github.com/Z3Prover/z3

## Limits

On `real_world_blind`, `v6` achieves `0.8746` grounding, `0.5385` verdict accuracy, and `0.5328` grounded pass. Cutting false-unknown abstention from `0.3484` to `0.1922` yields `0.7608` risk-flag PPV while lowering blind `clean_twin_specificity` from `0.8621` to `0.5287` with `clean_twin_ppv=0.4203` and `unknown_recall=0.5000`. On sanitized `val` and `dev`, `clean_twin_specificity` holds at `1.0000` with `clean_twin_ppv` above `0.934`. Checkpoints and datasets stay private until `final_review: true`.

## Platforms used

- **Hugging Face Jobs:** Ran `v6` two-stage training, BF16 merge, and rank-additive LoRA composition on `1x NVIDIA H200` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in `27` minutes (`1,619.71` s, `$2.2496` USD) plus 3-seed `real_world_blind` and `val` evaluations in HF Job `6b1ca1a9cc12545d6563c28e` totaling `2,398` s at `$3.3306` USD, and `dev` 3-seed plus 20-prompt general non-regression in HF Job `6b1cd36683f78225c49ff6e4` totaling `896` s at `$1.2444` USD.
- **Hugging Face Hub:** Hosts private adapter `narcolepticchicken/litil-clause-verifier-qwen3-8b` and private dataset `narcolepticchicken/litil-clause-verifier-data` with zero idle GPU time.
- **Firecrawl and White Circle API for offline dataset preparation:** Used offline prior to training to crawl public Markdown policy URLs and verify `120` `v6` contrastive groups across `240` completions in `53.51` s at `$0.6000` USD; `partner_tracks: []` on `ft-hf`, and reproduction scripts make zero live partner API calls.
