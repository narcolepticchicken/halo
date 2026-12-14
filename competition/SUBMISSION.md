# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `ft-hf`, model `Qwen/Qwen3-8B`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

We post-trained `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218` inside Halo `1.3.0` for `5`-category vendor policy auditing verified by Z3 `QF_LIA` in `ft_hf_entry/carveout/policy_verifier.py`, shared with sibling `ft-inkling` under FAQ `42`. Earlier synthetic-only `v2` scored `0.0684` on `117` `real_world_blind` items from `27` crawled vendors, `v3` scored `0.1852`, and `v5` reached `0.4188` verdict accuracy and `0.4046` grounded pass. Version `v5` had `0.3484` false-unknown abstention and lacked real-web `sla_and_liability` and `output_and_ip_rights` SFT carve-outs. Raw third-party policy bundles are omitted from git and replaced by `public_vendor_url_pointers.json` and `narcolepticchicken/litil-clause-verifier-data` under FAQ `95`.

Version `v6` at `narcolepticchicken/litil-clause-verifier-qwen3-8b` unifies both stages with `0.0` vendor or `5`-gram Jaccard overlap. Stage `1` SFT trains `3` epochs and `129` steps of BF16 LoRA at `r=64`, `alpha=128`, `lr=8e-5`, and `max_length=8192` across `252` projections and `651978` tokens to `eval_loss=0.0102`. Its `370` Z3-verified boxes from `74` vendors combine `110` crawled boxes across `19` domains, `140` URL-slug boxes across `30` domains, and `120` canonical anchors across `25` domains before BF16 base merge. Stage `2` Offline DAPO trains `2` epochs and `86` steps at `r=16`, `alpha=32`, `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.06`, `lr=1.2e-5`, and `min_log_prob=-3.0`. It covers `652302` tokens across `268` White-Circle-filtered `2`-completion groups totaling `536` completions across `70` vendors at median token ratio `0.9913`. Rank-additive composition builds one `r=80`, `alpha=160` adapter with `max_fp32_relative_error=4.35e-07`.

## Result

Evaluated on `1` `H200` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` across `3` seeds `42`, `43`, and `44` at `temperature=0.6`:

- `real_world_blind` across `117` items and `27` unseen crawled vendors: verdict accuracy rises `10.50x` from `0.0513` Base and `0.4188` `v5` to `0.5385` at `p=8.247e-04` vs `v5`, and grounded pass rises from `0.0057` Base and `0.4046` `v5` to `0.5328` at `p=3.124e-04`.
- Grounding and Z3 reach `0.8746`, Z3 executed agreement holds at `1.0`, risk-flag PPV reaches `0.7608`, and false unknown drops from `1.0` Base to `0.1922`.
- Sanitized unseen `val` across `60` items reaches `0.8667` vs `0.2556` Base, `dev` across `60` items reaches `0.8889` vs `0.2611` Base with `1.0` `clean_twin_specificity`, and `20`-prompt general capability holds at `0.9` across `18` of `20`.

## How to reproduce

```bash
bash ft_hf_entry/reproduce_eval.sh --full
```

Pass `--model` with `Qwen/Qwen3-8B`, `narcolepticchicken/litil-clause-verifier-qwen3-8b`, or a retrained directory plus `--seed` for single-model reruns. Pass `--fresh-seed` or run `python3 ft_hf_entry/scripts/build_5axis_policy_boxes.py --fresh-seed 42 --fresh-out /tmp/fresh.jsonl` for unseen Z3-verified items. `bash ft_hf_entry/scripts/reproduce_train.sh` accepts `--seed` and `--output-dir` and trains `v6` in `27` minutes on `1` `H200`.

## What it builds on

- [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- [whitecircle/halo](https://github.com/whitecircle/halo)
- [Z3Prover/z3](https://github.com/Z3Prover/z3)

## Limits

Cutting blind false-unknown abstention from `0.3484` to `0.1922` raises risk-flag PPV to `0.7608` while lowering blind `clean_twin_specificity` from `0.8621` to `0.5287` at `0.4203` `clean_twin_ppv` on multi-section web pages. Sanitized `val` and `dev` hold `1.0` specificity.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-02
