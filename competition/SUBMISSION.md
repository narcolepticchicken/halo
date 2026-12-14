# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `ft-mistral`, model `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why

We post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` at `fb3313d27dd71163eb24636a1845883489b542f2` inside Halo `1.3.0` on `RedlineRL`, which covers `310` clauses across `62` disjoint templates: `180` train, `40` validation, and `90` test with `0` overlap. Verifier code in `redlinerl_entry/redlinerl/` is shared with sibling `ft-meta` under FAQ `42` and `43`. Candidates must clear `4` gates strictly inside `redlined_clause`: word edit ratio in `[0.12, 0.38]`, full anchor retention, polarity-checked elimination of `3` traps, and unfenced JSON. Single-stage GRPO `v1` scored `0.1111`, unmatched `4`-to-`1` GRPO `v2` dropped to `0.0481` at `eval_negative/kl_mean` `9.0456`, and compact `v3` reached `0.4963` across `134` of `270` because `24` of `36` DPA targets put Subprocessor termination remedies in `rationale` for `0.0` DPA pass.

In `v4` at `narcolepticchicken/litil-clause-redliner-ministral-8b`, `build_v4_sft_and_dapo.py` repairs all `36` DPA and `36` AI `train.jsonl` targets in-clause with `0` novel `5`-gram overlap against validation or test. Stage `1` trains BF16 LoRA at rank `16` and `lora_alpha` `32` across `34` `ministral3` decoder layers with Pixtral frozen over `238` projections. It runs `3` epochs and `66` steps in `86.37` seconds at learning rate `1.0e-4` and `0.2052` mean edit ratio, reaching `0.55` on validation. After BF16 merge, Stage `2` runs `OfflineGRPOTrainer` for `43` steps in `150.0` seconds with `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.1`, `min_log_prob=-3.0`, and learning rate `2.0e-5`. Its `180` `1`-to-`1` near-miss groups total `360` completions at `eval_negative/kl_mean` `0.0155` and lift validation to `0.65`. Float64 QR-SVD builds one rank `32`, `lora_alpha` `64` adapter at `max_fp32_relative_error` `9.44e-8`.

## Result

We evaluated `270` held-out test rollouts over `90` clauses across `3` seeds `42`, `43`, and `44` at temperature `0.6` in `114.88` seconds on `1` `H200`. Checkpoint `v4` lifts strict `4`-gate pass rate from `0.0` on Base and `0.4963` on `v3` to `0.6926` across `187` of `270` rollouts. Seed pass rates reach `0.6778`, `0.6778`, and `0.7222` with McNemar `p` `1.01958e-56` vs Base and `+0.1963` at `p` `6.07339e-08` vs `v3`. Gate `1` reaches `1.0` at `0.2293` mean edit ratio, Gate `2` reaches `0.9556`, Gate `3` reaches `0.6926`, and Gate `4` holds at `1.0`. Family pass reaches `0.8333` on auto-renewal, `0.8148` on DPA subprocessors, `0.7778` on NDA residuals, `0.6667` on liability caps, and `0.3704` on AI clauses. General `20`-prompt capability scores `0.85` across `17` of `20` vs `0.9` Base.

## How to reproduce

```bash
bash redlinerl_entry/reproduce_eval.sh --full
```

Pass `--model` with a base ID, Hub LoRA ID, or retrained directory plus `--seed` for single-model reruns, and `--fresh-seed` or `python3 redlinerl_entry/scripts/build_benchmark.py --fresh-seed 42 --fresh-out /tmp/fresh.jsonl` for unseen clauses. `bash redlinerl_entry/scripts/reproduce_train.sh` accepts `--seed` and `--output-dir`, hydrates `narcolepticchicken/litil-clause-redliner-ministral-data`, and trains `v4` in `6` minutes on `1` `H200`.

## What it builds on

- [mistralai/Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- [whitecircle/halo](https://github.com/whitecircle/halo)

## Limits

Unseen test phrasings on `AI_ZDR_AND_WEIGHTS_LICENSE` at `0.3704` and `LIABILITY_CAP_AND_SUPERCAP` at `0.6667` account for most remaining Gate `3` misses, alongside `-0.05` `20`-prompt general delta.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-11
