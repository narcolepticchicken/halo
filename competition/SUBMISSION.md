# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `ft-meta`, model `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `ft-meta`

## What changed and why

We post-trained `meta-models/Muse-Glimmer-30B` at `1297fd7dfeac4598948a5d15886968435c81c2b7` on `RedlineRL` inside Halo `1.3.0` on `1` `H200` `141` GB GPU. Benchmark and `4`-gate verifier code in `redlinerl_entry/redlinerl/` is shared with sibling `ft-mistral` under FAQ `42` and `43`. `RedlineRL` spans `310` clauses across `62` disjoint templates: `180` train, `40` validation, and `90` test with max `5`-gram Jaccard `0.0227` on test. Candidates must emit unfenced JSON clearing `3` unilateral traps inside `redlined_clause` alone within `[0.12, 0.38]` word edit ratio and `1.0` anchor retention.

Base `Muse-Glimmer-30B` scores `0.2074` across `56` of `270` rollouts and over-edits `172` of `270` at `0.4352` mean edit ratio, while no-SFT `v1` Offline DAPO at `r=16` reached `0.2778` across `75` of `270`. In `v2` at `narcolepticchicken/litil-clause-redliner-muse-glimmer-30b`, Stage `1` trains BF16 LoRA at `r=16` and `lora_alpha` `32` across `364` projections in `52` `muse_glimmer_text` layers with `50` vision layers frozen. It runs `3` epochs and `66` steps in `285.3` seconds at `learning_rate` `1.0e-4` on `180` compact targets at `0.2014` mean edit ratio, lifting `3`-seed `val.jsonl` from `0.2417` to `0.7167`.

After streaming BF16 merge, Stage `2` runs `OfflineGRPOTrainer` with `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.1`, `min_log_prob=-3.0`, and `learning_rate` `2.0e-5`. It runs `43` steps in `289.3` seconds over `180` `1`-to-`1` near-miss groups totaling `360` trajectories and lifts `val.jsonl` to `0.7833`. Float64 QR-SVD composes one standalone `r=32`, `lora_alpha` `64` adapter with `max_fp32_relative_error` `9.25e-8` and max logit diff `0.0041213`.

## Result

We evaluated `270` held-out test rollouts over `90` clauses from `18` unseen templates across `3` seeds `42`, `43`, and `44` at temperature `0.6` on `1` `H200`. Checkpoint `v2` lifts strict `4`-gate pass rate from `0.2074` across `56` of `270` in `790.8` seconds on Base to `0.8296` across `224` of `270` in `321.49` seconds. That `+0.6222` gain scores `0.8556`, `0.8222`, and `0.8111` by seed at McNemar `p` `5.86714e-44`. Gate `1` rises from `0.3593` to `1.0` at `0.2264` mean edit ratio, Gates `2` and `4` hold at `1.0`, and Gate `3` rises from `0.5407` to `0.8296`. Family pass reaches `1.0` on auto-renewal, `0.9815` on NDA residuals, `0.8519` on DPA subprocessors, `0.6667` on AI retention, and `0.6481` on liability caps. General `20`-prompt capability scores `0.9` across `18` of `20` vs `0.95` Base.

## How to reproduce

```bash
bash redlinerl_entry/reproduce_eval.sh --full
```

Pass `--model` with a base ID, Hub LoRA ID, or retrained directory plus `--seed` for single-model reruns, and `--fresh-seed` or `python3 redlinerl_entry/scripts/build_benchmark.py --fresh-seed 42 --fresh-out /tmp/fresh.jsonl` for unseen clauses. `bash redlinerl_entry/scripts/reproduce_train.sh` accepts `--seed` and `--output-dir`, hydrates `narcolepticchicken/litil-clause-redliner-muse-data`, and trains `v2` in `13` minutes on `1` `H200`.

## What it builds on

- [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- [whitecircle/halo](https://github.com/whitecircle/halo)

## Limits

Remaining misses concentrate in Gate `3` sub-traps on AI clauses at `0.6667` across `18` failed rollouts and liability caps at `0.6481` across `19` failed rollouts, alongside a `-0.05` `20`-prompt general shift from `0.95` to `0.9`.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-06
