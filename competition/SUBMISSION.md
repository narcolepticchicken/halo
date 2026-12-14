# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `ft-inkling`, model `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `white-circle`, `modal`, `baseten`, `openrouter`, `firecrawl`, `lovable`
- Branch of the public fork that holds the final code: `narcolepticchicken/halo` (`ft-inkling` branch)

## What changed and why

`CARVEOUT` post-trains `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` on `CarveoutBench` `1.1.0` across `48` companies and `480` episodes over `5` checks. Solver `carveout_entry/carveout/policy_verifier.py` is shared with `ft-hf` under FAQ `42` and `43`. Freezing all `3072` MoE experts and training LoRA on the `24` text self-attention layers without SFT prevents `1.0` SFT collapse to `0.1333` validation pass on looped layers `6..17`. Multi-turn `reinforce` DAPO at `min_log_prob` `-3.0` avoids single-step truncation at `0.763`. Round `1` `v19` ran `1024` rollouts at `r=32`, `v20` added `1200` at `r=48`, and `v21` scaled to `r=64`. Round `4` `v22` (`narcolepticchicken/litil-clause-audit-inkling-2-mini`) trains `r=80`, `alpha=160`, seed `2242` across `106` groups and `424` completions via Halo `WhiteCircleScorer` with `39` span-grounding flags at `0.092`.

## Result

Episode pass rose from `0.7815` at `211/270` to `0.9111` at `246/270` across `270` matched `8`-turn `2048`-token `H200` rollouts over seeds `42, 43, 44`, scoring `0.9`, `0.9333`, and `0.9` by seed. Triplets rose from `0.6111` to `0.7666` at `69/90` with `1.0` PPV, `0.0` false clearances, and `0.95` or `19/20` general capability. `PRE_CONSENT_WIRE_DIFF` climbed from `0.3704` to `0.8704` and `EXIT_AND_RENEWAL_LOCK` rose from `0.5556` to `0.7222`.

On `30` untouched blind episodes across `10` unseen vendors at `0.002178` `5`-gram Jaccard over `4` Modal `B200` shards and `3` seeds, dual-document read-verified exactness rose from `0.8222` at `74/90` to `0.9111` at `82/90` with `90/90` status. Pre-frozen target-span pass moved from `0.7111` at `64/90` to `0.7333` at `66/90`, and triplets moved from `0.5333` to `0.6`. Live White Circle `2026-06-01` scored `540/540` traces at `511.49` ms p50 and `0.9860` specificity, cutting citation failures from `34` to `7`.

## Platforms used

- White Circle: `$9.18` of `$500.00` across `WhiteCircleScorer` RL, `240` test traces, `540/540` Base vs `v22` traces, and `347` probes.
- Modal: `$407.36` of `$500.00` (`$472.75` total) across `65.18` `B200` hours, `$11.36` blind-`30` `B200` eval in `2057.5` s, and CPU API.
- Baseten: `$23.41` of `$200.00` for `24/24` MicroVM runs at `137.53` ms p50 and `meta-models/muse-spark-open` Tier-2 routing at `0.9333` `v21` `k=2`.
- OpenRouter: `$1.61` across `1049` ZDR endpoints, `60` seed `42` episodes, and `1030` ZDR alignment endpoints.
- Firecrawl: `1491` of `11000` credits across `97` domains with `32` public and `65` gated under FAQ `95`.
- Lovable: `$0.00` app at https://carveout.lovable.app serving `97`-vendor lookup, contract and `.har` upload, Z3 checks, `ub_t03_A` proof, `1080p` video, and writeup via https://narcolepticchicken-clause-check.hf.space alongside `$83.54` across `29.45` HF `H200` hours.

## How to reproduce

```bash
bash carveout_entry/scripts/reproduce_train.sh
bash carveout_entry/reproduce_eval.sh
```

`carveout_entry/scripts/reproduce_train.sh` accepts `--seed` and `--output-dir` and trains `v22` from `narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3` in `159` minutes on `1` `B200`. `carveout_entry/reproduce_eval.sh` shards across available GPUs automatically and accepts `--model` with a base ID, Hub LoRA ID, or retrained directory plus `--seed` for single-model reruns, and `--fresh-seed` or `python3 -m carveout.dataset.compiler --fresh-seed 42 --fresh-out /tmp/fresh.jsonl` for unseen holdout triplets.

## What it builds on

- [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [whitecircle/halo](https://github.com/whitecircle/halo)

## Limits

Clickwrap portals return `DOC_GATED_BEHIND_CLICKWRAP`. Ablations `v5` to `v21` reused `test.jsonl` while `v22` scale `0.5` used `val.jsonl`, and blind-`30` strict span at `0.7333` covers `10` vendor clusters.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-02
