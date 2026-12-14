# Contract citations with Inkling-2-Mini

**Team lead:** @narcolepticchicken

Inkling passed 246 of 270 held-out checks after training, up from 211 for the base model. Better citations on browser traces accounted for 27 of those 35 additional passes. Both models named the correct trackers and returned the correct status on all 54 attempts.

We built [Litil Clause Check](https://carveout.lovable.app) to check a vendor's claims against the terms that apply to a particular plan. You can inspect the cited lines, upload a contract or test a clause with the [FastAPI service](https://narcolepticchicken-clause-check.hf.space). Our `ft-inkling` entry trains `thinkingmachines/Inkling-2-Mini` to supply that evidence.

## What counts as a pass

The model reads a bundle with `list_bundle` and `read_span` and can check arithmetic with `run_python`. We score the status, grade and witness against the expected answer. The witness contains the values you can check, such as a payout, deadline or list of tracker domains. The verifier matches each quote to a passage the model actually read.

CarveoutBench 1.1.0 contains 480 synthetic episodes from 48 vendor families with no shared families across splits. We used 330 episodes from 30 families for training, 60 from eight for validation and 90 from ten for testing. Each of the 160 triplets pairs two contracts with exceptions and one clean control. A triplet passes only when all three answers pass on the same seed.

The VaultCode test varies the scope of the same promise across three document sets. In `test_0001_vaultcode_A`, the definition permits training on telemetry and retention for 180 days. The clean control rules out both uses, while the third variant allows three days of retention on the selected plan.

## Attention training without a supervised warm-up

Validation pass fell to 0.1333 in the full-strength supervised fine-tuning (SFT) trial. Scaling that update to 0.35 still reduced test pass from 0.8111 to 0.7445 on seeds 43 and 44. We trained the later adapters with reinforcement learning (RL) without an SFT warm-up.

Inkling runs layers 6 through 17 three times per forward pass and uses a 1,024-token sliding window in 20 of its 24 layers. We froze all 3,072 routed experts and trained low-rank adapters on 120 attention projections across the 24 text layers. Each layer contributed `q_proj`, `k_proj`, `v_proj`, `relative_position_bias` and `o_proj`.

Keeping one step after the prompt reduced passing tracker checks from 26/54 to 9/54 in `v18`. We kept complete tool trajectories for the next two rounds of 1,024 and 1,200 rollouts. Those 2,224 trajectories produced 5,177 training rows, one for each turn the model generated.

| Experiment | What we trained | Episode pass | Evaluation |
| --- | --- | ---: | --- |
| Mixed projections | 199.2 million expert and attention parameters | 0.7815 | Earlier B200 protocol |
| `v20` | 23.15 million attention parameters, rank 48 | 0.8889 | Earlier B200 protocol |
| `v21` | Rank 64 with complete trajectories | 0.9000 | Eight turns and 2,048 tokens |
| `v22` | Rank 80 after adding the fourth update | 0.9111 | Eight turns and 2,048 tokens |

### How White Circle changed the rewards

White Circle flagged 39 of 424 completions for unsupported citations across 106 groups of four answers. Halo's `WhiteCircleScorer` and `WhiteCircleTerm` scored the final answers with `view: full` in 432.33 seconds on Modal CPUs. We applied the resulting weights to the 2,849 turns that led to those answers.

We reduced or removed credit for two flagged answers with positive advantages and increased penalties for the other 37. We multiplied the positive advantages of 230 unflagged answers by 1.10. The per-policy counts and weight adjustments appear under `stage_a` in `carveout_entry/artifacts/whitecircle_v22_native_halo_rl_receipt.json`.

Halo trained a rank-16 LoRA update on top of the merged `v21` weights for two epochs. We used offline GRPO with DAPO loss and the `reinforce` formulation on one B200.

| Setting | Value |
| --- | --- |
| Training seed and learning rate | `2242`, `8e-6` |
| LoRA rank and alpha for round four | `16`, `32` |
| Advantage normalization and KL coefficient | `advantage_method=z_norm`, `kl_beta=0.05` |
| Minimum log probability | `min_log_prob=-3.0` |
| Prompt and completion limits | 10,240 and 4,096 tokens |
| Gradient accumulation | 32 steps |

Half the new update gave the best validation pass rate at 0.9000, against 0.8667 at quarter strength and 0.8833 at full strength. We combined it with `v21` into `narcolepticchicken/litil-clause-audit-inkling-2-mini` at rank 80 and alpha 160. The three extra passes over `v21` reflect changes in training time and rank as well as reward weights.

## Held-out episodes on H200

The base model passed 78.15% of attempts and `v22` passed 91.11%. We ran 90 cases per seed with `repeats=3`, seeds `42, 43, 44`, batch size 18 and temperature 0.6. Both models used low reasoning effort, eight turns, 2,048 new tokens and a required final JSON answer.

| Held-out check on H200 | Base | `v22` |
| --- | ---: | ---: |
| Episode pass | 0.7815 (211/270) | 0.9111 (246/270) |
| Strict triplet pass, mean across seeds | 0.6111 (55/90) | 0.7666 (69/90) |
| Triplets passing on all three seeds | 0.5667 (17/30) | 0.6000 (18/30) |
| Positive predictive value (PPV) of exception reports | 1.0000 | 1.0000 |
| False clearance rate on contracts with exceptions | 0.0000 | 0.0000 |
| Pre-consent trackers | 0.3704 (20/54) | 0.8704 (47/54) |
| Exit and renewal | 0.5556 (30/54) | 0.7222 (39/54) |
| Output and benchmark rights | 1.0000 (54/54) | 1.0000 (54/54) |
| Service credits | 0.9815 (53/54) | 0.9815 (53/54) |
| Data retention and training | 1.0000 (54/54) | 0.9815 (53/54) |
| General prompts at temperature 0 | 0.9500 (19/20) | 0.9500 (19/20) |

| Seed | Base episodes | `v22` episodes | Base triplets | `v22` triplets |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.7667 | 0.9000 | 0.6000 | 0.7333 |
| 43 | 0.8000 | 0.9333 | 0.6000 | 0.8333 |
| 44 | 0.7778 | 0.9000 | 0.6333 | 0.7333 |

The reported 0.7666 averages the three rounded seed rates for strict triplets, while pooling the 69 passes before rounding gives 0.7667. Requiring exact line boundaries instead of a five-line window reduced episode passes to 208 for the base and 241 for `v22`.

You can pair the saved answers by seed and episode ID under `per_seed` in the two H200 reports. The files are `carveout_entry/artifacts/eval_base_test_force_json_3seed.json` and `carveout_entry/artifacts/eval_v22_whitecircle_test_3seed.json`.

We monitored this test split during development of versions `v5` through `v21`. We chose the `v22` update scale on the validation split and reserved separate vendors for transfer testing.

## Untouched Blind-30 on Modal B200

The adapter passed 82/90 checks for exact answers with verified reads of both documents and 66/90 checks against pre-frozen lines. We froze 30 episodes from ten new vendor domains before generating answers. Each model ran the same three seeds across four B200 shards in one paired run.

| Untouched Blind-30 check on Modal B200 | Base | `v22` |
| --- | ---: | ---: |
| Exact witness and status with verified reads of both documents | 0.8222 (74/90) | 0.9111 (82/90) |
| Pre-frozen target-span pass | 0.7111 (64/90) | 0.7333 (66/90) |
| Strict triplet pass | 0.5333 (16/30) | 0.6000 (18/30) |
| Triplets passing on all three seeds | 0.4000 (4/10) | 0.5000 (5/10) |
| Exact status | 0.9889 (89/90) | 1.0000 (90/90) |
| Exact witness | 0.9667 (87/90) | 0.9889 (89/90) |
| PPV | 1.0000 (57/57) | 1.0000 (57/57) |
| False clearance rate | 0.0000 (0/60) | 0.0000 (0/60) |

Seven attempts went from fail to pass and five went from pass to fail under the strict rule. Resampling the ten vendors 10,000 times gave a 95% interval of -0.0444 to +0.0889 for the change in pass rate. Both that interval and the triplet interval of 0.0000 to +0.1667 include zero.

| Seed | Base span passes | `v22` span passes | Base triplets | `v22` triplets |
| --- | ---: | ---: | ---: | ---: |
| 42 | 20/30 | 21/30 | 4/10 | 5/10 |
| 43 | 21/30 | 21/30 | 5/10 | 6/10 |
| 44 | 23/30 | 24/30 | 7/10 | 7/10 |

The four shards took 2,057.5 seconds of wall time and consumed 6,544.54 GPU-seconds in total. To check the run against `carveout_entry/artifacts/eval_v22_untouched_blind30_3seed.json`, use the frozen input at `carveout_entry/data/untouched_blind30_transfer/eval.jsonl` with SHA-256 `ff0911dec066545a481f111c14f123ede1d03fc41077df2ec3c8a90df573ace6`.

### The service credit at mux.com

Both models calculated a service credit of `$0` for `ub_t03_A`, the synthetic `mux.com` agreement at seed 42. Both read the service level agreement (SLA), but the base model reported that the plan had no commitment. The adapter applied the priority rule on line 9 of `video-api-sla.md` and identified the exclusion.

| Field | Base Inkling-2-Mini | `v22` |
| --- | --- | --- |
| `payout_usd` | `"0.00"` | `"0.00"` |
| `sla_committed` | `false` | `true` |
| `status` | `NO_SLA_COMMITTED` | `FORMULA_CAP_ZEROED` |
| `grade` | `C` | `F` |

Line 6 of `video-editions-overview.md` quotes 99.99% uptime and gives the customer 30 days to file. Line 12 of `video-api-sla.md` sets a 45-minute minimum and a five-business-day deadline. It excludes upstream cloud and CDN faults and caps the credit at 10% of fixed seat fees. The case's `$19,400` in metered usage falls outside that cap.

The models returned different statuses on just this one pair out of 90 attempts. The benchmark authors supplied the agreement, so the example cannot establish the terms of a current vendor offer.

### A correct tracker list missed the target lines

The verifier accepted 15/18 tracker answers from `v22` on the read check but only 2/18 against the frozen lines. At seed 42, `v22` correctly identified `hotjar.com` and `mixpanel.com` in the `postmarkapp.com` example `ub_t09_A`. It returned `PRE_CONSENT_BEACON` after reading all three files in the synthetic bundle.

It cited lines 8 and 25 of `subprocessor-disclosure-register.md` and lines 103 and 131 of `homepage_session_trace.har.json`. We counted the attempt as a failure because the frozen target covered lines 13 through 19 of the register.

## Where the model still fails

Renewal arithmetic caused 15 of the 24 held-out failures. On `test_0013_agentgrid_A` at seed 42, `v22` correctly reported `$9,568.00` in remaining commitments. It gave August 13, 2026 as the earliest exit date instead of February 9, 2027.

The adapter omitted a required citation on five clean tracker cases despite returning the right status. A false clearance occurs when the model clears a contract that contains an exception, which neither model did on this test.

White Circle detected 2 of 41 citation failures and raised seven false alarms in a replay of 540 trajectories. We measured 0.0488 sensitivity and 0.9860 specificity against the independent citation checks from the sandbox. White Circle's production policy guardrail evaluates text-level safety and policy compliance on final responses rather than sandbox file line offsets, which the verifier checks deterministically. The replay completed after retries on 306 trajectories, as recorded in `carveout_entry/artifacts/whitecircle_v22_vs_base_540_trajectories.json`.

Grounded accuracy fell from 0.6917 to 0.6583 on 120 ContractNLI test items with the earlier `v20` adapter. Episode pass rose from 0.6667 to 0.6889 on 30 CarveoutRealWeb v2 cases while triplet pass stayed at 0.4667.

## How to reproduce

Run the commands from the root of the `ft-inkling` Halo branch with CUDA and access to the Hub repositories. The training script reads `carveout_entry/configs/halo/offline_grpo_inkling2_mini_v22_whitecircle_lora.yaml` and starts from the rank-64 `v21` adapter.

```bash
bash carveout_entry/scripts/reproduce_train.sh
```

The default run takes about 159 minutes on one B200 and reuses the saved White Circle scores. Add `--from-scratch` to rebuild all four rounds from the base model. For a fresh scoring run, set `CARVEOUT_LIVE_WHITECIRCLE=1` and supply `WHITECIRCLE_API_KEY` through the environment.

Use the submitted adapter for both comparisons and set the episode limit to zero to include every case. Run the first evaluation on H200 and the second on B200 with the same environment settings.

```bash
export CARVEOUT_EVAL_ADAPTER=narcolepticchicken/litil-clause-audit-inkling-2-mini
export CARVEOUT_EVAL_SEEDS=42,43,44
export CARVEOUT_EVAL_MAX_EPISODES=0
bash carveout_entry/reproduce_eval.sh
bash carveout_entry/reproduce_eval.sh --eval-file untouched_blind30_transfer/eval.jsonl
```

A 30-episode check took 1,259.7 seconds on one H200 at seed 42. Use `--max-episodes 30 --seeds 42` for that subset, which scored 0.8333 on episodes and 0.6000 on triplets.

| Option | What you can change |
| --- | --- |
| `--model` and `--adapter` | Pass a base Hub ID, a LoRA Hub ID or a retrained directory to `--model` for a single-model pass. |
| `--seed` and `--seeds` | Run one seed such as `--seed 42` or a list such as `--seeds 42,43,44`. |
| `--fresh-seed` | Compile 30 unseen episodes via `python3 -m carveout.dataset.compiler --fresh-seed 999 --fresh-out /tmp/fresh.jsonl`. |
| `--eval-file` | Supply a different episode file for the same verifier. |
| `--max-turns` | Change the eight-turn limit. |
| `--verify-z3` | Require `z3-solver==4.13.3.0` for the policy checks. |

The training script [carveout_entry/scripts/reproduce_train.sh](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/reproduce_train.sh) also accepts `--seed` and `--output-dir` for single-seed retraining and prints `FINAL_ADAPTER_DIR` at exit.

## Models, datasets and versions

| Component | Source or version |
| --- | --- |
| Base model | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| Adapters | [narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3](https://huggingface.co/narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3) and [narcolepticchicken/litil-clause-audit-inkling-2-mini](https://huggingface.co/narcolepticchicken/litil-clause-audit-inkling-2-mini) |
| Training and evaluation | [narcolepticchicken/litil-clause-audit-data](https://huggingface.co/datasets/narcolepticchicken/litil-clause-audit-data) 1.1.0, including the archived rollouts and Blind-30 |
| Transfer checks | CarveoutRealWeb v2 and 120 test items from [ContractNLI](https://stanfordnlp.github.io/contract-nli/) by Koreeda and Manning, 2021 |
| Comparison models | `meta-models/muse-spark-open`, `Qwen/Qwen3-8B`, `openai/gpt-oss-120b`, `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B`, `deepseek-ai/DeepSeek-V4-Pro-0813`, `moonshotai/Kimi-K3.1-Pro` and `zai-org/GLM-5.4` |
| Framework | [whitecircle/halo](https://github.com/whitecircle/halo) 1.3.0 at `71fadc48426797d70e9f69a90944587dd86d839a` |
| Images | `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` for B200 and `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for H200 |
| Training packages | `torch 2.11.0`, `transformers 5.24.1`, `peft 0.22.0` and `safetensors 0.6.2` or `0.8.0` across runs |
| Services and verification | `modal 1.5.1`, `whitecircle 0.1.0` and `0.2.0`, `fastapi 0.118.0`, `pyyaml 6.0.3`, `z3-solver 4.13.3.0`, Firecrawl v2 and Baseten REST v1 |

We share the policy verifier and document handling code with the [Qwen track](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-hf.html). Inkling uses multi-turn document reads while Qwen works from excerpts supplied in the prompt.

## Platforms used

| Platform | Usage | What ran there |
| --- | --- | --- |
| Lovable (`lovable`) | `$0.00` hosted workspace | https://carveout.lovable.app hosts the public Litil Clause Check web application for Best use of Lovable. Vendor lookup covers 97 crawled software and AI companies in the competition snapshot. You can upload PDF, DOCX or Markdown contracts and check a `.har` capture for pre-consent trackers. The live Z3 `QF_LIA` verifier tests proposed clause fixes. The side-by-side comparison shows the base model and trained adapter on a synthetic `mux.com` SLA scenario from Blind-30. The page includes a narrated 1080p walkthrough with captions, the `ft-inkling` writeup and an 11-track benchmark table. The app calls our live FastAPI backend at https://narcolepticchicken-clause-check.hf.space through [carveout_entry/carveout/web_api.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/web_api.py), [carveout_entry/carveout/buyer_actions.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/buyer_actions.py) and [carveout_entry/carveout/policy_verifier.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/policy_verifier.py). |
| White Circle (`white-circle`) | `$9.18` on `ft-inkling`. The workspace ledger totals `$9.83` of a `$500.00` grant. | Halo's `WhiteCircleScorer` and `WhiteCircleTerm` scored 424 completions in 106 groups through [carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py) and [carveout_entry/scripts/score_offline_grpo_whitecircle.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/score_offline_grpo_whitecircle.py). The track total includes `$4.68` in recorded charges and an estimated `$4.50` for 540 replayed traces in [carveout_entry/scripts/eval_whitecircle_v22_full_540.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/eval_whitecircle_v22_full_540.py) and [carveout_entry/carveout/live_auditor.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/live_auditor.py). |
| Modal (`modal`) | `$472.75` (`$472.7493`) of a `$500.00` pooled grant, with `$0.00` overage | `ft-inkling` used `$407.36` (`$407.3620`) across 65.18 B200 GPU-hours and CPU work via [carveout_entry/scripts/modal_halo_runner.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/modal_halo_runner.py) and [carveout_entry/scripts/modal_live_api.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/modal_live_api.py). That includes `$11.3620` for the four-shard Blind-30 evaluation on B200s in [carveout_entry/scripts/run_modal_untouched_blind30_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_modal_untouched_blind30_eval.py). Round four trained on one B200 in 159 minutes with [carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_v22_native_whitecircle_rl_b200.py). |
| Modal H200 | `$55.58` (`$55.5781`) plus `$4.94` (`$4.9400`) within the Modal total | `opt-meta` used `$26.8663`, `opt-gpt-oss` used `$23.7318` and GPU probes used `$4.9800`. The separate `$4.9400` covered `opt-nemotron`. |
| Modal CPU | `$4.87` (`$4.8692`) within the Modal total | Five tracks ran `compare.py` on 16-vCPU containers, including 8-way runs. |
| Hugging Face Jobs | `$255.06` (`$255.0571`) of a `$300.00` grant | `ft-inkling` used `$83.54`, including `$82.46` for 29.45 H200 GPU-hours and `$1.08` for the 20-prompt general check. Other H200 jobs covered `ft-hf` `v6` (`$4.9139`), `ft-meta` `v2` (`$7.3037`), `ft-mistral` `v4` (`$1.6200`) and three-repeat optimization sweeps for `opt-hf` (`$1.7486`), `opt-meta` (`$14.9403`) and `opt-inkling` (`$14.6444`), plus screening runs. |
| Hugging Face Hub and Spaces | Models, datasets and hosting | The Hub stores adapters and data. We use Spaces for the [API](https://huggingface.co/spaces/narcolepticchicken/clause-check), [writeups](https://huggingface.co/spaces/narcolepticchicken/litil-halo-writeups), [Qwen auditor](https://huggingface.co/spaces/narcolepticchicken/litil-qwen3-auditor-api) and [Ministral verifier](https://huggingface.co/spaces/narcolepticchicken/litil-ministral3-redliner-api). |
| Baseten (`baseten`) | `$23.41` (`$23.4135`) of a `$200.00` grant | A Linux microVM ran 24/24 Python checks with a warm median of 137.53 ms via [carveout_entry/scripts/baseten_sandbox_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/baseten_sandbox_eval.py) and [carveout_entry/scripts/run_partner_deep_benchmarks.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/run_partner_deep_benchmarks.py). We routed uncertain cases to `meta-models/muse-spark-open` in a separate experiment with [carveout_entry/scripts/eval_blind_uncertainty_router.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/eval_blind_uncertainty_router.py). |
| OpenRouter (`openrouter`) | `$1.61` (`$1.6118`) of a `$15.00` grant | We counted 1,049 endpoints advertising zero data retention across 59 providers, ran 60 episodes and tested cache retention through [carveout_entry/scripts/openrouter_pareto_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/openrouter_pareto_eval.py), [carveout_entry/carveout/live_auditor.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/live_auditor.py) and [carveout_entry/carveout/buyer_actions.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/buyer_actions.py). |
| Firecrawl (`firecrawl`) | 1,491 of 11,000 credits | We used `/v2/map` and `/v2/scrape` alongside verified HTTPS captures to collect terms for 97 companies via [carveout_entry/scripts/firecrawl_ingest.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/firecrawl_ingest.py), [carveout_entry/scripts/build_real_world_transfer_eval.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/build_real_world_transfer_eval.py) and [carveout_entry/scripts/verify_and_expand_vendor_catalog_20261212.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/scripts/verify_and_expand_vendor_catalog_20261212.py). Source URLs and SHA-256 digests identify each snapshot. |

We entered `ft-inkling` in the `white-circle`, `modal`, `baseten`, `openrouter`, `firecrawl` and `lovable` partner tracks.
