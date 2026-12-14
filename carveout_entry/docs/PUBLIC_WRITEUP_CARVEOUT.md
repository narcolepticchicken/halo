# Litil Clause Check

**Team lead:** @narcolepticchicken

Our synthetic `mux.com` agreement promises 99.99% uptime yet gives the customer a `$0` service credit for the test outage. Both Inkling models read the clause, but the base model reported that no service level agreement (SLA) applied. The trained adapter applied the priority rule on line 9 of the SLA and explained why the credit was zero.

[Open Litil Clause Check](https://carveout.lovable.app) to compare a vendor's public promises with the terms for your plan. You can follow the [narrated walkthrough](https://narcolepticchicken-litil-halo-writeups.static.hf.space/demo/litil_clause_check_walkthrough_1080p.mp4) with [English captions](https://narcolepticchicken-litil-halo-writeups.static.hf.space/demo/litil_clause_check_walkthrough_1080p.vtt) or inspect the [full Inkling report](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-inkling.html).

## The service credit calculation

| Field | Base Inkling-2-Mini | `v22` |
| --- | --- | --- |
| `payout_usd` | `"0.00"` | `"0.00"` |
| `sla_committed` | `false` | `true` |
| `status` | `NO_SLA_COMMITTED` | `FORMULA_CAP_ZEROED` |
| `grade` | `C` | `F` |

Line 6 of `video-editions-overview.md` quotes 99.99% uptime and gives the customer 30 days to file. Line 12 of `video-api-sla.md` sets a 45-minute minimum and a five-business-day deadline. It excludes upstream cloud and CDN faults and caps the credit at 10% of fixed seat fees. The case's `$19,400` in metered usage falls outside that cap.

The `mux.com` comparison comes from `ub_t03_A` in the Blind-30 benchmark at seed 42. It was the only case in 90 paired attempts where the models returned different statuses. The terms belong to a benchmark scenario and do not establish what a customer can claim today.

## What the app checks

The competition snapshot covers 97 crawled software and AI companies. You can choose a plan, inspect the quoted source lines and compare two vendors against the same requirements. The checks cover retention and training, service credits, renewal deadlines, output rights and third-party browser requests before consent.

A missing agreement leaves the affected check unresolved. Uploading the order form lets you compare its terms with the public version and see which exceptions remain. The live verifier uses Z3 `QF_LIA` to test whether a proposed clause resolves the encoded conflict. Browser captures show requests from the browser and cannot establish how a server handles data afterward.

## How we trained Inkling

The model reads a bundle with `list_bundle` and `read_span` and can check arithmetic with `run_python`. We score the status, grade and witness against the expected answer. The witness contains the values you can check, such as a payout, deadline or list of tracker domains. The verifier matches each quote to a passage the model actually read.

CarveoutBench 1.1.0 contains 480 synthetic episodes from 48 vendor families with no shared families across splits. We used 330 episodes from 30 families for training, 60 from eight for validation and 90 from ten for testing. Each of the 160 triplets pairs two contracts with exceptions and one clean control. A triplet passes only when all three answers pass on the same seed.

The base model missed at least one required citation on 34 of 54 browser checks. It identified the trackers and status correctly every time. We kept complete tool conversations in training so the model could read another passage before returning an answer.

We trained low-rank adapters on the attention layers of `thinkingmachines/Inkling-2-Mini` without a supervised fine-tuning warm-up. All 3,072 routed experts stayed frozen. The final round used Halo's offline GRPO trainer with DAPO loss, `reinforce` gradients and normalized advantages within each group.

White Circle flagged 39 of 424 completions for citation problems across 106 groups. The flags reduced credit on two positive examples and increased penalties on 37 negative examples. We applied those weights across 2,849 turns.

The final round took 159 minutes on one Modal B200 with training seed 2242. We added a rank-16 update to the rank-64 `v21` adapter and selected half strength on the validation split. The resulting `v22` adapter has rank 80 and alpha 160.

## Held-out results on H200

Episode pass rose from 78.15% to 91.11% across 90 cases per seed. Each model ran with `repeats=3`, seeds `42, 43, 44`, temperature 0.6 and low reasoning effort. We allowed eight turns and 2,048 new tokens and required JSON on the final turn.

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

The adapter passed 27 more tracker checks and nine more renewal checks but missed one additional retention case. The triplet rate of 0.7666 averages the rounded results from each seed. Earlier models used this held-out split during development, so we tested transfer on separate vendors.

## Untouched Blind-30 results on Modal B200

The trained model gave the exact status and witness with verified reads of both documents in 91.11% of attempts. Requiring citations at the pre-frozen target lines reduced that figure to 73.33%. We fixed all 30 cases across ten unseen vendors before inference and ran four B200 shards with the same three seeds.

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

Seven attempts went from fail to pass and five went from pass to fail under the strict rule. The 95% interval for the difference spans -0.0444 to +0.0889 when we resample the ten vendors. The gain of two passes remains uncertain at that sample size.

## Where the model still fails

`v22` named both trackers correctly in the `postmarkapp.com` case `ub_t09_A` at seed 42. Its quotes came from lines 8 and 25 of the register, outside the required range of lines 13 through 19. The answer passed the read check and failed the target-span check.

The model missed 15 of 54 renewal cases on the held-out set, more than any other category. On `test_0013_agentgrid_A` at seed 42, the adapter correctly calculated `$9,568.00` in remaining commitments. It returned August 13, 2026 as the exit date when the first available date was February 9, 2027.

White Circle detected two of 41 citation failures across 540 saved trajectories and raised seven false alarms. White Circle's production policy guardrail evaluates text-level safety and policy compliance on final responses rather than sandbox file line offsets, so we use the deterministic document check for the reported pass rates. The external ContractNLI test also showed a regression on `v20`, from 0.6917 to 0.6583 grounded accuracy.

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

The Blind-30 file has SHA-256 `ff0911dec066545a481f111c14f123ede1d03fc41077df2ec3c8a90df573ace6`. You can compare your run with `carveout_entry/artifacts/eval_v22_untouched_blind30_3seed.json` on the Halo branch.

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

## Platforms used

| Platform | Usage | What ran there |
| --- | --- | --- |
| Lovable (`lovable`) | `$0.00` hosted workspace | https://carveout.lovable.app hosts the public Litil Clause Check web application for Best use of Lovable. Vendor lookup covers 97 crawled software and AI companies in the competition snapshot. You can upload PDF, DOCX or Markdown contracts and check a `.har` capture for pre-consent trackers. The live Z3 `QF_LIA` verifier tests proposed clause fixes. The side-by-side comparison shows the base model and trained adapter on a synthetic `mux.com` SLA scenario from Blind-30. The page includes a narrated 1080p walkthrough with captions, the `ft-inkling` writeup and an 11-track benchmark table. The app calls our live FastAPI backend at https://narcolepticchicken-clause-check.hf.space through [carveout_entry/carveout/web_api.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/web_api.py), [carveout_entry/carveout/buyer_actions.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/buyer_actions.py) and [carveout_entry/carveout/policy_verifier.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/policy_verifier.py). |
| White Circle (`white-circle`) | `$9.18` on `ft-inkling`. The workspace ledger totals `$9.83` of a `$500.00` grant. | Halo's `WhiteCircleScorer` and `WhiteCircleTerm` scored 424 completions in 106 groups. The track total includes `$4.68` in recorded charges and an estimated `$4.50` for 540 replayed traces. |
| Modal (`modal`) | `$472.75` (`$472.7493`) of a `$500.00` pooled grant, with `$0.00` overage | `ft-inkling` used `$407.36` (`$407.3620`) across 65.18 B200 GPU-hours and CPU work. That includes `$11.3620` for the four-shard Blind-30 evaluation on B200s. Round four trained on one B200 in 159 minutes. |
| Modal H200 | `$55.58` (`$55.5781`) plus `$4.94` (`$4.9400`) within the Modal total | `opt-meta` used `$26.8663`, `opt-gpt-oss` used `$23.7318` and GPU probes used `$4.9800`. The separate `$4.9400` covered `opt-nemotron`. |
| Modal CPU | `$4.87` (`$4.8692`) within the Modal total | Five tracks ran `compare.py` on 16-vCPU containers, including 8-way runs. |
| Hugging Face Jobs | `$255.06` (`$255.0571`) of a `$300.00` grant | `ft-inkling` used `$83.54`, including `$82.46` for 29.45 H200 GPU-hours and `$1.08` for the 20-prompt general check. Other H200 jobs covered `ft-hf` `v6` (`$4.9139`), `ft-meta` `v2` (`$7.3037`), `ft-mistral` `v4` (`$1.6200`) and three-repeat optimization sweeps for `opt-hf` (`$1.7486`), `opt-meta` (`$14.9403`) and `opt-inkling` (`$14.6444`), plus screening runs. |
| Hugging Face Hub and Spaces | Models, datasets and hosting | The Hub stores adapters and data. We use Spaces for the [API](https://huggingface.co/spaces/narcolepticchicken/clause-check), [writeups](https://huggingface.co/spaces/narcolepticchicken/litil-halo-writeups), [Qwen auditor](https://huggingface.co/spaces/narcolepticchicken/litil-qwen3-auditor-api) and [Ministral verifier](https://huggingface.co/spaces/narcolepticchicken/litil-ministral3-redliner-api). |
| Baseten (`baseten`) | `$23.41` (`$23.4135`) of a `$200.00` grant | A Linux microVM ran 24/24 Python checks with a warm median of 137.53 ms. We routed uncertain cases to `meta-models/muse-spark-open` in a separate experiment. |
| OpenRouter (`openrouter`) | `$1.61` (`$1.6118`) of a `$15.00` grant | We counted 1,049 endpoints advertising zero data retention across 59 providers, ran 60 episodes and tested cache retention. |
| Firecrawl (`firecrawl`) | 1,491 of 11,000 credits | We used `/v2/map` and `/v2/scrape` alongside verified HTTPS captures to collect terms for 97 companies. Source URLs and SHA-256 digests identify each snapshot. |

We entered `ft-inkling` in the `white-circle`, `modal`, `baseten`, `openrouter`, `firecrawl` and `lovable` partner tracks. The [other Halo reports](https://narcolepticchicken-litil-halo-writeups.static.hf.space/) cover Qwen policy extraction, the contract editors and the seven throughput benchmarks.
