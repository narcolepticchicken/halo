# Qwen3-8B on vendor contracts

**Team lead:** @narcolepticchicken

The `v6` adapter for Qwen3-8B gave 189 correct verdicts in 351 attempts and supported 187 of them with evidence. Verdict accuracy on the blind out-of-distribution (OOD) test rose 10.50x from 0.0513 to 0.5385, while grounded pass rose from 0.0057 to 0.5328. We evaluated 117 excerpts from 27 unseen crawled vendors across three seeds.

The [Qwen auditor](https://huggingface.co/spaces/narcolepticchicken/litil-qwen3-auditor-api) checks five categories of claims against contracts and browser traffic. The model quotes the public promise and the governing term, then records the conditions under which each applies. You can inspect the exact wording before relying on the comparison.

## How we checked the evidence

Each citation has to match the text in the named file and the file's SHA-256 digest. A Python enumerator and a Z3 `QF_LIA` solver compare the extracted terms independently in [ft_hf_entry/carveout/policy_verifier.py](https://github.com/narcolepticchicken/halo/blob/ft-hf/ft_hf_entry/carveout/policy_verifier.py) (shared with [carveout_entry/carveout/policy_verifier.py](https://github.com/narcolepticchicken/halo/blob/ft-inkling/carveout_entry/carveout/policy_verifier.py)). The two methods agreed on all 278 executed checks for an agreement rate of 1.0000, while 73 attempts never reached the solver.

| Result | Example |
| --- | --- |
| `CARVE-OUT` | A higher-ranking agreement permits retention that the public page rules out. |
| `CONTRADICTION` | Two equally authoritative schedules conflict and neither overrides the other. |
| `CONSISTENT` | Both obligations can hold for the same plan. |
| `UNKNOWN` | The controlling schedule sits behind a portal, a quote fails verification or the checkers disagree. |

## How we trained the adapter

The `v5` model returned empty governing fields in 56 of 57 grounded cases where it incorrectly abstained. It also treated 36 equal-rank conflicts as exceptions on the validation split. We removed synthetic tags, added vendor examples for service levels and output rights and trained on exact quotations with valid JSON escaping.

Supervised fine-tuning covered 370 examples from 74 vendors in 129 steps. We trained a rank-64 LoRA adapter over 252 projections for three epochs, then merged it into the BF16 base weights. The second stage paired each accepted answer with a rejected answer of similar length. It covered 268 pairs from 70 vendors over 86 steps.

Halo trained the rank-16 update with offline DAPO, group-normalized advantages and a KL coefficient of 0.06. We combined the updates into a rank-80 adapter with alpha 160. The two stages and merge took 1,619.71 seconds on one H200.

## Results across three seeds

Verdict accuracy reached 0.8667 on the validation split and 0.8889 on the development split. Both scores matched the grounded pass rates on those splits. We ran the `ft-hf` branch of [whitecircle/halo](https://github.com/whitecircle/halo) 1.3.0 at commit `71fadc48426797d70e9f69a90944587dd86d839a`. Each model ran on one NVIDIA H200 with `repeats=3`, seeds `42, 43, 44`, temperature 0.6 and a limit of 2,048 tokens.

| Split and model | Items | Verdict accuracy | Standard deviation | Range | Grounded pass | Grounding and Z3 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Blind base | 117 | 0.0513 | 0.0000 | 0.0513 to 0.0513 | 0.0057 | 0.1538 |
| Blind v5 | 117 | 0.4188 | 0.0185 | 0.3932 to 0.4359 | 0.4046 | 0.8177 |
| Blind v6 | 117 | 0.5385 | 0.0121 | 0.5214 to 0.5470 | 0.5328 | 0.8746 |
| Validation base | 60 | 0.2556 | 0.0079 | 0.2500 to 0.2667 | 0.1111 | 0.3500 |
| Validation v5 | 60 | 0.6833 | 0.0236 | 0.6500 to 0.7000 | 0.6611 | 0.9556 |
| Validation v6 | 60 | 0.8667 | 0.0360 | 0.8167 to 0.9000 | 0.8667 | 0.9889 |
| Development base | 60 | 0.2611 | 0.0079 | 0.2500 to 0.2667 | 0.0944 | 0.3945 |
| Development v5 | 60 | 0.6833 | 0.0136 | 0.6667 to 0.7000 | 0.6778 | 0.9833 |
| Development v6 | 60 | 0.8889 | 0.0416 | 0.8333 to 0.9333 | 0.8889 | 0.9944 |

The standard deviation and range describe how much verdict accuracy varied across the three evaluation seeds. The composite grounding and Z3 score of 0.8746 measures evidence quality independently of the final verdict and solver coverage. The base model and `v6` each passed 18 of 20 general prompts at temperature zero.

## Where the model still fails

False alarms rose from 12 to 41 across 87 clean vendor examples between `v5` and `v6`. Clean specificity fell from 0.8621 to 0.5287, while the share of incorrect abstentions fell from 0.3484 to 0.1922. Among 246 cases with a risk, `v6` marked 40 as consistent.

The base model abstained on every attempt, and six of 117 examples required that answer. Predicting `CARVE-OUT` every time would give 79 correct verdicts per seed without supplying any evidence. The 27 vendors were absent from training, but we inspected `v5` errors on `real_world_blind` before building `v6`. The split measures performance on unseen vendors and influenced the training recipe.

## How to reproduce

Use the `ft-hf` submission branch inside the Halo Hopper image with access to the model and dataset. Run these commands at the branch root for both training stages and the full evaluation with Z3.

```bash
bash ft_hf_entry/scripts/reproduce_train.sh
bash ft_hf_entry/reproduce_eval.sh --full
```

The [technical report](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-hf.html) gives the configuration files, model arguments and results for each category. The saved runs used the Transformers backend and `z3-solver==4.13.3.0`.

## Models, datasets and versions

| Component | Source |
| --- | --- |
| Base | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) at `b968826d9c46dd6066d109eabc6255188de91218` |
| BF16 LoRA adapter | [narcolepticchicken/litil-clause-verifier-qwen3-8b](https://huggingface.co/narcolepticchicken/litil-clause-verifier-qwen3-8b), rank 80 and alpha 160 |
| Training and evaluation | [narcolepticchicken/litil-clause-verifier-data](https://huggingface.co/datasets/narcolepticchicken/litil-clause-verifier-data) |
| Vendor sources | `ft_hf_entry/data/public_vendor_url_pointers.json` records URLs and SHA-256 hashes for the captured pages. |
| Image and solver | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and [Z3](https://github.com/Z3Prover/z3) via `z3-solver==4.13.3.0` |

## Platforms used

Hugging Face Jobs charged `$4.9139` for `ft-hf` `v6`, including a startup retry. The workspace total of `$255.06` (`$255.0571`) includes earlier experiments and the other tracks.

| Hugging Face Jobs ID on 1x H200 | Work | Seconds | Cost |
| --- | --- | ---: | ---: |
| `6b1ca1a9cc12545d6563c28e` | Training, merge, blind and validation runs | 2,398 | `$3.3306` |
| `6b1cd36683f78225c49ff6e4` | Development split and general prompts | 896 | `$1.2444` |
| `6b1cd22683f78225c49ff36c` | Startup retry | 244 | `$0.3389` |

| Platform | Use |
| --- | --- |
| Hugging Face Hub and Spaces | The Hub stores the adapter and datasets. The [Qwen auditor](https://huggingface.co/spaces/narcolepticchicken/litil-qwen3-auditor-api) exposes the verification interface. |
| Firecrawl | We collected public policy pages across 97 companies before training. The workspace used 1,491 of 11,000 credits. |
| White Circle | The offline check covered 120 pairs in 53.51 seconds. We removed 12 flagged preferred answers and penalized 18 rejected answers. White Circle's production guardrail evaluates text-level safety and policy compliance on final responses rather than sandbox file line offsets, which our verifier checks deterministically. The workspace ledger totals `$9.83` of a `$500.00` grant, including `$9.18` on `ft-inkling`. |

We set `partner_tracks: []` for `ft-hf` and used the prepared data to reproduce training without live Firecrawl or White Circle calls.
