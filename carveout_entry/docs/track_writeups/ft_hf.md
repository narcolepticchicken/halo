# Vendor policy checks with Qwen3-8B

**Team lead:** @narcolepticchicken

Qwen3-8B returned 189 correct verdicts in 351 attempts after training, up from 18 for the base model. The `v6` adapter grounded 187 of those answers in quoted text. Verdict accuracy on the blind out-of-distribution (OOD) test rose 10.50x from 0.0513 to 0.5385. Grounded pass rose from 0.0057 to 0.5328 on those same 351 attempts.

We tested 117 excerpts from 27 unseen crawled vendors to see whether Qwen could reconcile a public promise with the governing terms. A buyer needs the exact wording to distinguish an exception in a contract from a conflict between two statements of equal authority.

## How the verifier checks an answer

The verifier resolves each quotation against the named file and its SHA-256 digest. It records one-based line numbers for the full substring, including quotes that cross line breaks. A paraphrase or an ellipsis in place of omitted words fails that check.

A Python enumerator and a Z3 `QF_LIA` solver independently compare the extracted claims and obligations. The code in `ft_hf_entry/carveout/policy_verifier.py` assigns the result from the relative authority of the documents and any explicit override.

| Verdict | Condition |
| --- | --- |
| `CARVE-OUT` | A higher-ranking term or an explicit override narrows the public commitment. |
| `CONTRADICTION` | Equally authoritative provisions conflict without an explicit override. |
| `CONSISTENT` | The supplied terms can hold together. |
| `UNKNOWN` | A source is missing, the quote fails, a predicate lacks content or the checkers disagree. |

The two checkers agreed in all 278 cases where Z3 ran, for 1.0000 executed agreement. The remaining 73 attempts did not execute Z3. Agreement tests the logic of the supplied predicates and cannot establish that the model extracted the right ones.

## Errors that shaped the training set

The `v5` adapter left every governing field empty in 56 of 57 grounded answers that incorrectly returned `UNKNOWN`. Its supervised examples contained no real vendor exceptions for service levels or output rights. We added cases for both categories and 60 pairs where the rejected answer abstained despite available evidence.

On the validation split, 36 of 57 mistakes treated a conflict between peers as a higher-ranking exception. We removed artificial bracket tags from the training examples and added 45 pairs that differed on document authority.

The JSON parser rejected 22 blind responses from `v5` even though each one ended with a closing brace. The model copied backslashes or internal quotation marks from Markdown without escaping them for JSON. We trained on complete sentences and escaped the source text before serializing each target.

## Training on one H200

Training took 1,619.71 seconds for the two stages and adapter assembly. We used 370 supervised examples across 74 vendors, then 268 pairs across 70 vendors. The supervised set contained 110 crawled examples, 140 examples with multiple clauses and 120 synthetic examples without bracket tags.

| Setting | Supervised fine-tuning | Offline DAPO |
| --- | ---: | ---: |
| LoRA rank and alpha | 64 and 128 | 16 and 32 |
| Epochs and optimizer steps | 3 and 129 | 2 and 86 |
| Unmasked output tokens | 651,978 | 652,302 |
| Learning rate | `8e-5` | `1.2e-5` |
| Evaluation statistic | `eval_loss=0.0102` | `eval_negative/kl_mean=0.0021` |

We trained 252 projections at a maximum sequence length of 8,192 and merged the first adapter into the BF16 weights. Each of the 268 pairs then supplied one accepted answer and one rejected answer of similar length. The median ratio of rejected to accepted tokens was 0.9913 across 536 completions.

Halo used `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.06` and `min_log_prob=-3.0`. We combined both sets of LoRA factors into a single rank-80 update with alpha 160. The maximum relative error against the sum of the two updates was `4.35e-7` in FP32.

## Results on vendor and synthetic examples

The blind set yielded 42 more correct verdicts and 45 more grounded passes on `v6` than on `v5`. Accuracy reached 0.8667 on the validation split and 0.8889 on the development split. Both splits contain 60 examples and 180 attempts per model. We ran the `ft-hf` branch of [whitecircle/halo](https://github.com/whitecircle/halo) 1.3.0 at commit `71fadc48426797d70e9f69a90944587dd86d839a`. Each model ran on one NVIDIA H200 with `repeats=3`, seeds `42, 43, 44`, temperature 0.6 and a limit of 2,048 tokens.

| Split and model | Items | Verdict accuracy | Seeds 42 / 43 / 44 | Grounded pass | Grounding and Z3 | False unknown | Clean specificity / PPV | Seconds |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| Blind base | 117 | 0.0513 | 0.0513 / 0.0513 / 0.0513 | 0.0057 | 0.1538 | 1.0000 | 1.0000 / 0.0000 | 718.7 |
| Blind v5 | 117 | 0.4188 | 0.4359 / 0.4274 / 0.3932 | 0.4046 | 0.8177 | 0.3484 | 0.8621 / 0.4238 | 417.2 |
| Blind v6 | 117 | 0.5385 | 0.5470 / 0.5470 / 0.5214 | 0.5328 | 0.8746 | 0.1922 | 0.5287 / 0.4203 | 484.0 |
| Validation base | 60 | 0.2556 | 0.2500 / 0.2667 / 0.2500 | 0.1111 | 0.3500 | 0.9926 | 1.0000 / 0.3333 | 217.5 |
| Validation v5 | 60 | 0.6833 | 0.7000 / 0.7000 / 0.6500 | 0.6611 | 0.9556 | 0.0296 | 1.0000 / 0.8566 | 131.4 |
| Validation v6 | 60 | 0.8667 | 0.8833 / 0.9000 / 0.8167 | 0.8667 | 0.9889 | 0.0222 | 1.0000 / 0.9345 | 179.1 |
| Development base | 60 | 0.2611 | 0.2667 / 0.2500 / 0.2667 | 0.0944 | 0.3945 | 0.9852 | 1.0000 / 0.6667 | 229.0 |
| Development v5 | 60 | 0.6833 | 0.6833 / 0.6667 / 0.7000 | 0.6778 | 0.9833 | 0.0148 | 1.0000 / 0.8660 | 162.4 |
| Development v6 | 60 | 0.8889 | 0.9333 / 0.8333 / 0.9000 | 0.8889 | 0.9944 | 0.0074 | 1.0000 / 0.9361 | 214.5 |

Verdict accuracy counts correct labels, while grounded pass requires the label and supporting evidence together. The composite grounding and Z3 score measures evidence quality separately from verdict accuracy and solver execution coverage. Positive predictive value (PPV) for a clean answer was 0.4203 on the vendor pages.

The paired McNemar test for the blind verdict gain over the base model gave `p=1.874e-42`. Against `v5`, the corresponding values were `p=8.247e-04` for verdicts and `p=3.124e-04` for grounded passes. Each excerpt contributes three attempts.

### Results by category

Renewal accuracy rose from 0.3457 to 0.6667 on the vendor pages, the largest improvement over `v5`. Output rights fell from 0.5333 to 0.3733 despite gains on both synthetic splits.

| Category | Blind items | Blind base | Blind `v5` | Blind `v6` | Validation `v5` | Validation `v6` | Development `v5` | Development `v6` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retention and training | 19 | 0.0000 | 0.2632 | 0.3333 | 0.7500 | 0.8611 | 0.7222 | 0.8611 |
| Output and IP rights | 25 | 0.1200 | 0.5333 | 0.3733 | 0.6389 | 0.8889 | 0.6667 | 0.9167 |
| Renewal and term changes | 27 | 0.0370 | 0.3457 | 0.6667 | 0.7500 | 0.8611 | 0.7500 | 0.8889 |
| Service levels and liability | 21 | 0.0952 | 0.4445 | 0.6349 | 0.7222 | 0.8889 | 0.7500 | 1.0000 |
| Pre-consent trackers | 25 | 0.0000 | 0.4800 | 0.6400 | 0.5555 | 0.8333 | 0.5278 | 0.7778 |

The base model and `v6` each answered 18/20 general prompts correctly for a score of 0.9000. We ran that separate check at temperature zero with thinking disabled, seed 42 and a 1,024-token limit.

## Where the model still fails

The model incorrectly marked 40 of 246 risky cases as consistent, down from 61 on `v5`. It also flagged 41 of 87 clean cases as risky, up from 12. Clean specificity fell from 0.8621 to 0.5287 as false abstentions fell from 0.3484 to 0.1922. Risk alerts had a PPV of 0.7608 and recall for `UNKNOWN` was 0.5000.

The base model answered `UNKNOWN` every time, and only six of the 117 items carried that label. An answer of `CARVE-OUT` on every item would score 79/117 on verdicts alone without supplying a single quote. The 27 vendors were absent from training, but we inspected `v5` errors on `real_world_blind` before building `v6`. The split measures performance on unseen vendors and influenced the training recipe.

## How to reproduce

Run the commands from the root of the `ft-hf` Halo branch in the Hopper image. The saved evaluations used Transformers and required Z3. The wrapper installs the pinned solver when absent and downloads missing splits from the Hub.

```bash
bash ft_hf_entry/scripts/reproduce_train.sh
bash ft_hf_entry/reproduce_eval.sh --full
```

The two recipes are `ft_hf_entry/configs/halo/sft_qwen3_8b_5axis_v6_lora.yaml` and `ft_hf_entry/configs/halo/offline_grpo_qwen3_8b_5axis_v6_lora.yaml`. The training script accepts `--seed` and `--output-dir` and prints `FINAL_ADAPTER_DIR` on completion. For single-model or fresh-item reruns, pass `--model`, `--seed` and `--fresh-seed` directly to `reproduce_eval.sh` or invoke the unseen item generator on CPU.

```bash
bash ft_hf_entry/reproduce_eval.sh --full --model Qwen/Qwen3-8B --seed 42
bash ft_hf_entry/reproduce_eval.sh --full --model narcolepticchicken/litil-clause-verifier-qwen3-8b --seed 42
python3 ft_hf_entry/scripts/build_5axis_policy_boxes.py --fresh-seed 999 --fresh-out /tmp/fresh_5axis.jsonl
bash ft_hf_entry/reproduce_eval.sh --full --fresh-seed 999 --seed 42
```

The evaluator writes downloaded split files under `${TMPDIR:-/tmp}/carveout_ft_hf_reproduce/eval_data`. You can inspect the saved per-item results in `ft_hf_entry/artifacts/eval_qwen3_v6_blind_3seed.json` to distinguish solver calls from abstentions.

## Models, datasets and versions

| Component | Source |
| --- | --- |
| Base | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) at `b968826d9c46dd6066d109eabc6255188de91218` |
| BF16 LoRA adapter | [narcolepticchicken/litil-clause-verifier-qwen3-8b](https://huggingface.co/narcolepticchicken/litil-clause-verifier-qwen3-8b), rank 80 and alpha 160 |
| Training and evaluation | [narcolepticchicken/litil-clause-verifier-data](https://huggingface.co/datasets/narcolepticchicken/litil-clause-verifier-data) |
| Vendor sources | `ft_hf_entry/data/public_vendor_url_pointers.json` records URLs and SHA-256 hashes for the captured pages. |
| Image and solver | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and [Z3](https://github.com/Z3Prover/z3) via `z3-solver==4.13.3.0` |

## Platforms used

Hugging Face Jobs charged `$4.9139` for `ft-hf` `v6`, including a startup retry. The workspace total of `$255.06` includes earlier experiments and the other tracks.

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
