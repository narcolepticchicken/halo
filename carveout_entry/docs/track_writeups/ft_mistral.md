# Bounded clause edits with Ministral-3-8B

**Team lead:** @narcolepticchicken

Ministral passed all four redline checks on 187 of 270 attempts after training, up from zero for the base model. The `ft-mistral` pass rate rose from 0.0000 for the base to 0.4963 for `v3` and 0.6926 for `v4`. We ran 90 clauses from 18 unseen templates on one H200 with `repeats=3`, seeds `42, 43, 44` and temperature 0.6.

The base model met the first three requirements 40 times but failed the format check on every answer. It often wrapped valid JSON in Markdown fences. Looking only at preserved terms and corrected obligations, the base passed 90 attempts and `v4` passed 187.

## How we scored each edit

RedlineRL contains 310 clauses from 62 agreement templates. We reserved 180 clauses from 36 templates for training, 40 from eight for validation and 90 from 18 for testing. The splits share no templates, party names or drafting styles.

An edit passes only when it meets all four requirements in `redlinerl_entry/redlinerl/verifier.py` on the same attempt.

| Gate | Passing condition | Example failure |
| --- | --- | --- |
| 1. Edit size | Word-level Levenshtein distance divided by the original word count falls between 0.12 and 0.38 inclusive. | A copy changes zero words. |
| 2. Preserved terms | The clause retains all seven fixed terms, including the party names and commercial figures. | The edit changes the negotiated fee. |
| 3. Obligations | The text of `redlined_clause` corrects all three defects in the original clause. | The rationale promises a refund but the clause omits it. |
| 4. Response format | The answer contains unfenced JSON with the required keys, a complete clause and a rationale of at least 12 words. | Markdown fences surround an otherwise valid object. |

All 310 reference edits passed. Copies, wholesale rewrites and number swaps failed on all 90 test clauses. The verifier also rejected discretionary breach notices and refunds in the wrong direction.

We share the verifier and generator with [the Muse track](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-meta.html). The Ministral branch has its own training targets, Tekken inference code and adapter. Maximum five-word Jaccard similarity to the `v4` training targets reached 0.0169 on validation and 0.0226 on test.

## How the training examples changed

The first adapter passed 30/270 attempts after one round of offline GRPO on 1,080 base model answers. The next experiment paired each accepted answer with four rejected ones that were 31% shorter on average. JSON validity fell to 0.0926 and mean KL divergence on rejected answers reached 9.0456.

Matching each answer with one rejected edit of similar length reduced that divergence to 0.0831 in `v2.1`. The targets still changed 29.74% of the words on average, and 17 of 54 AI edits exceeded the 38% ceiling. We evaluated these intermediate runs with an earlier grader.

| Earlier grader on 270 attempts | Test pass | Validation pass | JSON validity |
| --- | ---: | ---: | ---: |
| `v2` supervised stage | 0.4259 (115/270) | 0.5000 | 1.0000 |
| `v2` with four rejections per accepted edit | 0.0481 (13/270) | 0.1333 | 0.0926 |
| `v2.1` with one matched rejection | 0.5704 (154/270) | 0.5750 | 0.9926 |

### Termination rights in the clause

The `v3` model failed all 54 tests for subprocessors and breach notice. In 24 of 36 training examples, the explanation mentioned a right to terminate but the clause never granted it. Only the edited clause enters the obligations check.

We rewrote 36 data processing examples to put the objection and termination rights in the clause. For the rejected answer we left termination in the explanation or made breach notice discretionary. We also revised 36 AI examples to use consistent language for output ownership and restrictions on training.

## Training on one H200

The two trainers took 236.37 seconds, and the full run with adapter composition took about six minutes. We trained 238 projections across 34 decoder layers and kept the Pixtral vision encoder frozen. The 180 reference edits changed 20.52% of the words on average, with a range of 14.66% to 23.62%.

| Setting | Supervised fine-tuning | Offline DAPO |
| --- | ---: | ---: |
| LoRA rank and alpha | 16 and 32 | 16 and 32 |
| Examples | 180 reference edits | 180 pairs, 360 completions |
| Epochs and steps | 3 and 66 | 1 and 43 |
| Output tokens | 157,803 | 104,771 |
| Learning rate | `1e-4` | `2e-5` |
| Trainer time | 86.37 s | 150.0 s |

We merged the supervised adapter into the BF16 weights before fitting the second adapter. Each training pair contains a correct edit and a similar-length edit with a remaining defect. Halo's `OfflineGRPOTrainer` used `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.10` and `min_log_prob=-3.0`.

The mean ratio of character counts within a pair was 0.9991. Mean KL divergence on rejected answers fell to 0.0155 in this run. We used double-precision QR and singular value decomposition to combine both updates into one rank-32 BF16 adapter with alpha 64.

The adapter contains 89,128,960 parameters in 170.07 MB. Maximum relative error against the combined weights was `9.44e-8` in FP32 and the largest next-token logit difference was 0.008268.

## Results on unseen templates

The adapter passed 53 more attempts than `v3` under the same grader, with 75 gains and 22 losses. The two-sided exact McNemar test gave `p=6.07339e-08` for that comparison. Against the base model, a paired bootstrap over 90 clauses gave a 95% interval of 0.6037 to 0.7815 for the gain.

| Model | Four gates | Seed 42 / 43 / 44 | Edit size | Preserved terms | Obligations | Format | Parseable JSON |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.0000 (0/270) | 0.0000 / 0.0000 / 0.0000 | 0.2037 | 0.9333 | 0.3333 | 0.0000 | 0.9333 |
| `v1` | 0.1111 (30/270) | 0.1111 / 0.0667 / 0.1556 | 0.1889 | 0.9778 | 0.3556 | 0.8556 | 0.9852 |
| `v3` | 0.4963 (134/270) | 0.4778 / 0.5111 / 0.5000 | 0.9815 | 0.9963 | 0.5148 | 1.0000 | 1.0000 |
| `v4` | 0.6926 (187/270) | 0.6778 / 0.6778 / 0.7222 | 1.0000 | 0.9556 | 0.6926 | 1.0000 | 1.0000 |

Subprocessor and breach notice edits accounted for 44 of the 53 additional passes over `v3`. Liability edits lost five passes, and the rate of preserving all seven terms fell from 0.9963 to 0.9556.

| Clause family | Base | `v3` | `v4` |
| --- | ---: | ---: | ---: |
| Renewal and fee increases | 0.0000 (0/54) | 0.7963 (43/54) | 0.8333 (45/54) |
| Subprocessors and breach notice | 0.0000 (0/54) | 0.0000 (0/54) | 0.8148 (44/54) |
| Confidentiality and residual knowledge | 0.0000 (0/54) | 0.6667 (36/54) | 0.7778 (42/54) |
| Liability caps | 0.0000 (0/54) | 0.7593 (41/54) | 0.6667 (36/54) |
| AI retention and weight licenses | 0.0000 (0/54) | 0.2593 (14/54) | 0.3704 (20/54) |

Inference took 114.88 seconds for `v4` and 200.29 seconds for the base on the full H200 test. The trained model passed 56 of 90 clauses on all three seeds.

### Validation and general prompts

Validation pass rose from 0.0000 for the base to 0.4417 for `v3` on the same 120 attempts. Supervised training alone brought `v4` to 0.5500 with 66 passes, and adding DAPO raised it to 0.6500 with 78 passes. We evaluated the intermediate adapter only on the validation split.

General accuracy fell from 0.9000 to 0.8500 on 20 prompts at temperature zero. The grader expected a literal 20 and rejected `19.999999999999998 m/s`, leaving 17 passing answers against 18 for the base.

## Where the model still fails

The adapter missed 34 of 54 AI edits, including clauses about who owns output and who can publish benchmarks. It also assigned the refund trigger to the wrong party's breach in `RL-TEST-039` at seed 42. You can inspect the saved wording in `redlinerl_entry/artifacts/eval_ministral3_redlinerl_3seed.json`.

## How to reproduce

Use the root of the `ft-mistral` Halo branch with the Hopper image and access to the Hub repositories. The training script downloads the RedlineRL splits, trains both stages and combines their adapters with `--method qr_svd`.

```bash
bash redlinerl_entry/scripts/reproduce_train.sh
bash redlinerl_entry/reproduce_eval.sh --full
```

Pass `--model` with `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `narcolepticchicken/litil-clause-redliner-ministral-8b` or a retrained directory plus `--seed` for single-model reruns. Pass `--fresh-seed 999` or run `python3 redlinerl_entry/scripts/build_benchmark.py --fresh-seed 999 --fresh-out /tmp/fresh_redlinerl.jsonl` to synthesize 30 unseen clauses on CPU. The training script accepts `--seed` and `--output-dir` and prints `FINAL_ADAPTER_DIR` at exit. The training examples come from `redlinerl_entry/scripts/build_v4_sft_and_dapo.py`, and you can compare reference clauses with the verifier in the [Ministral Space](https://huggingface.co/spaces/narcolepticchicken/litil-ministral3-redliner-api).

## Models, datasets and versions

| Component | Source |
| --- | --- |
| Base | [mistralai/Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) at `fb3313d27dd71163eb24636a1845883489b542f2` |
| Adapter | [narcolepticchicken/litil-clause-redliner-ministral-8b](https://huggingface.co/narcolepticchicken/litil-clause-redliner-ministral-8b) |
| Dataset | [narcolepticchicken/litil-clause-redliner-ministral-data](https://huggingface.co/datasets/narcolepticchicken/litil-clause-redliner-ministral-data) |
| Framework | [whitecircle/halo](https://github.com/whitecircle/halo) 1.3.0 at `71fadc48426797d70e9f69a90944587dd86d839a` |
| GPU image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Packages | `torch 2.11.0`, `transformers 5.24.1`, `peft 0.22.0` and `safetensors 0.8.0` |

## Platforms used

Hugging Face Jobs charged `$1.6200` for `ft-mistral` `v4` within a workspace total of `$255.06` (`$255.0571`). We entered partner tracks under `ft-inkling` and set `partner_tracks: []` on this branch.

| Platform | Work |
| --- | --- |
| Hugging Face Jobs | Job `6b1c7f0483f78225c49ef0a2` ran for 1,166.31 seconds on 1x H200. It covered training, adapter composition, validation, testing and the 20 general prompts. |
| Hugging Face Hub and Spaces | The Hub stores the adapter and dataset. `narcolepticchicken/litil-ministral3-redliner-api` hosts the Gradio verifier. |
| Linux GPU node | An 80 GB A100 ran the initial `v1` trial. |
