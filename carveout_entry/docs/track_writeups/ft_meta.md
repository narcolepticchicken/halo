# Bounded clause edits with Muse-Glimmer-30B

**Team lead:** @narcolepticchicken

Muse-Glimmer-30B passed all four redline checks on 224 of 270 attempts after training, up from 56 for the base model. The pass rate rose 4.00x from 0.2074 to 0.8296. Inference time for the same 270 attempts fell from 790.8 s to 321.49 s on 1x H200.

We trained the `ft-meta` adapter to correct a clause without changing the terms the parties had already settled. The base model produced valid JSON every time but exceeded the 38% edit ceiling on 172 attempts and fell below the 12% floor once. Its average edit distance was 43.52% of the original word count.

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

The highest five-word Jaccard similarity to a training example was 0.0170 on the validation split and 0.0227 on the test split. We share the benchmark generator and verifier with [the Ministral track](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-mistral.html). Each track has its own training targets, inference code and adapters.

## Why we added supervised examples

The `v1` adapter passed 75/270 edits after reinforcement learning without a supervised fine-tuning (SFT) warm-up, 19 more than the base model. The training run used 900 sampled answers over 51 steps on four A100 GPUs. The model still exceeded the 38% budget on 149 test attempts and passed no AI, data processing or confidentiality clauses.

We trained `v2` on 180 reference edits averaging 20.14% word changes, with a range of 14.14% to 23.36%. The supervised stage alone brought all 120 validation attempts inside the edit budget. Passes across all four gates rose from 29 to 86, then to 94 after offline DAPO.

Muse generates a private reasoning segment before opening the user-facing answer. Stopping at `<|eom|>` ends generation before the model writes its JSON. We excluded that token from the stop list and set `reasoning_effort="low"` in `muse-glimmer-reasoning-effort.jinja` for both models.

## Training on one H200

The full training run took 775.0 seconds, including the BF16 merge and adapter composition. We trained 364 projections across 52 text decoder layers and kept all 50 vision layers frozen.

| Setting | Supervised fine-tuning | Offline DAPO |
| --- | ---: | ---: |
| LoRA rank and alpha | 16 and 32 | 16 and 32 |
| Examples | 180 reference edits | 180 pairs, 360 completions |
| Epochs and steps | 3 and 66 | 1 and 43 |
| Output tokens | 189,774 | 126,356 |
| Learning rate | `1e-4` | `2e-5` |
| Trainer time | 285.3 s | 289.3 s |

We merged the supervised adapter into the BF16 weights before fitting the second adapter. Each training pair contains a correct edit and a similar-length edit with a remaining defect. Halo's `OfflineGRPOTrainer` used `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.10` and `min_log_prob=-3.0`.

The ratio of character counts within a pair ranged from 0.9822 to 1.0239. Mean KL divergence reached 0.03386 for rejected answers and 0.0002894 for accepted ones.

We combined the two updates with double-precision QR and singular value decomposition in `combine_peft_lora_adapters.py --method qr_svd`. The resulting rank-32 adapter contains 191,692,800 parameters in 365.73 MB with `lora_alpha=64`. Maximum relative error was `9.25e-8` in FP32 and the largest next-token logit difference was 0.0041213.

## Results on unseen templates

The adapter passed 72 of the 90 distinct clauses on all three seeds, against 12 for the base model. We ran `test.jsonl` with `repeats=3`, seeds `42, 43, 44` and temperature 0.6 on one NVIDIA H200.

| Model | Four gates | Seed 42 / 43 / 44 | Edit size | Preserved terms | Obligations | Format | Mean edit ratio |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.2074 (56/270) | 0.1889 / 0.2000 / 0.2333 | 0.3593 | 1.0000 | 0.5407 | 1.0000 | 0.4352 |
| `v1` | 0.2778 (75/270) | 0.2333 / 0.3000 / 0.3000 | 0.4444 | 1.0000 | 0.6000 | 1.0000 | 0.3922 |
| `v2` | 0.8296 (224/270) | 0.8556 / 0.8222 / 0.8111 | 1.0000 | 1.0000 | 0.8296 | 1.0000 | 0.2264 |

The adapter corrected 174 failing attempts and lost six that the base model passed. A paired bootstrap over 90 clauses gave a 95% interval of 0.5222 to 0.7185 for the gain. The two-sided exact McNemar test on paired attempts gave `p=5.86714e-44`.

| Clause family | Base | `v1` | `v2` |
| --- | ---: | ---: | ---: |
| Renewal and fee increases | 0.5185 (28/54) | 0.7963 (43/54) | 1.0000 (54/54) |
| Confidentiality and residual knowledge | 0.0000 (0/54) | 0.0000 (0/54) | 0.9815 (53/54) |
| Subprocessors and breach notice | 0.0000 (0/54) | 0.0000 (0/54) | 0.8519 (46/54) |
| AI retention and weight licenses | 0.0000 (0/54) | 0.0000 (0/54) | 0.6667 (36/54) |
| Liability caps | 0.5185 (28/54) | 0.5926 (32/54) | 0.6481 (35/54) |

### Validation and general prompts

Validation pass rose from 0.2417 for the base model to 0.7167 after supervised training and 0.7833 for `v2`. We evaluated the intermediate adapter on validation only, so the test results cannot isolate the contribution of DAPO.

General accuracy fell from 0.9500 to 0.9000 on 20 prompts at temperature zero. The adapter missed an instruction to use capital letters, leaving it with 18 correct answers against 19 for the base model.

## Where the model still fails

All 46 remaining failures involved the obligations check, and 45 came from the third test drafting style. The verifier rejected "waived bilaterally for both" in `RL-TEST-011` at seed 42 even though the edit named both parties. We kept that failure in the score because the wording fell outside the fixed list of accepted phrases.

## How to reproduce

Run these commands from the root of the `ft-meta` Halo branch with access to the model and dataset. The wrapper fetches the RedlineRL splits from the Hub and writes evaluation results under `${TMPDIR:-/tmp}/redlinerl_reproduce`.

```bash
bash redlinerl_entry/scripts/reproduce_train.sh
bash redlinerl_entry/reproduce_eval.sh --full
```

Pass `--model` with `meta-models/Muse-Glimmer-30B`, `narcolepticchicken/litil-clause-redliner-muse-glimmer-30b` or a retrained directory plus `--seed` to evaluate one checkpoint at a time. Pass `--fresh-seed 999` or run `python3 redlinerl_entry/scripts/build_benchmark.py --fresh-seed 999 --fresh-out /tmp/fresh_redlinerl.jsonl` to synthesize 30 unseen clauses on CPU. The training script accepts `--seed` and `--output-dir` and prints `FINAL_ADAPTER_DIR` at exit. The `--oracle-smoke` option checks the reference edits without running model inference, and saved clause text is in `redlinerl_entry/artifacts/eval_muse_glimmer_v2_test_3seed.json`.

## Models, datasets and versions

| Component | Source |
| --- | --- |
| Base | [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) at `1297fd7dfeac4598948a5d15886968435c81c2b7` |
| Adapter | [narcolepticchicken/litil-clause-redliner-muse-glimmer-30b](https://huggingface.co/narcolepticchicken/litil-clause-redliner-muse-glimmer-30b) |
| Dataset | [narcolepticchicken/litil-clause-redliner-muse-data](https://huggingface.co/datasets/narcolepticchicken/litil-clause-redliner-muse-data) |
| Framework | [whitecircle/halo](https://github.com/whitecircle/halo) 1.3.0 at `71fadc48426797d70e9f69a90944587dd86d839a` |
| GPU image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Packages | `torch 2.11.0`, `transformers 5.24.1`, `peft 0.22.0` and `safetensors 0.8.0` |

## Platforms used

Hugging Face Jobs charged `$7.3037` for `ft-meta` `v2` across 5,842 seconds on H200s. The workspace total of `$255.06` also covers earlier runs and the other tracks.

| Platform | Work |
| --- | --- |
| Hugging Face Jobs | `6b1c3636cc12545d6561be68` ran training and composition in a 1,225-second job. `6b1c44eccc12545d65620bc0` covered the three-seed evaluation, general prompts and upload in 2,233 seconds. The track total includes four setup and parity checks. |
| Hugging Face Hub | The Hub stores the adapter and the training, validation and test splits. |
| Linux GPU node | Four 80 GB A100s ran the `v1` comparison in 47.6 minutes, or 3.17 GPU-hours. |

We entered the partner tracks under `ft-inkling` and set `partner_tracks: []` on `ft-meta`.
