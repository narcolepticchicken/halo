# Litil Clause Check on Halo 1.3.0

**Team lead:** @narcolepticchicken

Inkling passed 246 of 270 contract checks after training, up from 211 for the base model. On a separate test with ten unseen vendors, it matched the required source lines in 66 of 90 attempts, up from 64.

[Litil Clause Check](https://carveout.lovable.app) pairs a vendor's claim with the contract term or network request that qualifies it. You can inspect the quoted lines, change an order form and test the proposed wording against the same policy. The [technical reports](https://narcolepticchicken-litil-halo-writeups.static.hf.space/) cover four post-training tracks and seven throughput benchmarks.

## Post-trained models on Halo 1.3.0

Inkling and Qwen must cite evidence for their findings, while Muse and Ministral must preserve the negotiated terms in their edits. We compared each adapter with its own base model on H200s at temperature 0.6, with `repeats=3` and seeds `42, 43, 44`. All branches start at [whitecircle/halo](https://github.com/whitecircle/halo) commit `71fadc48426797d70e9f69a90944587dd86d839a`.

| Track | Base model | Checkpoint | Test | Base | Post-trained |
| --- | --- | --- | --- | ---: | ---: |
| [ft-inkling](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-inkling.html) | `thinkingmachines/Inkling-2-Mini` | [narcolepticchicken/litil-clause-audit-inkling-2-mini](https://huggingface.co/narcolepticchicken/litil-clause-audit-inkling-2-mini) | Held-out episodes | 0.7815 (211/270) | 0.9111 (246/270) |
| [ft-meta](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-meta.html) | `meta-models/Muse-Glimmer-30B` | [narcolepticchicken/litil-clause-redliner-muse-glimmer-30b](https://huggingface.co/narcolepticchicken/litil-clause-redliner-muse-glimmer-30b) | Clause edits passing all four gates | 0.2074 (56/270) | 0.8296 (224/270), 4.00x |
| [ft-hf](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-hf.html) | `Qwen/Qwen3-8B` | [narcolepticchicken/litil-clause-verifier-qwen3-8b](https://huggingface.co/narcolepticchicken/litil-clause-verifier-qwen3-8b) | Blind vendor verdict accuracy | 0.0513 (18/351) | 0.5385 (189/351), 10.50x |
| [ft-mistral](https://narcolepticchicken-litil-halo-writeups.static.hf.space/ft-mistral.html) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | [narcolepticchicken/litil-clause-redliner-ministral-8b](https://huggingface.co/narcolepticchicken/litil-clause-redliner-ministral-8b) | Clause edits passing all four gates | 0.0000 (0/270) | 0.6926 (187/270) |

### Contract evidence from Inkling

Missing citations accounted for 34 failures on 54 browser traces even though the base model identified the correct trackers and status. We trained on complete tool calls and responses so a model could request a second passage before answering. The number of passing tracker checks rose from 20 to 47.

We froze all 3,072 routed experts and trained attention adapters across the 24 text layers without a supervised warm-up. The last round added a rank-16 update to `v21` and produced a rank-80 adapter. White Circle flagged 39 of 424 completions across 106 groups, changing the weights on two positive examples and 37 negatives. White Circle's production policy guardrail evaluates text-level safety and policy compliance on final responses rather than sandbox file line offsets, which our verifier checks deterministically.

A triplet passes when both variants with exceptions and the clean control pass together. Mean triplet pass rose from 0.6111 to 0.7666. Positive predictive value held at 1.0000, false clearances at 0.0000 and general accuracy at 0.9500 across 20 prompts.

### Untouched Blind-30 results

Eight more answers included the right status and exact values with verified reads of both documents. Only two more passed the stricter check against the target lines we chose before inference. We ran 30 cases per seed in four shards on Modal B200s.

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

The 95% interval for the change in strict pass rate runs from -0.0444 to +0.0889 across ten vendor clusters. Earlier experiments monitored the H200 test split, so we report its results separately from this transfer test.

### Qwen verdicts on vendor pages

Qwen returned 189 correct verdicts in 351 attempts and grounded 187 of them, a pass rate of 0.5328. The blind out-of-distribution test covered 117 excerpts from 27 crawled vendors absent from training. The model had to quote both sources and encode the terms for a Python enumerator and a Z3 `QF_LIA` solver. Agreement was 1.0000 on 278 executed solver checks.

We trained on 370 examples from 74 vendors, then paired correct answers with errors of similar length in 268 groups. The rank-64 supervised adapter and rank-16 reinforcement update form `v6`. Validation split accuracy rose from 0.2556 to 0.8667 and development split accuracy reached 0.8889.

False alarms on clean vendor examples rose from 12/87 on `v5` to 41/87 on `v6`. We examined `v5` errors on `real_world_blind` before revising the training set, so this benchmark influenced development.

### Bounded clause edits

Muse passed 224 edits and Ministral passed 187 under the same four checks. Each run covered 90 clauses from 18 unseen templates across three seeds. The grader requires a 12% to 38% word change, seven preserved terms, three corrections inside the clause and valid unfenced JSON.

Both recipes pair supervised fine-tuning with offline DAPO on 180 matched pairs of edits. We combined two rank-16 updates into one rank-32 adapter per model using double-precision QR and singular value decomposition.

| Model on 1x H200 | Supervised training | Offline DAPO | Validation after each stage | Test inference, base to adapter | General prompts, base to adapter |
| --- | ---: | ---: | --- | --- | --- |
| Muse `v2` | 285.3 s | 289.3 s | 86/120 to 94/120 | 790.8 s to 321.49 s | 19/20 to 18/20 |
| Ministral `v4` | 86.37 s | 150.0 s | 66/120 to 78/120 | 200.29 s to 114.88 s | 18/20 to 17/20 |

Ministral improved from 0.4963 on `v3` after we moved termination rights from the explanation into the operative clause. Its subprocessor score rose from 0/54 to 44/54, while liability clauses fell from 41/54 to 36/54. Base Ministral passed the first three checks 40 times but failed the response format requirement every time.

## Throughput on Halo 1.3.0

The CPU benchmarks measure packed rows per second in one process with 16 pinned CPUs. The GPU benchmarks measure training throughput or weight updates, with sequence length and batch size written as `6144x8`. We set `repeats=3` on each of the seven branches.

| Track | Model | Hardware | Workload and unit | Base | Optimized | Speedup | Other measurements |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| [opt-gemma](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-gemma.html) | `google/gemma-4-26B-A4B-it` | 16 CPUs | Tokenization, text-tokens/s | 2,994,445.6 | 198,547,602.9 | 66.3053x | Whole pinned text sample; data processing rose from 2,518.6 to 99,800.4 rows/s at 39.6257x. |
| [opt-gpt-oss](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-gpt-oss.html) | `openai/gpt-oss-20b` | 16 CPUs | Data processing, rows/s | 1,380.9 | 50,658.6 | 36.6849x | Tokenization reached 37.0927x on 16 CPUs; on 3x H200, weight sync rose from 1.35 to 2.96 syncs/s at 2.1846x. |
| [opt-mistral](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-mistral.html) | `mistralai/Mistral-Small-4-119B-2603` | 16 CPUs | Data processing, rows/s | 4,790.6 | 150,150.2 | 31.3423x | Tokenization reached 35.8693x on 16 CPUs; Ministral-3-8B training reached a 5.0932x geometric mean on 1x H200. |
| [opt-inkling](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-inkling.html) | `thinkingmachines/Inkling-2-Mini` | 1x RTX 6000 PRO | Supervised fine-tuning, tokens/s/GPU | 1,418.3 | 6,494.0 | 4.5788x | Geometric mean across 7 paired shapes from 1k to 8k tokens; unlocked 16k and 32k shapes, plus 25.0760x on 16 CPUs. |
| [opt-hf](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-hf.html) | `Qwen/Qwen3-4B-Instruct-2507` | 1x H200 | Reinforcement training, samples/s/GPU | 7.09 | 24.6 | 3.4669x | 4.47 to 13.9 at `6144x1` for 3.1069x and 11.3 to 43.6 at `6144x8` for 3.8683x. |
| [opt-meta](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-meta.html) | `meta-models/Muse-Glimmer-30B` | 1x H200 | Supervised fine-tuning, tokens/s/GPU | 2,313.0 | 6,513.0 | 2.8158x | Geometric mean across 9 paired shapes from 1k to 16k tokens; unlocked `32768x1` at 5,035.6 tokens/s/GPU, plus 26.6117x on 16 CPUs. |
| [opt-nemotron](https://narcolepticchicken-litil-halo-writeups.static.hf.space/opt-nemotron.html) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | 1x H200 | Reinforcement training, tokens/s/GPU | 3,059.42 | 6,747.46 | 2.2055x | Measured at `6144x2`; 16-CPU tokenization reached 34.5184x and data processing reached 35.1652x. |

### Data processing and tokenization

Gemma-4 tokenization ran 66.3053x faster on 16 CPUs, from 2,994,445.6 to 198,547,602.9 text-tokens/s. Our native reader decodes Parquet pages into Arrow buffers and packs documents with a segment tree. The encoder handles Gemma byte fallback, Inkling's `o200k` vocabulary and Mistral's Tekken merges separately.

### Training and weight updates

Qwen gained more at batch eight because the attention kernel skips padding across rows. We also computed log probabilities only for active completion tokens. Muse recomputed selected activations to fit longer sequences, and Nemotron grouped expert matrix multiplications and separated documents in the Mamba scan.

Median push time for GPT-OSS fell from 0.7387 to 0.3382 seconds after we grouped dense gathers and streamed expert tensors across three H200s. The Nemotron test used a custom single-GPU LoRA workload. We did not measure eight-GPU scaling.

## How to reproduce

Use the root of the named Halo branch inside the matching 1.3.0 image. The two RedlineRL branches use identical command paths with different models, datasets and training settings.

| Branch | Dataset on Hugging Face | Training | Evaluation |
| --- | --- | --- | --- |
| `ft-inkling` | `narcolepticchicken/litil-clause-audit-data` 1.1.0 | `bash carveout_entry/scripts/reproduce_train.sh` | `bash carveout_entry/reproduce_eval.sh` |
| `ft-hf` | `narcolepticchicken/litil-clause-verifier-data` | `bash ft_hf_entry/scripts/reproduce_train.sh` | `bash ft_hf_entry/reproduce_eval.sh --full` |
| `ft-meta` | `narcolepticchicken/litil-clause-redliner-muse-data` | `bash redlinerl_entry/scripts/reproduce_train.sh` | `bash redlinerl_entry/reproduce_eval.sh --full` |
| `ft-mistral` | `narcolepticchicken/litil-clause-redliner-ministral-data` | `bash redlinerl_entry/scripts/reproduce_train.sh` | `bash redlinerl_entry/reproduce_eval.sh --full` |

Use the Blackwell image for Inkling training and Blind-30, and the Hopper image for the held-out H200 run. The [Inkling report](track_writeups/ft_inkling.md) gives the adapter settings and the frozen input digest. Select the blind file explicitly from `ft-inkling`.

```bash
bash carveout_entry/reproduce_eval.sh --eval-file untouched_blind30_transfer/eval.jsonl
```

Run the `run.command` in each optimization branch's `competition/submission.yaml` to reproduce its workload. The [benchmark recipes](PUBLIC_WRITEUP_OPT_TRACKS.md) give individual comparison commands and the measured commits. We used `HuggingFaceFW/fineweb-edu` at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` and `openbmb/UltraFeedback` at `40b436560ca83a8dba36114c22ab3c66e43f6d5e`.

You can test the local HTTP handlers, document parser and verifier from the standalone Carveout checkout.

```bash
PYTHONPATH=. python3 -m pytest -q \
  tests/test_product_engine_quality.py \
  tests/test_buyer_actions_and_zdr_canary.py \
  tests/test_pentest_journey_and_uploader.py
PYTHONPATH=. python3 -m carveout.web_api --host 127.0.0.1 --port 4188
```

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

We entered `ft-inkling` in the `white-circle`, `modal`, `baseten`, `openrouter`, `firecrawl` and `lovable` partner tracks. The other ten branches set `partner_tracks: []`.

### Qwen training and evaluation jobs

The workspace ledger includes the startup retry in the `$4.9139` for `ft-hf` `v6` on one H200.

| H200 job | Work | Seconds | Cost |
| --- | --- | ---: | ---: |
| `6b1ca1a9cc12545d6563c28e` | Training, merge, blind and validation runs | 2,398 | `$3.3306` |
| `6b1cd36683f78225c49ff6e4` | Development split and general prompts | 896 | `$1.2444` |
| `6b1cd22683f78225c49ff36c` | Startup retry | 244 | `$0.3389` |
