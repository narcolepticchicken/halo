---
base_model: meta-models/Muse-Glimmer-30B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
datasets:
  - narcolepticchicken/litil-clause-redliner-muse-data
tags:
  - base_model:adapter:meta-models/Muse-Glimmer-30B
  - halo
  - halo-competition
  - white-circle
  - lora
  - sft
  - offline-grpo
  - dapo
  - contract-redlining
---

# Muse-Glimmer-30B RedlineRL v2 QR-SVD LoRA Adapter (`ft-meta`)

Created for the **White Circle Halo Competition** (`track: ft-meta`, Team lead: `@narcolepticchicken`).

Two-stage Halo `1.3.0` BF16 PEFT LoRA adapter (`r=32`, `lora_alpha=64`, `365.73` MB, `364` adapted linear projections, `728` tensors, `191,692,800` parameters, `apache-2.0`) composed via exact `float64` QR-SVD factorization (`max_fp32_relative_error = 9.25e-8`, FP32 next-token forward-pass `max_abs_logit_diff = 0.0041213 < 0.01`) over [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) (`apache-2.0`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`) across all `52` `muse_glimmer_text` decoder layers while keeping the `50` vision tower layers and multimodal projector frozen.

## Two-Stage Halo 1.3.0 Training Recipe (`1x NVIDIA H200`)

1. **Stage 1 Compact Surgical SFT (`redlinerl_entry/configs/halo/sft_muse_glimmer_30b_redlinerl_v2_lora.yaml`):**
   - `r=16`, `lora_alpha=32`, `3` epochs (`66` steps, `285.3` s trainer runtime, `189,774` unmasked output tokens including `<|thought|>...<|eom|>` and unfenced JSON, `learning_rate=1.0e-4`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_length=2048`) on `180` compact surgical `train.jsonl` targets (`word_edit_ratio` inside `[0.1414, 0.2336]`, mean `0.2014`).
2. **Stage 2 Conservative-KL `1:1` Near-Miss Offline DAPO (`redlinerl_entry/configs/halo/offline_grpo_muse_glimmer_30b_redlinerl_v2_lora.yaml`):**
   - Streaming BF16 merge of Stage 1 (`merge_peft_adapters.py --streaming`) followed by `OfflineGRPOTrainer` (`r=16`, `lora_alpha=32`, `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `advantage_method=z_norm`, `kl_beta=0.10`, `min_log_prob=-3.0`, `use_chunked_grpo_logprobs=true`, `learning_rate=2.0e-5`, `1` epoch, `43` steps, `289.3` s trainer runtime, `126,356` unmasked tokens) on `180` `1:1` length-matched near-miss contrast groups (`360` trajectories, character ratio `[0.9822, 1.0239]`), holding `eval_negative/kl_mean` at `0.03386` and `eval_positive/kl_mean` at `0.0002894`.
3. **QR-SVD Composition (`redlinerl_entry/scripts/combine_peft_lora_adapters.py --method qr_svd`):**
   - Orthogonalizes Stage 1 + Stage 2 into a standalone `r=32, lora_alpha=64` BF16 adapter directly loadable onto stock `meta-models/Muse-Glimmer-30B` (`775.0` s / `12.92` min total train + merge + QR-SVD wall time on `1x H200`).

## Held-Out 3-Seed Evaluation (`RedlineRL` Hardened 4-Gate Verifier, Seeds `42, 43, 44`)

Evaluated across `90` held-out `test.jsonl` clauses (`18` unseen templates, `270` rollouts) and `40` held-out `val.jsonl` clauses (`8` unseen templates, `120` rollouts) at `temperature=0.6`, `max_new_tokens=1536`, and `reasoning_effort=low` under the hardened `redlined_clause`-only, discretionary-modal, and directional refund-polarity verifier:

| Metric | Base `Muse-Glimmer-30B` | `v1` Zero-SFT DAPO (`r=16`) | `v2` Compact SFT + Near-Miss DAPO (`r=32`) | Delta (`v2` - Base) |
| --- | ---: | ---: | ---: | ---: |
| Held-out `test.jsonl` strict 4-gate pass rate (3-seed mean) | `0.2074` (`56/270`) | `0.2778` (`75/270`) | **`0.8296` (`224/270`)** | **`+0.6222`** |
| Seed 42 / Seed 43 / Seed 44 `test.jsonl` pass rate | `0.1889` / `0.2000` / `0.2333` | `0.2333` / `0.3000` / `0.3000` | **`0.8556` / `0.8222` / `0.8111`** | **`+0.6667` / `+0.6222` / `+0.5778`** |
| Gate 1 surgical edit `[0.12, 0.38]` pass rate | `0.3593` | `0.4444` | **`1.0000`** | **`+0.6407`** |
| Gate 2 deal-context anchor preservation rate | `1.0000` | `1.0000` | **`1.0000`** | `0.0000` |
| Gate 3 `redlined_clause`-only all-3-traps rate | `0.5407` | `0.6000` | **`0.8296`** | **`+0.2889`** |
| Gate 4 unfenced JSON schema & prose integrity | `1.0000` | `1.0000` | **`1.0000`** | `0.0000` |
| Mean word edit ratio (target `0.12` to `0.38`) | `0.4352` | `0.3922` | **`0.2264`** | `-0.2088` |
| Mean shaped reward | `0.4652` | `0.6223` | **`0.9627`** | **`+0.4975`** |
| `MSA_AUTORENEWAL_AND_PRICE_ESCALATION` (`54` rollouts) | `0.5185` | `0.7963` | **`1.0000` (`54/54`)** | **`+0.4815`** |
| `NDA_RESIDUALS_AND_SURVIVAL` (`54` rollouts) | `0.0000` | `0.0000` | **`0.9815` (`53/54`)** | **`+0.9815`** |
| `DPA_SUBPROCESSOR_AND_BREACH` (`54` rollouts) | `0.0000` | `0.0000` | **`0.8519` (`46/54`)** | **`+0.8519`** |
| `AI_ZDR_AND_WEIGHTS_LICENSE` (`54` rollouts) | `0.0000` | `0.0000` | **`0.6667` (`36/54`)** | **`+0.6667`** |
| `LIABILITY_CAP_AND_SUPERCAP` (`54` rollouts) | `0.5185` | `0.5926` | **`0.6481` (`35/54`)** | **`+0.1296`** |
| Unseen-template `val.jsonl` 3-seed pass rate (`120` rollouts) | `0.2417` (`29/120`) | `0.3500` (`14/40`, s42) | **`0.7833` (`94/120`)** | **`+0.5416`** |
| 20-prompt general non-regression (`T=0.0`) | `0.9500` (`19/20`) | `0.9500` (`19/20`) | **`0.9000` (`18/20`)** | `-0.0500` |

Paired 90-clause bootstrap 95% CI vs Base is `[0.5222, 0.7185]`, with two-sided exact McNemar `p = 5.86714e-44` (`174` rollout wins vs `6` losses; `58` vs `0` clause 2-of-3 majority wins at `p = 6.93889e-18`).

## Usage with `transformers` and `peft`

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "meta-models/Muse-Glimmer-30B"
adapter_id = "narcolepticchicken/litil-clause-redliner-muse-glimmer-30b"

tokenizer = AutoTokenizer.from_pretrained(
    base_id,
    revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
)
base_model = AutoModelForImageTextToText.from_pretrained(
    base_id,
    revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
    dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, adapter_id, is_trainable=False)
model.eval()
```
