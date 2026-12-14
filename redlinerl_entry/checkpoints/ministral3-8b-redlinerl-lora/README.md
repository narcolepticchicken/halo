# Ministral-3-8B RedlineRL v4 LoRA Checkpoint Metadata

Hosted on Hugging Face Hub at `narcolepticchicken/litil-clause-redliner-ministral-8b` (`170.07` MB BF16 `adapter_model.safetensors`, `r=32, lora_alpha=64`, `238` projections, `476` tensors, `89,128,960` parameters) to respect the `10` MB per-file git cap.

- **Stage 1 Compact Surgical SFT:** `redlinerl_entry/configs/halo/sft_ministral3_8b_redlinerl_v4_lora.yaml` (`r=16, lora_alpha=32`, `3` epochs, `66` steps, `86.37`s trainer runtime, `lr=1.0e-4`, `180` zero-leakage `train.jsonl` targets with `word_edit_ratio` inside `[0.1466, 0.2362]`, mean `0.2052`; `0.5500` or `66/120` on 3-seed `val.jsonl`).
- **Stage 2 Conservative-KL 1:1 Near-Miss Offline DAPO:** `redlinerl_entry/configs/halo/offline_grpo_ministral3_8b_redlinerl_v4_lora.yaml` (`r=16, lora_alpha=32`, `1.0` epoch, `43` steps, `150.0`s trainer runtime, `kl_beta=0.10`, `lr=2.0e-5`, `180` groups = `360` completions with `[0.9887, 1.0164]` char ratio).
- **Float64 QR/SVD Composition:** `redlinerl_entry/scripts/combine_peft_lora_adapters.py --method qr_svd` (`max_fp32_relative_error = 9.44e-8`, verified next-token logit parity `0.008268 < 1e-2`).
- **Held-out 3-Seed `test.jsonl` (`270` rollouts, `T=0.6`, hardened 4-gate verifier):** `0.6926` (`187/270`, seeds `42/43/44`: `0.6778 / 0.6778 / 0.7222`).
- **Held-out 3-Seed `val.jsonl` (`120` rollouts, `T=0.6`, hardened 4-gate verifier):** `0.6500` (`78/120`, vs `0.5500` SFT-only and `0.4417` `v3`).
