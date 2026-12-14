# Qwen3-8B 5-Axis Z3 Verifier Dataset Splits (Hugging Face Hub Linked)

Per Halo Competition repository limits (link datasets; do not commit full splits), full training and evaluation datasets live on Hugging Face Hub at `narcolepticchicken/litil-clause-verifier-data` and are hydrated automatically on demand by `reproduce_train.sh` and `reproduce_eval.sh` via `scripts/ensure_hf_datasets.py`:

```bash
python3 ft_hf_entry/scripts/ensure_hf_datasets.py
```

Only tiny `<50 KB` metadata, provenance receipts, and offline smoke fixtures (`README.md`, `manifest.json`, `whitecircle_qwen3_v6_rl_receipt.json`, `whitecircle_qwen3_v5_rl_receipt.json`, and `smoke_synthetic_fixture.jsonl`) are tracked in git.
