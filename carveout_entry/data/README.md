# CARVEOUT Dataset Splits (Hugging Face Hub Linked)

Per Halo Competition repository limits (`AGENTS.md:104`: link datasets; do not commit full splits), full training and evaluation datasets live on Hugging Face Hub at `narcolepticchicken/litil-clause-audit-data` and are hydrated automatically on demand by `reproduce_train.sh` and `reproduce_eval.sh` via `scripts/ensure_hf_datasets.py`:

```bash
python3 carveout_entry/scripts/ensure_hf_datasets.py
```

Only tiny metadata and offline unit-test smoke fixtures (`carveout_bench/README.md`, `carveout_bench/manifest.json`, and the 3-row `<25 KB` `smoke_synthetic_fixture.jsonl`) are tracked in git.
