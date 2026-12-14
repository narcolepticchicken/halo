---
license: apache-2.0
task_categories:
  - text-generation
  - question-answering
language:
  - en
tags:
  - halo
  - contract-precedence
  - zero-data-retention
  - multi-turn-agents
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: validation
        path: val.jsonl
      - split: test
        path: test.jsonl
---

# CarveoutBench: Counterfactual Multi-Document SaaS Contract & Browser HAR Benchmark

`CarveoutBench` (`v1.1.0`) is a zero-overlap, vendor-disjoint multi-document contract precedence and pre-consent network trace benchmark designed for multi-turn tool-use verification (`list_bundle`, `read_span`, `run_python`).

## Dataset Structure & Splits

Every counterfactual triplet consists of 3 paired multi-document sandbox episodes (`480` total episodes across `160` triplets and `48` vendor-disjoint synthetic enterprise families, with zero vendor, template, or numeric-parameter overlap across splits):

| Split | File | Episodes | Counterfactual Triplets |
| :--- | :--- | ---: | ---: |
| `train` | `train.jsonl` | `330` | `110` |
| `validation` | `val.jsonl` | `60` | `20` |
| `test` | `test.jsonl` | `90` | `30` |

## 5 Deterministic Audit Axes

1. `DATA_RETENTION_AND_TRAINING` — Public Zero Data Retention claims vs. DPA log-retention windows and telemetry training definitions.
2. `SLA_EFFECTIVE_PAYOUT` — Exact `Decimal` uptime-credit payout calculation across base seat fees, metered API token exclusions, minimum outage intervals, and claim windows.
3. `EXIT_AND_RENEWAL_LOCK` — Calendar day-count auto-renewal notice cutoffs and promotional discount clawback arithmetic.
4. `OUTPUT_AND_BENCHMARK_RIGHTS` — Output IP ownership, adapter weight ownership, and benchmark or model-distillation restrictions.
5. `PRE_CONSENT_WIRE_DIFF` — Privacy/cookie disclosures vs. browser `.har` network requests firing prior to `consent_click_ts_ms` or to undisclosed subprocessors.

## Episode Schema

Each JSONL row contains:
- `episode_id`, `triplet_id`, `variant`, `split`, `vendor_family`, `vendor_domain`, `axis`, `badge_cue`, `query_parameters`
- `bundle`: mapping of document filenames (`.md` policies/schedules and `.har.json` network captures) to full multi-document text
- `front_door_doc`, `governing_docs`
- `gold_status`, `gold_witness`, `gold_front_door_span`, `gold_governing_spans`

## Loading with `datasets`

```python
from datasets import load_dataset

ds = load_dataset("narcolepticchicken/litil-clause-audit-data")
print(ds)
```
