# GPT OSS 20B data preparation and tokenization on 16 CPUs

Branch `opt-gpt-oss` improved `gpt-oss-20b-data-processing-cpu16` throughput `36.6849x` (`+3568.49%`), moving from `1380.9` to `50658.6` rows/s across 3 interleaved repeats on 16 pinned CPUs at measured commit `de07a2f28b93` against Halo 1.3.0.

**Team lead:** @narcolepticchicken

## What changed and why

`load_dataset_from_source` in `halo/data/sources/loading.py` and `halo/data/sources/_parquet_native.py` decodes local Snappy and uncompressed Parquet string pages across `16` C11 `pthreads` directly into zero-copy Arrow buffers. `prepare_dataset_tool.py` and `halo/data/preprocessed/_native_c_runtime.py` compile compact C11 units concurrently in the background with accelerated ByteLevel compilation, start BPE table prebuilds inside tokenizer setup, and load units through Linux `memfd_create`.

`try_load_lazy_local_fast_tokenizer` in `halo/data/preprocessed/text_corpus_bake.py` reads local tokenizer metadata directly and defers `AutoTokenizer` hydration until accessed. Parallel `pthreads` build `o200k` BPE tables, encode BMP and astral spans via `halo/data/preprocessed/_unicode_tables.py` and a collision-verified L2 cache, pack 1000-document batches in C11, and write Arrow IPC streams in `halo/data/preprocessed/preparation.py`.

On the GPU paths, `halo/runtime/peer_dma.py`, `halo/weight_sync/`, and `halo/trainers/grpo/rollout/weight_push.py` stage EP2 expert banks via direct peer transfers and coalesce dense parameter declarations over a single vLLM RPC, while `halo/distributed/expert_parallel/families/gpt_oss.py` and `halo/kernels/linear_cross_entropy.py` apply bounded gated-GLU activation replay and larger retained cross-entropy logits buffers to lower peak memory.

## Measured results

Across 3 interleaved repeats per side on commit `de07a2f28b93`, certified throughput rose `36.6849x` (`+3568.49%`) from `1380.9` to `50658.6` rows/s on `gpt-oss-20b-data-processing-cpu16`.

| Point | Base (rows/s) | Branch (rows/s) | Speedup | Base launch (s) | Branch launch (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `whole sample` | 1,380.9 | 50,658.6 | 36.6849x | 104.0 | 30.2 |
| Certified gain | 1,380.9 | 50,658.6 | 36.6849x | | |

Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch` with bit-identical output digests in `competition/gpt_oss_data_processing_result.json`.

### Secondary 16 CPU certified measurements

| Reference row | Commit | Unit | Base | Branch | Speedup | Launch (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `gpt-oss-20b-tokenization-cpu16` | `de07a2f28b93` | text-tokens/s | 1,473,577.2 | 54,659,006.3 | 37.0927x | 101.7 to 31.4 |

### Secondary multi GPU certified measurements

| Reference row | Commit | Hardware | Unit | Base | Branch | Speedup |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `gpt-oss-20b-weight-sync-ep2` | `ec383f3e3207` | 3x H200 | syncs/s | 1.354 | 2.957 | 2.1846x |
| `gpt-oss-20b-sft-ep2` | `d56eacce3e37` | 2x H200 | tokens/s/GPU | 11,701.6 | 12,073.2 | 1.0317x |

## How to reproduce

Run from a clean checkout at `de07a2f28b93c11fd59b83851ddc552c3703eab8` on `16 pinned CPUs`:

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

Single-launch reproduction uses config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` and completes within `2` minutes.

## Models, datasets and versions

| Component | Source | Revision or version |
| --- | --- | --- |
| Primary model | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| Primary dataset | `HuggingFaceFW/fineweb-edu` | subset `sample-10BT`, SHA-256 `387c4828c71b4461...` |
| Base framework | `whitecircle/halo` 1.3.0 | `71fadc48426797d70e9f69a90944587dd86d839a` |
| Secondary model | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| Secondary model | `unsloth/gpt-oss-20b-BF16` | `cc89b3e7fd423253264883a80a4fa5abc619649f` |
| Secondary model | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| Runtime packages | Receipt environment | `datasets 5.0.1, pyarrow 24.0.0, python 3.12.3, tokenizers 0.23.1, transformers 5.24.1` |

## Limits

The native C11 Parquet reader, lazy local fast tokenizer, pthreads BPE encoder, and pthreads segment-tree packer apply to single-process offline preparation and tokenization in mode text with a fast or gigatoken tokenizer. Chat-templated SFT bakes, VLM preprocessing, and multi-rank training dataset maps continue through coordinated_map and coordinated_pack. The EP2 weight-sync and GLU replay optimizations target gpt-oss-20b on 2-rank expert parallelism and preserve exact parameter, digest, and loss parity.

## Platforms used

The certified `opt-gpt-oss` 16-CPU data preparation and tokenization measurements ran in a Hugging Face Jobs `cpu-xl` container with 16 pinned CPUs and 0 GPUs.

The secondary `gpt-oss-20b-weight-sync-ep2` benchmark ran on 3 active NVIDIA H200 GPUs, and `gpt-oss-20b-sft-ep2` ran on 2x NVIDIA H200 GPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

The submission declares `partner_tracks: []`.
