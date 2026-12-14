# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `opt-gpt-oss`, model `openai/gpt-oss-20b`
- Category: `data-processing`, row `gpt-oss-20b-data-processing-cpu16`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `opt-gpt-oss`

## What changed and why

`load_dataset_from_source` in `halo/data/sources/loading.py` and `halo/data/sources/_parquet_native.py` decodes local Snappy and uncompressed Parquet string pages across `16` C11 `pthreads` directly into zero-copy Arrow buffers. `prepare_dataset_tool.py` and `halo/data/preprocessed/_native_c_runtime.py` compile compact C11 units concurrently in the background with accelerated ByteLevel compilation, start BPE table prebuilds inside tokenizer setup, and load units through Linux `memfd_create`.

`try_load_lazy_local_fast_tokenizer` in `halo/data/preprocessed/text_corpus_bake.py` reads local tokenizer metadata directly and defers `AutoTokenizer` hydration until accessed. Parallel `pthreads` build `o200k` BPE tables, encode BMP and astral spans via `halo/data/preprocessed/_unicode_tables.py` and a collision-verified L2 cache, pack 1000-document batches in C11, and write Arrow IPC streams in `halo/data/preprocessed/preparation.py`.

On the GPU paths, `halo/runtime/peer_dma.py`, `halo/weight_sync/`, and `halo/trainers/grpo/rollout/weight_push.py` stage EP2 expert banks via direct peer transfers and coalesce dense parameter declarations over a single vLLM RPC, while `halo/distributed/expert_parallel/families/gpt_oss.py` and `halo/kernels/linear_cross_entropy.py` apply bounded gated-GLU activation replay and larger retained cross-entropy logits buffers to lower peak memory.

## Result

Throughput on `gpt-oss-20b-data-processing-cpu16` rose `36.6849x` (`+3568.49%`) from `1380.9` to `50658.6` rows/s across `3` interleaved cold repeats on `16` pinned CPUs (`0` GPUs, seed `None`, commit `de07a2f28b93`). Median launch-to-exit fell from `104.0` s to `30.2` s.

- `whole sample`: `1380.9` -> `50658.6` rows/s, `36.6849x`.
- `gpt-oss-20b-tokenization-cpu16` (`whole sample`, commit `de07a2f28b93`): `1473577.2` -> `54659006.3` text-tokens/s, `37.0927x`.
- `gpt-oss-20b-weight-sync-ep2` on `3` H200 GPUs, commit `ec383f3e3207`: `1.35` -> `2.96` syncs/s, `0.7387` s -> `0.3382` s, `2.1846x`.
- `gpt-oss-20b-sft-ep2` on `2` H200 GPUs, commit `d56eacce3e37`: `11701.6` -> `12073.2` tokens/s/GPU, `1.0317x` across `7` shared points, with `seq 16k, batch 1` fitting at `14380.1` tokens/s/GPU where base runs out of memory.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Runs on `16` pinned CPUs with `0` GPUs in under `1` minute; `run.gpus` is `1` and `run.hardware` is empty per CPU row rules.

## What it builds on

- https://huggingface.co/openai/gpt-oss-20b
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://github.com/whitecircle/halo

## Limits

The native C11 Parquet reader, lazy local fast tokenizer, pthreads BPE encoder, and pthreads segment-tree packer apply to single-process offline preparation and tokenization in mode text with a fast or gigatoken tokenizer. Chat-templated SFT bakes, VLM preprocessing, and multi-rank training dataset maps continue through coordinated_map and coordinated_pack. The EP2 weight-sync and GLU replay optimizations target gpt-oss-20b on 2-rank expert parallelism and preserve exact parameter, digest, and loss parity.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-13
