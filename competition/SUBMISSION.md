# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `opt-gemma`, model `google/gemma-4-26B-A4B-it`
- Category: `tokenization`, row `gemma4-26b-a4b-tokenization-cpu16`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

Behind `tokenizer_backend: hf`, we replace single-process raw-text encoding and local Parquet string decoding with four background-compiled `gcc` C11 units loaded via Linux `memfd_create`. Token IDs, packed row boundaries, and `batch_digests_sha256` remain bit-identical to stock `AutoTokenizer` and `PyArrow`, including raw `U+2581` plus space merges.

`halo/data/sources/loading.py` and `halo/data/sources/_parquet_native.py` decode local Snappy and uncompressed Parquet string pages across 16 `pthreads` into zero-copy Arrow buffers with system `libsnappy` dispatch. `try_load_lazy_local_fast_tokenizer` in `halo/data/preprocessed/text_corpus_bake.py` builds Gemma ByteFallback-BPE tables during Parquet decode, encodes UTF-8 spans with a 14-byte short-piece cache and lock-free `<stdatomic.h>` memo table, packs 1000-document windows, and writes Arrow IPC streams in `halo/data/preprocessed/preparation.py`.

## Result

Throughput moved `66.3053x` (`+6530.52%`) from `2994445.6` to `198547602.9` text-tokens/s on `gemma4-26b-a4b-tokenization-cpu16` across `16` pinned CPUs with `0` GPUs (`3` interleaved repeats, seed `None`, commit `5499ae8c10c7`). Launch-to-exit time dropped from `57.4` s to `22.9` s.

- `whole sample`: `2994445.6` -> `198547602.9` text-tokens/s, `66.3053x`.
- `gemma4-26b-a4b-data-processing-cpu16` (`whole sample`): `2518.6` -> `99800.4` rows/s (`39.6257x`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Runs on `16` pinned CPUs with `0` GPUs in under `2` minutes; `run.gpus` is `1` and `run.hardware` is empty per CPU row rules.

## What it builds on

- https://huggingface.co/google/gemma-4-26B-A4B-it
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://github.com/whitecircle/halo

## Limits

The native C11 Parquet reader, lazy local fast tokenizer, pthreads BPE encoder, and pthreads segment-tree packer apply to single-process offline preparation and tokenization in mode text under tokenizer_backend hf or gigatoken. When gcc or cc is absent on PATH, Parquet loading and tokenizer setup fall back to PyArrow pq.read_table and AutoTokenizer. Unsupported post_processor, decoder, or non-BPE tokenizer specs fall back to HuggingFace backend_tokenizer in Python. Chat-templated SFT bakes, VLM preprocessing, and multi-rank training dataset maps continue through coordinated_map and coordinated_pack.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-09
