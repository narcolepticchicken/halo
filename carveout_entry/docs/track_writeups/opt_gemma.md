# Gemma 4 26B A4B tokenization and data preparation on 16 CPUs

Branch `opt-gemma` improved `gemma4-26b-a4b-tokenization-cpu16` throughput `66.3053x` (`+6530.52%`), moving from `2994445.6` to `198547602.9` text-tokens/s across 3 interleaved repeats on 16 pinned CPUs at measured commit `5499ae8c10c7` against Halo 1.3.0.

**Team lead:** @narcolepticchicken

## What changed and why

Behind `tokenizer_backend: hf`, we replace single-process raw-text encoding and local Parquet string decoding with four background-compiled `gcc` C11 units loaded via Linux `memfd_create`. Token IDs, packed row boundaries, and `batch_digests_sha256` remain bit-identical to stock `AutoTokenizer` and `PyArrow`, including raw `U+2581` plus space merges.

`halo/data/sources/loading.py` and `halo/data/sources/_parquet_native.py` decode local Snappy and uncompressed Parquet string pages across 16 `pthreads` into zero-copy Arrow buffers with system `libsnappy` dispatch. `try_load_lazy_local_fast_tokenizer` in `halo/data/preprocessed/text_corpus_bake.py` builds Gemma ByteFallback-BPE tables during Parquet decode, encodes UTF-8 spans with a 14-byte short-piece cache and lock-free `<stdatomic.h>` memo table, packs 1000-document windows, and writes Arrow IPC streams in `halo/data/preprocessed/preparation.py`.

## Measured results

Across 3 interleaved repeats per side on commit `5499ae8c10c7`, certified throughput rose `66.3053x` (`+6530.52%`) from `2994445.6` to `198547602.9` text-tokens/s on `gemma4-26b-a4b-tokenization-cpu16`.

| Point | Base (text-tokens/s) | Branch (text-tokens/s) | Speedup | Base launch (s) | Branch launch (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `whole sample` | 2,994,445.6 | 198,547,602.9 | 66.3053x | 57.4 | 22.9 |
| Certified gain | 2,994,445.6 | 198,547,602.9 | 66.3053x | | |

Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch` with bit-identical output digests in `competition/gemma4_tokenization_result.json`.

### Secondary 16 CPU certified measurements

| Reference row | Commit | Unit | Base | Branch | Speedup | Launch (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `gemma4-26b-a4b-data-processing-cpu16` | `5499ae8c10c7` | rows/s | 2,518.6 | 99,800.4 | 39.6257x | 66.1 to 27.7 |

## How to reproduce

Run from a clean checkout at `5499ae8c10c7db8ed990d86c5511c4d0f60208c0` on `16 pinned CPUs`:

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

Single-launch reproduction uses config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` and completes within `2` minutes.

## Models, datasets and versions

| Component | Source | Revision or version |
| --- | --- | --- |
| Primary model | `google/gemma-4-26B-A4B-it` | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Primary dataset | `HuggingFaceFW/fineweb-edu` | subset `sample-10BT`, SHA-256 `387c4828c71b4461...` |
| Base framework | `whitecircle/halo` 1.3.0 | `71fadc48426797d70e9f69a90944587dd86d839a` |
| Secondary model | `google/gemma-4-26B-A4B-it` | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Runtime packages | Receipt environment | `datasets 5.0.1, pyarrow 24.0.0, python 3.12.3, tokenizers 0.23.1, transformers 5.24.1` |

## Limits

The native C11 Parquet reader, lazy local fast tokenizer, pthreads BPE encoder, and pthreads segment-tree packer apply to single-process offline preparation and tokenization in mode text under tokenizer_backend hf or gigatoken. When gcc or cc is absent on PATH, Parquet loading and tokenizer setup fall back to PyArrow pq.read_table and AutoTokenizer. Unsupported post_processor, decoder, or non-BPE tokenizer specs fall back to HuggingFace backend_tokenizer in Python. Chat-templated SFT bakes, VLM preprocessing, and multi-rank training dataset maps continue through coordinated_map and coordinated_pack.

## Platforms used

The certified `opt-gemma` measurement ran on a 16-CPU Linux Modal container with 0 GPUs.

The submission declares `partner_tracks: []`.
