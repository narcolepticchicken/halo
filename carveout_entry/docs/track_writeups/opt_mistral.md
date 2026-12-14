# Mistral Small 4 data preparation on 16 CPUs and Ministral 3 training

Branch `opt-mistral` improved `mistral-small-4-data-processing-cpu16` throughput `31.3423x` (`+3034.23%`), moving from `4790.6` to `150150.2` rows/s across 3 interleaved repeats on 16 pinned CPUs at measured commit `850c8f465aec` against Halo 1.3.0.

**Team lead:** @narcolepticchicken

## What changed and why

This branch speeds up `mistralai/Mistral-Small-4-119B-2603` offline raw-text preparation on `16` CPUs. Parallel `gcc` C11 units behind `tokenizer_backend: hf` load via `memfd_create`. Sixteen `pthreads` in `halo/data/sources/_parquet_native.py` and `loading.py` decode Parquet pages into zero-copy Arrow buffers. `_tokenizer_json.py` and `text_corpus_bake.py` parse `tokenizer.json` via `mmap` and build Tekken BPE tables with a per-thread L2 cache and `<stdatomic.h>` memo table for bit-identical `batch_digests_sha256`.

On GPU, we add packed varlen Hopper SM90 FlashAttention-3 over cached host spans and reset `position_ids` in `logprob_scoring.py`, `packed_forward.py`, `varlen_flash_attention.py`, and `mistral_attention.py`. We pair packed scoring with fp32 Triton scaled RoPE in `mistral_scaled_rope.py`, 34-layer checkpoint relaxation, fused LoRA in `fused_lora.py`, zero-walk unwrapping in `unwrapping.py`, Liger fusion, and SM90 `AdamWBF16`.

## Measured results

Across 3 interleaved repeats per side on commit `850c8f465aec`, certified throughput rose `31.3423x` (`+3034.23%`) from `4790.6` to `150150.2` rows/s on `mistral-small-4-data-processing-cpu16`.

| Point | Base (rows/s) | Branch (rows/s) | Speedup | Base launch (s) | Branch launch (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `whole sample` | 4,790.6 | 150,150.2 | 31.3423x | 32.4 | 8.8 |
| Certified gain | 4,790.6 | 150,150.2 | 31.3423x | | |

Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch` with bit-identical output digests in `competition/mistral_small_4_data_processing_result.json`.

### Secondary 16 CPU certified measurements

| Reference row | Commit | Unit | Base | Branch | Speedup | Launch (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `mistral-small-4-tokenization-cpu16` | `850c8f465aec` | text-tokens/s | 4,066,397.5 | 145,859,112.7 | 35.8693x | 42.6 to 11.0 |

### Supplementary Ministral 3 8B training benchmark

On one NVIDIA H200 at commit `daa1311edb53` across 3 interleaved repeats over steps 6 through 15, `Ministral-3-8B-Instruct-2512-BF16` gained `5.0932x` geometric mean with zero batch digest differences.

| Batch | Base (tok/s/GPU) | Branch (tok/s/GPU) | Speedup | Base GiB | Branch GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `6144x16` | 1,738.30 | 14,821.80 | 8.5266x | 20.45 | 74.61 |
| `6144x8` | 1,817.46 | 13,821.41 | 7.6048x | 19.02 | 51.93 |
| `6144x1` | 1,258.90 | 2,565.12 | 2.0376x | 17.37 | 30.90 |
| 3-batch geometric mean | | | 5.0932x | | |

## How to reproduce

Run at commit `850c8f465aecf70eb86df9016f65ed625713dabf` (cherry-picked to `opt-mistral` at `5a4c8b187ed4`) on `16 pinned CPUs`:

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

Single-launch reproduction uses config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` and completes within `2` minutes.

## Models, datasets and versions

| Component | Source | Revision or version |
| --- | --- | --- |
| Primary model | `mistralai/Mistral-Small-4-119B-2603` | `a11f36bebf709121056b1dbcc943d1c6afbe494d` |
| Primary dataset | `HuggingFaceFW/fineweb-edu` | subset `sample-10BT`, SHA-256 `387c4828c71b4461...` |
| Base framework | `whitecircle/halo` 1.3.0 | `71fadc48426797d70e9f69a90944587dd86d839a` |
| Secondary model | `mistralai/Mistral-Small-4-119B-2603` | `a11f36bebf709121056b1dbcc943d1c6afbe494d` |
| Secondary model | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | `fb3313d27dd71163eb24636a1845883489b542f2` |
| Runtime packages | Receipt environment | `datasets 5.2.0, pyarrow 26.0.1, python 3.12.10, tokenizers 0.23.3, transformers 5.24.1` |

## Limits

The native C11 Parquet reader, lazy local fast tokenizer, pthreads Tekken BPE encoder, and pthreads segment-tree packer apply to single-process offline preparation and tokenization in mode text under tokenizer_backend hf or gigatoken. Execution falls back cleanly to PyArrow pq.read_table, AutoTokenizer, and HuggingFace backend_tokenizer when gcc or cc is absent or for unsupported post_processor, decoder, or non-BPE specs. On the GPU training path, VRAM-aware GC relaxation raises batch 16 peak allocated memory from 20.45 to 74.61 GiB and backs off automatically on smaller GPUs or FSDP and EP sharded runs. CUDA graph capture defaults off (HALO_MISTRAL_CUDA_GRAPH=0) to avoid gradient-checkpointing capture conflicts. Blackwell B200 SM100 dispatches varlen attention to PyTorch ATen FlashAttention-2. Multi-GPU 8x H200 EP8 Mistral Small 4 119B training runs were not benchmarked here.

## Platforms used

The certified run executed on 16 pinned CPUs with 0 GPUs.

The supplementary `Ministral-3-8B` offline reinforcement runs executed on 1x NVIDIA H200 with 139.8 GiB VRAM inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

The submission declares `partner_tracks: []`.
