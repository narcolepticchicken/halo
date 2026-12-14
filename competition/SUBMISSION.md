# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `opt-mistral`, model `mistralai/Mistral-Small-4-119B-2603`
- Category: `data-processing`, row `mistral-small-4-data-processing-cpu16`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

This branch speeds up `mistralai/Mistral-Small-4-119B-2603` offline raw-text preparation on `16` CPUs. Parallel `gcc` C11 units behind `tokenizer_backend: hf` load via `memfd_create`. Sixteen `pthreads` in `halo/data/sources/_parquet_native.py` and `loading.py` decode Parquet pages into zero-copy Arrow buffers. `_tokenizer_json.py` and `text_corpus_bake.py` parse `tokenizer.json` via `mmap` and build Tekken BPE tables with a per-thread L2 cache and `<stdatomic.h>` memo table for bit-identical `batch_digests_sha256`.

On GPU, we add packed varlen Hopper SM90 FlashAttention-3 over cached host spans and reset `position_ids` in `logprob_scoring.py`, `packed_forward.py`, `varlen_flash_attention.py`, and `mistral_attention.py`. We pair packed scoring with fp32 Triton scaled RoPE in `mistral_scaled_rope.py`, 34-layer checkpoint relaxation, fused LoRA in `fused_lora.py`, zero-walk unwrapping in `unwrapping.py`, Liger fusion, and SM90 `AdamWBF16`.

## Result

We ran `3` interleaved cold repeats per side after `1` discarded warm-up launch on `16` pinned CPUs (`0` GPUs, Python 3.12.10, PyArrow 26.0.1, Datasets 5.2.0, Tokenizers 0.23.3, Transformers 5.24.1). Measured commit `850c8f465aec` was cherry-picked at `5a4c8b187ed4` alongside the GPU edits:

- `whole sample`: `4790.6` -> `150150.2` rows/s, `31.3423x`.
- `mistral-small-4-tokenization-cpu16` (`whole sample`): `4066397.5` -> `145859112.7` text-tokens/s (`35.8693x`).
- Supplementary `1` `H200` (`Ministral-3-8B`, commit `daa1311edb53`, `3` repeats in `hopper-1.3.0`): `8.5266x` at batch 16 (`1738.30` -> `14821.80` tok/s/GPU), `7.6048x` at batch 8 (`1817.46` -> `13821.41`), and `2.0376x` at batch 1 (`1258.90` -> `2565.12`), yielding a `5.0932x` geometric mean with `0` digest diffs across `476` parameters.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Runs on `16` pinned CPUs with `0` GPUs in under `2` minutes; `run.gpus` is `1` and `run.hardware` is empty per CPU row rules. Primary CPU16 measurements ran with `Python 3.12.10, PyArrow 26.0.1, Datasets 5.2.0, Tokenizers 0.23.3, Transformers 5.24.1`.

## What it builds on

- https://huggingface.co/mistralai/Mistral-Small-4-119B-2603
- https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://huggingface.co/datasets/openbmb/UltraFeedback
- https://github.com/whitecircle/halo

## Limits

The native C11 Parquet reader, lazy local fast tokenizer, pthreads Tekken BPE encoder, and pthreads segment-tree packer apply to single-process offline preparation and tokenization in mode text under tokenizer_backend hf or gigatoken. Execution falls back cleanly to PyArrow pq.read_table, AutoTokenizer, and HuggingFace backend_tokenizer when gcc or cc is absent or for unsupported post_processor, decoder, or non-BPE specs. On the GPU training path, VRAM-aware GC relaxation raises batch 16 peak allocated memory from 20.45 to 74.61 GiB and backs off automatically on smaller GPUs or FSDP and EP sharded runs. CUDA graph capture defaults off (HALO_MISTRAL_CUDA_GRAPH=0) to avoid gradient-checkpointing capture conflicts. Blackwell B200 SM100 dispatches varlen attention to PyTorch ATen FlashAttention-2. Multi-GPU 8x H200 EP8 Mistral Small 4 119B training runs were not benchmarked here.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-09
