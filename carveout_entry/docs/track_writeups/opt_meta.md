# Muse Glimmer 30B supervised fine tuning on one H200

Branch `opt-meta` improved `muse-glimmer-30b-sft-lora-1gpu` throughput `2.8158x` (`+181.58%`), moving from `2313.0` to `6513.0` tokens/s/GPU across 3 interleaved repeats on 1 NVIDIA H200 at measured commit `3e686e91a0cf` against Halo 1.3.0.

**Team lead:** @narcolepticchicken

## What changed and why

We pack frozen `GateUp`, `QKV`, `Down`, and `O` projections into single-copy E4M3 FP8 slabs with rowwise weight scales and per-token activation quantization in `halo/kernels/muse_fp8.py`, `halo/models/families/muse_glimmer.py`, and `scripts/training/sft.py`, alongside an FP8 untied output head. During backward, `MuseFP8Slab` folds weight scales into output gradients and transposes weights into a shared workspace for `torch._scaled_mm`.

We capture steady-state Mode-2 CUDA graphs across uncheckpointed layers in `halo/models/families/muse_decoder_graph.py` and reprice selective activation checkpointing in `halo/callbacks/gradient_checkpointing_plan.py` and `halo/models/gradient_checkpointing_plan.py`. In `halo/kernels/muse_head_ce.py`, hidden states compact to labeled tokens before 202048 vocabulary softcapped fp32 cross-entropy so `32768x1` fits on `1` `H200` where base runs out of memory. Fused `CenteredRMSNorm` norm-quantization, batched LoRA `B`/`dH` with retained gated dropout, 2D-strided sigmoid gating with batched QK-norm and RoPE, SM90 multi-tensor BF16 AdamW, and `16` `pthreads` C11 `memfd_create` units for `Muse Spark` `o200k` tokenization remain active.

## Measured results

Across 3 interleaved repeats per side on commit `3e686e91a0cf`, certified throughput rose `2.8158x` (`+181.58%`) from `2313.0` to `6513.0` tokens/s/GPU on `muse-glimmer-30b-sft-lora-1gpu`.

| Point | Base (tokens/s/GPU) | Branch (tokens/s/GPU) | Speedup | Base GiB | Branch GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 1,599.4 | 5,924.6 | 3.7042x | 61.1 | 72.5 |
| `seq 1k, largest batch that fits (16)` | 2,543.2 | 6,938.9 | 2.7283x | 111.8 | 133.5 |
| `seq 2k, batch 1` | 2,133.9 | 6,633.5 | 3.1086x | 64.4 | 87.0 |
| `seq 2k, largest batch that fits (8)` | 2,526.5 | 6,818.0 | 2.6985x | 111.8 | 133.5 |
| `seq 4k, batch 1` | 2,365.2 | 6,749.9 | 2.8538x | 71.2 | 116.1 |
| `seq 4k, largest batch that fits (5)` | 2,503.2 | 6,208.1 | 2.4800x | 125.3 | 134.3 |
| `seq 8k, batch 1` | 2,434.9 | 6,691.8 | 2.7482x | 84.7 | 133.5 |
| `seq 8k, largest batch that fits (2)` | 2,471.6 | 6,486.4 | 2.6244x | 111.8 | 133.5 |
| `seq 16k, batch 1` | 2,425.1 | 6,235.5 | 2.5712x | 111.8 | 133.5 |
| `seq 16k, largest batch that fits (1)` | 2,425.1 | 6,235.5 | 2.5712x | 111.8 | 133.5 |
| `seq 32k, batch 1` | OOM | 5,035.6 | Unpaired | | 133.5 |
| Geometric mean | 2,313.0 | 6,513.0 | 2.8158x | | |

Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` in `competition/muse_glimmer_30b_sft_lora_result.json`.

### Secondary 16 CPU certified measurements

| Reference row | Commit | Unit | Base | Branch | Speedup | Launch (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `muse-spark-open-data-processing-cpu16` | `094e5fad6d7b` | rows/s | 3,032.9 | 80,710.3 | 26.6117x | 57.4 to 27.1 |

## How to reproduce

Run from a clean checkout at `3e686e91a0cf0c8137363510ea1ea28b3daee16e` on `H200`:

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x5
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

Single-launch reproduction uses config `scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml` and completes within `3` minutes.

## Models, datasets and versions

| Component | Source | Revision or version |
| --- | --- | --- |
| Primary model | `meta-models/Muse-Glimmer-30B` | `1297fd7dfeac4598948a5d15886968435c81c2b7` |
| Primary dataset | `HuggingFaceH4/ultrachat_200k` | subset `train_sft`, SHA-256 `ae73c91e5319509d...` |
| Base framework | `whitecircle/halo` 1.3.0 | `71fadc48426797d70e9f69a90944587dd86d839a` |
| Secondary model | `unsloth/Muse-Spark-Open-816B-A42B` | `49cade7b0c6ed297f0434229ac67eea5f9ae1220` |
| Runtime packages | Receipt environment | `cuda 13.0, ngc_pytorch 26.03, torch 2.11.0+cu130, transformers 5.24.1` |

## Limits

Single-device SM90+ FP8 frozen-weight slab packing (HALO_MUSE_FP8_BACKBONE, HALO_MUSE_FP8_FAST_ACCUM, HALO_MUSE_FP8_HEAD) requires world_size == 1, CUDA compute capability >= 9.0, non-offloaded/non-compiled text SFT, and plain bias-free bf16 projections with one bf16 LoRA adapter per base, falling back to bf16 otherwise and slightly changing floating-point rounding. Steady-state Mode-2 CUDA graph capture (HALO_MUSE_CUDAGRAPH=1) requires FlashAttention-3 with one microbatch per step. When logits_to_keep is non-zero, use_token_scaling is true, or lm_head carries a PEFT wrapper, the compacted softcap head falls back to stock logits. For CPU offline preparation under tokenizer_backend hf or gigatoken, non-BPE tokenizers or environments without gcc/cc fall back to AutoTokenizer and PyArrow.

## Platforms used

The certified `opt-meta` run executed on 1x NVIDIA H200 (the manifest and receipt record hardware only).

The submission declares `partner_tracks: []`.
