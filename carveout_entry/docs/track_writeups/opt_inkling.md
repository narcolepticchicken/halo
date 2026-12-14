# Inkling 2 Mini supervised fine tuning on one RTX 6000 PRO

Branch `opt-inkling` improved `inkling2-mini-sft-lora-1gpu` throughput `4.5788x` (`+357.88%`), moving from `1418.3` to `6494.0` tokens/s/GPU across 3 interleaved repeats on 1 NVIDIA RTX 6000 PRO at measured commit `0547cc671a52` against Halo 1.3.0.

**Team lead:** @narcolepticchicken

## What changed and why

We accelerated `Inkling-2-Mini`'s `48-visit` looped decoder and selective activation checkpointing on `1` `RTX 6000 PRO`. In `halo/kernels/relative_logit_attention.py` and `halo/models/attention/inkling2_relative_flex.py`, we factorized relative-logit FlexAttention with extent skipping and bounded full-attention `dKV`. We fused register-resident block-attention residuals, row-strided gates, `L2Clip`, and attention-sink ops in `halo/kernels/block_attention_residual.py` and `halo/kernels/inkling2_attention_ops.py`, alongside frozen static short convolutions in `halo/kernels/short_convolution.py`.

For the frozen routed experts and output head, `halo/kernels/softcapped_swiglu.py`, `halo/kernels/grouped_mm.py`, and `halo/kernels/inkling2_head_ce.py` combine packed softcapped SwiGLU, grouped FP8/BF16 matrix multiplies, and `1024-row` frozen softcapped fp32 cross-entropy so `32768x1` fits without full logit allocation. In `halo/models/gradient_checkpointing_plan.py`, a `0.94` allocator-headroom planner retains looped visits selectively, paired with multi-tensor BF16 AdamW steps. On CPU, `16` `pthreads` in `_parquet_native.py` and four `memfd_create` C11 units in `text_corpus_bake.py` speed shared `Inkling 2` `o200k` BPE encoding and packing.

## Measured results

Across 3 interleaved repeats per side on commit `0547cc671a52`, certified throughput rose `4.5788x` (`+357.88%`) from `1418.3` to `6494.0` tokens/s/GPU on `inkling2-mini-sft-lora-1gpu`.

| Point | Base (tokens/s/GPU) | Branch (tokens/s/GPU) | Speedup | Base GiB | Branch GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 751.5 | 5,537.3 | 7.3687x | 53.6 | 61.9 |
| `seq 1k, largest batch that fits (8)` | 1,580.5 | 6,830.1 | 4.3215x | 84.2 | 71.1 |
| `seq 2k, batch 1` | 1,362.7 | 7,032.5 | 5.1605x | 58.0 | 72.7 |
| `seq 2k, largest batch that fits (5)` | 1,597.4 | 6,295.1 | 3.9408x | 92.9 | 69.7 |
| `seq 4k, batch 1` | 1,624.8 | 7,422.7 | 4.5683x | 66.7 | 81.3 |
| `seq 4k, largest batch that fits (2)` | 1,664.7 | 6,380.2 | 3.8325x | 84.2 | 71.1 |
| `seq 8k, batch 1` | 1,650.6 | 6,142.8 | 3.7214x | 84.2 | 71.1 |
| `seq 8k, largest batch that fits (1)` | 1,650.6 | 6,142.8 | 3.7214x | 84.2 | 71.1 |
| `seq 16k, batch 1` | OOM | 5,291.0 | Unpaired | | 76.3 |
| `seq 32k, batch 1` | OOM | 4,607.3 | Unpaired | | 77.6 |
| Geometric mean | 1,418.3 | 6,494.0 | 4.5788x | | |

Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` in `competition/inkling2_mini_sft_lora_result.json`.

### Secondary 16 CPU certified measurements

| Reference row | Commit | Unit | Base | Branch | Speedup | Launch (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `inkling2-small-data-processing-cpu16` | `9539327996d5` | rows/s | 2,660.4 | 66,711.1 | 25.0760x | 65.7 to 31.4 |

## How to reproduce

Run from a clean checkout at `0547cc671a5237a06776b1f91c0b3069a6d23e6d` on `RTX 6000 PRO`:

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x2
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

Single-launch reproduction uses config `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml` and completes within `3` minutes.

## Models, datasets and versions

| Component | Source | Revision or version |
| --- | --- | --- |
| Primary model | `thinkingmachines/Inkling-2-Mini` | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| Primary dataset | `HuggingFaceH4/ultrachat_200k` | subset `train_sft`, SHA-256 `313bfe2ff1eeeb16...` |
| Base framework | `whitecircle/halo` 1.3.0 | `71fadc48426797d70e9f69a90944587dd86d839a` |
| Secondary model | `thinkingmachines/Inkling-2-Small` | `885d78bfca61a7e9a498e33cfa7ad35850533b8c` |
| Runtime packages | Receipt environment | `cuda 13.0, ngc_pytorch 26.03, torch 2.11.0+cu130, transformers 5.24.1` |

## Limits

When attn_implementation is forced to eager, non-zero logits_to_keep is requested, or lm_head carries a PEFT wrapper, Inkling-2-Mini falls back to the stock attention and logit paths. For offline CPU text preparation, environments without gcc/cc or non-BPE tokenizers fall back to PyArrow and AutoTokenizer.

## Platforms used

The certified `opt-inkling` run executed on 1x NVIDIA RTX 6000 PRO (the manifest and receipt record hardware only).

The submission declares `partner_tracks: []`.
