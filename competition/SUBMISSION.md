# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `opt-inkling`, model `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time`, row `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

We accelerated `Inkling-2-Mini`'s `48-visit` looped decoder and selective activation checkpointing on `1` `RTX 6000 PRO`. In `halo/kernels/relative_logit_attention.py` and `halo/models/attention/inkling2_relative_flex.py`, we factorized relative-logit FlexAttention with extent skipping and bounded full-attention `dKV`. We fused register-resident block-attention residuals, row-strided gates, `L2Clip`, and attention-sink ops in `halo/kernels/block_attention_residual.py` and `halo/kernels/inkling2_attention_ops.py`, alongside frozen static short convolutions in `halo/kernels/short_convolution.py`.

For the frozen routed experts and output head, `halo/kernels/softcapped_swiglu.py`, `halo/kernels/grouped_mm.py`, and `halo/kernels/inkling2_head_ce.py` combine packed softcapped SwiGLU, grouped FP8/BF16 matrix multiplies, and `1024-row` frozen softcapped fp32 cross-entropy so `32768x1` fits without full logit allocation. In `halo/models/gradient_checkpointing_plan.py`, a `0.94` allocator-headroom planner retains looped visits selectively, paired with multi-tensor BF16 AdamW steps. On CPU, `16` `pthreads` in `_parquet_native.py` and four `memfd_create` C11 units in `text_corpus_bake.py` speed shared `Inkling 2` `o200k` BPE encoding and packing.

## Result

Geometric mean throughput rose `4.5788x` (`+357.88%`) from `1418.3` to `6494.0` tokens/s/GPU across the `7` shapes both sides fit on `inkling2-mini-sft-lora-1gpu`. We measured commit `0547cc671a52` on `1` `RTX 6000 PRO` across `3` interleaved repeats at seed `42`:

- `seq 1k, batch 1`: `751.5` -> `5537.3` tokens/s/GPU, `7.3687x`.
- `seq 1k, largest batch that fits (8)`: `1580.5` -> `6830.1` tokens/s/GPU, `4.3215x`.
- `seq 2k, batch 1`: `1362.7` -> `7032.5` tokens/s/GPU, `5.1605x`.
- `seq 2k, largest batch that fits (5)`: `1597.4` -> `6295.1` tokens/s/GPU, `3.9408x`.
- `seq 4k, batch 1`: `1624.8` -> `7422.7` tokens/s/GPU, `4.5683x`.
- `seq 4k, largest batch that fits (2)`: `1664.7` -> `6380.2` tokens/s/GPU, `3.8325x`.
- `seq 8k, batch 1`: `1650.6` -> `6142.8` tokens/s/GPU, `3.7214x`.
- `seq 8k, largest batch that fits (1)`: `1650.6` -> `6142.8` tokens/s/GPU, `3.7214x`.
- `seq 16k, batch 1`: base ran out of memory, head reached `5291.0` tokens/s/GPU at `76.3` GiB.
- `seq 32k, batch 1`: base ran out of memory, head reached `4607.3` tokens/s/GPU at `77.6` GiB.
- Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` across `240` stepped parameters. Secondary `inkling2-small-data-processing-cpu16` rose `25.0760x` from `2660.4` to `66711.1` rows/s on `16` pinned CPUs.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x2
```

Runs one point cold on `1` `RTX 6000 PRO` in under `3` minutes; `compare.py run` reproduces the full `12-point` sweep.

## What it builds on

- https://huggingface.co/thinkingmachines/Inkling-2-Mini
- https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://github.com/whitecircle/halo

## Limits

When attn_implementation is forced to eager, non-zero logits_to_keep is requested, or lm_head carries a PEFT wrapper, Inkling-2-Mini falls back to the stock attention and logit paths. For offline CPU text preparation, environments without gcc/cc or non-BPE tokenizers fall back to PyArrow and AutoTokenizer.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-09
