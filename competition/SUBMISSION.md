# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `opt-meta`, model `meta-models/Muse-Glimmer-30B`
- Category: `sft-step-time`, row `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

We pack frozen `GateUp`, `QKV`, `Down`, and `O` projections into single-copy E4M3 FP8 slabs with rowwise weight scales and per-token activation quantization in `halo/kernels/muse_fp8.py`, `halo/models/families/muse_glimmer.py`, and `scripts/training/sft.py`, alongside an FP8 untied output head. During backward, `MuseFP8Slab` folds weight scales into output gradients and transposes weights into a shared workspace for `torch._scaled_mm`.

We capture steady-state Mode-2 CUDA graphs across uncheckpointed layers in `halo/models/families/muse_decoder_graph.py` and reprice selective activation checkpointing in `halo/callbacks/gradient_checkpointing_plan.py` and `halo/models/gradient_checkpointing_plan.py`. In `halo/kernels/muse_head_ce.py`, hidden states compact to labeled tokens before 202048 vocabulary softcapped fp32 cross-entropy so `32768x1` fits on `1` `H200` where base runs out of memory. Fused `CenteredRMSNorm` norm-quant, batched LoRA `B`/`dH` with retained gated dropout, 2D-strided sigmoid gating with batched QK-norm and RoPE, SM90 multi-tensor BF16 AdamW, and `16` `pthreads` C11 `memfd_create` units for `Muse Spark` `o200k` tokenization remain active.

## Result

Throughput moved `2.8158x` (`+181.58%`) from `2313.0` to `6513.0` tokens/s/GPU on `muse-glimmer-30b-sft-lora-1gpu` (`1` `H200`, `3` interleaved repeats, seed `42`, commit `3e686e91a0cf`):

- `seq 1k, batch 1`: `1599.4` -> `5924.6` tokens/s/GPU, `3.7042x`.
- `seq 1k, largest batch that fits (16)`: `2543.2` -> `6938.9` tokens/s/GPU, `2.7283x`.
- `seq 2k, batch 1`: `2133.9` -> `6633.5` tokens/s/GPU, `3.1086x`.
- `seq 2k, largest batch that fits (8)`: `2526.5` -> `6818.0` tokens/s/GPU, `2.6985x`.
- `seq 4k, batch 1`: `2365.2` -> `6749.9` tokens/s/GPU, `2.8538x`.
- `seq 4k, largest batch that fits (5)`: `2503.2` -> `6208.1` tokens/s/GPU, `2.4800x`.
- `seq 8k, batch 1`: `2434.9` -> `6691.8` tokens/s/GPU, `2.7482x`.
- `seq 8k, largest batch that fits (2)`: `2471.6` -> `6486.4` tokens/s/GPU, `2.6244x`.
- `seq 16k, batch 1`: `2425.1` -> `6235.5` tokens/s/GPU, `2.5712x`.
- `seq 16k, largest batch that fits (1)`: `2425.1` -> `6235.5` tokens/s/GPU, `2.5712x`.
- `seq 32k, batch 1`: base ran out of memory, head reached `5035.6` tokens/s/GPU at `133.5` GiB.
- `muse-spark-open-data-processing-cpu16`: `3032.9` -> `80710.3` rows/s (`26.6117x`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x5
```

Runs one point cold on `1` `H200` in under `3` minutes; `compare.py run` reproduces the full `12-point` sweep.

## What it builds on

- https://huggingface.co/meta-models/Muse-Glimmer-30B
- https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B
- https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://github.com/whitecircle/halo

## Limits

Single-device SM90+ FP8 frozen-weight slab packing (HALO_MUSE_FP8_BACKBONE, HALO_MUSE_FP8_FAST_ACCUM, HALO_MUSE_FP8_HEAD) requires world_size == 1, CUDA compute capability >= 9.0, non-offloaded/non-compiled text SFT, and plain bias-free bf16 projections with one bf16 LoRA adapter per base, falling back to bf16 otherwise and slightly changing floating-point rounding. Steady-state Mode-2 CUDA graph capture (HALO_MUSE_CUDAGRAPH=1) requires FlashAttention-3 with one microbatch per step. When logits_to_keep is non-zero, use_token_scaling is true, or lm_head carries a PEFT wrapper, the compacted softcap head falls back to stock logits. For CPU offline preparation under tokenizer_backend hf or gigatoken, non-BPE tokenizers or environments without gcc/cc fall back to AutoTokenizer and PyArrow.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-13
