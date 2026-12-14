# Qwen3 4B offline reinforcement training on one H200

Branch `opt-hf` improved `qwen3-4b-offline-grpo-1gpu` throughput `3.4669x` (`+246.68%`), moving from `7.09` to `24.6` samples/s/GPU across 3 interleaved repeats on 1 NVIDIA H200 at measured commit `bc4b6a737ba0` against Halo 1.3.0.

**Team lead:** @narcolepticchicken

## What changed and why

Under `scripts/benchmarks/reference/configs/qwen3-4b-offline-grpo-1gpu.yaml`, `use_chunked_grpo_logprobs` and `use_liger_kernel` are false. Stock `OfflineGRPOTrainer` passed padded prompts and completions through 36 decoder layers and materialized full logits over 151936 vocabulary tokens.

We precomputed `[lo, hi)` row spans and varlen `cu_seq_lens` in `halo/data/collators/offline_grpo.py`, `halo/trainers/grpo/offline/trainer.py`, and `halo/trainers/grpo/packed_forward.py` to remove host stream stalls. Packed completion spans dispatch to SM90 FlashAttention-3 varlen kernels in `halo/kernels/varlen_flash_attention.py` and feed a fused fp32 Triton online log-softmax kernel in `halo/kernels/active_logprobs.py`. We compiled dense layers with `cpp_wrapper=True`, warmed CUDA graph buckets in `halo/models/families/qwen3_cuda_graph.py`, enabled SM90 rowwise FP8 projections with dual-axis `dY` quantization in `halo/kernels/fp8_linear.py`, fused QK-norm and RoPE in `halo/kernels/qwen3_qk_norm_rope.py`, relaxed checkpointing, and pooled pinned tables in `halo/optimizers/adamw_bf16.py`.

## Measured results

Across 3 interleaved repeats per side on commit `bc4b6a737ba0`, certified throughput rose `3.4669x` (`+246.68%`) from `7.09` to `24.6` samples/s/GPU on `qwen3-4b-offline-grpo-1gpu`.

| Point | Base (samples/s/GPU) | Branch (samples/s/GPU) | Speedup | Base GiB | Branch GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seq 6k, batch 1` | 4.47 | 13.9 | 3.1069x | 31.5 | 31.8 |
| `seq 6k, batch 8` | 11.3 | 43.6 | 3.8683x | 31.6 | 54.2 |
| Geometric mean | 7.09 | 24.6 | 3.4669x | | |

Every repeat passed `finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean` in `competition/qwen3_4b_offline_grpo_result.json`.

## How to reproduce

Run from a clean checkout at `bc4b6a737ba0a55a897983618cf42ba8611259ff` on `H200`:

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

Single-launch reproduction uses config `scripts/benchmarks/reference/configs/qwen3-4b-offline-grpo-1gpu.yaml` and completes within `2` minutes.

## Models, datasets and versions

| Component | Source | Revision or version |
| --- | --- | --- |
| Primary model | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Primary dataset | `openbmb/UltraFeedback` | subset `train`, SHA-256 `41fa6a12783ba30c...` |
| Base framework | `whitecircle/halo` 1.3.0 | `71fadc48426797d70e9f69a90944587dd86d839a` |
| Runtime packages | Receipt environment | `cuda 13.0, ngc_pytorch 26.03, torch 2.11.0+cu130, transformers 5.24.1` |

## Limits

Packed active-completion scoring targets single-node non-CP and non-PP Qwen3 runs with HALO_QWEN3_PACKED_OFFLINE_GRPO=1, HALO_QWEN3_FUSED_QK_ROPE=1, HALO_QWEN3_FUSED_LAYERS=1, HALO_QWEN3_CPP_WRAPPER=1, HALO_QWEN3_FA3=1, HALO_QWEN3_CUDA_GRAPH=1, HALO_QWEN3_PACKED_FP8_LINEAR=1, and HALO_QWEN3_AUTO_CHECKPOINT_RELAX=1; setting flags to 0 restores stock execution. At batch 8, VRAM-aware gradient checkpointing relaxation and graph/FP8 buffers increase peak allocated memory by +22.59 GiB from 31.64 GiB to 54.24 GiB, backing off automatically on smaller cards or upon OOM. All kernels run on Hopper H200 SM90 with ATen FA2 fallback on Blackwell/other CUDA. Multi-GPU distributed Qwen3 and online reinforcement rows were not certified in this result.

## Platforms used

The certified `opt-hf` measurement ran on Hugging Face Jobs using 1x NVIDIA H200 across 1186.5 wall seconds (16 launches).

The submission declares `partner_tracks: []`.
