# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `opt-hf`, model `Qwen/Qwen3-4B-Instruct-2507`
- Category: `other`, row `qwen3-4b-offline-grpo-1gpu`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

Under `scripts/benchmarks/reference/configs/qwen3-4b-offline-grpo-1gpu.yaml`, `use_chunked_grpo_logprobs` and `use_liger_kernel` are false. Stock `OfflineGRPOTrainer` passed padded prompts and completions through 36 decoder layers and materialized full logits over 151936 vocabulary tokens.

We precomputed `[lo, hi)` row spans and varlen `cu_seq_lens` in `halo/data/collators/offline_grpo.py`, `halo/trainers/grpo/offline/trainer.py`, and `halo/trainers/grpo/packed_forward.py` to remove host stream stalls. Packed completion spans dispatch to SM90 FlashAttention-3 varlen kernels in `halo/kernels/varlen_flash_attention.py` and feed a fused fp32 Triton online log-softmax kernel in `halo/kernels/active_logprobs.py`. We compiled dense layers with `cpp_wrapper=True`, warmed CUDA graph buckets in `halo/models/families/qwen3_cuda_graph.py`, enabled SM90 rowwise FP8 projections with dual-axis `dY` quantization in `halo/kernels/fp8_linear.py`, fused QK-norm and RoPE in `halo/kernels/qwen3_qk_norm_rope.py`, relaxed checkpointing, and pooled pinned tables in `halo/optimizers/adamw_bf16.py`.

## Result

Throughput moved `3.4669x` (`+246.68%`) from `7.09` to `24.6` samples/s/GPU on `qwen3-4b-offline-grpo-1gpu` (`1` `H200`, `3` interleaved repeats, seed `42`, commit `bc4b6a737ba0`):

- `seq 6k, batch 1`: `4.47` -> `13.9` samples/s/GPU, `3.1069x`.
- `seq 6k, batch 8`: `11.3` -> `43.6` samples/s/GPU, `3.8683x`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Runs `6144x8` on `1` `H200` in under `2` minutes; full `16`-launch verification ran in `1186.5` seconds.

## What it builds on

- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://huggingface.co/datasets/openbmb/UltraFeedback
- https://github.com/whitecircle/halo

## Limits

Packed active-completion scoring targets single-node non-CP and non-PP Qwen3 runs with HALO_QWEN3_PACKED_OFFLINE_GRPO=1, HALO_QWEN3_FUSED_QK_ROPE=1, HALO_QWEN3_FUSED_LAYERS=1, HALO_QWEN3_CPP_WRAPPER=1, HALO_QWEN3_FA3=1, HALO_QWEN3_CUDA_GRAPH=1, HALO_QWEN3_PACKED_FP8_LINEAR=1, and HALO_QWEN3_AUTO_CHECKPOINT_RELAX=1; setting flags to 0 restores stock execution. At batch 8, VRAM-aware gradient checkpointing relaxation and graph/FP8 buffers increase peak allocated memory by +22.59 GiB from 31.64 GiB to 54.24 GiB, backing off automatically on smaller cards or upon OOM. All kernels run on Hopper H200 SM90 with ATen FA2 fallback on Blackwell/other CUDA. Multi-GPU distributed Qwen3 and online reinforcement rows were not certified in this result.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-08
