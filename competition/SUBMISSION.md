# Submission

## Track

- **Team lead:** @narcolepticchicken
- Track: `opt-nemotron`, model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `async-rl`, row `nemotron-3.5-lightning-offline-grpo-ep8`
- Best-use tracks: none
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

Nemotron-H runs its Mamba-2 chunk scan forward in fp32 because bf16 collapses recurrent state contractions. Stock Halo launched 18 eager PyTorch scan operations in `halo/models/families/nemotron_h.py`, materialized 5-D score planes in HBM, and split packed rows on host lengths. We replaced the scan with native `seq_idx` Triton kernels in `halo/kernels/mamba_chunk_scan.py` under `HALO_NEMOTRON_SCAN_KERNEL=1` and `HALO_NEMOTRON_SCAN_BWD_PRECISION=tf32`. The forward stays IEEE-754 fp32, while backward dots use TF32, retain `CB` and `y_off`, prune endpoint contractions and dead triangular tiles, fuse `dg_part`, and skip frozen parameter stores.

We added a frozen width 4 `causal_conv1d` plus SiLU `dX`-only backward in `halo/kernels/causal_conv1d_frozen.py`, direct bf16 output in `halo/kernels/gated_rms_norm.py`, an SM90 `1x1`-cluster persistent grouped GEMM in `halo/kernels/grouped_mm.py`, and 512-expert sigmoid routing in `halo/kernels/sigmoid_routing.py`. Under attention-only LoRA, blocks 0 to 4 run under `no_grad` with binary-scale and `no_grad` fast LoRA, zero-sync `cu_seq_lens`, cached checkpointing relaxation with EP8 collective support, packed SM90 FlashAttention-3 scoring, and SM90 `AdamWBF16`. We also ported lazy imports, mmap `tokenizer.json` parsing, native C11 `BL_UNIT=3` Nemotron `pat_kind=4` tokenization, native Parquet footer reading, and packed Arrow stream writing for 16-CPU data preparation.

## Result

Throughput moved `2.2055x` (`+120.55%`) from `3059.42` to `6747.46` tokens/s/GPU on a custom `1` `H200` LoRA `recording.py` run adapted from `nemotron-3.5-lightning-offline-grpo-ep8` (`3` interleaved repeats, seed `42`, GPU commit `369da172a649`):

- `6144x2`: `3059.42` -> `6747.46` tokens/s/GPU, `2.2055x`.

Separately on `16` CPUs at commit `ecfc32fef8e2` (`3` repeats on HF `cpu-xl`):

- `nemotron-3.5-lightning-tokenization-cpu16`: `1,727,918.7` -> `59,644,995.5` text-tokens/s (`34.518x`).
- `nemotron-3.5-lightning-data-processing-cpu16`: `1,478.0` -> `51,975.1` rows/s (`35.165x`).

## How to reproduce

```bash
mkdir -p /tmp/halo-nemotron-ref && python scripts/benchmarks/reference/data.py nemotron-3.5-lightning-offline-grpo-ep8 --root=/tmp/halo-nemotron-ref --seq=6144 && python -c "from pathlib import Path; from scripts.benchmarks.reference.launching import render_config; Path('/tmp/nemotron-offline-grpo.yaml').write_text(render_config(Path('scripts/benchmarks/reference/configs/nemotron-3.5-lightning-offline-grpo-ep8.yaml').read_text(), {'REF_DATA': '/tmp/halo-nemotron-ref/data/nemotron-3.5-lightning-offline-grpo-ep8/s6144/canonical.jsonl', 'REF_SEQ': '6144', 'REF_BATCH': '2', 'REF_STEPS': '12', 'REF_OUTPUT_DIR': '/tmp/halo-nemotron-out'}))" && REF_OUT=/tmp/nemotron-offline-grpo-recording.json torchrun --nproc_per_node=1 scripts/benchmarks/reference/recording.py scripts/training/grpo/offline.py /tmp/nemotron-offline-grpo.yaml --expert_parallel_size=1 --use_peft=true --lora_r=16 --lora_alpha=32 --overwrite_output_dir=true --report_to=none
```

Requires `1` `H200` GPU and finishes cold within `6` minutes.

## What it builds on

- https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- https://huggingface.co/datasets/openbmb/UltraFeedback
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://github.com/whitecircle/halo

## Limits

Targets Nemotron-H hybrid Mamba-2, attention, and MoE layers on CUDA, covering 23 of 52 layers as Mamba-2 on Nemotron 3.5 Lightning and 40 of 88 on Nemotron 3.5 Super VL. Because Halo ships no 1-GPU Nemotron reference row, this benchmark adapts nemotron-3.5-lightning-offline-grpo-ep8 to 1x H200 with expert_parallel_size=1, LoRA r=16 alpha=32, batch 2, and 12 steps using recording.py. The SM90 1x1-cluster persistent grouped MoE GEMM activates on Hopper (9, 0) when average tokens per expert is at most 96 across 128 experts and falls back to F.grouped_mm on larger batches or Blackwell B200 SM100 GPUs. On B200, varlen attention dispatches to PyTorch ATen FlashAttention-2 while Triton Mamba-2 scan, frozen width 4 causal_conv1d dX backward, and multi-tensor AdamWBF16 run natively. Setting HALO_NEMOTRON_SCAN_KERNEL=0, HALO_NEMOTRON_SCAN_BWD_PRECISION=ieee, HALO_NEMOTRON_PACKED_OFFLINE_GRPO=0, HALO_NEMOTRON_AUTO_CHECKPOINT_RELAX=0, HALO_NEMOTRON_FUSED_RMS_NORM=0, or HALO_EP_SHARED_OVERLAP=0 restores each stock path. Full 8-GPU EP8 scaling was not measured in the 1-GPU H200 run.

## Acknowledgment

- Rules read and accepted by: @narcolepticchicken, 2026-12-02
