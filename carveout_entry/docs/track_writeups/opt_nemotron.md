# Nemotron 3.5 Lightning offline reinforcement training on one H200

Branch `opt-nemotron` improved `nemotron-3.5-lightning-offline-grpo-ep8` throughput `2.2055x` (`+120.55%`), moving from `3,059.42` to `6,747.46` tokens/s/GPU across 3 interleaved repeats on 1 NVIDIA H200 at measured commit `369da172a649` against Halo 1.3.0.

**Team lead:** @narcolepticchicken

## What changed and why

Nemotron-H runs its Mamba-2 chunk scan forward in fp32 because bf16 collapses recurrent state contractions. Stock Halo launched 18 eager PyTorch scan operations in `halo/models/families/nemotron_h.py`, materialized 5-D score planes in HBM, and split packed rows on host lengths. We replaced the scan with native `seq_idx` Triton kernels in `halo/kernels/mamba_chunk_scan.py` under `HALO_NEMOTRON_SCAN_KERNEL=1` and `HALO_NEMOTRON_SCAN_BWD_PRECISION=tf32`. The forward stays IEEE-754 fp32, while backward dots use TF32, retain `CB` and `y_off`, prune endpoint contractions and dead triangular tiles, fuse `dg_part`, and skip frozen parameter stores.

We added a frozen width 4 `causal_conv1d` plus SiLU `dX`-only backward in `halo/kernels/causal_conv1d_frozen.py`, direct bf16 output in `halo/kernels/gated_rms_norm.py`, an SM90 `1x1`-cluster persistent grouped GEMM in `halo/kernels/grouped_mm.py`, and 512-expert sigmoid routing in `halo/kernels/sigmoid_routing.py`. Under attention-only LoRA, blocks 0 to 4 run under `no_grad` with binary-scale and `no_grad` fast LoRA, zero-sync `cu_seq_lens`, cached checkpointing relaxation with EP8 collective support, packed SM90 FlashAttention-3 scoring, and SM90 `AdamWBF16`. We also ported lazy imports, mmap `tokenizer.json` parsing, native C11 `BL_UNIT=3` Nemotron `pat_kind=4` tokenization, native Parquet footer reading, and packed Arrow stream writing for 16-CPU data preparation.

## Measured results

Across 3 interleaved repeats at seed 42 on commit `369da172a649`, throughput rose `2.2055x` (`+120.55%`) from `3,059.42` to `6,747.46` tokens/s/GPU in a custom 1-GPU LoRA `recording.py` comparison over steps 6 through 12.

| Point | Base (tokens/s/GPU) | Branch (tokens/s/GPU) | Speedup |
| --- | ---: | ---: | ---: |
| `6144x2` | 3,059.42 | 6,747.46 | 2.2055x |
| Certified gain | 3,059.42 | 6,747.46 | 2.2055x |

Base repeats recorded `3,059.42, 3,117.75, 2,955.27` tokens/s/GPU and branch repeats recorded `6,744.84, 6,977.79, 6,747.46` tokens/s/GPU. Step-1 loss measured `0.889579` inside `0.880184` to `0.897965`, and mean loss over steps 2 to 12 measured `-0.087891` against `-0.087827` within the `0.000439` tolerance in `competition/nemotron_grpo_benchmark.json`.

### Secondary 16 CPU certified measurements

| Reference row | Commit | Unit | Base | Branch | Speedup | Launch (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `nemotron-3.5-lightning-tokenization-cpu16` | `ecfc32fef8e2` | text-tokens/s | 1,727,918.7 | 59,644,995.5 | 34.5184x | 92.2 to 20.9 |
| `nemotron-3.5-lightning-data-processing-cpu16` | `ecfc32fef8e2` | rows/s | 1,478.0 | 51,975.1 | 35.1652x | 97.6 to 21.2 |

## How to reproduce

Run from a clean checkout at `369da172a649bc05b07187715c37450a39dd02bf` on `H200`:

```bash
mkdir -p /tmp/halo-nemotron-ref && python scripts/benchmarks/reference/data.py nemotron-3.5-lightning-offline-grpo-ep8 --root=/tmp/halo-nemotron-ref --seq=6144 && python -c "from pathlib import Path; from scripts.benchmarks.reference.launching import render_config; Path('/tmp/nemotron-offline-grpo.yaml').write_text(render_config(Path('scripts/benchmarks/reference/configs/nemotron-3.5-lightning-offline-grpo-ep8.yaml').read_text(), {'REF_DATA': '/tmp/halo-nemotron-ref/data/nemotron-3.5-lightning-offline-grpo-ep8/s6144/canonical.jsonl', 'REF_SEQ': '6144', 'REF_BATCH': '2', 'REF_STEPS': '12', 'REF_OUTPUT_DIR': '/tmp/halo-nemotron-out'}))" && REF_OUT=/tmp/nemotron-offline-grpo-recording.json torchrun --nproc_per_node=1 scripts/benchmarks/reference/recording.py scripts/training/grpo/offline.py /tmp/nemotron-offline-grpo.yaml --expert_parallel_size=1 --use_peft=true --lora_r=16 --lora_alpha=32 --overwrite_output_dir=true --report_to=none
```

Single-launch reproduction uses config `scripts/benchmarks/reference/configs/nemotron-3.5-lightning-offline-grpo-ep8.yaml` and completes within `6` minutes.

## Models, datasets and versions

| Component | Source | Revision or version |
| --- | --- | --- |
| Primary model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` |
| Primary dataset | `openbmb/UltraFeedback` | subset `train` |
| Base framework | `whitecircle/halo` 1.3.0 | `71fadc48426797d70e9f69a90944587dd86d839a` |

## Limits

Targets Nemotron-H hybrid Mamba-2, attention, and MoE layers on CUDA, covering 23 of 52 layers as Mamba-2 on Nemotron 3.5 Lightning and 40 of 88 on Nemotron 3.5 Super VL. Because Halo ships no 1-GPU Nemotron reference row, this benchmark adapts nemotron-3.5-lightning-offline-grpo-ep8 to 1x H200 with expert_parallel_size=1, LoRA r=16 alpha=32, batch 2, and 12 steps using recording.py. The SM90 1x1-cluster persistent grouped MoE GEMM activates on Hopper (9, 0) when average tokens per expert is at most 96 across 128 experts and falls back to F.grouped_mm on larger batches or Blackwell B200 SM100 GPUs. On B200, varlen attention dispatches to PyTorch ATen FlashAttention-2 while Triton Mamba-2 scan, frozen width 4 causal_conv1d dX backward, and multi-tensor AdamWBF16 run natively. Setting HALO_NEMOTRON_SCAN_KERNEL=0, HALO_NEMOTRON_SCAN_BWD_PRECISION=ieee, HALO_NEMOTRON_PACKED_OFFLINE_GRPO=0, HALO_NEMOTRON_AUTO_CHECKPOINT_RELAX=0, HALO_NEMOTRON_FUSED_RMS_NORM=0, or HALO_EP_SHARED_OVERLAP=0 restores each stock path. Full 8-GPU EP8 scaling was not measured in the 1-GPU H200 run.

## Platforms used

The certified `opt-nemotron` 1-GPU LoRA benchmark ran on 1x NVIDIA H200, and the secondary 16-CPU tokenization and data preparation benchmarks ran in a 16-CPU Hugging Face Jobs `cpu-xl` container.

The submission declares `partner_tracks: []`.
