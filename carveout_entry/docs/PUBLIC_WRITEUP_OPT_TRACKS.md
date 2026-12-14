# Halo 1.3.0 training and data preparation benchmarks

Across seven optimization branches built on Halo 1.3.0, Inkling 2 Mini supervised fine tuning gained `4.5788x` from `1418.3` to `6494.0` tokens/s/GPU on one RTX 6000 PRO. On 16 pinned CPUs, Gemma 4 tokenization gained `66.3053x` from `2,994,445.6` to `198,547,602.9` text-tokens/s. Each branch was measured across three interleaved repeats per side against `71fadc484267`.

**Team lead:** @narcolepticchicken

## GPU training and weight transfers

| Branch | Workload | Hardware | Unit | Base | Branch | Speedup |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [opt-inkling](track_writeups/opt_inkling.md) | Inkling 2 Mini LoRA, seven paired shapes | 1x RTX 6000 PRO | tokens/s/GPU | 1,418.3 | 6,494.0 | 4.5788x |
| [opt-hf](track_writeups/opt_hf.md) | Qwen3 4B offline training, two batches | 1x H200 | samples/s/GPU | 7.09 | 24.6 | 3.4669x |
| [opt-meta](track_writeups/opt_meta.md) | Muse Glimmer 30B LoRA, nine paired shapes | 1x H200 | tokens/s/GPU | 2,313.0 | 6,513.0 | 2.8158x |
| [opt-nemotron](track_writeups/opt_nemotron.md) | Nemotron 3.5 Lightning custom 1-GPU LoRA | 1x H200 | tokens/s/GPU | 3,059.42 | 6,747.46 | 2.2055x |
| [opt-mistral](track_writeups/opt_mistral.md) | Ministral 3 8B offline training, B16 rate and 3-batch geomean | 1x H200 | tokens/s/GPU | 1,738.30 | 14,821.80 | 5.0932x |
| [opt-gpt-oss](track_writeups/opt_gpt_oss.md) | GPT OSS 20B weight push | 3x H200 | syncs/s | 1.35 | 2.96 | 2.1846x |

## Data processing and tokenization on 16 CPUs

The preparation clock counts input documents from sample loading through publication of the packed dataset, while the tokenization clock counts text tokens after loading.

| Branch | Reference row | Measured commit | Unit | Base median | Branch median | Speedup |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [opt-gemma](track_writeups/opt_gemma.md) | `gemma4-26b-a4b-data-processing-cpu16` | `5499ae8c10c7` | rows/s | 2,518.6 | 99,800.4 | 39.6257x |
| [opt-gemma](track_writeups/opt_gemma.md) | `gemma4-26b-a4b-tokenization-cpu16` | `5499ae8c10c7` | text-tokens/s | 2,994,445.6 | 198,547,602.9 | 66.3053x |
| [opt-gpt-oss](track_writeups/opt_gpt_oss.md) | `gpt-oss-20b-data-processing-cpu16` | `de07a2f28b93` | rows/s | 1,380.9 | 50,658.6 | 36.6849x |
| [opt-gpt-oss](track_writeups/opt_gpt_oss.md) | `gpt-oss-20b-tokenization-cpu16` | `de07a2f28b93` | text-tokens/s | 1,473,577.2 | 54,659,006.3 | 37.0927x |
| [opt-mistral](track_writeups/opt_mistral.md) | `mistral-small-4-data-processing-cpu16` | `850c8f465aec` | rows/s | 4,790.6 | 150,150.2 | 31.3423x |
| [opt-mistral](track_writeups/opt_mistral.md) | `mistral-small-4-tokenization-cpu16` | `850c8f465aec` | text-tokens/s | 4,066,397.5 | 145,859,112.7 | 35.8693x |
| [opt-nemotron](track_writeups/opt_nemotron.md) | `nemotron-3.5-lightning-tokenization-cpu16` | `ecfc32fef8e2` | text-tokens/s | 1,727,918.7 | 59,644,995.5 | 34.5184x |
| [opt-nemotron](track_writeups/opt_nemotron.md) | `nemotron-3.5-lightning-data-processing-cpu16` | `ecfc32fef8e2` | rows/s | 1,478.0 | 51,975.1 | 35.1652x |
| [opt-meta](track_writeups/opt_meta.md) | `muse-spark-open-data-processing-cpu16` | `094e5fad6d7b` | rows/s | 3,032.9 | 80,710.3 | 26.6117x |
| [opt-inkling](track_writeups/opt_inkling.md) | `inkling2-small-data-processing-cpu16` | `9539327996d5` | rows/s | 2,660.4 | 66,711.1 | 25.0760x |

## How to reproduce

Run each track writeup's `compare.py measure` command on its branch, or run `compare.py run` across three repeats against `71fadc48426797d70e9f69a90944587dd86d839a`.

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x2
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x5
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

## Platforms used

`opt-gemma` and `opt-mistral` ran primary 16-CPU benchmarks on 16-CPU Modal Linux containers, while `opt-gpt-oss` and `opt-nemotron` ran 16-CPU benchmarks on Hugging Face Jobs `cpu-xl` containers. `opt-hf`, `opt-meta`, `opt-nemotron`, and supplementary `Ministral-3-8B` runs executed on 1x NVIDIA H200, `opt-gpt-oss` secondary weight transfers and EP2 training ran on 3x and 2x NVIDIA H200, and `opt-inkling` executed on 1x NVIDIA RTX 6000 PRO. All seven submissions declare `partner_tracks: []`.

## Data and limits

The 16-CPU rows evaluate 100,000 FineWeb-Edu documents (`HuggingFaceFW/fineweb-edu`) under single-process `mode: text` with `gcc`. The offline reinforcement rows use `openbmb/UltraFeedback`, and the supervised fine-tuning rows use the `train_sft` split of `HuggingFaceH4/ultrachat_200k`. Individual branch writeups list exact model revisions, package versions, and fallback conditions.
