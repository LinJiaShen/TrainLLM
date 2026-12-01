# Phase I delivery report

The original public revision was `139870db6cf83d2ce91077fd4369f61f4ce07ff1`. The development branch is `research/llm-lab` and preserves all six historical commits. The frozen Phase I revision is `27a1ac4f70cf3628249ef192ba383b6a21883982`. [Environment audit](environment.md) · [Experiment protocol](protocol.md) · [Reproduction commands](reproduction.md) · [Evidence manifest](../experiments/manifests/index.json).

## Training

Instrument Log v1 includes 480/60/60 train/validation/test documents with 45,826/5,738/5,728 eligible targets. Each model sampled 183,328 training targets over 240 steps. All evaluations used the same 38-symbol alphabet. The final training loss is the token-weighted mean over the final 20-step interval.

| Model | Parameters | Training loss | Validation loss | Test loss | Validation PPL | Test PPL | Wall time (s) | Peak RSS (MiB) | Checkpoint (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bigram | 1,444 | 2.9567 | 2.9304 | 2.9314 | 18.734 | 18.753 | 1.47 | 261.5 | 31,881 |
| Decoder | 109,056 | 0.2748 | 0.2813 | 0.2830 | 1.325 | 1.327 | 4.11 | 289.4 | 1,354,195 |
| Wider decoder | 349,152 | 0.2752 | 0.2803 | 0.2839 | 1.324 | 1.328 | 9.00 | 309.5 | 4,241,243 |

Peak RSS for the three pretraining rows is the process high-water mark observed at the end of each run in a shared process. Training step throughput excludes validation and checkpoint writes. Training wall time includes them. The pilot result predates the first implementation commit and records the then-dirty working tree. The main runs record clean source revisions.

## Adaptation

Instrument Alert v1 uses 256/64/96 examples across separate layouts and identifier ranges. Validation and test losses are answer negative log likelihoods in each model's tokenization. Evaluation takes an unrestricted single generated token. Accuracy and Exact Match coincide. The two baselines were scored before their corresponding adapter runs.

| Base | Rank | Total parameters | Trainable | Validation loss | Test loss | Test exact match | Test valid-label rate | Adapter bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local decoder | 0 | 109,056 | 0 | 0.506 | 0.595 | 61.46% | 100% | — |
| Local decoder | 2 | 110,080 | 1,024 | 0.523 | 0.296 | 95.83% | 100% | 6,567 |
| Local decoder | 8 | 113,152 | 4,096 | 0.632 | 0.888 | 50.00% | 100% | 18,855 |
| Pythia | 0 | 14,067,712 | 0 | 8.470 | 8.595 | 0.00% | 0% | — |
| Pythia | 2 | 14,073,856 | 6,144 | 0.008 | 2.304 | 50.00% | 100% | 26,264 |
| Pythia | 8 | 14,092,288 | 24,576 | 0.769 | 0.698 | 50.00% | 100% | 100,000 |

Local ranks trained for about 1.44 and 1.46 seconds, with a shared process high-water mark of about 311 MiB. Pythia ranks trained for 4.26 and 3.90 seconds at about 323 and 356 answer targets/s. Separate Pythia processes peaked at about 417, 419 and 420 MiB for ranks 0, 2 and 8. Pythia base parameter storage is 56,270,848 bytes in FP32. Adapter file bytes and process RSS measure different quantities. Rank 2 Pythia's low validation loss coexisted with chance-level accuracy on the held-out layout. The raw records include training curves, gradients, per-example decisions and timings.

## Inference

Each cell summarizes warmed batch-1 greedy generation over 11 trials of 12 tokens, using medians. Timings are CPU wall time. Cached and uncached output IDs matched at each tested length.

| Prompt tokens | First token uncached / cached (ms) | Inter-token uncached / cached (ms) | Throughput uncached / cached (tokens/s) | Live cache bytes |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.906 / 1.210 | 0.897 / 1.059 | 1,115 / 930 | 19,456 |
| 24 | 0.846 / 1.023 | 0.931 / 0.787 | 1,083 / 1,231 | 35,840 |
| 48 | 0.909 / 1.016 | 1.045 / 0.723 | 960 / 1,363 | 60,416 |

The greedy sample began with “log 000: relay reading 60, limit 42. alert=n.” Its contradictory alert illustrates a failure of numerical consistency. At the same prompt, the eight trials for temperature, top-k and top-p each produced eight distinct continuations. Greedy yielded one.

## Retrieval and mock output policy

Instrument Manual v1 has ten records and ten test queries, including two unanswerable questions. BM25 achieved Recall@1/3/5 of 1/1/1 with mean retrieval latency 0.094 ms. Dense Pythia vectors scored 0.375/0.625/0.750 and 3.74 ms including query encoding. For no context, BM25 and oracle context, Exact Match and citation correctness were zero. Token F1 was 0.000, 0.070 and 0.100, respectively. Every output was unsupported under the frozen scoring rule. Unanswerable abstention was zero in all modes. Mean answer latencies were 56.42, 56.27 and 55.23 ms.

For example, given the Cedar valve record specifying 22 mm, Pythia continued with “If missing, say unknown.” in all three modes. The result records include the supplied evidence, parsed output and scores for each query.

The separate deterministic schema, allowlist and authorization gate accepted 2/2 expected normal responses and 0/5 invalid responses. It returned zero unauthorized mock actions. Fixture median overhead ranged from 3.5 to 4.2 microseconds. This experiment measures the validator on fixed responses. Model-level prompt-injection and mitigation comparisons are deferred.

## Checks and release status

- Local dependency-light path verified from a fresh environment. The optional PEFT environment also ran the direct numerical comparison. [Verification details](verification.md).
- Main result manifests and all seven figures are checked in. Figures cover architecture and causal mask, learning curves, capacity and throughput, KV cache, LoRA, retrieval, and policy decisions with answer latency.
- Candidate history, paths and content were reviewed for credentials, private materials and large binaries. Training checkpoints and model files are ignored. Owner study notes live outside the checkout.
- PyTorch and the other installed packages remain external dependencies. No third-party code, model checkpoint or external dataset is vendored. Original synthetic generators supply the three datasets. Pythia-14M's model card declares Apache-2.0. The same immutable revision pins its tokenizer. [Pythia-14M model card](https://huggingface.co/EleutherAI/pythia-14m).
- The Phase I candidate was verified locally. See the [release license and attribution](attribution.md) and [hosted CPU checks](https://github.com/LinJiaShen/TrainLLM/actions/workflows/cpu.yml) for the integrated release.
- [Negative results and deferred features](limitations.md).
