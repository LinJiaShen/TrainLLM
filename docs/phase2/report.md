# Phase II research report

Baseline `27a1ac4f70cf3628249ef192ba383b6a21883982`. The frozen Phase II revision is `70f104edd3a65d0efc73ee35a4189a870ae99e39`. Phase I source, configs, tests, figures and raw files remain in place. The archived baseline audit checked the supplied claims, and the independent 240-step replay reproduced all three test perplexities exactly on this host. The archive check was completed during early Phase II execution, after the first generalization run had started. The protocol had already been committed before that run. [Frozen protocol](protocol.md) · [Exact reproduction](reproduction.md) · [Artifact and figure inventory](../../experiments/phase2/manifest.json).

## Generalization and LoRA

Instrument Threshold v2 uses 384 training, 64 validation and six 48-example test groups, with balanced y/n labels and disjoint IDs. Labels are determined by reading ≥ limit. In-distribution groups use distinct IDs in the training numerical domain. The other groups isolate a new ID range, high readings and limits, an unseen layout, high numbers with unseen layouts and IDs, or equality and one-below decisions. Four separate 48-pair comparisons change layout, ID, irrelevant device note or the numeric reading. The artifacts record split checksums, per-example outputs, NLL, confusion matrices, precision, recall and output validity.

The nine-configuration screen varied rank, learning rate, scale, step count, initialization and target projection. With scale 2, rank 2/4/8 validation NLL was .723/.811/.774 nats. Rank 4 at learning rates .001/.003/.006 reached .868/.811/.805. Only rank 4 varied the scale in this single-seed screen. Rank 4 output projection had the largest relative update norms (.80 and .62) and the worst validation NLL (.941). Finite gradient traces, changed update norms across settings and the single-seed protocol do not identify an instability or prove excess update magnitude caused failure.

Rank 2 at LR .003, scale 2 and 160 steps was selected by validation NLL. The final trials used three seeds and kept model settings fixed for the layout-diversity contrast. Values are mean exact match ± sample SD in percentage points. The identical frozen model is shown once.

| Held-out shift | Frozen | Single-layout LoRA | Diverse-layout LoRA |
| --- | ---: | ---: | ---: |
| In distribution | 47.9 | 75.0 ± 4.2 | 70.1 ± 1.2 |
| Unseen IDs | 52.1 | 67.4 ± 12.7 | 70.8 ± 7.2 |
| High numbers | 66.7 | 61.8 ± 12.7 | 61.1 ± 6.4 |
| Unseen layout | 56.2 | 41.7 ± 0.0 | 44.4 ± 4.3 |
| Combined shift | 39.6 | 45.8 ± 5.5 | 50.7 ± 5.2 |
| Near boundary | 47.9 | 54.9 ± 7.9 | 56.9 ± 1.2 |

Numerical counterfactual pair accuracy, requiring both outputs correct, was 6.2% frozen, 20.8% single layout and 23.6% diverse layout. Layout pair accuracy was 29.2%, 36.8% and 42.4%. Diversity improved these pair metrics and combined-shift accuracy in this sample, alongside lower in-domain accuracy. Both adapters underperformed the frozen model on the unseen-layout marginal. Small sample size, short training, one screening seed and a synthetic rule limit claims about numerical reasoning or a superior rank.

The original local keyword-task replay was highly seed-sensitive. Rank 2 produced 95.8%, 50.0% and 59.4% test accuracy, while rank 8 produced 50.0%, 64.6% and 53.1%. One seed favored rank 8. Rank 8 predicted n on 96, 82 and 93 of 96 cases for those seeds. The Phase I Pythia rank-2 and rank-8 adapters predicted y and n respectively for all original test examples. Rendering those same 96 examples in the original training layout gave both adapters 100%, with balanced outputs. Rank 2 retained 100% in the validation layout, while rank 8 scored 55.2%. This matched-example comparison establishes layout dependence and single-class collapse. It does not isolate overfitting, insufficient optimization or a mechanism inside the network.

## Accelerator and precision

Windows 11 Enterprise build 26300, Ryzen 7 5700X3D, 8 physical/16 logical cores, 63.9 GiB visible RAM, Python 3.12.4, and two host threads per study. The RTX 5060 Ti reported driver 621.01, 16,311 MiB total, 13,265 MiB free and 7% utilization at the initial audit. WDDM listed active desktop/application processes and reported per-process memory as unavailable. No external workload was stopped. The verified CPU environment stayed on PyTorch 2.7.1+cpu with CUDA unavailable. The isolated PyTorch 2.7.1+cu128 build reported CUDA 12.8, device capability 12.0 and operational native BF16. Free memory changed between runs. [Official PyTorch wheels](https://pytorch.org/get-started/previous-versions/).

Allocation, matrix multiplication, forward/backward and AdamW smoke steps succeeded in all three CUDA modes. The timed run matched CPU and GPU inputs, model, seeds, 120 updates, context 64 and batch 16. Synchronization bounded transfer, training and evaluation. Weights and optimizer state were FP32. BF16 used autocast, FP16 used autocast plus GradScaler, and validation was FP32 for every mode. Recorded losses and gradient norms stayed finite.

| Device / precision | Target tokens/s | Training s | Validation loss | Peak CPU RSS MiB | Peak device allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 45,222 | 2.016 | .290766 | 288.9 | — |
| CUDA FP32 | 39,675 | 2.298 | .290766 | 1,289 | 32.7 / 58 |
| CUDA BF16 | 40,375 | 2.258 | .290774 | 1,495 | 30.8 / 54 |
| CUDA FP16 | 41,818 | 2.180 | .290768 | 1,532 | 30.8 / 54 |

The CPU won on this workload. CUDA mixed precision modestly reduced peak allocator usage. The GPU pilot took 16–17 seconds including warm-up and matrix operations. Timed training excludes initialization, pilot, transfer and evaluation. These are single-host measurements with background activity and no fused attention or compilation.

## Instruction model adaptation

SmolLM2-135M-Instruct, Apache-2.0, is pinned together with its tokenizer at `12fd25f77366fa6b3b4b768ec3050bf629380bac`. We used the model's native chat template and recorded its checksum. The hypothesis was that chat tuning could improve validity or transfer relative to the small base language model. On the original keyword task, raw original and alternate prompts both generated zero valid responses. A rule in chat format gave 97.9% valid labels and 47.9% accuracy, predicting y for all 94 valid outputs. [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).

On the new threshold task, rank-4 PEFT trained 230,400 of 134,745,408 parameters (0.171%) targeting q_proj and v_proj. It processed 320 answer targets in 17.69 seconds (18.1 targets/s), peaked at 888 MiB in device allocations during training, and wrote a 937,056-byte adapter. On the in-distribution group, canonical valid-label rate was 100% and accuracy was 50% before and after training. Both scored 50% across all six test groups. Validation accuracy fell from 60.9% to 50.0% as validation NLL fell from 2.218 to .737. The base predicted y on all 48 in-distribution examples and the adapter predicted n on all 48. Strict JSON validity was zero on that group in both cases. This is a single-rank, single-seed negative transfer result. The local decoder, Pythia and SmolLM2 comparisons use task metrics where the underlying task is matched. Per-token losses remain tokenizer-specific.

## Retrieval and generation

Pump Register v2 has 36 overlapping records, two development queries and 16 test queries, including four each of exact, paraphrased, two-record and unanswerable cases. BM25 Recall@3 was 100% in all answerable categories. Pooled Pythia Recall@3 was 75%, 25% and 12.5%. Dedicated MiniLM and fixed equal-weight reciprocal rank fusion each reached 100%, 75% and 100%. Retrieval results include all cutoffs, latency, ranking rows and index sizes. BM25 averaged 0.27–0.37 ms across those categories, MiniLM 6.67–8.01 ms. The MiniLM model and tokenizer share revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

Under no context, BM25 top four and oracle context, respectively, the deterministic parser reached 25%, 100% and 100% exact match. On the no-context condition it abstained on every question. Both Pythia and SmolLM2 reached 0% exact match and citation correctness with oracle or retrieved context. Their unsupported rates were 100% and their unanswerable abstention rates were 0% in all modes. Oracle-context mean CPU latency was about 90 ms for Pythia and 915 ms for SmolLM2. On one oracle query with answer `34 | r010`, SmolLM2 repeated the question and Pythia produced an unfinished lead-in. The parser uses a known schema and small alias map, so perfect performance describes this corpus only. The matched-context comparisons show a generator limitation under the frozen prompts and token budgets.

## Inference and security

The preallocated cache shares the original projections, scaling and position rules. It is a separate inference module, and the original recomputation and concatenation paths remain available. Forward comparisons passed at absolute 2e-6 and relative 2e-5 tolerances on CPU and CUDA. CPU regression covers multi-token suffixes, rollover, reset, invalid shape, batching and seeded sampling. Every timed trial verified greedy output equality. Reported storage distinguishes live K/V tensor bytes and allocated buffer capacity.

At batch 1 and prompt 48 on CPU, recomputation, concatenation and preallocation yielded .940, .631 and .701 ms median inter-token latency. Concatenation and preallocation stored 60,416 live bytes. Preallocation reserved 65,536 bytes. On CUDA the corresponding medians were 2.519, 2.103 and 2.824 ms. At a prompt of 60, context rollover compresses any latency advantage. No consistent preallocation speedup was measured.

The Phase I deterministic schema and authorization fixtures were retained and their archived outcomes verified. Model-level prompt-injection and prompting mitigation experiments are deferred. The validator result applies to the original fixed synthetic responses.

## Local release review

- The candidate includes source, immutable model identifiers, raw results, reproduction commands, and eight measured figure files. Figure captions and provenance are linked in the manifest.
- Regression coverage retains Phase I and adds counterfactual construction, classification metrics, cache equivalence, prompt formatting, LoRA scale and RAG scoring. CPU-only verification recorded 26 passed and 2 optional skips. The PEFT-enabled CPU environment recorded 27 passed and one CUDA skip. The dedicated CUDA cache regression passed. The offline smoke run and both artifact manifests passed validation. These are local observations. See the [hosted CPU checks](https://github.com/LinJiaShen/TrainLLM/actions/workflows/cpu.yml) for the integrated release.
- Instrument Log, Instrument Alert, Instrument Threshold and Pump Register are original synthetic collections. Pythia-14M, SmolLM2 and MiniLM declare Apache-2.0. The candidate contains no model weights. [Pythia model card](https://huggingface.co/EleutherAI/pythia-14m).
- Six existing private study notes remain outside Git. The integrated release documents its MIT terms and upstream model licenses in [attribution](../attribution.md). Full fine-tuning, QLoRA, larger models and advanced serving are deferred.
