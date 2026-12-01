# Figure index

## Phase I

| Figure | Contents |
| --- | --- |
| [Architecture](../experiments/figures/architecture.png) | Decoder topology and causal mask |
| [Learning](../experiments/figures/learning.png) | Training and validation losses, validation perplexity |
| [Capacity](../experiments/figures/capacity.png) | Model size, validation loss and throughput |
| [Adaptation](../experiments/figures/adaptation.png) | Local and Pythia accuracy, trainable fraction and RSS |
| [Cache](../experiments/figures/cache.png) | First-token latency, inter-token latency and storage |
| [Retrieval](../experiments/figures/retrieval.png) | Recall and generator outcomes |
| [Policy and latency](../experiments/figures/policy-and-latency.png) | Fixed response fixtures and answer latency |

[Phase I measurements](../experiments/manifests/index.json)

## Phase II

| Figure | Contents |
| --- | --- |
| [Baseline](../experiments/phase2/figures/baseline.png) | Archived and replayed test perplexities |
| [Generalization](../experiments/phase2/figures/generalization.png) | Shift accuracy and validation-only configuration screen |
| [Confusion](../experiments/phase2/figures/confusion.png) | Combined-shift prediction counts |
| [Failure analysis](../experiments/phase2/figures/failure-analysis.png) | Seed sensitivity and layout-dependent class collapse |
| [Accelerator](../experiments/phase2/figures/accelerator.png) | Throughput, convergence and CUDA allocations |
| [Instruction model](../experiments/phase2/figures/instruction.png) | Accuracy and trainable parameter count |
| [Retrieval and generation](../experiments/phase2/figures/retrieval-generation.png) | Retrieval by query type and matched-evidence outcomes |
| [Cache](../experiments/phase2/figures/cache.png) | CPU and CUDA decode latency and tensor storage |

[Phase II measurements](../experiments/phase2/manifest.json)
