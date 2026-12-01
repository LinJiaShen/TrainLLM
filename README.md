# TrainLLM

TrainLLM is a CPU-reproducible language modeling lab. It implements decoder-only attention and LoRA directly with PyTorch tensor operations, trains a character language model from scratch, adapts a pinned public Pythia checkpoint, and measures local retrieval and inference on small synthetic datasets.

## From-scratch language modeling

All three models saw 183,328 non-padding target tokens from Instrument Log v1. The corpus contains 480 training, 60 validation and 60 held-out documents. The results use the same 38-symbol training alphabet and 64-token context.

| Model | Parameters | Validation loss (nats) | Validation perplexity | Test perplexity | Training tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bigram | 1,444 | 2.9304 | 18.734 | 18.753 | 678,823 |
| Decoder | 109,056 | 0.2813 | 1.325 | 1.327 | 50,776 |
| Wider decoder | 349,152 | 0.2803 | 1.324 | 1.328 | 23,046 |

![Decoder architecture and causal mask](experiments/figures/architecture.png)

![Measured loss and perplexity](experiments/figures/learning.png)

![Capacity and training throughput](experiments/figures/capacity.png)

The implementation includes explicit multi-head causal attention, pre-normalized residual blocks, AdamW, token-weighted evaluation and resumable checkpoints. Read the [architecture and source walkthrough](docs/architecture.md) and [mathematical background](docs/mathematical_background.md).

## LoRA adaptation

Instrument Alert v1 has 256 training, 64 validation and 96 test examples, with separate identifier ranges and prompt layouts. The independently implemented rank-2 adapter improved held-out exact match from 61.5% to 95.8%. Rank 8 reached 50.0%. The 14,067,712-parameter Pythia base produced zero valid labels. Both PEFT ranks reached 100% valid-label rate and 50.0% exact match on the balanced test set.

![Accuracy, trainable fraction and peak resident memory by LoRA rank](experiments/figures/adaptation.png)

## Inference

Greedy, temperature, top-k and top-p decoding share one generator. With a 48-token prompt, median inter-token latency fell from 1.045 ms to 0.723 ms with the cache, using 60,416 live K/V bytes by the end of decoding. At eight prompt tokens, caching increased latency. Cached and uncached greedy outputs matched at each measured length.

![Cache latency and storage](experiments/figures/cache.png)

## Retrieval and output policy

BM25 achieved 100% Recall@1 on eight answerable queries. Mean-pooled Pythia representations achieved 37.5%. Local Pythia produced zero exact matches and zero correct citations even with oracle context. The output-policy study checked seven fixed mock responses against schema and authorization rules. Both valid responses passed, all five invalid responses were rejected, and no unauthorized mock action was selected.

![Retrieval and answer quality](experiments/figures/retrieval.png)

![Policy fixtures and local answer latency](experiments/figures/policy-and-latency.png)

## Reproduce

With Python 3.12.4 in an active virtual environment, run:

```sh
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e .
python -m pytest -q
python -m trainllm.study --mode smoke --steps 3
python -m trainllm.verify runs/metrics.json
```

The offline workflow exercises the causal mask, cached generation, resume, independent LoRA and retrieval arithmetic. The optional dependency set enables a direct PEFT equivalence test and the pretrained experiments. See [reproduction commands](docs/reproduction.md), [numerical verification](docs/verification.md), the [experiment protocol](docs/protocol.md), [hardware audit](docs/environment.md), and [raw results and figure manifest](experiments/manifests/index.json).

## Scope and attribution

Instrument Log, Instrument Alert and Instrument Manual are original, deterministic synthetic generators. The pretrained study uses [EleutherAI Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) under Apache-2.0 at the pinned model and tokenizer revision in the manifest. The main experiments use CPU FP32. The [limitations and negative results](docs/limitations.md) discuss generalization, benchmark scope and deferred work. Repository-wide redistribution terms are pending owner review.

For the numerical results and local release checks, see the [delivery report](docs/delivery.md).
