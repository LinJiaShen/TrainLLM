# Frozen experiment protocol

The hypothesis is that a causal decoder lowers character-level held-out loss compared with a bigram at equal training tokens. Compare width 64/depth 2 and width 96/depth 3 at context 64, 16 sequences per step, seed 1729, AdamW at 0.002, norm clipping at 1, FP32 and two CPU threads. Run a 10-step pilot first. Budget 240 steps per configuration, contingent on the pilot fitting five minutes per model. Compare validation throughout and test only final checkpoints. Report all three results, regardless of ordering.

The source is the original deterministic Instrument Log v1 synthetic generator. Split by shuffled document identity before fitting the alphabet. Windows never span documents. Evaluation covers every eligible next-character target once, including shorter tails. Report token-weighted cross-entropy and exponential perplexity. Compare parameter counts, process peak RSS, wall time and token throughput. Keep timing observations separate from model quality.

Adaptation tests whether frozen-backbone low-rank updates improve a delayed binary decision with new instrument identifiers and different prompt layouts. Report answer negative log likelihood, greedy one-token exact match, valid-label rate and raw per-example decisions. Compare frozen checkpoint and ranks 2 and 8 at fixed seed and steps. Select no checkpoints or hyperparameters on test data. The acceptance criteria are executable training, split isolation, numerical verification and complete reporting. Accuracy gains are hypotheses.

Cache verification compares complete logits at absolute positions and generation at several context lengths. Record CPU latency and live key/value bytes. Retrieval and security evaluation use deterministic local synthetic fixtures and report scope explicitly.
## Pretrained adaptation protocol
Freeze Pythia-14M revision cf967c0a9a04383db6f7b1108d86b2962634b4ac. Compare unmodified Pythia, PEFT query-key-value ranks 2 and 8, 120 steps at batch 8 and AdamW 0.002. Use the same splits, unrestricted greedy one-token labels, FP32, seed 1729 and two CPU threads. Compare within each tokenizer only. Each rank runs in its own process.

## Retrieval and policy protocol

Instrument Manual v1 has ten synthetic records, two development queries and ten held-out queries (eight answerable). Freeze BM25 parameters at 1.2 and 0.75, and compare exact cosine retrieval with mean-pooled frozen Pythia representations. Evaluate Recall, Precision, MRR and nDCG at cutoffs 1, 3 and 5, using MRR over the full returned ranking. Fix top three lexical documents for generation and compare no evidence and oracle evidence. Use at most twelve greedy tokens and parse the first nonempty line. Report all examples. For unsupported rate, count nonempty, non-abstaining outputs unless the answer is exact and its supplied citation is correct.

Mock Output Policy v1 checks fixed outputs at the deterministic schema and authorization boundary. Compare expected gate decisions and report latency over 1,000 repetitions after one warm-up. The gate returns values only and exposes no callable tools.
