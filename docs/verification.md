# Numerical verification

The CPU tests use a uniform analytical attention example with probabilities 1, 1/2 and 1/3 over the first three visible prefixes. Future-token edits preserve earlier logits. Cached prefix and multi-token suffix logits match a complete forward pass within absolute 2e-6 and relative 2e-5 tolerances. Cached and uncached generation agree for greedy and seeded sampling through the context rollover.

An analytical weighted loss fixture has three targets with probabilities 3/4, 3/4 and 1/4. The overfit test requires validation loss under 0.05 nats and bitwise matching parameters after a split resume. The analytical LoRA fixture expects an update of [8, −10] after assigning A and B. Merged and unmerged FP64 outputs agree within 1e-12 absolute and relative tolerance. Tests confirm exact first-pass equality, frozen base weights, trainable scalar count and state round-trip.

Tests cover deterministic document splits, normalization and shifted targets, invalid configurations, gradients, retrieval ranking and metric arithmetic, schema validity, duplicate-key rejection and the authorization gate. The smoke run writes checkpoints and result JSON. The artifact verifier checks the final step, token count, finite losses, perplexity arithmetic and throughput. The GitHub Actions workflow runs the same offline smoke and tests on a hosted CPU runner once enabled.
In the optional environment, a separate FP64 test assigns identical rank-2 matrices to the independent layer and PEFT and verifies unmerged and merged forward agreement within 1e-12.
