# Mathematical background

For batch B, sequence T, width D and H heads, the combined input projection maps [B,T,D] to [B,T,3D]. After splitting and transposing, Q, K and V have shape [B,H,T,D/H]. Head logits are QKᵀ divided by sqrt(D/H). With a cached prefix of length L, query i can attend to key j exactly when j ≤ L+i. The invalid logits become negative infinity before softmax. Attention normalizes over keys and multiplies the resulting probabilities by V.

For each valid target y, negative log likelihood equals logsumexp(z) minus z[y]. The corpus cross-entropy is the sum divided by valid target count. Perplexity is exp(cross-entropy). Tokenization determines the units. Backpropagation gives softmax(z) minus a one-hot target at a single position. AdamW maintains first and second gradient moments with bias correction and applies decoupled weight decay. Clipping scales gradients when their joint norm exceeds one.

Greedy decoding selects the maximum logit. A positive temperature T divides logits by T before softmax. Top-k masks every logit after the highest k. Top-p keeps the shortest sorted prefix whose cumulative probability reaches p and samples after renormalization. With both filters, top-p is computed after top-k.

Cached FP32 storage is 2 × layers × batch × stored positions × width × 4 bytes. That expression describes live tensor bytes. Temporary attention matrices, concatenation, model weights and the allocator are separate process costs.

For a linear map W of shape [out,in], LoRA learns A of shape [rank,in] and B of shape [out,rank]. The update is (alpha/rank) BA. Initial B is zero, so the base function is preserved although the first gradient can reach B. The adapter trains rank × (in + out) scalars per map. Merging adds the product to frozen W and preserves its bias.

BM25 multiplies inverse document frequency log(1 + (N − df + 0.5)/(df + 0.5)) by normalized term frequency tf(k1 + 1)/(tf + k1(1 − b + b × length/mean_length)). Query terms are counted once. Zero-score documents are excluded and ties are broken by ascending document ID. Exact cosine similarities use L2-normalized vectors. Reciprocal rank is the inverse of the first relevant rank. Binary nDCG divides discounted hit mass by the best achievable hit placement.
