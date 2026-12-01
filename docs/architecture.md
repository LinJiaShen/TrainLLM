# Architecture and walkthrough

The core path is `data.documents → Alphabet.fit → windows → training.fit → model.Decoder`. Documents are normalized before encoding, and the sorted alphabet comes from training text. The 38 symbols include PAD, UNK, BOS and EOS. Windows contain at most 64 inputs and 64 shifted targets. Every eligible target occurs once in evaluation. Short rows are right-padded and padding targets use PyTorch's `-100` ignore index. Longer documents continue in another window with reset positions and no cross-window attention.

`Decoder` adds token and learned absolute position embeddings. Each pre-normalized block applies an explicit QKV projection, causal attention and a GELU MLP of width four times the model width. Both sublayers have residual connections. A final normalization and untied vocabulary projection return [batch, sequence, vocabulary] logits.

`training.fit` samples training windows with replacement using a private seeded generator. It records token-weighted training and validation losses, clips gradients, and writes checkpoints atomically within the output directory. Checkpoints contain model, optimizer and random generator state. Use the original data and configuration when resuming. Choose separate work directories for concurrent runs.

`inference.generate` supports greedy decoding and seeded temperature, top-k and nucleus sampling. Each layer caches the projected K and V in [batch, head, time, head width] order. When the context fills, the generator rebuilds from the sliding window to preserve absolute position semantics.

`adaptation.adapt` freezes the trained decoder and wraps each QKV projection. `pretrained.LastToken` projects only the answer position through Pythia's vocabulary head. A forward comparison checks this optimization against standard Transformers logits. PEFT trains adapters on the existing query/key/value maps.

`retrieval.BM25` maps a query to ranked document IDs. `rag` compares this path with an exact cosine search over pooled Pythia hidden states. Its generation path formats record IDs with text, passes them to local Pythia and parses a value and citation. `security.validate` checks serialized output against a schema, an allowlist and a separate authorization grant.
