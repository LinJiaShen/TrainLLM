"""Exact MiniLM and fixed reciprocal rank fusion on the frozen RAG queries."""

from collections import defaultdict
from statistics import mean
from time import perf_counter

import torch

from trainllm.phase2.common import WORK, fingerprint, save
from trainllm.phase2.rag import corpus, split_queries
from trainllm.retrieval import BM25, ranking_metrics

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def fuse(*rankings: list[str]) -> list[str]:
    scores = defaultdict(float)
    for ranking in rankings:
        for position, key in enumerate(ranking, 1):
            scores[key] += 1 / (60 + position)
    return sorted(scores, key=lambda key: (-scores[key], key))


@torch.inference_mode()
def main():
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(2)
    settings = {"revision": REVISION, "cache_dir": WORK / "models", "token": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **settings)
    model = AutoModel.from_pretrained(MODEL, use_safetensors=True, **settings).eval()
    docs = corpus()

    def encode(texts):
        ids = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        hidden = model(**ids).last_hidden_state
        mask = ids.attention_mask[:, :, None]
        return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)
    index = encode(list(docs.values()))
    lexical = BM25(docs)
    encode(["warmup"])
    rows = []
    for query in split_queries()["test"]:
        start = perf_counter()
        scores = (index @ encode([query.text])[0]).tolist()
        dense = [key for key, _ in sorted(zip(docs, scores), key=lambda pair: (-pair[1], pair[0]))]
        dense_ms = (perf_counter() - start) * 1000
        hybrid = fuse(lexical.rank(query.text), dense)
        hybrid_ms = (perf_counter() - start) * 1000
        for method, ranking, ms in [("minilm", dense, dense_ms), ("hybrid", hybrid, hybrid_ms)]:
            rows.append({"query": query.key, "category": query.category, "method": method,
                         "ranking": ranking, "ms": ms,
                         "metrics": {str(k): ranking_metrics(ranking, set(query.evidence), k)
                                     for k in (1, 3, 5)} if query.evidence else {}})
    summary = {}
    for method in ("minilm", "hybrid"):
        summary[method] = {}
        for category in ("exact", "paraphrase", "ambiguous"):
            subset = [r for r in rows if (r["method"], r["category"]) == (method, category)]
            summary[method][category] = {"mean_ms": mean(r["ms"] for r in subset),
                "metrics": {k: {m: mean(r["metrics"][k][m] for r in subset)
                                for m in ("recall", "precision", "mrr", "ndcg")}
                            for k in ("1", "3", "5")}}
    save("dense", {"model": MODEL, "model_revision": REVISION, "tokenizer_revision": REVISION,
                   "license": "Apache-2.0", "data_sha256": fingerprint([docs, split_queries()]),
                   "dense_tensor_bytes": index.numel() * index.element_size(), "rrf_constant": 60,
                   "rows": rows, "summary": summary})


if __name__ == "__main__":
    main()
