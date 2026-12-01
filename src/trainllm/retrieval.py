"""Transparent BM25 and deterministic ranking metrics for small collections."""

from collections import Counter
import math
import re


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, documents: dict[str, str], k1: float = 1.2, b: float = 0.75) -> None:
        if not documents or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 configuration")
        self.k1, self.b = k1, b
        self.counts = {key: Counter(tokens(text)) for key, text in documents.items()}
        self.lengths = {key: sum(counts.values()) for key, counts in self.counts.items()}
        self.average = sum(self.lengths.values()) / len(documents)
        if self.average == 0:
            raise ValueError("The corpus must contain at least one term")
        self.df = Counter(term for counts in self.counts.values() for term in counts)

    def rank(self, query: str) -> list[str]:
        scores = {}
        for key, counts in self.counts.items():
            norm = self.k1 * (1 - self.b + self.b * self.lengths[key] / self.average)
            score = 0.0
            for term in sorted(set(tokens(query))):
                df, tf = self.df[term], counts[term]
                if tf:
                    idf = math.log1p((len(self.counts) - df + 0.5) / (df + 0.5))
                    score += idf * tf * (self.k1 + 1) / (tf + norm)
            if score:
                scores[key] = score
        return sorted(scores, key=lambda key: (-scores[key], key))


def ranking_metrics(ranked: list[str], relevant: set[str], k: int) -> dict:
    if k < 1 or not relevant or len(set(ranked)) != len(ranked):
        raise ValueError("Expected positive cutoff, qrels and unique ranked IDs")
    hits = [key in relevant for key in ranked[:k]]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {"recall": sum(hits) / len(relevant), "precision": sum(hits) / k,
            "mrr": next((1 / (i + 1) for i, key in enumerate(ranked) if key in relevant), 0.0),
            "ndcg": sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal}


def token_f1(answer: str, expected: str) -> float:
    got, target = Counter(tokens(answer)), Counter(tokens(expected))
    denominator = sum(got.values()) + sum(target.values())
    return 2 * sum((got & target).values()) / denominator if denominator else 1.0

