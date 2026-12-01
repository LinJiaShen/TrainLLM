"""Check archived Phase I evidence against rounded delivery claims."""

import json
from pathlib import Path

from trainllm.phase2.common import save


def main() -> None:
    root = Path("experiments/results")
    def read(name: str) -> dict:
        return json.loads((root / f"{name}.json").read_text())
    research, rag, policy = map(read, ("research", "rag", "policy"))
    models = research["models"]
    local = research["adaptation"]["models"]
    pythia = {str(rank): read(f"pythia-{rank}") for rank in (0, 2, 8)}
    values = {
        "perplexities": [round(v["test"]["perplexity"], 3) for v in models.values()],
        "parameters": [v["parameters"] for v in models.values()],
        "targets": [v["history"][-1]["tokens"] for v in models.values()],
        "local_accuracy": [round(m["test"]["accuracy"] * 100, 2) for m in local.values()],
        "pythia_valid": [m["test"]["valid_label_rate"] for m in pythia.values()],
        "pythia_accuracy": [m["test"]["accuracy"] for m in pythia.values()],
        "pythia_rank2_losses": [round(pythia["2"][split]["loss"], 3)
                                for split in ("validation", "test")],
        "cache_48": [round(m["median"]["inter_token_ms"], 3)
                     for m in research["inference"]["48"].values()],
        "cache_8_slower": research["inference"]["8"]["cached"]["median"]["inter_token_ms"] >
                          research["inference"]["8"]["uncached"]["median"]["inter_token_ms"],
        "recall_at_1": [m["mean_metrics"]["1"]["recall"] for m in rag["retrieval"].values()],
        "oracle_exact_citation": [rag["generation"]["oracle"][k]
                                  for k in ("mean_exact", "answerable_citation_rate")],
        "policy_correct": [sum(r["matched"] and r["expected_accepted"] for r in policy["rows"]),
                           sum(r["matched"] and not r["expected_accepted"] for r in policy["rows"])],
    }
    expected = {
        "perplexities": [18.753, 1.327, 1.328], "parameters": [1444, 109056, 349152],
        "targets": [183328] * 3, "local_accuracy": [61.46, 95.83, 50],
        "pythia_valid": [0, 1, 1], "pythia_accuracy": [0, .5, .5],
        "pythia_rank2_losses": [.008, 2.304], "cache_48": [1.045, .723],
        "cache_8_slower": True, "recall_at_1": [1, .375],
        "oracle_exact_citation": [0, 0], "policy_correct": [2, 5],
    }
    if values != expected:
        raise ValueError({k: (values[k], v) for k, v in expected.items() if values[k] != v})
    save("archive", {"verified": values})


if __name__ == "__main__":
    main()
