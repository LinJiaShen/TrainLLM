"""Render Phase II figures from measured JSON artifacts."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("experiments/phase2/results"))
    parser.add_argument("--out", type=Path, default=Path("experiments/phase2/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    def read(key):
        return json.loads((args.data / f"{key}.json").read_text(encoding="utf8"))
    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(args.out / f"{filename}.png", dpi=145)
        plt.close(fig)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .22})

    archive, reproduction = read("archive"), read("phase1-reproduction")
    names = list(reproduction["models"])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(names, archive["verified"]["perplexities"], "o", label="Archived (rounded)")
    ax.plot(names, [reproduction["models"][name]["test"]["perplexity"] for name in names],
            "+", markersize=12, label="Phase II reproduction")
    ax.set(ylabel="Test character perplexity", yscale="log", title="Phase I baseline reproduction")
    ax.legend()
    save(fig, "baseline")

    g = read("generalization")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    short = ["In distribution", "Unseen ID", "High range", "Unseen layout", "Combined", "Boundary"]
    x = np.arange(6)
    for name, groups in g["aggregate"].items():
        values = list(groups.values())[:6]
        axes[0].errorbar(x, [v["mean"] for v in values], yerr=[v["sample_sd"] for v in values],
                         fmt="o-", capsize=3, label=name)
    axes[0].axhline(.5, color="gray", linestyle=":")
    axes[0].set(xticks=x, xticklabels=short, ylabel="Accuracy (mean ± sample SD)",
                title="Threshold shifts, three seeds per adapter")
    axes[0].tick_params(axis="x", labelrotation=30)
    axes[0].legend()
    screen = g["screen"]
    labels = ["Rank 2", "Rank 4", "Rank 8", "LR .001", "LR .006", "Scale 1",
              "80 steps", "Normal init", "Output map"]
    axes[1].bar(labels, [v["validation"]["nll"] for v in screen.values()])
    axes[1].tick_params(axis="x", labelrotation=42)
    axes[1].set(ylabel="Validation NLL (nats)", title="Single-seed adapter screening")
    save(fig, "generalization")

    pythia = read("pythia-diagnosis")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for rank, rows in g["original_replay"].items():
        axes[0].plot([str(r["seed"]) for r in rows], [r["test"]["test"]["accuracy"] for r in rows],
                     "o-", label=f"rank {rank}")
    axes[0].set(ylabel="Held-out accuracy", xlabel="Seed", ylim=(0, 1.07), title="Local replay")
    axes[0].legend()
    for rank, ax in zip(("2", "8"), axes[1:]):
        trials = pythia["reports"][rank]["paired"]["layouts"]
        x = np.arange(3)
        n = [r["predicted"]["n"] for r in trials.values()]
        y = [r["predicted"]["y"] for r in trials.values()]
        ax.bar(x, n, label="n")
        ax.bar(x, y, bottom=n, label="y")
        ax.set(xticks=x, xticklabels=["Train", "Validation", "Test"],
               ylabel="Predictions", title=f"Pythia rank {rank}, fixed examples")
    axes[2].legend()
    save(fig, "failure-analysis")

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for name, ax in zip(("frozen", "selected", "diverse"), axes):
        matrices = [trial["test"]["combined"]["confusion"] for trial in g["final"][name]]
        values = np.array([[mean(m[actual][pred] for m in matrices)
                            for pred in ("n", "y", "invalid")] for actual in ("n", "y")])
        ax.imshow(values, cmap="Blues", vmin=0, vmax=24)
        ax.grid(False)
        ax.set(xticks=range(3), xticklabels=["n", "y", "invalid"], yticks=range(2),
               yticklabels=["n", "y"], xlabel="Predicted", ylabel="Actual", title=name)
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                ax.text(x, y, f"{value:.1f}", ha="center", va="center",
                        color="white" if value > 13 else "black")
    fig.suptitle("Combined shift confusion matrices (mean counts per seed)")
    save(fig, "confusion")

    trials = [read(f"train-{d}-{p}") for d, p in (("cpu", "fp32"), ("cuda", "fp32"),
              ("cuda", "bf16"), ("cuda", "fp16"))]
    names = [f"{r['device'].upper()} {r['precision'].upper()}" for r in trials]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].bar(names, [r["tokens_per_second"] / 1000 for r in trials])
    axes[0].tick_params(axis="x", labelrotation=28)
    axes[0].set(ylabel="Thousands of target tokens/s", title="Matched training throughput")
    for r, name in zip(trials, names):
        axes[1].plot([v[0] for v in r["loss_and_gradient_norm"]], label=name, alpha=.78)
    axes[1].set(xlabel="Update", ylabel="Training loss (nats)", title="Convergence")
    axes[1].legend(fontsize=7)
    axes[2].bar(names[1:], [r["gpu_peak_allocated_bytes"] / 2**20 for r in trials[1:]])
    axes[2].tick_params(axis="x", labelrotation=28)
    axes[2].set(ylabel="MiB", title="Peak CUDA allocated memory")
    save(fig, "accelerator")

    ins = read("instruction")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, name in enumerate(("base", "adapted")):
        stats = list(ins[name]["canonical"].values())[:7]
        axes[0].bar(np.arange(7) + i * .33, [v["accuracy"] for v in stats], width=.33, label=name)
        axes[1].scatter(0 if not i else ins["trainable"], mean(v["accuracy"] for v in stats[1:]),
                        label=name, s=70)
    axes[0].set(xticks=np.arange(7)+.17, xticklabels=["Validation", *short],
                ylabel="One-token exact match", ylim=(0, 1), title="SmolLM2 threshold decisions")
    axes[0].tick_params(axis="x", labelrotation=30)
    axes[1].set(xlabel="Trainable parameters", ylabel="Mean held-out accuracy",
                ylim=(0, 1), title="Quality versus trainable parameter count")
    axes[0].legend()
    save(fig, "instruction")

    rag, dense = read("rag"), read("dense")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for method, r in (rag["retrieval_summary"] | dense["summary"]).items():
        axes[0].plot(list(r), [v["metrics"]["3"]["recall"] for v in r.values()], "o-", label=method)
    axes[0].set(ylabel="Recall@3", ylim=(0, 1.08), title="Retrieval by query type")
    axes[0].legend(fontsize=8)
    modes = ["none", "bm25", "oracle"]
    for i, (method, rows) in enumerate(rag["generation_summary"].items()):
        axes[1].bar(np.arange(3) + .2*i, [rows[m]["exact"] for m in modes], width=.2, label=method)
        axes[2].scatter([i]*3, [rows[m]["unsupported"] for m in modes], marker="x", color="tab:red")
        axes[2].scatter([i+.16]*3, [rows[m]["unanswerable_abstention"] for m in modes],
                        marker="o", color="tab:blue")
    axes[1].set(xticks=np.arange(3)+.2, xticklabels=modes, ylabel="Exact match", ylim=(0, 1.08),
                title="Matched evidence conditions")
    axes[1].legend(fontsize=8)
    axes[2].set(xticks=range(3), xticklabels=list(rag["generation_summary"]),
                ylim=(-.08, 1.08), title="Unsupported (×) and abstention (○)")
    save(fig, "retrieval-generation")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for col, device in enumerate(("cpu", "cuda")):
        rows = read(f"cache-{device}")["rows"]
        for mode in ("full", "concat", "preallocated"):
            for batch in (1, 4):
                selected = [r for r in rows if r["mode"] == mode and r["batch"] == batch]
                axes[0][col].plot([r["prompt"] for r in selected],
                                  [r["median"]["inter_token_ms"] for r in selected],
                                  marker="o", linestyle="-" if batch == 1 else ":", label=f"{mode}, B={batch}")
            selected = [r for r in rows if r["mode"] == mode and r["batch"] == 1]
            axes[1][col].plot([r["prompt"] for r in selected],
                              [r["median"]["storage_bytes"] / 1024 for r in selected],
                              marker="o", label=mode)
        axes[0][col].set(ylabel="Inter-token latency (ms)", title=f"{device.upper()} synchronized decode")
        axes[1][col].set(xlabel="Prompt tokens", ylabel="Stored tensor capacity (KiB)",
                         title=f"{device.upper()}, batch 1")
    axes[0][0].legend(fontsize=7)
    axes[1][0].legend(fontsize=7)
    save(fig, "cache")


if __name__ == "__main__":
    main()
