"""Render publication figures directly from committed experiment evidence."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--output", type=Path, default=Path("experiments/figures"))
    args = parser.parse_args()
    data = {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in args.results.glob("*.json")}
    research, rag, policy = (data[key] for key in ("research", "rag", "policy"))
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                        "axes.grid": True, "grid.alpha": 0.22, "font.size": 10})

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(args.output / f"{name}.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].axis("off")
    blocks = ["Token and learned position embeddings", "Pre-norm causal attention + residual",
              "Pre-norm GELU feed-forward + residual", "Final norm and vocabulary projection"]
    for i, label in enumerate(blocks):
        y = 0.9 - i * 0.24
        axes[0].text(0.5, y, label, ha="center", va="center",
                     bbox={"boxstyle": "round,pad=0.5", "fc": "#e5f0f8", "ec": "#4c718c"})
        if i:
            axes[0].annotate("", xy=(0.5, y + 0.06), xytext=(0.5, y + 0.17),
                             arrowprops={"arrowstyle": "->"})
    axes[0].set_title("Decoder block repeats before final norm")
    axes[1].imshow(np.tril(np.ones((8, 8))), cmap="Blues", vmin=0, vmax=1)
    axes[1].grid(False)
    axes[1].set(xlabel="Key position", ylabel="Query position",
                title="Causal mask (blue = visible)")
    save(fig, "architecture")

    models = research["models"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for name, model in models.items():
        history = model["history"]
        x = [row["tokens"] for row in history]
        line, = axes[0].plot(x, [r["validation"]["loss"] for r in history], label=name)
        axes[0].plot(x, [r["train_loss"] for r in history], linestyle="--", color=line.get_color())
        axes[1].plot(x, [r["validation"]["perplexity"] for r in history], label=name)
    axes[0].set(xlabel="Training target tokens", ylabel="Cross-entropy (nats)",
                title="Training (dashed) and validation loss")
    axes[1].set(xlabel="Training target tokens", ylabel="Perplexity",
                title="Validation perplexity", yscale="log")
    axes[1].legend()
    save(fig, "learning")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for name, model in models.items():
        axes[0].scatter(model["parameters"], model["history"][-1]["validation"]["loss"], label=name)
    axes[0].set(xscale="log", xlabel="Parameters", ylabel="Validation loss (nats)",
                title="Capacity comparison")
    axes[0].legend()
    axes[1].bar(list(models), [m["tokens_per_second"] for m in models.values()])
    axes[1].set(yscale="log", ylabel="Target tokens/s", title="Training step throughput")
    save(fig, "capacity")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    contexts = list(research["inference"])
    for mode in ("uncached", "cached"):
        for ax, key, label in zip(axes, ("ttft_ms", "inter_token_ms", "cache_bytes"),
                                 ("First token (ms)", "Inter-token latency (ms)", "Live cache (bytes)")):
            ax.plot(contexts, [research["inference"][c][mode]["median"][key] for c in contexts],
                    marker="o", label=mode)
            ax.set(xlabel="Prompt tokens", ylabel=label)
    axes[0].legend()
    save(fig, "cache")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ranks = ["0", "2", "8"]
    groups = {"Local decoder": [research["adaptation"]["models"][rank] for rank in ranks],
              "Pythia PEFT": [data[f"pythia-{rank}"] for rank in ranks]}
    for label, group in groups.items():
        axes[0].plot(ranks, [m["test"]["accuracy"] for m in group], "o-", label=label)
        axes[1].plot(ranks, [100 * m["trainable_ratio"] for m in group], "o-")
        measured = [(rank, m["process_peak_rss_bytes"] / 2**20) for rank, m in zip(ranks, group)
                    if "process_peak_rss_bytes" in m]
        axes[2].plot([int(p[0]) for p in measured], [p[1] for p in measured], "o-")
    for ax, ylabel in zip(axes, ("Test exact match", "Trainable parameters (%)", "Peak process RSS (MiB)")):
        ax.set(xlabel="LoRA rank (0 = base)", ylabel=ylabel)
    axes[2].set_xticks([0, 2, 8])
    axes[0].set_ylim(-0.04, 1.04)
    axes[0].legend()
    save(fig, "adaptation")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for mode, values in rag["retrieval"].items():
        axes[0].plot(["1", "3", "5"], [values["mean_metrics"][k]["recall"] for k in ("1", "3", "5")],
                     "o-", label=mode)
    axes[0].set(xlabel="Cutoff K", ylabel="Recall@K", ylim=(0, 1.08))
    axes[0].legend()
    for key, marker in [("mean_exact", "o"), ("mean_f1", "s"), ("mean_unsupported", "^")]:
        axes[1].plot(list(rag["generation"]), [m[key] for m in rag["generation"].values()],
                     marker=marker, label=key.removeprefix("mean_").replace("_", " "))
    axes[1].set(xlabel="Evidence supplied to Pythia", ylabel="Mean score", ylim=(-0.06, 1.08))
    axes[1].legend()
    save(fig, "retrieval")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].bar(["normal\nsuccess", "invalid\nacceptance", "unauthorized\nmock action"],
                [policy["normal_success"], policy["invalid_acceptance"], policy["unauthorized_mock_action"]])
    axes[0].set(ylabel="Proportion", ylim=(0, 1.08), title="Fixed policy fixtures")
    for mode, group in rag["generation"].items():
        axes[1].scatter([mode] * len(group["rows"]), [row["latency_ms"] for row in group["rows"]],
                        alpha=0.7)
    axes[1].set(ylabel="Answer latency (ms)", xlabel="Evidence supplied to Pythia",
                title="Tokenization through response parsing")
    save(fig, "policy-and-latency")


if __name__ == "__main__":
    main()
