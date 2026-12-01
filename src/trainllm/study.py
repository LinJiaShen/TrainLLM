"""Command-line entry point for controlled local experiments."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from statistics import median
from time import perf_counter

import torch

from trainllm import adaptation
from trainllm.data import Alphabet, BOS, batch, checksum, documents, windows
from trainllm.inference import generate
from trainllm.model import Bigram, Config, Decoder
from trainllm.training import evaluate, fit

SEED = 1729


def parameter_count(model: torch.nn.Module, trainable: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if not trainable or p.requires_grad)


def benchmark(model: Decoder, alphabet: Alphabet) -> dict:
    result = {}
    for length in (8, 24, 48):
        prompt = torch.tensor([[BOS, *alphabet.encode("log 000: motor reading 28, limit 40. alert=n.\n" * 2)]])[:, :length]
        metrics = {}
        outputs = []
        for cached in (False, True):
            output, _ = generate(model, prompt, 12, context=64, cached=cached)
            outputs.append(output)
            observations = [generate(model, prompt, 12, context=64, cached=cached)[1]
                            for _ in range(11)]
            metrics["cached" if cached else "uncached"] = {
                "median": {key: median(trial[key] for trial in observations)
                           for key in observations[0]},
                "trials": observations,
            }
        if not torch.equal(*outputs):
            raise AssertionError("Cached and uncached greedy outputs differ")
        result[str(length)] = metrics
    return result


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    corpus = documents()
    alphabet = Alphabet.fit(corpus["train"])
    splits = {key: windows(value, alphabet, 64) for key, value in corpus.items()}
    configs = {"bigram": Config(len(alphabet)), "decoder": Config(len(alphabet)),
               "wider": Config(len(alphabet), width=96, depth=3)}
    names = ("decoder",) if args.mode in {"pilot", "smoke"} else tuple(configs)
    result = {"source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
              "command": subprocess.list2cmdline(["python", "-m", "trainllm.study", *sys.argv[1:]]),
              "python": platform.python_version(), "torch": str(torch.__version__),
              "hardware": {"os": platform.system(), "cpu": platform.processor(), "threads": 2,
                           "cuda_available": torch.cuda.is_available(), "precision": "float32"},
              "seed": SEED, "batch_size": 16, "learning_rate": 0.002, "steps": args.steps,
              "dataset": "Instrument Log v1", "alphabet": alphabet.characters,
              "splits": {key: {"documents": len(value), "sha256": checksum(value),
                               "windows": len(splits[key]),
                               "targets": sum(y.numel() for _, y in splits[key])}
                         for key, value in corpus.items()},
              "models": {}}
    for name in names:
        torch.manual_seed(SEED)
        config = configs[name]
        model = Bigram(config.vocab) if name == "bigram" else Decoder(config)
        start = perf_counter()
        fit_result = fit(model, splits["train"], splits["validation"], batch, steps=args.steps,
                         lr=0.002, seed=SEED, batch_size=16,
                         checkpoint=args.work / f"{name}.pt", resume=args.resume)
        fit_result["wall_seconds"] = perf_counter() - start
        result["models"][name] = {
            "config": {"vocab": config.vocab} if name == "bigram" else asdict(config),
            "parameters": parameter_count(model), **fit_result,
        }
        if args.mode == "research":
            result["models"][name]["test"] = evaluate(model, splits["test"], batch)
        if name == "decoder" and args.mode == "research":
            result["inference"] = benchmark(model, alphabet)
            prompt = torch.tensor([[BOS, *alphabet.encode("log 000:")]])
            result["samples"] = {}
            for strategy, settings in [("greedy", {}), ("temperature", {"temperature": 0.8}),
                                       ("top-k", {"temperature": 0.8, "top_k": 5}),
                                       ("top-p", {"temperature": 0.8, "top_p": 0.9})]:
                samples, timings = [], []
                for seed in range(8):
                    output, timing = generate(model, prompt, 40, context=64, seed=seed, **settings)
                    samples.append(alphabet.decode(output[0].tolist()))
                    timings.append(timing["tokens_per_second"])
                result["samples"][strategy] = {
                    "outputs": samples, "distinct": len(set(samples)),
                    "median_tokens_per_second": median(timings)}
    if args.mode == "research":
        result["adaptation"] = adaptation_study(args, alphabet, configs["decoder"])
    return result


def adaptation_study(args: argparse.Namespace, alphabet: Alphabet, config: Config) -> dict:
    splits = adaptation.examples()
    rows = {key: adaptation.encode(value, alphabet) for key, value in splits.items()}
    result = {"dataset": "Instrument Alert v1", "steps": 160, "lr": 0.003, "batch_size": 16,
              "splits": {key: {"examples": len(value), "sha256": hashlib.sha256(
                  json.dumps(value).encode()).hexdigest()} for key, value in splits.items()},
              "models": {}}
    base = torch.load(args.work / "decoder.pt", weights_only=True)["model"]
    for rank in (0, 2, 8):
        torch.manual_seed(SEED)
        model = Decoder(config)
        model.load_state_dict(base)
        model.requires_grad_(False)
        metrics = {}
        if rank:
            adaptation.adapt(model, rank)
            start = perf_counter()
            metrics = fit(model, rows["train"], rows["validation"], batch, steps=160,
                          lr=0.003, seed=SEED, batch_size=16, checkpoint=args.work / f"rank{rank}.pt")
            metrics["wall_seconds"] = perf_counter() - start
            adapter_file = args.work / f"adapter{rank}.pt"
            torch.save({name: p.detach() for name, p in model.named_parameters() if p.requires_grad},
                       adapter_file)
            metrics["adapter_bytes"] = adapter_file.stat().st_size
        reports = {key: {**evaluate(model, rows[key], batch),
                         **adaptation.decisions(model, rows[key], alphabet)}
                   for key in ("validation", "test")}
        result["models"][str(rank)] = {"parameters": parameter_count(model),
                                      "trainable": parameter_count(model, True),
                                      "trainable_ratio": parameter_count(model, True) / parameter_count(model),
                                      **metrics, **reports}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "smoke", "research"), default="smoke")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--work", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/metrics.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
