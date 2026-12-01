"""CPU PEFT adaptation of an immutable public Pythia checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from peft import LoraConfig, get_peft_model
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from trainllm.adaptation import examples
from trainllm.study import SEED, parameter_count
from trainllm.training import evaluate, fit, peak_rss_bytes

MODEL = "EleutherAI/pythia-14m"
REVISION = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"


def load_model(cache: Path) -> tuple:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=cache, token=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, cache_dir=cache, use_safetensors=True, token=False
    )
    return tokenizer, model


def collate(rows: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, targets = zip(*rows)
    return pad_sequence(inputs, batch_first=True, padding_value=-1), torch.stack(targets)


class LastToken(nn.Module):
    """Project only the answer position rather than every position in the prefix."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = ids >= 0
        lengths = mask.sum(-1) - 1
        hidden = self.model.gpt_neox(input_ids=ids.clamp_min(0), attention_mask=mask,
                                     use_cache=False).last_hidden_state
        return self.model.embed_out(hidden[torch.arange(ids.size(0)), lengths])[:, None, :]


@torch.inference_mode()
def score(model: nn.Module, rows: list, labels: set[int], tokenizer: object) -> dict:
    predictions = []
    for start in range(0, len(rows), 16):
        x, y = collate(rows[start:start + 16])
        prediction = model(x)[:, 0].argmax(-1).tolist()
        predictions.extend(zip(prediction, y.flatten().tolist()))
    correct = sum(a == b for a, b in predictions) / len(predictions)
    return {"accuracy": correct, "exact_match": correct,
            "valid_label_rate": sum(a in labels for a, _ in predictions) / len(predictions),
            "predictions": [[tokenizer.decode([a]), tokenizer.decode([b])] for a, b in predictions]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs/pretrained"))
    parser.add_argument("--output", type=Path, default=Path("runs/pretrained.json"))
    parser.add_argument("--rank", choices=(0, 2, 8), type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    tokenizer, backbone = load_model(args.work / "cache")
    labels = {label: tokenizer.encode(" " + label, add_special_tokens=False) for label in "yn"}
    if any(len(tokens) != 1 for tokens in labels.values()):
        raise ValueError("The answer encoding must be one token")
    source = examples()
    rows = {key: [(torch.tensor(tokenizer.encode(prompt, add_special_tokens=False)),
                   torch.tensor(labels[answer])) for prompt, answer in group]
            for key, group in source.items()}
    model = LastToken(backbone.requires_grad_(False))
    # Verify the optimized answer projection against the normal public forward.
    ids, _ = collate(rows["validation"][:3])
    mask = ids >= 0
    with torch.inference_mode():
        reference = backbone(ids.clamp_min(0), attention_mask=mask, use_cache=False).logits
        torch.testing.assert_close(model(ids)[:, 0],
                                   reference[torch.arange(len(ids)), mask.sum(-1) - 1],
                                   atol=1e-5, rtol=1e-5)
    metrics = {}
    if args.rank:
        model.model = get_peft_model(backbone, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, target_modules=["query_key_value"],
            bias="none", lora_dropout=0.0,
        ))
        start = perf_counter()
        metrics = fit(model, rows["train"], rows["validation"], collate, steps=120,
                      lr=0.002, seed=SEED, batch_size=8,
                      checkpoint=args.work / f"rank{args.rank}.pt")
        metrics["wall_seconds"] = perf_counter() - start
        folder = args.work / f"adapter{args.rank}"
        model.model.save_pretrained(folder)
        metrics["adapter_bytes"] = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
    result = {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "command": subprocess.list2cmdline(["python", "-m", "trainllm.pretrained", *sys.argv[1:]]),
        "torch": str(torch.__version__), "model": MODEL, "model_revision": REVISION,
        "tokenizer_revision": REVISION, "license": "Apache-2.0", "rank": args.rank,
        "precision": "float32", "device": "cpu", "threads": 2, "seed": SEED,
        "steps": 120 if args.rank else 0, "batch_size": 8, "lr": 0.002,
        "parameters": parameter_count(model), "trainable": parameter_count(model, True),
        "trainable_ratio": parameter_count(model, True) / parameter_count(model),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "dataset": "Instrument Alert v1",
        "splits": {key: {"examples": len(value), "sha256": hashlib.sha256(
                  json.dumps(value).encode()).hexdigest()} for key, value in source.items()},
        **metrics,
        **{key: {**evaluate(model, rows[key], collate),
                 **score(model, rows[key], {v[0] for v in labels.values()}, tokenizer)}
           for key in ("validation", "test")},
        "process_peak_rss_bytes": peak_rss_bytes(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
