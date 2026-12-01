"""Controlled LoRA screen and held-out threshold generalization."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev

import torch

from trainllm import adaptation
from trainllm.data import Alphabet, batch, documents
from trainllm.lora import LoRA
from trainllm.model import Config, Decoder
from trainllm.phase2.common import WORK, fingerprint, save
from trainllm.phase2.shifts import classification, counterfactuals, dataset
from trainllm.training import fit

SEEDS = (1729, 1730, 1731)


@dataclass(frozen=True)
class Setting:
    rank: int
    lr: float = 0.003
    scale: float = 2
    steps: int = 160
    init: str = "kaiming"
    target: str = "qkv"
    diverse: bool = False


def wrap(model: Decoder, setting: Setting) -> None:
    model.requires_grad_(False)
    for block in model.blocks:
        base = getattr(block.attention, setting.target)
        adapter = LoRA(base, setting.rank, setting.scale * setting.rank)
        if setting.init == "normal":
            torch.nn.init.normal_(adapter.a, std=0.02)
        setattr(block.attention, setting.target, adapter)


@torch.inference_mode()
def score(model: Decoder, rows: list, alphabet: Alphabet) -> dict:
    model.eval()
    predictions, labels, nll = [], [], []
    for start in range(0, len(rows), 32):
        x, y = batch(rows[start:start + 32])
        positions = (y != -100).int().argmax(1)
        logits = model(x)[torch.arange(len(x)), positions].log_softmax(-1)
        targets = y[torch.arange(len(x)), positions]
        predictions.extend(alphabet.decode([i]) for i in logits.argmax(-1).tolist())
        labels.extend(alphabet.decode([i]) for i in targets.tolist())
        nll.extend((-logits[torch.arange(len(x)), targets]).tolist())
    return classification(predictions, labels, nll)


def update_size(model: Decoder) -> list[float]:
    return [(layer.scale * (layer.b @ layer.a)).norm().item() / layer.base.weight.norm().item()
            for layer in model.modules() if isinstance(layer, LoRA)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("runs/research/decoder.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    alphabet = Alphabet.fit(documents()["train"])
    base = torch.load(args.base, weights_only=True)["model"]
    original = adaptation.examples()

    def encode(rows):
        return adaptation.encode([(r.prompt, r.label) for r in rows], alphabet)

    def run(setting: Setting | None, seed: int, groups: dict, name: str, heldout: bool) -> dict:
        torch.manual_seed(seed)
        model = Decoder(Config(len(alphabet)))
        model.load_state_dict(base)
        training = {}
        if setting is not None:
            wrap(model, setting)
            training = fit(model, groups["train"], groups["validation"], batch, steps=setting.steps,
                           lr=setting.lr, seed=seed, batch_size=16, interval=40,
                           checkpoint=WORK / "lora" / f"{name}.pt")
        report = {"seed": seed, "setting": asdict(setting) if setting else None,
                  "training": training, "relative_update_norms": update_size(model),
                  "validation": score(model, groups["validation"], alphabet)}
        if heldout:
            report["test"] = {key: score(model, rows, alphabet) for key, rows in groups.items()
                              if key not in {"train", "validation"}}
        return report

    single, diverse = dataset(), dataset(True)
    groups = {key: encode(rows) for key, rows in single.items()}
    diverse_groups = {**groups, "train": encode(diverse["train"])}
    for key in counterfactuals(single["in_distribution"][0]):
        groups[f"pair_{key}"] = encode([counterfactuals(r)[key] for r in single["in_distribution"]])
        diverse_groups[f"pair_{key}"] = groups[f"pair_{key}"]
    settings = {
        "r2": Setting(2), "r4": Setting(4), "r8": Setting(8),
        "r4_lr_low": Setting(4, lr=0.001), "r4_lr_high": Setting(4, lr=0.006),
        "r4_lower_scale": Setting(4, scale=1), "r4_short": Setting(4, steps=80),
        "r4_normal": Setting(4, init="normal"), "r4_out": Setting(4, target="output"),
    }
    screen = {key: run(setting, SEEDS[0], groups, key, False) for key, setting in settings.items()}
    selected = min(settings, key=lambda key: screen[key]["validation"]["nll"])
    choice = settings[selected]
    final = {}
    for name, setting, rows in [
        ("frozen", None, groups), ("selected", choice, groups),
        ("diverse", Setting(**{**asdict(choice), "diverse": True}), diverse_groups),
    ]:
        final[name] = [run(setting, seed, rows, f"{name}-{seed}", True) for seed in SEEDS]
        for trial in final[name]:
            normal = trial["test"]["in_distribution"]
            trial["pair_metrics"] = {}
            for key in ("layout", "id", "note", "numeric"):
                other = trial["test"][f"pair_{key}"]
                pairs = list(zip(normal["predictions"], other["predictions"],
                                 normal["labels"], other["labels"]))
                trial["pair_metrics"][key] = {
                    "both_correct": mean(a == y and b == z for a, b, y, z in pairs),
                    "valid_agreement": mean(a in ("n", "y") and a == b for a, b, _, _ in pairs),
                    "valid_flip": mean(a in ("n", "y") and b in ("n", "y") and a != b
                                       for a, b, _, _ in pairs)}
    original_groups = {key: adaptation.encode(rows, alphabet) for key, rows in original.items()}
    replay = {str(rank): [run(Setting(rank), seed, original_groups, f"replay-{rank}-{seed}", True)
                          for seed in SEEDS] for rank in (2, 8)}
    aggregate = {name: {key: {"mean": mean(samples), "sample_sd": stdev(samples), "runs": len(samples)}
                        for key in runs[0]["test"]
                        for samples in [[r["test"][key]["accuracy"] for r in runs]]}
                 for name, runs in final.items()}
    save("generalization", {"dataset": "Instrument Threshold v2", "base_checkpoint": str(args.base),
                            "base_checkpoint_sha256": __import__("hashlib").sha256(args.base.read_bytes()).hexdigest(),
                            "splits": {key: {"size": len(rows), "sha256": fingerprint(rows),
                                             "min_id": min(r.unit for r in rows),
                                             "max_id": max(r.unit for r in rows)}
                                       for key, rows in single.items()},
                            "diverse_train_sha256": fingerprint(diverse["train"]),
                            "original_dataset": {key: {"n": len(rows), "sha256": fingerprint(rows),
                                "char_length_range": [min(len(p) for p, _ in rows), max(len(p) for p, _ in rows)],
                                "labels": {v: sum(a == v for _, a in rows) for v in ("n", "y")}}
                                for key, rows in original.items()},
                            "char_label_ids": alphabet.encode("ny"), "screen": screen,
                            "selected": selected, "final": final, "aggregate": aggregate,
                            "original_replay": replay})


if __name__ == "__main__":
    main()
