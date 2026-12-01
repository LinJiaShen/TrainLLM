"""Delayed instrument decision with disjoint identifier ranges and layouts."""

import random

import torch
from torch import nn

from trainllm.data import Alphabet, BOS
from trainllm.lora import LoRA
from trainllm.model import Decoder


def examples() -> dict[str, list[tuple[str, str]]]:
    rng = random.Random(2048)
    result = {}
    for name, start, count, layout in [
        ("train", 0, 256, "unit {id:04d}: {event}; report alert="),
        ("validation", 256, 64, "report for unit {id:04d}: {event}. alert="),
        ("test", 320, 96, "{event} noted for unit {id:04d}. alert="),
    ]:
        rows = [
            (layout.format(id=index, event="alarm" if index % 2 else "normal"),
             "y" if index % 2 else "n")
            for index in range(start, start + count)
        ]
        # Randomize identifiers independently of the label to remove a parity shortcut.
        ids = list(range(start, start + count))
        rng.shuffle(ids)
        result[name] = [
            (prompt.replace(f"{start + position:04d}", f"{index:04d}"), label)
            for position, ((prompt, label), index) in enumerate(zip(rows, ids))
        ]
        rng.shuffle(result[name])
    return result


def encode(rows: list[tuple[str, str]], alphabet: Alphabet) -> list:
    encoded = []
    for prompt, answer in rows:
        ids = torch.tensor([BOS, *alphabet.encode(prompt)])
        target = torch.full_like(ids, -100)
        target[-1] = alphabet.encode(answer)[0]
        encoded.append((ids, target))
    return encoded


def adapt(model: Decoder, rank: int) -> Decoder:
    model.requires_grad_(False)
    for block in model.blocks:
        block.attention.qkv = LoRA(block.attention.qkv, rank, 2 * rank)
    return model


@torch.inference_mode()
def decisions(model: nn.Module, rows: list, alphabet: Alphabet) -> dict:
    model.eval()
    valid = set(alphabet.encode("yn"))
    predictions = [
        (model(x[None])[0, -1].argmax().item(), y[-1].item()) for x, y in rows
    ]
    accuracy = sum(p == y for p, y in predictions) / len(predictions)
    return {"accuracy": accuracy, "exact_match": accuracy,
            "valid_label_rate": sum(p in valid for p, _ in predictions) / len(predictions),
            "predictions": [[alphabet.decode([p]), alphabet.decode([y])] for p, y in predictions]}
