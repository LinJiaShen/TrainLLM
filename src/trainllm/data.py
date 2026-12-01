"""A deterministic instrument-log corpus and document-local token windows."""

import hashlib
import random
import unicodedata
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

DEVICES = ("motor", "pump", "valve", "relay")
PAD, UNK, BOS, EOS = range(4)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


@dataclass(frozen=True)
class Alphabet:
    characters: str

    @classmethod
    def fit(cls, documents: list[str]) -> "Alphabet":
        return cls("".join(sorted(set(normalize("".join(documents))))))

    def __len__(self) -> int:
        return len(self.characters) + 4

    def encode(self, text: str) -> list[int]:
        lookup = {character: i + 4 for i, character in enumerate(self.characters)}
        return [lookup.get(character, UNK) for character in normalize(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.characters[i - 4] if i >= 4 else "�" if i == UNK else ""
                       for i in ids)


def documents() -> dict[str, list[str]]:
    rng = random.Random(1729)
    corpus = []
    for index in range(600):
        device = rng.choice(DEVICES)
        value = rng.randint(10, 89)
        limit = rng.randint(25, 75)
        status = "y" if value >= limit else "n"
        corpus.append(
            f"log {index:03d}: {device} reading {value}, limit {limit}. alert={status}.\n"
            f"inspection: {device} reading {value}; limit {limit}; alert={status}.\n"
        )
    rng.shuffle(corpus)
    return {"train": corpus[:480], "validation": corpus[480:540], "test": corpus[540:]}


def checksum(split: list[str]) -> str:
    return hashlib.sha256("".join(split).encode("utf-8")).hexdigest()


def windows(split: list[str], alphabet: Alphabet, context: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    result = []
    for doc in split:
        ids = torch.tensor([BOS, *alphabet.encode(doc), EOS])
        for start in range(0, len(ids) - 1, context):
            span = ids[start:start + context + 1]
            result.append((span[:-1], span[1:]))
    return result


def batch(rows: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, targets = zip(*rows)
    return pad_sequence(inputs, batch_first=True, padding_value=PAD), pad_sequence(
        targets, batch_first=True, padding_value=-100
    )
