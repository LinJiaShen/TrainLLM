"""Decoder-only language models with explicit causal attention."""

from dataclasses import dataclass
import math

import torch
from torch import nn

Cache = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Config:
    vocab: int
    context: int = 64
    width: int = 64
    heads: int = 4
    depth: int = 2

    def __post_init__(self) -> None:
        if min(self.vocab, self.context, self.width, self.heads, self.depth) < 1:
            raise ValueError("All dimensions must be positive")
        if self.width % self.heads:
            raise ValueError("Width must be divisible by heads")


def causal_weights(q: torch.Tensor, k: torch.Tensor, offset: int) -> torch.Tensor:
    """Return [batch, heads, query positions, key positions] probabilities."""
    queries = torch.arange(q.size(-2), device=q.device) + offset
    keys = torch.arange(k.size(-2), device=k.device)
    scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.size(-1))
    return scores.masked_fill(keys > queries[:, None], -torch.inf).softmax(-1).to(q.dtype)


class Attention(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)

    def forward(self, x: torch.Tensor, past: Cache | None) -> tuple[torch.Tensor, Cache]:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, width // self.heads
                                      ).permute(2, 0, 3, 1, 4).unbind()
        offset = 0
        if past is not None:
            offset = past[0].size(-2)
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        attended = (causal_weights(q, k, offset) @ v).transpose(1, 2).reshape(batch, length, width)
        return self.output(attended), (k, v)


class Block(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        width = config.width
        self.attention = Attention(config)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, past: Cache | None) -> tuple[torch.Tensor, Cache]:
        attended, state = self.attention(self.norm1(x), past)
        x = x + attended
        return x + self.mlp(self.norm2(x)), state


class Decoder(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.depth))
        self.norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, config.vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.forward_cached(ids)[0]

    def forward_cached(
        self, ids: torch.Tensor, past: tuple[Cache, ...] | None = None
    ) -> tuple[torch.Tensor, tuple[Cache, ...]]:
        offset = 0 if past is None else past[0][0].size(-2)
        if not 0 < ids.size(1) <= self.config.context - offset:
            raise ValueError("Input and cache must fit the configured context")
        positions = torch.arange(offset, offset + ids.size(1), device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        states = []
        for index, block in enumerate(self.blocks):
            x, state = block(x, None if past is None else past[index])
            states.append(state)
        return self.head(self.norm(x)), tuple(states)


class Bigram(nn.Module):
    def __init__(self, vocab: int) -> None:
        super().__init__()
        self.table = nn.Embedding(vocab, vocab)
        nn.init.zeros_(self.table.weight)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table(ids)
