"""Independent low-rank updates to frozen linear maps."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError("Rank must fit both layer dimensions")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Alpha must be finite and positive")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * F.linear(F.linear(x, self.a), self.b)

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        weight = self.base.weight
        result = nn.Linear(self.base.in_features, self.base.out_features,
                           bias=self.base.bias is not None, device=weight.device, dtype=weight.dtype)
        result.weight.copy_(weight + self.scale * (self.b @ self.a))
        if self.base.bias is not None:
            result.bias.copy_(self.base.bias)
        return result.requires_grad_(False)
