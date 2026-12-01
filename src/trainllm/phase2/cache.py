"""Preallocated inference cache with the Phase I decoder's absolute positions."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from trainllm.data import Alphabet, documents
from trainllm.inference import select
from trainllm.model import Config, Decoder, causal_weights
from trainllm.phase2.common import save
from trainllm.training import peak_rss_bytes


class PreallocatedCache:
    def __init__(self, model: Decoder, batch: int) -> None:
        config = model.config
        if batch < 1:
            raise ValueError("Batch must be positive")
        shape = (2, config.depth, batch, config.heads, config.context, config.width // config.heads)
        self.buffer = model.tokens.weight.new_empty(shape)
        self.length = 0
        self.model = model

    def reset(self) -> None:
        self.length = 0

    @property
    def reserved_bytes(self) -> int:
        return self.buffer.numel() * self.buffer.element_size()

    @property
    def live_bytes(self) -> int:
        return self.reserved_bytes * self.length // self.model.config.context

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or ids.size(0) != self.buffer.size(2) or not 0 < ids.size(1) <= (
            self.model.config.context - self.length
        ):
            raise ValueError("Input dimensions exceed the cache capacity")
        model = self.model
        start, end = self.length, self.length + ids.size(1)
        positions = torch.arange(start, end, device=ids.device)
        x = model.tokens(ids) + model.positions(positions)
        for index, block in enumerate(model.blocks):
            attention = block.attention
            b, t, d = x.shape
            q, k, v = attention.qkv(block.norm1(x)).reshape(
                b, t, 3, attention.heads, d // attention.heads
            ).permute(2, 0, 3, 1, 4).unbind()
            keys, values = self.buffer[:, index].unbind()
            keys[:, :, start:end].copy_(k)
            values[:, :, start:end].copy_(v)
            probs = causal_weights(q, keys[:, :, :end], start)
            attended = (probs @ values[:, :, :end]).transpose(1, 2).reshape(b, t, d)
            x = x + attention.output(attended)
            x = x + block.mlp(block.norm2(x))
        self.length = end
        return model.head(model.norm(x))


@torch.inference_mode()
def decode(model: Decoder, prompt: torch.Tensor, steps: int, mode: str,
           *, temperature: float = 0, seed: int = 1729) -> tuple[torch.Tensor, dict]:
    def sync() -> None:
        if prompt.is_cuda:
            torch.cuda.synchronize(prompt.device)

    sync()
    start = perf_counter()
    cache = PreallocatedCache(model, len(prompt)) if mode == "preallocated" else None
    sync()
    allocation = perf_counter() - start
    rng = torch.Generator(device=prompt.device).manual_seed(seed)
    context = model.config.context
    output, state, observed = prompt, None, []
    for index in range(steps):
        start = perf_counter()
        if cache is not None:
            if cache.length == context:
                cache.reset()
            ids = output[:, -1:] if cache.length else output[:, -context:]
            scores = cache.forward(ids)
        elif mode == "concat":
            if state is not None and state[0][0].size(-2) == context:
                state = None
            ids = output[:, -1:] if state is not None else output[:, -context:]
            scores, state = model.forward_cached(ids, state)
        elif mode == "full":
            scores = model(output[:, -context:])
        else:
            raise ValueError("Unknown cache mode")
        if not index:
            sync()
            prefill = perf_counter() - start
        token = select(scores[:, -1, :], temperature, None, 1, rng)
        output = torch.cat((output, token), dim=1)
        sync()
        observed.append(perf_counter() - start)
    live = (cache.live_bytes if cache is not None else
            sum(x.numel() * x.element_size() for pair in state for x in pair) if state else 0)
    return output, {"allocation_ms": allocation * 1000, "prefill_ms": prefill * 1000,
                    "ttft_ms": (allocation + observed[0]) * 1000,
                    "inter_token_ms": 1000 * sum(observed[1:]) / max(1, steps - 1),
                    "tokens_per_second": steps * len(prompt) / (allocation + sum(observed)),
                    "live_bytes": live, "storage_bytes": cache.reserved_bytes if cache else live,
                    "process_peak_rss_bytes": peak_rss_bytes()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--base", type=Path, default=Path("runs/research/decoder.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1729)
    device = torch.device(args.device)
    alphabet = Alphabet.fit(documents()["train"])
    model = Decoder(Config(len(alphabet)))
    model.load_state_dict(torch.load(args.base, weights_only=True)["model"])
    model.to(device).eval()
    rows = []
    for batch in (1, 4):
        for length in (8, 24, 48, 60):
            prompt = torch.randint(len(alphabet), (batch, length)).to(device)
            reference, _ = decode(model, prompt, 12, "full")
            for mode in ("full", "concat", "preallocated"):
                for _ in range(2):
                    decode(model, prompt, 12, mode)
                if prompt.is_cuda:
                    torch.cuda.reset_peak_memory_stats()
                results = []
                for _ in range(11):
                    output, timing = decode(model, prompt, 12, mode)
                    if not torch.equal(output, reference):
                        raise AssertionError("Greedy tokens diverged")
                    results.append(timing)
                rows.append({"batch": batch, "prompt": length, "mode": mode, "trials": results,
                             "median": {k: median(t[k] for t in results) for k in results[0]},
                             "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()
                             if prompt.is_cuda else None})
    save(f"cache-{args.device}", {"device": args.device, "steps": 12, "context": 64,
                                 "seed": 1729, "rows": rows})


if __name__ == "__main__":
    main()
