import math

import pytest
import torch
from torch import nn

from trainllm.adaptation import examples
from trainllm.data import Alphabet, BOS, EOS, batch, documents, windows
from trainllm.inference import generate
from trainllm.lora import LoRA
from trainllm.model import Bigram, Config, Decoder, causal_weights
from trainllm.training import evaluate, fit


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    torch.set_num_threads(2)


def test_dataset():
    splits = documents()
    assert len(set().union(*map(set, splits.values()))) == 600
    tokenizer = Alphabet.fit(splits["train"])
    assert tokenizer.decode(tokenizer.encode("motor 27\r\n")) == "motor 27\n"
    x, y = batch(windows(["motor"], tokenizer, 4))
    ids = tokenizer.encode("motor")
    assert x.tolist() == [[BOS, *ids[:3]], [*ids[3:], 0, 0]]
    assert y.tolist() == [[*ids[:4]], [ids[-1], EOS, -100, -100]]
    adaptation = examples()
    assert all(len({p for p, _ in rows}) == len(rows) for rows in adaptation.values())
    assert sum(len(rows) for rows in adaptation.values()) == 416


def test_stable_causal_attention():
    q = torch.full((1, 2, 3, 4), 1e4)
    weights = causal_weights(q, q, 0)
    expected = torch.tensor([[1, 0, 0], [0.5, 0.5, 0], [1/3, 1/3, 1/3]])
    assert weights.shape == (1, 2, 3, 3)
    torch.testing.assert_close(weights[0, 0], expected)
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 2, 3))


def test_decoder_causality_and_cache():
    torch.manual_seed(3)
    model = Decoder(Config(13, context=8, width=16, depth=2)).eval()
    x = torch.randint(13, (2, 8))
    altered = x.clone()
    altered[:, 4:] = (altered[:, 4:] + 1) % 13
    logits = model(x)
    assert logits.shape == (2, 8, 13)
    torch.testing.assert_close(logits[:, :4], model(altered)[:, :4])
    prefix, state = model.forward_cached(x[:, :3])
    suffix, state = model.forward_cached(x[:, 3:], state)
    torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), logits, atol=2e-6, rtol=2e-5)
    logits.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.blocks[0].attention.qkv.weight.grad.abs().sum() > 0
    for options in ({}, {"temperature": 0.8, "top_k": 4, "top_p": 0.8}):
        a, _ = generate(model, x[:, :3], 9, context=8, **options)
        b, _ = generate(model, x[:, :3], 9, context=8, cached=True, **options)
        assert torch.equal(a, b)


def test_token_weighted_evaluation():
    model = Bigram(2)
    with torch.no_grad():
        model.table.weight.copy_(torch.tensor([[math.log(3), 0], [0, math.log(3)]]))
    rows = [(torch.tensor([0, 0]), torch.tensor([0, 0])),
            (torch.tensor([1]), torch.tensor([0]))]
    expected = (-2 * math.log(0.75) - math.log(0.25)) / 3
    assert evaluate(model, rows, batch)["loss"] == pytest.approx(expected)


def test_overfit_and_exact_resume(tmp_path):
    torch.manual_seed(11)
    model = Decoder(Config(5, context=4, width=16, depth=1))
    resumed = Decoder(model.config)
    resumed.load_state_dict(model.state_dict())
    rows = [(torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 4]))]
    params = dict(lr=0.01, seed=17, batch_size=4, interval=10)
    full = fit(model, rows, rows, batch, steps=40, checkpoint=tmp_path / "full.pt", **params)
    fit(resumed, rows, rows, batch, steps=13, checkpoint=tmp_path / "resume.pt", **params)
    part = fit(resumed, rows, rows, batch, steps=40, checkpoint=tmp_path / "resume.pt",
               resume=True, **params)
    assert full["history"] == part["history"]
    assert part["history"][-1]["validation"]["loss"] < 0.05
    for a, b in zip(model.parameters(), resumed.parameters()):
        assert torch.equal(a, b)


def test_lora_reference_freeze_merge_and_save(tmp_path):
    torch.manual_seed(47)
    base = nn.Linear(3, 2, dtype=torch.float64)
    layer = LoRA(base, rank=1, alpha=2)
    x = torch.tensor([[1., 1., -1.]], dtype=torch.float64)
    torch.testing.assert_close(layer(x), base(x), atol=0, rtol=0)
    opt = torch.optim.AdamW([layer.a, layer.b])
    original = [p.detach().clone() for p in base.parameters()]
    for _ in range(2):
        opt.zero_grad()
        layer(x).square().sum().backward()
        opt.step()
    assert all(p.grad is None and torch.equal(p, before)
               for p, before in zip(base.parameters(), original))
    with torch.no_grad():
        layer.a.copy_(torch.tensor([[1., 2., 3.]], dtype=torch.float64))
        layer.b.copy_(torch.tensor([[4.], [-5.]], dtype=torch.float64))
    y = base(x)  # 1 + 2 - 3 = 0. Use a second analytical input with nonzero update.
    torch.testing.assert_close(layer(x), y)
    x = torch.tensor([[2., 1., -1.]], dtype=torch.float64)
    torch.testing.assert_close(layer(x) - base(x), torch.tensor([[8., -10.]], dtype=torch.float64))
    torch.testing.assert_close(layer.merged()(x), layer(x), atol=1e-12, rtol=1e-12)
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 5
    path = tmp_path / "lora.pt"
    torch.save(layer.state_dict(), path)
    other = LoRA(nn.Linear(3, 2, dtype=torch.float64), 1, 2)
    other.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(other(x), layer(x), atol=0, rtol=0)


@pytest.mark.parametrize("config", [dict(vocab=0), dict(vocab=8, width=17)])
def test_invalid_config(config):
    with pytest.raises(ValueError):
        Config(**config)
