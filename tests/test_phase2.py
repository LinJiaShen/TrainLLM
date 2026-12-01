import pytest
import torch

from trainllm.model import Config, Decoder
from trainllm.phase2.cache import PreallocatedCache, decode
from trainllm.phase2.instruction import format_prompt, parse
from trainllm.phase2.shifts import classification, counterfactuals, dataset


def test_split_and_counterfactual_invariants():
    groups = dataset(True)
    ids = [row.unit for rows in groups.values() for row in rows]
    assert len(ids) == len(set(ids))
    for name, rows in groups.items():
        assert sum(r.label == "y" for r in rows) * 2 == len(rows), name
        for r in rows:
            assert (r.label == "y") == (r.reading >= r.limit)
    for r in groups["in_distribution"]:
        changed = counterfactuals(r)
        assert changed["layout"].prompt != r.prompt
        assert changed["numeric"].label != r.label
        assert all(changed[k].label == r.label for k in ("layout", "id", "note"))
    assert {r.layout for r in groups["unseen_layout"]} == {2}
    assert {r.reading - r.limit for r in groups["boundary"]} == {0, -1}


def test_unrestricted_classification():
    result = classification(["bad", "n", "n", "y"], ["y", "n", "y", "y"], [1, 2, 3, 4])
    assert result["accuracy"] == .5
    assert result["valid"] == .75
    assert result["nll"] == 2.5
    assert result["confusion"]["y"] == {"n": 1, "y": 1, "invalid": 1}
    assert result["precision"]["n"] == .5
    assert result["recall"]["y"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("context", (8, 16))
def test_preallocated_logits_reset_rollover_and_sampling(context):
    torch.set_num_threads(2)
    torch.manual_seed(5)
    model = Decoder(Config(13, context=context, width=16)).eval()
    ids = torch.randint(13, (2, context))
    cache = PreallocatedCache(model, 2)
    with torch.inference_mode():
        expected = model(ids)
    logits = torch.cat((cache.forward(ids[:, :3]), cache.forward(ids[:, 3:4]),
                        cache.forward(ids[:, 4:])), dim=1)
    torch.testing.assert_close(logits, expected, atol=2e-6, rtol=2e-5)
    with pytest.raises(ValueError):
        cache.forward(ids[:, :1])
    cache.reset()
    assert cache.live_bytes == 0
    with pytest.raises(ValueError):
        cache.forward(ids[:1])
    torch.testing.assert_close(cache.forward(ids), expected, atol=2e-6, rtol=2e-5)
    for t in (0, .8):
        outputs = [decode(model, ids[:, :3], context + 2, mode, temperature=t)[0]
                   for mode in ("full", "concat", "preallocated")]
        assert all(torch.equal(outputs[0], output) for output in outputs[1:])


def test_instruction_formatting():
    class FakeTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            assert len(messages) == 1 and messages[0]["role"] == "user"
            return messages[0]["content"] + "<assistant>"
    assert format_prompt(FakeTokenizer(), "alert=", "raw") == "alert="
    assert 'JSON {"alert":"y"}' in format_prompt(FakeTokenizer(), "alert=", "json")
    assert parse('{"alert":"n"}', "json") == "n"
    assert parse('{"alert":"n","x":0}', "json") == ""
    with pytest.raises(ValueError):
        format_prompt(FakeTokenizer(), "x", "unsupported")

def test_lora_scaling_is_explicit():
    from trainllm.phase2.generalization import Setting, wrap
    model = Decoder(Config(13, width=16))
    wrap(model, Setting(rank=4, scale=0.5, target="output"))
    assert all(block.attention.output.scale == 0.5 for block in model.blocks)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2 * 4 * 32
