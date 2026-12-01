import pytest
import torch
from torch import nn

from trainllm.lora import LoRA


def test_independent_lora_matches_peft():
    peft = pytest.importorskip("peft")
    torch.manual_seed(53)
    independent = LoRA(nn.Linear(4, 3, bias=True, dtype=torch.float64), 2, 4)
    original = nn.Sequential(nn.Linear(4, 3, bias=True, dtype=torch.float64))
    original[0].load_state_dict(independent.base.state_dict())
    reference = peft.get_peft_model(original, peft.LoraConfig(
        r=2, lora_alpha=4, lora_dropout=0.0, target_modules=["0"],
    ))
    with torch.no_grad():
        independent.b.normal_()
        reference.base_model.model[0].lora_A["default"].weight.copy_(independent.a)
        reference.base_model.model[0].lora_B["default"].weight.copy_(independent.b)
    x = torch.randn(5, 4, dtype=torch.float64)
    torch.testing.assert_close(independent(x), reference(x), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(independent.merged()(x), reference.merge_and_unload()(x),
                               atol=1e-12, rtol=1e-12)
