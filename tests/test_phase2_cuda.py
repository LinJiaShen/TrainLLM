"""Optional accelerator regression with no driver or weights needed in CPU CI."""

import pytest
import torch

from trainllm.model import Config, Decoder
from trainllm.phase2.cache import PreallocatedCache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an operational CUDA device")
def test_cuda_preallocated_logits():
    torch.manual_seed(5)
    model = Decoder(Config(13, context=16, width=16)).cuda().eval()
    ids = torch.randint(13, (2, 16), device="cuda")
    cache = PreallocatedCache(model, 2)
    with torch.inference_mode():
        expected = model(ids)
        actual = torch.cat((cache.forward(ids[:, :4]), cache.forward(ids[:, 4:])), dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
