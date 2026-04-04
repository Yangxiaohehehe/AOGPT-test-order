import torch

from AOGPT import AOGPT, AOGPTConfig


def test_sample_random_orders_returns_tensor_with_expected_shape():
    model = AOGPT(
        AOGPTConfig(
            block_size=8,
            vocab_size=32,
            n_layer=1,
            n_head=1,
            n_embd=8,
            dropout=0.0,
            bias=True,
        )
    )
    inputs = torch.randint(0, 32, (2, 8))

    orders = model.sample_random_orders(inputs)

    assert orders.shape == inputs.shape
    assert orders.device == inputs.device
    expected = torch.arange(inputs.shape[1])
    for row in orders:
        assert torch.equal(torch.sort(row).values, expected)
