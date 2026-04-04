import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from AOGPT import AOGPT, AOGPTConfig


def test_sample_random_orders_returns_tensor_with_expected_shape():
    model = AOGPT(
        AOGPTConfig(
            block_size=8,
            block_order_block_len=2,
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


def test_forward_supports_manual_orders_and_returns_token_losses():
    model = AOGPT(
        AOGPTConfig(
            block_size=8,
            block_order_block_len=2,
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

    logits, loss, token_losses = model(
        inputs,
        mode=None,
        orders=orders,
        return_token_loss=True,
    )

    assert logits.shape == (2, 9, 32)
    assert loss.ndim == 0
    assert token_losses.shape == inputs.shape
    assert torch.all(token_losses >= 0)


def test_forward_can_return_hidden_states_in_original_order():
    model = AOGPT(
        AOGPTConfig(
            block_size=8,
            block_order_block_len=2,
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

    logits, loss, token_losses, hidden_states = model(
        inputs,
        mode=None,
        orders=orders,
        return_token_loss=True,
        return_hidden=True,
    )

    assert logits.shape == (2, 9, 32)
    assert loss.ndim == 0
    assert token_losses.shape == inputs.shape
    assert hidden_states.shape == (2, 8, 8)
