"""Backpropagation step: compute gradients with autograd."""

import torch


def zero_grad(optimizer):
    """Clear gradients left over from the previous step."""
    optimizer.zero_grad(set_to_none=True)


def backward(loss):
    """Run reverse-mode autograd from the scalar ``loss``."""
    loss.backward()


def clip_gradients(model, max_norm):
    """Clip the global gradient norm; returns the pre-clip norm as a float."""
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item()
