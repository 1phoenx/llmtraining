"""Parameter update: AdamW optimizer with warmup + cosine learning-rate schedule."""

import math

import torch

from config import BETA1, BETA2, MIN_LR, WEIGHT_DECAY


def build_optimizer(model, lr, weight_decay=WEIGHT_DECAY, betas=(BETA1, BETA2)):
    """Create AdamW over all model parameters."""
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)


def lr_at(step, total_steps, lr, min_lr=MIN_LR, warmup=75):
    """Linear warmup for ``warmup`` steps, then cosine decay to ``min_lr``."""
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, progress)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer, lr):
    """Set the learning rate on every parameter group."""
    for group in optimizer.param_groups:
        group["lr"] = lr


def update_parameters(optimizer):
    """Apply one AdamW step using the gradients computed by ``backward``."""
    optimizer.step()
