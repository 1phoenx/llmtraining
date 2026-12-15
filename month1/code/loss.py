"""Loss: cross-entropy between predicted logits and the next character id."""

from torch.nn import functional as F

from config import BATCH, CONTEXT
from data import get_batch


def cross_entropy(logits, targets):
    """Average cross-entropy (nats) over every position in the batch.

    logits: [batch, length, vocab_size], targets: [batch, length].
    """
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def batch_loss(model, data, generator, batch_size=BATCH, context=CONTEXT):
    """Draw one batch, run the forward pass, and return its mean loss."""
    inputs, targets = get_batch(data, generator, batch_size, context)
    logits = model(inputs)
    return cross_entropy(logits, targets)
