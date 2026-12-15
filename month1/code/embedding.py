"""Embedding layer: learned byte vectors plus learned position vectors."""

import torch
from torch import nn

from config import CONTEXT, DROPOUT, WIDTH


class InputEmbedding(nn.Module):
    """Look up a token vector and a position vector, add them, then apply dropout.

    ``tokens`` maps byte id -> vector (vocab_size x width).
    ``positions`` maps position 0..context-1 -> vector (context x width).
    """

    def __init__(self, vocab_size, width=WIDTH, context=CONTEXT, dropout=DROPOUT):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(context, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ids):
        """ids: [batch, length] -> [batch, length, width]."""
        length = ids.shape[1]
        positions = torch.arange(length, device=ids.device)
        return self.dropout(self.tokens(ids) + self.positions(positions))
