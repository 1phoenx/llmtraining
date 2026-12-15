"""One pre-norm Transformer block: attention sub-layer plus MLP sub-layer."""

from torch import nn

from attention import CausalSelfAttention
from config import BIAS, DROPOUT, FFN_WIDTH, HEADS, WIDTH
from mlp import MLP


class TransformerBlock(nn.Module):
    """Pre-norm residual block with dropout on each residual branch.

    x = x + Dropout(Attention(LayerNorm(x)))
    x = x + Dropout(MLP(LayerNorm(x)))
    """

    def __init__(self, width=WIDTH, heads=HEADS, ffn=FFN_WIDTH,
                 dropout=DROPOUT, bias=BIAS):
        super().__init__()
        self.attention = CausalSelfAttention(width, heads, dropout, bias)
        self.mlp = MLP(width, ffn, bias, dropout)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout1(self.attention(self.norm1(x), mask))
        x = x + self.dropout2(self.mlp(self.norm2(x)))
        return x
