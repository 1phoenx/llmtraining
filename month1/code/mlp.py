"""Position-wise feed-forward network (MLP)."""

from torch import nn
from torch.nn import functional as F

from config import BIAS, DROPOUT, FFN_WIDTH, WIDTH


class MLP(nn.Module):
    """width -> hidden -> ReLU -> width, applied to each position independently."""

    def __init__(self, width=WIDTH, hidden=None, bias=BIAS, dropout=DROPOUT):
        super().__init__()
        hidden = FFN_WIDTH if hidden is None else hidden
        self.linear1 = nn.Linear(width, hidden, bias=bias)
        self.linear2 = nn.Linear(hidden, width, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.linear2(F.relu(self.linear1(x))))
