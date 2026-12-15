"""Causal multi-head self-attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from config import BIAS, DROPOUT, HEADS, WIDTH


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with an optional mask.

    ``in_proj_weight`` packs Q, K, V stacked along the output dimension:
    [W_q; W_k; W_v], each WIDTH x WIDTH.

    ``mask`` is a boolean [length, length] tensor where True means
    "blocked". For causal attention it is the strict upper triangle.
    """

    def __init__(self, width=WIDTH, heads=HEADS, dropout=DROPOUT, bias=BIAS):
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.dropout_p = dropout

        self.out_proj = nn.Linear(width, width, bias=bias)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * width, width))
        if bias:
            self.in_proj_bias = nn.Parameter(torch.empty(3 * width))
        else:
            self.register_parameter("in_proj_bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.in_proj_weight, std=0.02)
        if self.in_proj_bias is not None:
            nn.init.zeros_(self.in_proj_bias)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, mask=None):
        """x: [batch, length, width] -> [batch, length, width]."""
        batch, length, width = x.shape

        # Project to Q, K, V: [batch, length, 3 * width].
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.split(width, dim=-1)

        # Split width into heads: [batch, heads, length, head_dim].
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product scores: [batch, heads, length, length].
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=self.dropout_p, training=self.training)

        # Weighted sum of values: [batch, heads, length, head_dim].
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, length, width)
        return self.out_proj(out)
