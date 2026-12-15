"""The byte-level autoregressive Transformer model."""

import torch
from torch import nn

from block import TransformerBlock
from config import (
    BIAS,
    CONTEXT,
    DROPOUT,
    FFN_WIDTH,
    HEADS,
    LAYERS,
    TIE_WEIGHTS,
    WIDTH,
)
from embedding import InputEmbedding


class LanguageModel(nn.Module):
    """Predict the next byte id from a sequence of byte ids.

    Flow:
      ids [batch, length]
        -> InputEmbedding                  [batch, length, width]
        -> LAYERS x TransformerBlock       [batch, length, width]
        -> LayerNorm                       [batch, length, width]
        -> Linear (output head)            [batch, length, vocab_size]  (logits)
    """

    def __init__(self, vocab_size, causal=True, width=WIDTH, layers=LAYERS,
                 heads=HEADS, context=CONTEXT, ffn=FFN_WIDTH,
                 dropout=DROPOUT, bias=BIAS, tie_weights=TIE_WEIGHTS):
        super().__init__()
        self.causal = causal
        self.embedding = InputEmbedding(vocab_size, width, context, dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(width, heads, ffn, dropout, bias) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=bias)
        self.apply(self._init_weights)
        if tie_weights:
            # 在统一初始化之后绑定，避免共享张量被二次初始化。
            self.head.weight = self.embedding.tokens.weight
        self.register_buffer(
            "causal_mask",
            torch.ones(context, context, dtype=torch.bool).triu(1),
            persistent=False,
        )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, ids):
        length = ids.shape[1]
        hidden = self.embedding(ids)
        for block in self.blocks:
            mask = self.causal_mask[:length, :length] if self.causal else None
            hidden = block(hidden, mask)
        return self.head(self.norm(hidden))
