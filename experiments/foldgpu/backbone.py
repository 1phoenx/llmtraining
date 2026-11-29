"""A bidirectional (MLM) transformer backbone sized like ESM-2 8M.

Dimensions follow facebook/biohub esm2_t6_8M_UR50D/config.json as verified on
2026-11-28: hidden 320, 6 layers, 20 heads (head dim 16), FFN 1280, GELU,
pre-LN, RoPE position embeddings, no linear biases, layer_norm_eps 1e-5,
initializer_range 0.02.

The vocabulary is ours, not ESM-2's 33: this model is shared between text and
protein, so the embedding table covers a few hundred symbols instead of 33.
That is the one place where the parameter count drifts from the 8M reference;
everything else is identical, which is what makes the frozen-ESM-2 arm a fair
yardstick for the structure head.

Written against plain torch so the cluster job needs only torch.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Config:
    def __init__(self, vocab_size, hidden=320, layers=6, heads=20, ffn=1280,
                 max_positions=1026, layer_norm_eps=1e-5, init_range=0.02):
        if hidden % heads:
            raise ValueError(f"hidden {hidden} not divisible by heads {heads}")
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.layers = layers
        self.heads = heads
        self.head_dim = hidden // heads
        self.ffn = ffn
        self.max_positions = max_positions
        self.layer_norm_eps = layer_norm_eps
        self.init_range = init_range


def rope_cache(length, head_dim, device, dtype, base=10000.0):
    """cos/sin of shape [length, head_dim] for rotary position embeddings."""
    half = head_dim // 2
    inv = base ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
    angles = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(tensor, cos, sin):
    """tensor: [batch, heads, length, head_dim]; rotate adjacent pairs."""
    b, h, n, d = tensor.shape
    x = tensor.reshape(b, h, n, d // 2, 2)
    x0, x1 = x.unbind(-1)
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack((out0, out1), dim=-1).reshape(b, h, n, d)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.hidden, 3 * cfg.hidden, bias=False)
        self.out = nn.Linear(cfg.hidden, cfg.hidden, bias=False)

    def forward(self, x, cos, sin):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (b, n, self.heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # bidirectional: no causal mask, MLM sees both sides
        att = F.scaled_dot_product_attention(q, k, v)
        return self.out(att.transpose(1, 2).reshape(b, n, -1))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.hidden, eps=cfg.layer_norm_eps)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.hidden, eps=cfg.layer_norm_eps)
        self.up = nn.Linear(cfg.hidden, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.hidden, bias=False)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        h = self.ln2(x)
        return x + self.down(F.gelu(self.up(h)))


class Backbone(nn.Module):
    """Outputs contextualised hidden states; heads sit on top."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.ln_final = nn.LayerNorm(cfg.hidden, eps=cfg.layer_norm_eps)
        self.apply(self._init)

    def _init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=self.cfg.init_range)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=self.cfg.init_range)

    def forward(self, ids):
        if ids.shape[1] > self.cfg.max_positions:
            raise ValueError(f"length {ids.shape[1]} exceeds max_positions {self.cfg.max_positions}")
        cos, sin = rope_cache(ids.shape[1], self.cfg.head_dim, ids.device, self.embed.weight.dtype)
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.ln_final(x)


class MaskedLM(nn.Module):
    """Backbone plus a tied output projection over the same vocabulary."""

    def __init__(self, cfg):
        super().__init__()
        self.backbone = Backbone(cfg)
        self.head = nn.Linear(cfg.hidden, cfg.vocab_size, bias=True)
        self.head.weight = self.backbone.embed.weight
        nn.init.zeros_(self.head.bias)

    def forward(self, ids):
        return self.head(self.backbone(ids))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    cfg = Config(vocab_size=285)
    model = MaskedLM(cfg)
    n = count_parameters(model)
    ids = torch.randint(0, cfg.vocab_size, (2, 64))
    logits = model(ids)
    print(f"vocab {cfg.vocab_size} hidden {cfg.hidden} layers {cfg.layers} heads {cfg.heads}")
    print(f"parameters {n:,}")
    print(f"ids {tuple(ids.shape)} -> logits {tuple(logits.shape)}")
    assert logits.shape == (2, 64, cfg.vocab_size)
    tied = model.head.weight.data_ptr() == model.backbone.embed.weight.data_ptr()
    print(f"output projection tied to embedding: {tied}")
    assert tied
    with torch.no_grad():
        ids2 = ids.clone()
        ids2[:, 10] = (ids2[:, 10] + 1) % cfg.vocab_size
        a, b = model(ids), model(ids2)
    same_before = torch.allclose(a[:, :10], b[:, :10])
    print(f"changing residue 10 leaves residues 0-9 unchanged: {same_before}  (bidirectional => should be False)")
