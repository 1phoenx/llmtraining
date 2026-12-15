"""Save and load checkpoints (model weights, vocabulary, and model config)."""

import torch

from model import LanguageModel
from tokenizer import ByteTokenizer


def save_checkpoint(path, model, tokenizer, model_config=None):
    """Write weights, vocabulary, and construction config to ``path``."""
    torch.save({
        "model": model.state_dict(),
        "vocab": tokenizer.vocab,
        "model_config": model_config or {},
    }, path)


def load_checkpoint(path, causal=True):
    """Load a checkpoint and return ``(model, tokenizer)``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    tokenizer = ByteTokenizer(ckpt.get("vocab"))
    model_config = ckpt.get("model_config", {})
    model = LanguageModel(len(tokenizer), causal=causal, **model_config)
    model.load_state_dict(ckpt["model"])
    return model, tokenizer
