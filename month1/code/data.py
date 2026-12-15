"""Dataset loading, train/validation split, and batch sampling."""

import hashlib
from pathlib import Path

import torch

from config import BATCH, CONTEXT, TRAIN_RATIO
from tokenizer import ByteTokenizer


def read_bytes(path):
    """Read raw bytes and return ``(raw_bytes, sha256_of_raw_bytes)``."""
    raw = Path(path).read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def split_bytes(raw, ratio=TRAIN_RATIO):
    """Split bytes in file order: first ``ratio`` for training, rest for validation."""
    split = int(len(raw) * ratio)
    return raw[:split], raw[split:]


def build_datasets(path, context=CONTEXT):
    """Load bytes and encode both splits with the fixed 256-symbol byte vocabulary.

    Returns ``(tokenizer, train_ids, val_ids, data_sha256)``.
    """
    raw, data_sha256 = read_bytes(path)
    train_bytes, val_bytes = split_bytes(raw)

    tokenizer = ByteTokenizer()

    # Both splits need at least context + 1 bytes to form input/target windows.
    if len(train_bytes) <= context or len(val_bytes) <= context:
        raise ValueError("both splits must be longer than the context window")

    train_ids = torch.tensor(tokenizer.encode(train_bytes), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_bytes), dtype=torch.long)
    return tokenizer, train_ids, val_ids, data_sha256


def get_batch(data, generator, batch_size=BATCH, context=CONTEXT):
    """Sample ``batch_size`` windows of ``context`` bytes and next-byte targets.

    Input and target are both ``[batch_size, context]`` with targets shifted right by one.
    """
    starts = torch.randint(len(data) - context, (batch_size,), generator=generator)
    indices = starts[:, None] + torch.arange(context)
    return data[indices], data[indices + 1]


def iter_eval_batches(data, batch_size=BATCH, context=CONTEXT):
    """Deterministically walk the split in non-overlapping windows (covers the whole split)."""
    n_windows = (len(data) - 1) // context
    starts = torch.arange(0, n_windows * context, context)
    for i in range(0, len(starts), batch_size):
        s = starts[i:i + batch_size]
        indices = s[:, None] + torch.arange(context)
        yield data[indices], data[indices + 1]
