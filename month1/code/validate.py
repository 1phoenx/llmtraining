"""Validation: measure train/validation loss.

Train loss uses a fixed set of random batches (cheap, same every time).
Validation loss walks the whole validation split with non-overlapping windows.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from checkpoint import load_checkpoint
from config import BATCH, CONTEXT, EVAL_BATCHES, EVAL_SEED
from data import build_datasets, get_batch, iter_eval_batches
from loss import cross_entropy


@torch.no_grad()
def evaluate(model, train, val, eval_seed=EVAL_SEED, batches=EVAL_BATCHES,
             batch_size=BATCH, context=CONTEXT):
    """Return average ``(train_loss, val_loss)``."""
    was_training = model.training
    model.eval()

    generator = torch.Generator().manual_seed(eval_seed)
    train_losses = []
    for _ in range(batches):
        inputs, targets = get_batch(train, generator, batch_size, context)
        train_losses.append(cross_entropy(model(inputs), targets).item())
    train_loss = sum(train_losses) / len(train_losses)

    total = 0.0
    count = 0
    for inputs, targets in iter_eval_batches(val, batch_size, context):
        total += cross_entropy(model(inputs), targets).item() * inputs.shape[0]
        count += inputs.shape[0]
    val_loss = total / max(1, count)

    model.train(was_training)
    return train_loss, val_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--causal", choices=("yes", "no"), default="yes")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    tokenizer, train, val, _ = build_datasets(args.data, CONTEXT)
    model, _ = load_checkpoint(args.ckpt, causal=args.causal == "yes")
    train_loss, val_loss = evaluate(model, train, val)

    result = {
        "checkpoint": str(args.ckpt),
        "causal": args.causal == "yes",
        "vocab_size": len(tokenizer),
        "train_loss": train_loss,
        "val_loss": val_loss,
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
