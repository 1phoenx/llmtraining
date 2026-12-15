"""Check whether a position can see bytes to its right, and where the loss sits.

Loads a saved checkpoint and rebuilds the same train/validation split as data.py.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from checkpoint import load_checkpoint
from config import CONTEXT
from data import get_batch, split_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--causal", choices=("yes", "no"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    causal = args.causal == "yes"
    model, tokenizer = load_checkpoint(args.ckpt, causal=causal)
    model.eval()

    raw = args.data.read_bytes()
    _, val_bytes = split_bytes(raw)
    val = torch.tensor(tokenizer.encode(val_bytes), dtype=torch.long)

    generator = torch.Generator().manual_seed(2026)
    inputs, targets = get_batch(val, generator)
    with torch.no_grad():
        logits = model(inputs)
        per_pos = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="none"
        ).view(inputs.shape)
        pred = logits.argmax(dim=-1)

    early = per_pos[:, :-1].mean().item()
    last = per_pos[:, -1].mean().item()
    copy_next = (pred[:, :-1] == inputs[:, 1:]).float().mean().item()

    probe = inputs[:1].clone()
    changed = probe.clone()
    pos = 40
    changed[0, pos] = (changed[0, pos] + 1) % len(tokenizer)
    with torch.no_grad():
        before = model(probe)
        after = model(changed)
    earlier_delta = (before[0, :pos] - after[0, :pos]).abs().max().item()
    later_delta = (before[0, pos:] - after[0, pos:]).abs().max().item()

    result = {
        "checkpoint": str(args.ckpt),
        "causal": causal,
        "eval_batch_shape": list(inputs.shape),
        "mean_loss_positions_0_to_len_minus_2": early,
        "mean_loss_last_position": last,
        "argmax_equals_next_input_positions_before_last": copy_next,
        "future_change_position": pos,
        "max_logit_change_before_that_position": earlier_delta,
        "max_logit_change_at_or_after_that_position": later_delta,
        "earlier_positions_affected_by_future_change": earlier_delta > 1e-5,
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
