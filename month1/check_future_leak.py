"""Check whether a position can see characters to its right, and where the loss sits.

Loads a saved checkpoint and rebuilds the same train/validation split as train.py.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import train


def load_model(ckpt_path, causal):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = ckpt["vocab"]
    model = train.LanguageModel(len(vocab), causal=causal)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, vocab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--causal", choices=("yes", "no"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    causal = args.causal == "yes"
    model, vocab = load_model(args.ckpt, causal)
    encode = {char: index for index, char in enumerate(vocab)}

    text = args.data.read_text(encoding="utf-8")
    split = int(len(text) * 0.9)
    val = torch.tensor([encode[char] for char in text[split:]])

    generator = torch.Generator().manual_seed(2026)
    inputs, targets = train.get_batch(val, generator)
    # get_batch uses the training BATCH constant.
    with torch.no_grad():
        logits = model(inputs)
        per_pos = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="none"
        ).view(inputs.shape)
        pred = logits.argmax(dim=-1)

    early = per_pos[:, :-1].mean().item()
    last = per_pos[:, -1].mean().item()
    # For positions before the last one, the next input character is the target.
    copy_next = (pred[:, :-1] == inputs[:, 1:]).float().mean().item()
    last_copy_unavailable = None

    # Change one character near the right side and see whether earlier logits move.
    probe = inputs[:1].clone()
    changed = probe.clone()
    pos = 40
    changed[0, pos] = (changed[0, pos] + 1) % len(vocab)
    with torch.no_grad():
        before = model(probe)
        after = model(changed)
    earlier_delta = (before[0, :pos] - after[0, :pos]).abs().max().item()
    later_delta = (before[0, pos:] - after[0, pos:]).abs().max().item()

    result = {
        "checkpoint": str(args.ckpt),
        "causal": causal,
        "eval_batch_shape": list(inputs.shape),
        "mean_loss_positions_0_to_62": early,
        "mean_loss_position_63": last,
        "argmax_equals_next_input_positions_0_to_62": copy_next,
        "future_change_position": pos,
        "max_logit_change_before_that_position": earlier_delta,
        "max_logit_change_at_or_after_that_position": later_delta,
        "earlier_positions_affected_by_future_change": earlier_delta > 1e-5,
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
