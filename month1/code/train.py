"""Train a byte-level autoregressive Transformer (scaling configuration)."""

import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from backward import backward, clip_gradients, zero_grad
from checkpoint import save_checkpoint
from config import (
    BATCH,
    BATCH_SEED,
    BIAS,
    CONTEXT,
    DROPOUT,
    EVAL_BATCHES,
    EVAL_INTERVAL,
    EVAL_SEED,
    FFN_WIDTH,
    GRAD_CLIP,
    HEADS,
    LAYERS,
    LR,
    MIN_LR,
    SEED,
    STEPS,
    TIE_WEIGHTS,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    WIDTH,
)
from data import build_datasets
from generate import generate
from loss import batch_loss
from model import LanguageModel
from optimizer import build_optimizer, lr_at, set_lr, update_parameters
from validate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--no-causal", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0:
        parser.error("--steps and --lr must be positive")

    torch.set_num_threads(4)
    torch.manual_seed(SEED)

    tokenizer, train, val, data_sha256 = build_datasets(args.data, CONTEXT)
    vocab = tokenizer.vocab
    text = args.data.read_bytes().decode("utf-8", errors="replace")

    args.out.mkdir(parents=True, exist_ok=False)

    model_config = {
        "width": WIDTH,
        "layers": LAYERS,
        "heads": HEADS,
        "context": CONTEXT,
        "ffn": FFN_WIDTH,
        "dropout": DROPOUT,
        "bias": BIAS,
        "tie_weights": TIE_WEIGHTS,
    }
    model = LanguageModel(len(vocab), causal=not args.no_causal, **model_config)
    optimizer = build_optimizer(model, args.lr, WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(BATCH_SEED)

    config = {
        "learning_rate": args.lr, "min_lr": MIN_LR, "warmup_steps": WARMUP_STEPS,
        "steps": args.steps, "seed": SEED, "batch_seed": BATCH_SEED,
        "eval_seed": EVAL_SEED, "device": "cpu", "threads": torch.get_num_threads(),
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": str(torch.__version__), "matplotlib": matplotlib.__version__,
        "optimizer": "AdamW", "betas": [0.9, 0.95], "weight_decay": WEIGHT_DECAY,
        "grad_clip": GRAD_CLIP, "data_sha256": data_sha256,
        "train_tokens": len(train), "val_tokens": len(val),
        "processed_train_tokens": args.steps * BATCH * CONTEXT,
        "batch_size": BATCH, "context": CONTEXT, "width": WIDTH,
        "layers": LAYERS, "heads": HEADS, "ffn": FFN_WIDTH,
        "dropout": DROPOUT, "bias": BIAS, "tie_weights": TIE_WEIGHTS,
        "vocab_size": len(vocab), "tokenizer": "byte",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "causal": not args.no_causal,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    rows = [(0, *evaluate(model, train, val))]
    with (args.out / "loss.csv").open("w", newline="") as loss_file:
        writer = csv.writer(loss_file)
        writer.writerow(["step", "train_loss", "val_loss"])
        writer.writerow(rows[0])
        for step in range(1, args.steps + 1):
            set_lr(optimizer, lr_at(step - 1, args.steps, args.lr, MIN_LR, WARMUP_STEPS))
            zero_grad(optimizer)
            loss = batch_loss(model, train, generator)
            backward(loss)
            clip_gradients(model, GRAD_CLIP)
            update_parameters(optimizer)
            if step % EVAL_INTERVAL == 0 or step == args.steps:
                row = (step, *evaluate(model, train, val))
                rows.append(row)
                writer.writerow(row)
                loss_file.flush()
                print(f"step {step:4}  train {row[1]:.4f}  val {row[2]:.4f}", flush=True)

    steps, train_losses, val_losses = zip(*rows)
    plt.plot(steps, train_losses, label="Train")
    plt.plot(steps, val_losses, label="Validation")
    plt.xlabel("Optimizer steps")
    plt.ylabel("Cross-entropy (nats per byte)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out / "loss.png", dpi=150)

    prompt = text[:20]
    (args.out / "sample.txt").write_text(
        generate(model, prompt, tokenizer, context=CONTEXT) + "\n", encoding="utf-8"
    )
    save_checkpoint(args.out / "model.pt", model, tokenizer, model_config)


if __name__ == "__main__":
    main()
