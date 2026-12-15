"""Generate figures for the learning-rate experiment report."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUNS = [
    ("lr=8e-4 (baseline)", "baseline", "#1f77b4"),
    ("lr=1.6e-3", "lr-1.6e-3", "#d62728"),
    ("lr=4e-4", "lr-4e-4", "#ff7f0e"),
    ("lr=8e-5", "lr-8e-5", "#2ca02c"),
]


def load(directory):
    steps, train, val = [], [], []
    with (HERE / directory / "loss.csv").open() as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            train.append(float(row["train_loss"]))
            val.append(float(row["val_loss"]))
    return steps, train, val


def main():
    data = {name: load(d) for name, d, _ in RUNS}
    colors = {name: c for name, _, c in RUNS}

    # Fig 1: validation loss curves.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, _, _ in RUNS:
        steps, _, val = data[name]
        ax.plot(steps, val, label=name, color=colors[name], linewidth=1.6)
    ax.set_xlabel("Optimizer steps")
    ax.set_ylabel("Validation loss (nats/byte)")
    ax.set_title("Validation loss during training (fixed model, data, 2500 steps)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig_val_loss_curves.png", dpi=180)
    plt.close(fig)

    # Fig 2: train vs validation loss for each run.
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharex=True, sharey=True)
    for ax, (name, _, _) in zip(axes.flat, RUNS):
        steps, train, val = data[name]
        ax.plot(steps, train, label="train", color="#1f77b4", linewidth=1.1)
        ax.plot(steps, val, label="val", color="#d62728", linewidth=1.1)
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Optimizer steps")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cross-entropy (nats/byte)")
    fig.suptitle("Train / validation loss per peak learning rate", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "fig_train_val_grid.png", dpi=180)
    plt.close(fig)

    # Fig 3: final validation loss vs peak learning rate.
    pairs = []
    for name, directory, _ in RUNS:
        cfg = json.loads((HERE / directory / "config.json").read_text())
        val = data[name][2][-1]
        pairs.append((cfg["learning_rate"], val))
    pairs.sort()
    lrs, vals = zip(*pairs)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(lrs, vals, marker="o", color="#1f77b4")
    for lr, v in zip(lrs, vals):
        ax.annotate(f"{v:.4f}", (lr, v), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Peak learning rate (log scale)")
    ax.set_ylabel("Final validation loss at step 2500 (nats/byte)")
    ax.set_title("Final validation loss vs. peak learning rate")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(HERE / "fig_final_val_vs_lr.png", dpi=180)
    plt.close(fig)

    # Fig 4: learning-rate schedules and steps to reach val < 2.0 / 2.5.
    import math

    def lr_at(step, total_steps, lr, min_lr=8e-5, warmup=75):
        if step < warmup:
            return lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        progress = min(1.0, progress)
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax = axes[0]
    for name, directory, _ in RUNS:
        cfg = json.loads((HERE / directory / "config.json").read_text())
        xs = list(range(0, 2500, 25))
        ys = [lr_at(s, 2500, cfg["learning_rate"]) for s in xs]
        ax.plot(xs, ys, label=name, color=colors[name], linewidth=1.4)
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning rate")
    ax.set_title("LR schedule (warmup + cosine)")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7)

    ax = axes[1]
    thresholds = [2.5, 2.0]
    names = [name for name, _, _ in RUNS]
    for i, name in enumerate(names):
        steps, _, val = data[name]
        reached = []
        for thr in thresholds:
            s = next((s for s, v in zip(steps, val) if v < thr), 2501)
            reached.append(s)
        ax.barh([i - 0.18, i + 0.18], reached, height=0.34,
                color=["#8da0cb", "#fc8d62"], label=["val < 2.5", "val < 2.0"] if i == 0 else None)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("First step reaching threshold (2501 = not reached)")
    ax.set_title("Convergence speed")
    ax.grid(alpha=0.25, axis="x")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "fig_lr_schedule_and_speed.png", dpi=180)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
