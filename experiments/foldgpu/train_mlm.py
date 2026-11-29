"""Unified-mask MLM pretraining over a mixed protein + text corpus.

One model, one vocabulary, one objective. The arm is chosen with --mix:

  mixed   protein and text records interleaved at a fixed 1:1 token ratio
  protein protein records only
  text    text records only

Every arm sees the same per-step token count, so "mixed vs protein" differs only
by what occupies the slots. --protein-tokens sets the run length.

Training is interruptible: checkpoint every --save-min minutes, resume
automatically, exit 143 on SIGTERM. Metrics append to metrics.jsonl so a killed
job still leaves evidence.
"""

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from backbone import Config, MaskedLM, count_parameters
from tokenizer import (EOS, MASK, PAD, PROT_START, TEXT_START, VOCAB_SIZE,
                       encode_protein, encode_text)

MASK_PROB, RANDOM_FRAC = 0.15, 0.10


def load_proteins(path):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        alphabet = ["<cls>", "<pad>", "<eos>", "<unk>"] + list("LAGVSERTIDPKQNFYMHWCXBUZO.-") + ["<null_1>", "<mask>"]
        table = pq.read_table(path)
        out = []
        for ids in table.column("input_ids").to_pylist():
            seq = "".join(alphabet[i] for i in ids if 4 <= i <= 23)
            if len(seq) >= 30:
                out.append(seq)
        return out
    seqs = [s.strip() for s in path.read_text().splitlines() if s.strip()]
    return [s for s in seqs if all(r in "ACDEFGHIKLMNPQRSTVWY" for r in s)]


class Corpus:
    def __init__(self, proteins, text, seq_len, seed, mix):
        self.seq_len = seq_len
        self.proteins = proteins
        self.text_bytes = Path(text).read_bytes()
        self.rng = random.Random(seed)
        self.pw, self.tw = {"protein": (1, 0), "text": (0, 1), "mixed": (1, 1)}[mix]

    def sample_protein(self):
        seq = self.proteins[self.rng.randrange(len(self.proteins))]
        start = 0 if len(seq) <= self.seq_len else self.rng.randrange(len(seq) - self.seq_len)
        return encode_protein(seq[start:start + self.seq_len])

    def sample_text(self):
        n = min(self.seq_len, len(self.text_bytes))
        start = self.rng.randrange(max(len(self.text_bytes) - n, 1))
        return encode_text(self.text_bytes[start:start + n])

    def sample(self, source=None):
        if source is None:
            r = self.rng.random() * (self.pw + self.tw)
            source = "protein" if r < self.pw else "text"
        return self.sample_protein() if source == "protein" else self.sample_text()

    def batch(self, batch_size, source=None):
        rows = [self.sample(source) for _ in range(batch_size)]
        width = max(len(r) for r in rows)
        ids = np.full((batch_size, width), PAD, dtype=np.int64)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = r
        return torch.from_numpy(ids)


def mask_batch(ids, generator, mask_prob=MASK_PROB, random_frac=RANDOM_FRAC):
    """BERT-style: 15% selected, of which random_frac become random ids and the
    rest <mask>. Targets are -100 everywhere else; markers and <eos> never masked."""
    mask = torch.rand(ids.shape, generator=generator) < mask_prob
    mask &= ids != PAD
    for tok in (PROT_START, TEXT_START, EOS):
        mask &= ids != tok
    targets = torch.where(mask, ids, torch.full_like(ids, -100))
    draw = torch.rand(ids.shape, generator=generator)
    masked = torch.where(mask, torch.full_like(ids, MASK), ids)
    replace = mask & (draw < random_frac)
    masked = torch.where(replace,
                         torch.randint(4, VOCAB_SIZE, ids.shape, generator=generator),
                         masked)
    return masked, targets


class Checkpointer:
    def __init__(self, model, optimizer, out_dir, every_min=10):
        self.model, self.optimizer = model, optimizer
        self.dir = Path(os.environ.get("GPUHUB_CHECKPOINT_DIR", out_dir / "ckpt"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every = every_min * 60
        self.last = time.time()
        self.stop = False
        signal.signal(signal.SIGTERM, self._on_term)

    def _on_term(self, *_):
        self.stop = True

    def resume(self):
        path = self.dir / "latest.pt"
        if not path.exists():
            return 0, 0
        state = torch.load(path, map_location="cpu")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        return state["step"], state["tokens"]

    def save(self, step, tokens, force=False):
        if not force and time.time() - self.last < self.every:
            return
        state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "torch_rng": torch.get_rng_state(), "step": step, "tokens": tokens}
        tmp = self.dir / "latest.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.dir / "latest.pt")
        self.last = time.time()


def lr_at(step, total, base_lr, warmup_frac=0.04):
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return base_lr * step / warm
    progress = (step - warm) / max(1, total - warm)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proteins", default="/root/autodl-tmp/data/bloyal")
    parser.add_argument("--text", default="/root/autodl-tmp/data/tinystories.txt")
    parser.add_argument("--mix", choices=["mixed", "protein", "text"], default="mixed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=float, default=2e9,
                        help="total tokens for this arm")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=200000)
    parser.add_argument("--save-min", type=int, default=8)
    parser.add_argument("--time-budget-min", type=float, default=0)
    parser.add_argument("--amp", choices=["bf16", "none"], default="bf16")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    prot_path = Path(args.proteins)
    if prot_path.is_dir():
        parquets = sorted(prot_path.glob("train-*.parquet"))
        proteins = []
        for p in parquets:
            proteins.extend(load_proteins(p))
    else:
        proteins = load_proteins(prot_path)
    print(f"proteins {len(proteins):,}", flush=True)

    corpus = Corpus(proteins, args.text, args.seq_len, args.seed, args.mix)
    per_step = args.batch * args.seq_len
    total_steps = min(args.max_steps, max(1, int(math.ceil(args.tokens / per_step))))

    cfg = Config(vocab_size=VOCAB_SIZE)
    model = MaskedLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay, betas=(0.9, 0.95))
    # bf16 autocast is what the throughput probe measured; without it the run is
    # ~2.5x slower at identical loss. Gradients accumulate in fp32 (master weights).
    amp_dtype = torch.bfloat16 if (device == "cuda" and args.amp == "bf16") else None
    ckpt = Checkpointer(model, optimizer, args.out, args.save_min)
    start_step, tokens_seen = ckpt.resume()
    if start_step:
        print(f"resumed at step {start_step}", flush=True)

    config = vars(args) | {"params": count_parameters(model), "per_step": per_step,
                           "planned_steps": total_steps, "device": device,
                           "protein_count": len(proteins), "vocab": VOCAB_SIZE}
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in config.items()}
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    metrics = (args.out / "metrics.jsonl").open("a")
    t_start = time.time()
    mask_gen = torch.Generator().manual_seed(args.seed + 1)
    step, loss = start_step, float("nan")

    for step in range(start_step, total_steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, total_steps, args.lr)
        ids = corpus.batch(args.batch)
        masked, targets = mask_batch(ids, mask_gen)
        masked = masked.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(masked)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.to(device).reshape(-1),
                ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tokens_seen += int((ids != PAD).sum())
        if step % 50 == 0 or step == total_steps - 1:
            record = {"step": step, "loss": float(loss), "lr": optimizer.param_groups[0]["lr"],
                      "tokens": tokens_seen, "elapsed_s": round(time.time() - t_start, 1),
                      "mix": args.mix}
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            print(json.dumps(record), flush=True)
        ckpt.save(step + 1, tokens_seen)
        if ckpt.stop:
            ckpt.save(step + 1, tokens_seen, force=True)
            print("SIGTERM: saved, exiting 143", flush=True)
            sys.exit(143)
        if args.time_budget_min and (time.time() - t_start) / 60 > args.time_budget_min:
            print(f"time budget reached at step {step}", flush=True)
            break

    ckpt.save(step + 1, tokens_seen, force=True)
    metrics.close()
    summary = {"steps": step + 1, "tokens": tokens_seen,
               "wall_s": round(time.time() - t_start, 1), "final_loss": float(loss)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
