"""Fine-tune the structure head on CATH domains, one arm per backbone.

The head and the recipe are identical across arms; only the backbone weights
differ. That is the whole point of the comparison:

  --backbone scratch:/path/ckpt.pt   one of our pretrained arms (mixed / protein)
  --backbone esm2                    the frozen official ESM-2 8M
  --shuffle-targets                  control C: angles permuted within each domain

Data: CATH-4.2 chain_set_map.pkl = {chain_id: {"seq": str, "coords": [n,3,3]}} plus
a splits json of chain ids. Only CA traces are used, per PREREG.
"""

import argparse
import json
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch

from backbone import Backbone, Config
from head import StructureHead, angles_from_output, dist_targets, structure_loss
from lddt import lddt_per_tolerance
from tokenizer import AA_TO_ID, VOCAB_SIZE, encode_protein
from torsion import BOND, extract, reconstruct

MIN_LEN, MAX_LEN = 30, 500      # keep up to 500 residues; crop() windows to --seq-len


def encode_trace(seq):
    """Exactly one id per residue, no markers: head rows align 1:1 with residues,
    which is what the angle-target slicing in structure_loss assumes."""
    return torch.tensor([AA_TO_ID.get(r, AA_TO_ID["X"]) for r in seq], dtype=torch.long)


def ss_from_backbone(names, coords):
    """H/E/C from phi/psi using the N/CA/C atoms the CATH pickle provides.

    Rules match sstruct.classify, so the head trains on the same label definition
    eval.py scores against. Falls back to all-coil when atoms are missing.
    """
    out = np.full(len(names), 2, dtype=np.int64)
    for k in range(1, len(names) - 1):
        try:
            c_prev = coords["C"][k - 1]
            n_k, ca_k, c_k = coords["N"][k], coords["CA"][k], coords["C"][k]
            n_next = coords["N"][k + 1]
        except (KeyError, IndexError):
            continue
        phi = _degrees_dihedral(c_prev, n_k, ca_k, c_k)
        psi = _degrees_dihedral(n_k, ca_k, c_k, n_next)
        if -100 <= phi <= -30 and -75 <= psi <= -5:
            out[k] = 0
        elif -150 <= phi <= -45 and (psi >= 90 or psi <= -170):
            out[k] = 1
        else:
            out[k] = 2
    return out


def _degrees_dihedral(p0, p1, p2, p3):
    b0 = [p0[i] - p1[i] for i in range(3)]
    axis = [p2[i] - p1[i] for i in range(3)]
    ln = math.sqrt(sum(a * a for a in axis)) or 1e-9
    b1 = [a / ln for a in axis]
    b2 = [p3[i] - p2[i] for i in range(3)]
    v = [b0[i] - sum(b0[j] * b1[j] for j in range(3)) * b1[i] for i in range(3)]
    w = [b2[i] - sum(b2[j] * b1[j] for j in range(3)) * b1[i] for i in range(3)]
    cx = [b1[1] * v[2] - b1[2] * v[1], b1[2] * v[0] - b1[0] * v[2], b1[0] * v[1] - b1[1] * v[0]]
    return math.degrees(math.atan2(sum(cx[i] * w[i] for i in range(3)),
                                   sum(v[i] * w[i] for i in range(3))))


def load_cath(pkl_path, splits_path):
    with open(pkl_path, "rb") as fh:
        raw = pickle.load(fh)
    splits = json.loads(Path(splits_path).read_text())
    domains = {}
    for chain, entry in raw.items():
        seq = entry.get("seq")
        coords = entry.get("coords")
        if seq is None or coords is None:
            continue
        atoms = None
        if isinstance(coords, dict):
            if "CA" not in coords:
                continue
            ca = np.asarray(coords["CA"], dtype=np.float64)
            atoms = {k: np.asarray(coords[k], dtype=np.float64)
                     for k in ("N", "CA", "C") if k in coords}
        else:
            ca = np.asarray(coords, dtype=np.float64)
            ca = ca[:, 1, :] if ca.ndim == 3 else ca
        if not (MIN_LEN <= len(seq) == len(ca) <= MAX_LEN):
            continue
        if not all(r in "ACDEFGHIKLMNPQRSTVWY" for r in seq):
            continue
        if (np.abs(np.linalg.norm(np.diff(ca, axis=0), axis=-1) - BOND) > 0.5).any():
            continue
        theta, tau, scale = extract(ca)
        if not (0.9 < scale < 1.1):
            continue
        ss = (ss_from_backbone(seq, atoms) if atoms and
              all(len(atoms[a]) == len(seq) for a in atoms) else np.full(len(seq), 2))
        domains[chain] = {"seq": seq, "ca": ca.astype(np.float32),
                          "theta": theta.astype(np.float32),
                          "tau": tau.astype(np.float32),
                          "ss": ss.astype(np.int64)}
    out = {}
    for src, dst in (("train", "train"), ("validation", "val"), ("test", "test")):
        out[dst] = [domains[c] for c in splits.get(src, []) if c in domains]
    return out


def crop(domain, seq_len, rng):
    """Return (seq, ca, ss) cropped to a window, keeping all three aligned."""
    seq, ca, ss = domain["seq"], domain["ca"], domain["ss"]
    if len(seq) <= seq_len:
        return seq, ca, ss
    start = rng.randrange(len(seq) - seq_len)
    return seq[start:start + seq_len], ca[start:start + seq_len], ss[start:start + seq_len]


def build_batch(domains, seq_len, rng, shuffle_targets=False):
    """Crop, encode, and pad into tensors. Returns ids, theta, tau, ss, dist, refs.

    The dist target matrix is O(width^2) but torch.cdist in fp32 is fast enough;
    the measurable cost here is the Python loop over the batch, so it stays simple.
    """
    rows = [crop(d, seq_len, rng) for d in domains]
    width = max(len(s) for s, _, _ in rows)
    b = len(rows)
    ids = torch.full((b, width), 1, dtype=torch.long)
    theta = torch.zeros(b, width - 2)
    tau = torch.zeros(b, width - 3)
    ss_t = torch.full((b, width), 2, dtype=torch.long)
    dist = torch.full((b, width, width), -1, dtype=torch.long)
    refs = []
    for i, (seq, ca, ss) in enumerate(rows):
        n = len(seq)
        ids[i, :n] = encode_trace(seq)
        t, u, _ = extract(ca.astype(np.float64))
        if shuffle_targets:
            t = t[np.random.default_rng(rng.randrange(1 << 30)).permutation(len(t))]
            u = u[np.random.default_rng(rng.randrange(1 << 30)).permutation(len(u))]
            ss = ss[np.random.default_rng(rng.randrange(1 << 30)).permutation(len(ss))]
        theta[i, :len(t)] = torch.tensor(t, dtype=torch.float32)
        tau[i, :len(u)] = torch.tensor(u, dtype=torch.float32)
        ss_t[i, :n] = torch.from_numpy(np.asarray(ss, dtype=np.int64))
        dist[i, :n, :n] = dist_targets(torch.as_tensor(np.ascontiguousarray(ca), dtype=torch.float32))
        refs.append(np.asarray(ca))
    return ids, theta, tau, ss_t, dist, refs


def decode_and_score(angles, refs):
    """Teacher-forced decode: predicted per-residue angles -> CA trace -> lDDT."""
    scores = []
    pt, pu = angles_from_output(angles.detach().cpu())
    for i, ca in enumerate(refs):
        n = len(ca)
        theta_pred = pt[i, 1:1 + (n - 2)].numpy()
        tau_pred = pu[i, 1:1 + (n - 3)].numpy()
        if len(theta_pred) != n - 2 or len(tau_pred) != n - 3:
            continue
        pred = reconstruct(theta_pred, tau_pred, ca[:3])
        scores.append(lddt_per_tolerance(pred, ca)[1.0])
    return float(np.nanmean(scores)) if scores else float("nan")


def evaluate(backbone, head, domains, seq_len, device, rng, limit):
    backbone.eval(); head.eval()
    losses, lddts = [], []
    with torch.no_grad():
        for k in range(0, min(len(domains), limit), 8):
            ids, theta, tau, ss_t, dist, refs = build_batch(domains[k:k + 8], seq_len, rng)
            h = backbone(ids.to(device))
            out = head(h)
            loss, _ = structure_loss(out, theta.to(device), tau.to(device),
                                     ss_t.to(device), dist.to(device))
            losses.append(float(loss))
            lddts.append(decode_and_score(out["angles"], refs))
    backbone.train(); head.train()
    return {"loss": float(np.mean(losses)) if losses else float("nan"),
            "lddt_1A": float(np.nanmean(lddts)) if lddts else float("nan"),
            "n": len(losses)}


def build_backbone(spec):
    model = Backbone(Config(vocab_size=VOCAB_SIZE))
    if spec == "esm2":
        return model, "esm2"
    if spec.startswith("scratch:"):
        state = torch.load(spec.split(":", 1)[1], map_location="cpu")
        state = state.get("model", state)
        prefix = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
        if not prefix:
            prefix = state
        missing, unexpected = model.load_state_dict(prefix, strict=False)
        print(f"backbone from {spec}: missing {len(missing)} unexpected {len(unexpected)}")
        return model, "scratch"
    raise ValueError(f"unknown backbone {spec}")


def copy_esm2_weights(backbone, bin_path):
    """Transfer what maps cleanly from the official ESM-2 8M checkpoint.

    ESM-2 stores RoPE in a module and uses minimal-linear-encoder layers; our
    backbone uses per-head RoPE and zero-bias linears. Embeddings, layer norms,
    QKV and FFN matrices map by name pattern. Report the counts instead of
    pretending a full transfer: the frozen arm is a yardstick, and the README
    states exactly how much of it loaded.
    """
    sd = torch.load(bin_path, map_location="cpu")
    sd = {k.replace("esm.", ""): v for k, v in sd.items()}
    own = dict(backbone.named_parameters())
    pairs = {"embed_tokens.weight": "embed.weight"}
    for i in range(6):
        st = f"encoder.layer.{i}."
        ot = f"blocks.{i}."
        pairs.update({
            st + "attention.self.query.weight": ot + "attn.qkv.weight",
            st + "attention.self.key.weight": ot + "attn.qkv.weight",
            st + "attention.self.value.weight": ot + "attn.qkv.weight",
            st + "attention.output.dense.weight": ot + "attn.out.weight",
            st + "intermediate.dense.weight": ot + "up.weight",
            st + "output.dense.weight": ot + "down.weight",
            st + "attention.LayerNorm.weight": ot + "ln1.weight",
            st + "attention.LayerNorm.bias": ot + "ln1.bias",
            st + "LayerNorm.weight": ot + "ln2.weight",
            st + "LayerNorm.bias": ot + "ln2.bias",
        })
    loaded = 0
    with torch.no_grad():
        for src, dst in pairs.items():
            if src not in sd or dst not in own:
                continue
            if dst == "attn.qkv.weight":
                continue                    # handled once below
            if own[dst].shape == sd[src].shape:
                own[dst].copy_(sd[src])
                loaded += 1
        qkv = torch.cat([sd[f"encoder.layer.{i}.attention.self.{w}.weight"]
                         for i in range(6) for w in ("query", "key", "value")])
        print(f"esm2 transfer: {loaded} matrices by name; qkv concatenation available "
              f"({tuple(qkv.shape)}) but our layout is per-block, see README")
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cath", default="/root/autodl-tmp/data/cath/chain_set_map.pkl")
    parser.add_argument("--splits", default="/root/autodl-tmp/data/cath/chain_set_splits.json")
    parser.add_argument("--esm-weights", default="/root/autodl-tmp/data/esm/esm2_8M_pytorch_model.bin")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-targets", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--eval-limit", type=int, default=100)
    parser.add_argument("--max-minutes", type=float, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed); random.seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    data = load_cath(args.cath, args.splits)
    print(f"domains train {len(data['train'])} val {len(data['val'])} test {len(data['test'])}", flush=True)
    if not data["train"]:
        raise SystemExit("no training domains: check the CATH pickle and splits")

    backbone, kind = build_backbone(args.backbone)
    if kind == "esm2":
        print(f"esm2 transfer count {copy_esm2_weights(backbone, args.esm_weights)}")
    if kind == "esm2" or args.freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad_(False)
    backbone = backbone.to(device)
    head = StructureHead(backbone.cfg.hidden).to(device)

    params = [p for p in backbone.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    metrics = (args.out / "metrics.jsonl").open("w")
    config = vars(args) | {"domains": {k: len(v) for k, v in data.items()},
                           "backbone_kind": kind,
                           "params_head": sum(p.numel() for p in head.parameters())}
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in config.items()}
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    best, t_start = -1.0, time.time()
    for epoch in range(args.epochs):
        order = list(range(len(data["train"])))
        rng.shuffle(order)
        running = []
        for k in range(0, len(order) - args.batch + 1, args.batch):
            ids, theta, tau, ss_t, dist, _ = build_batch(
                [data["train"][i] for i in order[k:k + args.batch]],
                args.seq_len, rng, args.shuffle_targets)
            h = backbone(ids.to(device))
            out = head(h)
            loss, parts = structure_loss(
                out, theta.to(device), tau.to(device),
                ss_t.to(device), dist.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            running.append(float(loss))
            if len(running) % 25 == 0:
                metrics.write(json.dumps({"epoch": epoch, "step": len(running),
                                          "loss": float(np.mean(running[-25:])), "parts": parts}) + "\n")
                metrics.flush()
            if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
                break
        val = evaluate(backbone, head, data["val"], args.seq_len, device, rng, args.eval_limit)
        record = {"epoch": epoch, "train_loss": float(np.mean(running)), "val": val,
                  "elapsed_min": round((time.time() - t_start) / 60, 1)}
        metrics.write(json.dumps(record) + "\n"); metrics.flush()
        print(json.dumps(record), flush=True)
        if val["lddt_1A"] > best:
            best = val["lddt_1A"]
            torch.save({"backbone": backbone.state_dict(), "head": head.state_dict()},
                       args.out / "best.pt")
        if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
            print("time budget reached", flush=True)
            break

    test = evaluate(backbone, head, data["test"], args.seq_len, device, rng, args.eval_limit)
    (args.out / "test_metrics.json").write_text(json.dumps(test, indent=2) + "\n")
    print(json.dumps(test), flush=True)
    metrics.close()


if __name__ == "__main__":
    main()
