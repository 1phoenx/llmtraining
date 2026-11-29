"""Full evaluation of one fine-tuned arm on the CATH test split.

Goes beyond the quick lDDT in finetune.py:
  - lDDT at 1/2/4 A, TM-score, 8 A contact precision by separation
  - secondary-structure Q3 and per-class accuracy
  - theta / tau MAE in degrees
  - grouped bootstrap CI over test domains (not per-pair, which would fake precision)

Also computes a held-out protein MLM perplexity for the arm's own backbone, which
is the x axis of the perplexity-vs-accuracy check in PREREG Q4.
"""

import argparse
import json
import math
import pickle
import random
from pathlib import Path

import numpy as np
import torch

from backbone import Config, MaskedLM
from finetune import build_backbone, copy_esm2_weights, crop, load_cath, MIN_LEN, MAX_LEN
from head import StructureHead, angles_from_output, dist_targets, structure_loss
from lddt import contacts, kabsch, lddt_per_tolerance, tm_score
from tokenizer import AA_TO_ID, PAD, VOCAB_SIZE, encode_protein
from torsion import BOND, extract, reconstruct


def load_domain_ca(entry):
    coords = entry.get("coords")
    if isinstance(coords, dict):
        coords = coords["CA"]
    coords = np.asarray(coords, dtype=np.float64)
    return coords[:, 1, :] if coords.ndim == 3 else coords


@torch.no_grad()
def evaluate_domains(backbone, head, domains, seq_len, device, shuffle_seed=None):
    rows = []
    for domain in domains:
        seq, ca = domain["seq"][:seq_len], domain["ca"][:seq_len]
        n = len(seq)
        if n < 2 * MIN_LEN // 10:
            continue
        ids = torch.tensor([[AA_TO_ID.get(r, AA_TO_ID["X"]) for r in seq]])
        h = backbone(ids.to(device))
        out = head(h)
        pt, pu = angles_from_output(out["angles"])
        theta_pred = pt[0, 1:1 + (n - 2)].cpu().numpy()
        tau_pred = pu[0, 1:1 + (n - 3)].cpu().numpy()
        pred = reconstruct(theta_pred, tau_pred, ca[:3])
        ltol = lddt_per_tolerance(pred, ca)
        tm = tm_score(pred, ca)
        con = contacts(pred, ca)

        theta_true, tau_true, _ = extract(ca)
        theta_mae = float(np.degrees(np.abs(np.angle(np.exp(1j * (theta_pred - theta_true))))).mean())
        tau_mae = float(np.degrees(np.abs(np.angle(np.exp(1j * (tau_pred - tau_true))))).mean())

        ss_true = domain["ss"][:seq_len]          # phi/psi labels computed in load_cath
        ss_pred = out["ss"][0, :n].argmax(-1).cpu().numpy()
        q3 = float((ss_pred == ss_true).mean())

        rows.append({
            "n": n, "lddt_0.5": ltol[0.5], "lddt_1": ltol[1.0],
            "lddt_2": ltol[2.0], "lddt_4": ltol[4.0], "tm": tm,
            "contact_long_precision": con.get("long", {}).get("precision", float("nan")),
            "contact_long_P@L": con.get("long_P@L", float("nan")),
            "theta_mae": theta_mae, "tau_mae": tau_mae, "q3": q3,
        })
    return rows


def grouped_bootstrap(rows, key, groups=None, n_boot=5000, seed=0):
    """CI over domains (groups defaults to one group per domain)."""
    vals = np.array([r[key] for r in rows], dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if len(vals) < 2:
        return {"mean": float(vals.mean()) if len(vals) else float("nan"),
                "lo": float("nan"), "hi": float("nan"), "n": int(len(vals))}
    rng = np.random.default_rng(seed)
    boots = np.array([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n_boot)])
    return {"mean": float(vals.mean()), "median": float(np.median(vals)),
            "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "n": int(len(vals))}


@torch.no_grad()
def held_out_mlm_ppl(backbone, domains_mlm, device, seq_len=256):
    """Masked-LM perplexity of the same backbone, on held-out protein sequence.
    Only meaningful for scratch arms (their vocabulary covers residues)."""
    from tokenizer import MASK
    model = MaskedLM(Config(vocab_size=VOCAB_SIZE)).to(device)
    sd = backbone.state_dict()
    model.backbone.load_state_dict(sd, strict=False)
    model.eval()
    total_nll, total_tok = 0.0, 0
    g = torch.Generator().manual_seed(0)
    for domain in domains_mlm[:200]:
        seq = domain["seq"][:seq_len]
        if len(seq) < 32:
            continue
        ids = torch.tensor([[AA_TO_ID.get(r, AA_TO_ID["X"]) for r in seq]])
        mask = torch.rand(ids.shape, generator=g) < 0.15
        targets = torch.where(mask, ids, torch.full_like(ids, -100))
        masked = torch.where(mask, torch.full_like(ids, MASK), ids).to(device)
        logits = model(masked)
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.to(device).reshape(-1),
            ignore_index=-100, reduction="sum")
        total_nll += float(nll)
        total_tok += int((targets != -100).sum())
    return math.exp(total_nll / max(total_tok, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="a finetune output dir with best.pt")
    parser.add_argument("--cath", default="/root/autodl-tmp/data/cath/chain_set_map.pkl")
    parser.add_argument("--splits", default="/root/autodl-tmp/data/cath/chain_set_splits.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = json.loads((args.run / "config.json").read_text())
    data = load_cath(args.cath, args.splits)
    test = data["test"][:args.limit]

    backbone, kind = build_backbone(cfg["backbone"]) if cfg["backbone"] != "esm2" \
        else build_backbone("esm2")
    head = StructureHead(backbone.cfg.hidden)
    state = torch.load(args.run / "best.pt", map_location="cpu")
    backbone.load_state_dict(state["backbone"])
    head.load_state_dict(state["head"])
    backbone.to(device).eval(); head.to(device).eval()

    rows = evaluate_domains(backbone, head, test, args.seq_len, device)
    summary = {k: grouped_bootstrap(rows, k) for k in
               ("lddt_0.5", "lddt_1", "lddt_2", "lddt_4", "tm",
                "contact_long_precision", "contact_long_P@L", "theta_mae", "tau_mae", "q3")}
    summary["arm"] = str(args.run)
    summary["n_domains"] = len(rows)
    ppl = held_out_mlm_ppl(backbone, data["test"], device, args.seq_len) if kind == "scratch" else None
    summary["mlm_ppl"] = ppl
    (args.out / "eval.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / "per_domain.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
