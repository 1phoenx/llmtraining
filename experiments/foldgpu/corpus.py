"""Build the two corpora: protein sequences for MLM, domains for structure fine-tuning.

Everything printed here is evidence: the reject histogram says exactly which
domains were thrown out and why, so "the data is clean" is a measured claim, not
an assumption.

Split policy: superfamily disjoint (SCOPe a.b.c), 85/5/10. Asserted, not hoped.
"""

import argparse
import gzip
import json
import random
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

from sstruct import ca_trace, parse_atoms, secondary_structure
from torsion import BOND, extract

MIN_LEN, MAX_LEN = 30, 256
CA_TOLERANCE = 0.4                # |CA_i - CA_i+1| must be 3.81 +- this
DOMAIN_RE = re.compile(r"/(d[0-9A-Za-z]{4}[a-zA-Z0-9_]{0,3})\.ent$")


def read_cla(path):
    """domid -> strand/class/fold/superfamily/family. Header lines start with '#'."""
    out = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            domid, pdb, chain, hierarchy = parts[0], parts[1], parts[2], parts[3]
            bits = hierarchy.split(".")
            if len(bits) < 4:
                continue
            out[domid] = {
                "pdb": pdb,
                "chain": chain.rstrip(":"),
                "class": bits[0],
                "fold": ".".join(bits[:2]),
                "superfamily": ".".join(bits[:3]),
                "family": hierarchy,
            }
    return out


def resolution_from_pdb(path):
    """REMARK 2 RESOLUTION line, or None when the file does not carry it."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("REMARK   2 RESOLUTION."):
                try:
                    return float(line.split()[3])
                except (IndexError, ValueError):
                    return None
    return None


def build_record(path, chain=None):
    """Return (seq, ca[n,3], ss[n]) or raise ValueError with the reject reason."""
    try:
        residues = parse_atoms(path, chain=chain)
    except ValueError as exc:
        raise ValueError(f"chain:{exc}") from exc
    if not residues:
        raise ValueError("no_residues")
    ids = sorted(residues)
    if ids[-1] - ids[0] + 1 != len(ids):
        raise ValueError("residue_gaps")
    if any(r not in "ACDEFGHIKLMNPQRSTVWY" for r in (residues[i]["name"] for i in ids)):
        raise ValueError("nonstandard_residue")
    _, seq, ss = secondary_structure(residues)
    ca = np.asarray(ca_trace(residues, ids), dtype=np.float32)
    if len(ca) != len(seq):
        raise ValueError("missing_CA")
    steps = np.linalg.norm(np.diff(ca, axis=0), axis=-1)
    if (np.abs(steps - BOND) > CA_TOLERANCE).any():
        raise ValueError("CA_chain_break")
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        raise ValueError("length")
    return seq, ca, np.asarray(ss, dtype=np.int64)


def collect_finetune(scop_dir, cla_path, rejects):
    """Walk the extracted ASTRAL tree and keep usable domains."""
    cla = read_cla(cla_path)
    records = {}
    for path in sorted(Path(scop_dir).rglob("*.ent")):
        match = DOMAIN_RE.search(path.as_posix())
        if not match:
            rejects["name_pattern"] += 1
            continue
        domid = match.group(1)
        meta = cla.get(domid)
        if meta is None:
            rejects["not_in_cla"] += 1
            continue
        try:
            seq, ca, ss = build_record(path, chain=meta["chain"] or None)
        except ValueError as exc:
            rejects[str(exc).split(":")[0]] += 1
            continue
        theta, tau, scale = extract(ca.astype(np.float64))
        if not (0.95 < scale < 1.05):
            rejects["bond_scale"] += 1
            continue
        records[domid] = {
            "seq": seq, "ca": ca, "ss": ss, "theta": theta.astype(np.float32),
            "tau": tau.astype(np.float32), "superfamily": meta["superfamily"],
            "fold": meta["fold"], "resolution": resolution_from_pdb(path),
        }
    return records


def split_by_superfamily(records, seed=20261128, fractions=(0.85, 0.05, 0.15)):
    fams = sorted({r["superfamily"] for r in records.values()})
    rng = random.Random(seed)
    rng.shuffle(fams)
    n = len(fams)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    assign = {}
    for i, fam in enumerate(fams):
        assign[fam] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    out = {"train": {}, "val": {}, "test": {}}
    for domid, rec in records.items():
        out[assign[rec["superfamily"]]][domid] = rec
    sets = {name: {r["superfamily"] for r in part.values()} for name, part in out.items()}
    assert not (sets["train"] & sets["val"]), "superfamily leaked train<->val"
    assert not (sets["train"] & sets["test"]), "superfamily leaked train<->test"
    assert not (sets["val"] & sets["test"]), "superfamily leaked val<->test"
    return out


def kmers(sequences, k=8):
    out = set()
    for seq in sequences:
        for i in range(len(seq) - k + 1):
            out.add(seq[i:i + k])
    return out


def iter_fasta_gz(path):
    name, chunks = None, []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name, chunks = line[1:].strip(), []
            else:
                chunks.append(line.strip())
    if name is not None:
        yield name, "".join(chunks)


def collect_pretrain(uniref_path, banned_kmers, want, rejects, seed=20261128):
    rng = random.Random(seed)
    kept = []
    for heading, seq in iter_fasta_gz(uniref_path):
        if not (MIN_LEN <= len(seq) <= 512):
            rejects["length"] += 1
            continue
        if any(r not in "ACDEFGHIKLMNPQRSTVWY" for r in seq):
            rejects["nonstandard_residue"] += 1
            continue
        low = seq.lower()
        if len(set(seq)) < 8 or seq.count(max(set(seq), key=seq.count)) / len(seq) > 0.35:
            rejects["low_complexity"] += 1
            continue
        if banned_kmers and any(seq[i:i + 8] in banned_kmers for i in range(0, len(seq) - 7, 4)):
            rejects["leak_8mer"] += 1
            continue
        kept.append(seq)
        if len(kept) >= want:
            break
    rng.shuffle(kept)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scop-extract", type=Path, help="directory the ASTRAL tarball was extracted into")
    parser.add_argument("--cla", type=Path, help="dir.cla.scope.2.08-stable.txt")
    parser.add_argument("--uniref", type=Path, help="uniref50.fasta.gz")
    parser.add_argument("--proteins", type=int, default=0, help="how many pretraining sequences to keep")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    test_sequences = []

    if args.scop_extract and args.cla:
        rejects = Counter()
        records = collect_finetune(args.scop_extract, args.cla, rejects)
        parts = split_by_superfamily(records)
        summary["finetune"] = {
            name: {"domains": len(p), "superfamilies": len({r["superfamily"] for r in p.values()})}
            for name, p in parts.items()
        }
        summary["finetune_rejects"] = dict(rejects.most_common())
        res = [r["resolution"] for r in records.values() if r["resolution"] is not None]
        summary["resolution_known_fraction"] = f"{len(res) / max(len(records), 1):.3f}"
        if res:
            summary["resolution_median"] = float(np.median(res))
        for name, part in parts.items():
            np.savez_compressed(
                args.out / f"finetune_{name}.npz",
                ids=np.array(sorted(part)),
                seq=np.array([part[k]["seq"] for k in sorted(part)]),
                ca=np.array([part[k]["ca"] for k in sorted(part)], dtype=object),
                ss=np.array([part[k]["ss"] for k in sorted(part)], dtype=object),
                theta=np.array([part[k]["theta"] for k in sorted(part)], dtype=object),
                tau=np.array([part[k]["tau"] for k in sorted(part)], dtype=object),
                superfamily=np.array([part[k]["superfamily"] for k in sorted(part)]),
                fold=np.array([part[k]["fold"] for k in sorted(part)]),
                allow_pickle=True,
            )
        test_sequences = [p["seq"] for p in parts["test"].values()] + \
                         [p["seq"] for p in parts["val"].values()]

    if args.uniref and args.proteins:
        rejects = Counter()
        banned = kmers(test_sequences) if test_sequences else set()
        kept = collect_pretrain(args.uniref, banned, args.proteins, rejects)
        (args.out / "pretrain_proteins.txt").write_text("\n".join(kept) + "\n")
        summary["pretrain"] = {"kept": len(kept), "rejects": dict(rejects.most_common()),
                               "banned_kmers": len(banned)}
        summary["pretrain_residues"] = int(sum(len(s) for s in kept))

    (args.out / "corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
