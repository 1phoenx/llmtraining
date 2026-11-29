"""Secondary structure from backbone atoms, plus ATOM parsing shared by the corpus.

SCOPe has no SS file per domain, so labels are computed here from phi/psi. The
rules are coarse (a DSSP-lite) and stated explicitly rather than hidden:

  H  phi in [-100, -30] and psi in [-75, -5]
  E  phi in [-150, -45] and (psi >= 90 or psi <= -170)
  C  otherwise

Absolute Q3 numbers are therefore not comparable with DSSP-based papers; the
classifier is only ever used to *compare arms on the same labels*, which is what
the pre-registration asks for. Sanity check: 1MBN is a largely helical globin and
must come out mostly H.
"""

import math
from collections import defaultdict

RES3_TO_1 = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV",
))
SS_NAMES = ("H", "E", "C")


def parse_atoms(path, chain=None):
    """Return {resid: {"name": one-letter, "N"/"CA"/"C"/"O": (x, y, z)}}.

    chain=None keeps the only chain present and raises when there are several,
    which is the filter the corpus relies on.
    """
    residues = defaultdict(dict)
    chains = set()
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line[:6] not in ("ATOM  ", "HETATM"):
                continue
            if line[:6] == "HETATM" and line[17:20].strip() not in RES3_TO_1:
                continue
            c = line[21]
            chains.add(c)
            if chain is not None and c != chain:
                continue
            atom = line[12:16].strip()
            if atom not in ("N", "CA", "C", "O"):
                continue
            if line[16] not in (" ", "A"):          # altloc: keep blank/A only
                continue
            if line[26] != " ":                     # insertion codes rejected
                continue
            try:
                xyz = tuple(float(line[s:s + 8]) for s in (30, 38, 46))
                resid = int(line[22:26])
            except ValueError:
                continue
            if not all(math.isfinite(v) for v in xyz):
                continue
            residues[resid][atom] = xyz
            residues[resid]["name"] = RES3_TO_1.get(line[17:20].strip(), "X")
    if chain is None and len(chains) > 1:
        raise ValueError(f"multiple chains in {path}: {sorted(chains)}")
    return dict(residues)


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def dihedral(p0, p1, p2, p3):
    """Torsion about the p1-p2 bond, in degrees.

    Project the two outer bonds onto the plane perpendicular to the central bond
    and take the signed angle between them. The earlier formulation built the
    reference vector from the plane normal, which silently flipped the sign and
    labelled every helical residue as coil; 1MBN is the regression test.
    """
    b0 = _sub(p0, p1)
    axis = _sub(p2, p1)
    length = math.sqrt(_dot(axis, axis))
    if length < 1e-8:
        return 0.0
    b1 = [c / length for c in axis]
    b2 = _sub(p3, p2)
    v = [b0[i] - _dot(b0, b1) * b1[i] for i in range(3)]
    w = [b2[i] - _dot(b2, b1) * b1[i] for i in range(3)]
    return math.degrees(math.atan2(_dot(_cross(b1, v), w), _dot(v, w)))


def classify(phi, psi):
    if phi is None or psi is None:
        return 2                                     # C
    if -100 <= phi <= -30 and -75 <= psi <= -5:
        return 0                                     # H
    if -150 <= phi <= -45 and (psi >= 90 or psi <= -170):
        return 1                                     # E
    return 2


def secondary_structure(residues):
    """residues: dict from parse_atoms -> (order, seq, ss list of 0/1/2)."""
    ids = sorted(residues)
    seq, ss = [], []
    for k, rid in enumerate(ids):
        atom = residues[rid]
        seq.append(atom.get("name", "X"))
        phi = psi = None
        if k > 0 and {"C", "N", "CA", "C"} <= residues[ids[k - 1]].keys() and {"C", "N", "CA"} <= atom.keys():
            phi = dihedral(residues[ids[k - 1]]["C"], atom["N"], atom["CA"], atom["C"])
        if k + 1 < len(ids) and {"N", "CA", "C"} <= atom.keys() and {"N"} <= residues[ids[k + 1]].keys():
            psi = dihedral(atom["N"], atom["CA"], atom["C"], residues[ids[k + 1]]["N"])
        ss.append(classify(phi, psi))
    return ids, "".join(seq), ss


def ca_trace(residues, ids):
    return [residues[rid]["CA"] for rid in ids if "CA" in residues[rid]]


if __name__ == "__main__":
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "1mbn/data/reference.pdb"
    residues = parse_atoms(path)
    ids, seq, ss = secondary_structure(residues)
    counts = [ss.count(k) for k in (0, 1, 2)]
    n = len(ss)
    print(f"residues {n}  sequence {seq[:20]}...")
    print(f"H {counts[0] / n:.1%}  E {counts[1] / n:.1%}  C {counts[2] / n:.1%}")
    print(f"CA atoms {len(ca_trace(residues, ids))}")
    assert n == 153, n
    assert counts[0] / n > 0.6, "1MBN is a globin and must come out mostly helical"
