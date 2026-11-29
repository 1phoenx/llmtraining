"""Structure metrics on CA traces: lDDT, contacts by separation, TM-score.

The lDDT definition and the 15 A pair cutoff are copied from
experiments/1mbn/evaluate.py (lines 13-18, 21-25, 131-139, 142-164) so that the
numbers here stay comparable with that frozen experiment. That directory is not
imported or modified; the arithmetic is reimplemented vectorized in numpy and
generalized to any chain length.

lDDT: for reference pairs closer than CUTOFF, a pair is retained when the
predicted distance is within each tolerance; the score is retained /
(4 * pairs). Distances are CA-only, so this measures backbone agreement, not
side chains.
"""

import numpy as np

CUTOFF = 15.0
TOLERANCES = (0.5, 1.0, 2.0, 4.0)
CONTACT_CUTOFF = 8.0
SEPARATION_BINS = {"short": (6, 11), "medium": (12, 23), "long": (24, 10 ** 6)}


def pair_distances(xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    d = xyz[:, None, :] - xyz[None, :, :]
    return np.sqrt(np.sum(d * d, axis=-1))


def reference_pairs(ref_xyz, cutoff=CUTOFF):
    """Upper-triangle pairs closer than cutoff, as (i, j, distance)."""
    dm = pair_distances(ref_xyz)
    n = len(ref_xyz)
    iu = np.triu_indices(n, k=1)
    mask = dm[iu] < cutoff
    return iu[0][mask], iu[1][mask], dm[iu][mask]


def lddt(pred_xyz, ref_xyz, cutoff=CUTOFF, tolerances=TOLERANCES):
    """Returns (lddt, per_tolerance_retained, n_pairs). All residues must match 1:1."""
    pred_xyz = np.asarray(pred_xyz, dtype=np.float64)
    ref_xyz = np.asarray(ref_xyz, dtype=np.float64)
    if pred_xyz.shape != ref_xyz.shape:
        raise ValueError(f"shape mismatch {pred_xyz.shape} vs {ref_xyz.shape}")
    i, j, ref_d = reference_pairs(ref_xyz, cutoff)
    if len(i) == 0:
        return float("nan"), (), 0
    err = np.abs(pair_distances(pred_xyz)[i, j] - ref_d)
    retained = tuple(int((err < t).sum()) for t in tolerances)
    return sum(retained) / (len(tolerances) * len(i)), retained, len(i)


def lddt_per_tolerance(pred_xyz, ref_xyz, cutoff=CUTOFF, tolerances=TOLERANCES):
    """lDDT at each tolerance separately, so the 1 A and 4 A columns can be reported apart."""
    _, retained, n = lddt(pred_xyz, ref_xyz, cutoff, tolerances)
    if n == 0:
        return {t: float("nan") for t in tolerances}
    return {t: r / n for t, r in zip(tolerances, retained)}


def contacts(pred_xyz, ref_xyz, cutoff=CONTACT_CUTOFF):
    """Per separation bin: precision, recall of predicted contacts, and P@L.

    A contact is a residue pair closer than cutoff. Precision counts on
    predicted contacts, which is the honest side for a structure model: it says
    how much of what the model claims to be in contact really is.
    """
    pred_xyz = np.asarray(pred_xyz, dtype=np.float64)
    ref_xyz = np.asarray(ref_xyz, dtype=np.float64)
    n = len(ref_xyz)
    dp = pair_distances(pred_xyz)
    dr = pair_distances(ref_xyz)
    iu = np.triu_indices(n, k=1)
    sep = np.abs(iu[0] - iu[1])
    pred_c = dp[iu] < cutoff
    ref_c = dr[iu] < cutoff
    out = {}
    for name, (lo, hi) in SEPARATION_BINS.items():
        m = (sep >= lo) & (sep <= hi)
        if not m.any():
            continue
        pc, rc = pred_c[m], ref_c[m]
        tp = int((pc & rc).sum())
        out[name] = {
            "precision": tp / int(pc.sum()) if pc.any() else float("nan"),
            "recall": tp / int(rc.sum()) if rc.any() else float("nan"),
            "n_reference": int(rc.sum()),
            "n_predicted": int(pc.sum()),
        }
    # precision among the L strongest long-range predictions (ESM-2's P@L)
    far = np.where(sep >= SEPARATION_BINS["long"][0])[0]
    if len(far):
        top = far[np.argsort(dp[iu][far])][:n]
        out["long_P@L"] = float(ref_c[top].mean())
    return out


def kabsch(p, q, w=None):
    """Weighted rotation and centroids taking p onto q."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=np.float64)
    wp = w / w.sum()
    pc, qc = wp @ p, wp @ q
    s = np.sqrt(w)[:, None]
    u, _, vt = np.linalg.svd(((p - pc) * s).T @ ((q - qc) * s))
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return rot, pc, qc


def tm_score(pred_xyz, ref_xyz, n_iter=20):
    """TM-score (Zhang & Skolnick 2004), approximated by iterated weighted Kabsch.

    TM = max over superpositions of mean_i 1/(1 + (d_i/d0)^2),
    d0 = max(0.5, 1.24 * cbrt(L - 15) - 1.8).

    The exact score maximises over all superpositions; this refines from the
    unweighted Kabsch fit, so it can be a few thousandths below TM-align.
    Kept as `tm_score` with that caveat documented, never presented as TM-align.
    """
    pred = np.asarray(pred_xyz, dtype=np.float64)
    ref = np.asarray(ref_xyz, dtype=np.float64)
    L = len(ref)
    d0 = max(0.5, 1.24 * np.cbrt(L - 15) - 1.8)
    w = np.ones(L)
    best = 0.0
    for _ in range(n_iter):
        rot, pc, qc = kabsch(pred, ref, w)
        d = (pred - pc) @ rot - (ref - qc)
        dist2 = np.sum(d * d, axis=-1)
        score = float(np.mean(1.0 / (1.0 + dist2 / d0 ** 2)))
        if score <= best + 1e-9:
            break
        best = score
        w = 1.0 / (1.0 + dist2 / d0 ** 2)
    return best


if __name__ == "__main__":
    from pathlib import Path
    import sys

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from torsion import read_ca_pdb, rotate, kabsch_rmsd

    ref = here.parent / "1mbn" / "data" / "reference.pdb"
    ca = read_ca_pdb(ref)
    rng = np.random.default_rng(20261125)

    print(f"reference pairs < {CUTOFF} A: {len(reference_pairs(ca)[0])}")
    print(f"identity          lDDT {lddt(ca, ca)[0]:.4f}  {lddt_per_tolerance(ca, ca)}")
    print(f"rotated           lDDT {lddt(rotate(ca, 3), ca)[0]:.4f}")
    shuf = ca[rng.permutation(len(ca))]
    print(f"shuffled          lDDT {lddt(shuf, ca)[0]:.4f}  (1mbn reports 0.1174)")
    print(f"identity          TM   {tm_score(ca, ca):.4f}")
    print(f"rotated           TM   {tm_score(rotate(ca, 3), ca):.4f}")
    print(f"shuffled          TM   {tm_score(shuf, ca):.4f}")
    print(f"identity          RMSD {kabsch_rmsd(ca, ca):.2e}")
    print(f"contacts identity {contacts(ca, ca)['long']}")
    print(f"contacts shuffled {contacts(shuf, ca)['long']}")
