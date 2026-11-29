"""CA trace <-> (pseudo-bond angle theta, pseudo-dihedral tau) with fixed bond length.

A CA trace of n residues is fully determined, up to rigid motion, by
  theta[i]  angle at residue i between residues i-1, i, i+1      (n-2 values)
  tau[i]    dihedral over residues i-2, i-1, i, i+1              (n-3 values)
given three seed points and the CA-CA bond length.

Being rigid-motion free is what lets a small model regress these instead of raw
coordinates: the target never depends on where the protein sits in space.
"""

import numpy as np

BOND = 3.81  # CA-CA distance in A, near constant in real structures


def normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def extract(ca, bond=BOND):
    """ca: [n, 3] -> (theta [n-2], tau [n-3], bond_scale) in radians."""
    ca = np.asarray(ca, dtype=np.float64)
    if len(ca) < 4:
        raise ValueError("need at least 4 CA points")
    fwd = ca[1:] - ca[:-1]                      # [n-1, 3]
    lengths = np.linalg.norm(fwd, axis=-1)
    bond_scale = float(np.median(lengths) / bond)

    # theta[i] at residue i+1 between i, i+1, i+2
    v1 = normalize(ca[:-2] - ca[1:-1])          # points backward
    v2 = normalize(ca[2:] - ca[1:-1])           # points forward
    theta = np.arccos(np.clip(np.sum(v1 * v2, axis=-1), -1.0, 1.0))

    # tau over quadruple (i, i+1, i+2, i+3)
    a = normalize(ca[2:-1] - ca[1:-2])          # bond i+1 -> i+2
    s = normalize(ca[1:-2] - ca[:-3])           # bond i -> i+1 (previous bond)
    w = ca[3:] - ca[2:-1]                       # bond i+2 -> i+3
    s_perp = s - np.sum(s * a, axis=-1, keepdims=True) * a
    n1 = normalize(s_perp)
    m2 = np.cross(a, n1)
    w_perp = w - np.sum(w * a, axis=-1, keepdims=True) * a
    tau = np.arctan2(np.sum(w_perp * m2, axis=-1), np.sum(w_perp * n1, axis=-1))
    return theta, tau, bond_scale


def reconstruct(theta, tau, seed, bond=BOND):
    """seed: [3,3] first three CA points -> [n, 3] with n = len(theta) + 2.

    bond is the CA-CA length: a scalar, or one length per appended residue.
    Real structures vary ~0.1%, so a constant bond leaves an RMSD floor near
    0.1-0.2 A over a domain; passing the true lengths roundtrips exactly.
    """
    theta = np.asarray(theta, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    if len(tau) != len(theta) - 1:
        raise ValueError(f"len(tau) must be len(theta)-1: {len(tau)} vs {len(theta)}")
    lengths = np.broadcast_to(np.asarray(bond, dtype=np.float64), tau.shape)
    out = [np.array(p, dtype=np.float64) for p in seed[:3]]
    for i in range(len(tau)):
        a = normalize(out[-1] - out[-2])
        prev = out[-2] - out[-3]
        prev_perp = prev - np.dot(prev, a) * a
        n1 = normalize(prev_perp)
        m2 = np.cross(a, n1)
        # theta[i] is the angle at residue i+1; appending residue i+3 needs
        # the angle at residue i+2, which is theta[i + 1].
        ang = theta[i + 1]
        b = lengths[i]
        w = (-b * np.cos(ang) * a
             + b * np.sin(ang) * (np.cos(tau[i]) * n1 + np.sin(tau[i]) * m2))
        out.append(out[-1] + w)
    return np.stack(out)


def kabsch_rmsd(p, q):
    """RMSD after optimal rigid superposition of p onto q."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    assert p.shape == q.shape
    pc, qc = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    diff = pc @ rot - qc
    return float(np.sqrt((diff ** 2).sum(1).mean()))


def rotate(ca, rng=None):
    """Random proper rotation about the centroid; used by the invariance control."""
    rng = np.random.default_rng(0 if rng is None else rng)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    c = np.asarray(ca, dtype=np.float64)
    return (c - c.mean(0)) @ q + c.mean(0)


def read_ca_pdb(path, chain="A"):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line[:6] == "ATOM  " and line[12:16].strip() == "CA" and line[21] == chain:
                out.append((int(line[22:26]), float(line[30:38]),
                            float(line[38:46]), float(line[46:54])))
    out.sort()
    return np.array([[x, y, z] for _, x, y, z in out])


if __name__ == "__main__":
    import sys
    from pathlib import Path

    ref = Path(__file__).resolve().parents[1] / "1mbn" / "data" / "reference.pdb"
    ca = read_ca_pdb(ref if len(sys.argv) < 2 else sys.argv[1])
    theta, tau, scale = extract(ca)
    print(f"residues {len(ca)}  theta {len(theta)}  tau {len(tau)}")
    print(f"bond scale {scale:.4f}  theta deg [{np.degrees(theta).min():.1f}, {np.degrees(theta).max():.1f}]")
    print(f"tau deg [{np.degrees(tau).min():.1f}, {np.degrees(tau).max():.1f}]")

    true_lengths = np.linalg.norm(ca[3:] - ca[2:-1], axis=-1)
    exact = reconstruct(theta, tau, ca[:3], bond=true_lengths)
    print(f"roundtrip RMSD with true bonds  {kabsch_rmsd(exact, ca):.2e} A")

    fixed = reconstruct(theta, tau, ca[:3])
    print(f"roundtrip RMSD with {BOND} A bond  {kabsch_rmsd(fixed, ca):.4f} A  (geometric floor)")

    rot = rotate(ca, 7)
    t2, u2, _ = extract(rot)
    print(f"theta delta after rotation {np.abs(np.degrees(t2 - theta)).max():.2e} deg")
    print(f"tau delta after rotation   {np.abs(np.degrees(u2 - tau)).max():.2e} deg")
    print(f"rebuilt from rotated seed RMSD {kabsch_rmsd(reconstruct(t2, u2, rot[:3]), rot):.4f} A")
