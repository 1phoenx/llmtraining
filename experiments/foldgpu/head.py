"""Structure head: backbone hidden states -> CA torsion angles, SS and distances.

Deliberately minimal. ESMFold's ablation shows the language-model representation
supplies most of the accuracy and the folding trunk is close to optional (CAMEO
lDDT 0.74 with trunk, 0.66 without), and triangular updates are worth only a few
hundredths. So the trunk here is a few blocks with an outer product mean, one
axial pair attention, a pair->single read-out, and no triangle operations. It is
identical across all arms, which is what makes them comparable.

Predicting (theta, tau) instead of XYZ keeps the target rigid motion free; see
torsion.py for the roundtrip check and the 0.16 A bond-length floor.

Angle indexing convention (matches torsion.extract):
  extract theta[j] = angle at residue j+1,   j = 0 .. n-3
  extract tau[k]   = dihedral k..k+3,        k = 0 .. n-4
  per-residue predictions: theta at residue m ~ extract[m-1]
                           tau   at residue m ~ extract[m-2] (dihedral m-2..m+1)
so per-residue prediction slices [1:-1] and [1:-2] line up with the extracted
arrays after the first two residues.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

PAIR_CHANNELS = 64
PAIR_HEADS = 4
N_DIST_BINS = 16
DIST_MAX = 20.0


class PairInit(nn.Module):
    """pair[i,j] = Linear(h_i + h_j) plus a learned relative-separation bias."""

    def __init__(self, hidden, channels=PAIR_CHANNELS, max_sep=32):
        super().__init__()
        self.proj = nn.Linear(hidden, channels)
        self.rel = nn.Embedding(max_sep + 1, channels)
        self.max_sep = max_sep

    def forward(self, h):
        pair = self.proj(h[:, :, None, :] + h[:, None, :, :])       # [b, n, n, c]
        n = h.shape[1]
        pos = torch.arange(n, device=h.device)
        sep = (pos[:, None] - pos[None, :]).abs().clamp(max=self.max_sep)
        return pair + self.rel(sep)[None]


class TrunkBlock(nn.Module):
    def __init__(self, hidden, channels=PAIR_CHANNELS, heads=PAIR_HEADS, ffn=512):
        super().__init__()
        self.ln_s1 = nn.LayerNorm(hidden)
        self.outer_a = nn.Linear(hidden, channels)
        self.outer_b = nn.Linear(hidden, channels)
        self.ln_p1 = nn.LayerNorm(channels)
        self.pair_to_single = nn.Linear(channels, hidden)
        self.ln_s2 = nn.LayerNorm(hidden)
        self.mhsa = nn.MultiheadAttention(hidden, 8, batch_first=True)
        self.ln_s3 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, ffn), nn.GELU(), nn.Linear(ffn, hidden))
        self.ln_p2 = nn.LayerNorm(channels)
        self.pair_attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.ln_p3 = nn.LayerNorm(channels)
        self.pair_ff = nn.Sequential(nn.Linear(channels, channels * 2), nn.GELU(),
                                     nn.Linear(channels * 2, channels))

    def forward(self, single, pair):
        s = self.ln_s1(single)
        a, b = self.outer_a(s), self.outer_b(s)
        pair = pair + torch.einsum("bic,bjc->bijc", a, b) / math.sqrt(single.shape[1])
        single = single + self.pair_to_single(self.ln_p1(pair).sum(dim=2))
        s = self.ln_s2(single)
        single = single + self.mhsa(s, s, s, need_weights=False)[0]
        single = single + self.ff(self.ln_s3(single))
        b_, n, m, c = pair.shape
        rows = self.ln_p2(pair).reshape(b_ * n, m, c)
        rows = rows + self.pair_attn(rows, rows, rows, need_weights=False)[0]
        pair = rows.reshape(b_, n, m, c)
        pair = pair + self.pair_ff(self.ln_p3(pair))
        return single, pair


class StructureHead(nn.Module):
    def __init__(self, hidden, blocks=4):
        super().__init__()
        self.pair_init = PairInit(hidden)
        self.blocks = nn.ModuleList(TrunkBlock(hidden) for _ in range(blocks))
        self.ln_single = nn.LayerNorm(hidden)
        self.angles = nn.Linear(hidden, 4)      # (sin, cos) x (theta, tau)
        self.ss = nn.Linear(hidden, 3)          # H / E / C
        self.dist = nn.Sequential(nn.Linear(PAIR_CHANNELS, PAIR_CHANNELS), nn.GELU(),
                                  nn.Linear(PAIR_CHANNELS, N_DIST_BINS))

    def forward(self, h):
        single, pair = h, self.pair_init(h)
        for block in self.blocks:
            single, pair = block(single, pair)
        single = self.ln_single(single)
        angles = self.angles(single)
        angles = angles / angles.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        dist = self.dist(pair + pair.transpose(1, 2))
        return {"angles": angles, "ss": self.ss(single), "dist": dist}


def angles_from_output(angles):
    """[b, n, 4] -> (theta [b, n], tau [b, n]) in radians, one value per residue."""
    sin_t, cos_t, sin_u, cos_u = angles.unbind(-1)
    return torch.atan2(sin_t, cos_t), torch.atan2(sin_u, cos_u)


def dist_targets(ref_xyz, max_dist=DIST_MAX, bins=N_DIST_BINS):
    """Bin per residue pair; -1 beyond max_dist, masked out of the loss."""
    d = torch.cdist(ref_xyz, ref_xyz)
    width = max_dist / (bins - 1)
    idx = torch.round(d / width).long().clamp(max=bins - 1)
    return torch.where(d <= max_dist, idx, torch.full_like(idx, -1))


def structure_loss(out, theta, tau, ss, dist_idx,
                   w_ss=1.0, w_theta=1.0, w_tau=1.0, w_dist=0.5):
    """theta: [b, n-2], tau: [b, n-3], ss: [b, n], dist_idx: [b, n, n]."""
    pred_t, pred_u = angles_from_output(out["angles"])
    l_theta = (1.0 - torch.cos(pred_t[:, 1:-1] - theta)).mean()
    l_tau = (1.0 - torch.cos(pred_u[:, 1:-2] - tau)).mean()
    l_ss = F.cross_entropy(out["ss"].transpose(1, 2), ss)
    mask = dist_idx >= 0
    l_dist = F.cross_entropy(out["dist"][mask], dist_idx[mask]) if bool(mask.any()) else out["dist"].sum() * 0
    total = w_ss * l_ss + w_theta * l_theta + w_tau * l_tau + w_dist * l_dist
    return total, {"ss": float(l_ss), "theta": float(l_theta), "tau": float(l_tau), "dist": float(l_dist)}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from backbone import Backbone, Config
    from torsion import extract, kabsch_rmsd, read_ca_pdb, reconstruct

    torch.manual_seed(0)
    cfg = Config(vocab_size=291)
    bb = Backbone(cfg).eval()
    head = StructureHead(cfg.hidden, blocks=2).eval()

    ca = read_ca_pdb(here.parent / "1mbn/data/reference.pdb")
    n = len(ca)
    theta, tau, _ = extract(ca)
    ids = torch.randint(4, 24, (1, n))
    with torch.no_grad():
        h = bb(ids)
        out = head(h)

    print(f"hidden {tuple(h.shape)} -> angles {tuple(out['angles'].shape)} "
          f"ss {tuple(out['ss'].shape)} dist {tuple(out['dist'].shape)}")
    assert out["angles"].shape == (1, n, 4)
    assert out["ss"].shape == (1, n, 3)
    assert out["dist"].shape == (1, n, n, N_DIST_BINS)
    r = out["angles"].norm(dim=-1)
    print(f"angle radius {r.min():.6f}..{r.max():.6f}")
    print(f"head parameters {sum(p.numel() for p in head.parameters()):,}")

    ref = torch.tensor(ca)
    d_idx = dist_targets(ref)[None]
    ss = torch.zeros(n, dtype=torch.long)
    loss, parts = structure_loss(out, torch.tensor(theta)[None], torch.tensor(tau)[None], ss[None], d_idx)
    print(f"random-prediction loss {loss.item():.4f} {parts}")

    # A head fed the true angles must reconstruct the reference up to the bond floor.
    truth = torch.zeros(1, n, 4, dtype=torch.float64)
    t_ext = torch.zeros(n, dtype=torch.float64)
    u_ext = torch.zeros(n, dtype=torch.float64)
    t_ext[1:-1] = torch.tensor(theta)
    u_ext[1:-2] = torch.tensor(tau)
    truth[0, :, 0] = torch.sin(t_ext)
    truth[0, :, 1] = torch.cos(t_ext)
    truth[0, :, 2] = torch.sin(u_ext)
    truth[0, :, 3] = torch.cos(u_ext)
    pt, pu = angles_from_output(truth)
    assert torch.allclose(pt[:, 1:-1], torch.tensor(theta).unsqueeze(0), atol=1e-9)
    assert torch.allclose(pu[:, 1:-2], torch.tensor(tau).unsqueeze(0), atol=1e-9)
    print("angle slicing roundtrip: exact")

    perfect_out = {"angles": truth, "ss": out["ss"], "dist": out["dist"]}
    l2, parts2 = structure_loss(perfect_out, torch.tensor(theta)[None], torch.tensor(tau)[None], ss[None], d_idx)
    print(f"loss with exact angles {parts2['theta']:.2e} {parts2['tau']:.2e} (should be ~0)")
    print(f"reference reconstruct RMSD floor {kabsch_rmsd(reconstruct(theta, tau, ca[:3]), ca):.4f} A")
