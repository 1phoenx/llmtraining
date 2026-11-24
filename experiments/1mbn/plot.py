"""Draw the three coordinate controls using the same projection, scale and residue colors."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib import font_manager
import numpy as np

from evaluate import HERE, load_reference, parse_candidate


def main():
    sequence, _ = load_reference()
    with (HERE / "results/scores.csv").open() as stream:
        scores = {row["sample"]: float(row["lddt_ca"]) for row in csv.DictReader(stream)
                  if row["lddt_ca"] != "NA"}
    names = ("original", "rotated", "shuffled")
    font = next((f for f in ("Hiragino Sans GB", "Noto Sans CJK SC", "Heiti SC")
                 if f in font_manager.get_font_names()), None)
    labels = ("实验坐标", "绕 z 轴旋转 90°", "残基坐标错配") if font else (
        "Experimental", "Rotated 90° about z", "Residue coordinates shuffled")
    if font:
        plt.rcParams["font.family"] = ["DejaVu Sans", font]
    # An orthonormal pair of viewing axes. Only the rendering is projected and centered.
    right = np.array([1., 1., 0.]) / np.sqrt(2)
    up = np.array([-1., 1., 2.]) / np.sqrt(6)
    basis = np.stack([right, up], axis=1)
    projected = []
    for name in names:
        text = (HERE / "controls" / f"{name}.pdb").read_text()
        coords = parse_candidate(text, sequence).points
        points = np.array([coords[i] for i in range(1, len(sequence) + 1)])
        projected.append((points - points.mean(axis=0)) @ basis)
    limit = max(np.abs(points).max() for points in projected) * 1.06
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.0))
    cmap = plt.get_cmap("viridis")
    for ax, name, title, points in zip(axes, names, labels, projected):
        segments = np.stack([points[:-1], points[1:]], axis=1)
        lines = LineCollection(segments, colors=cmap(np.linspace(0, 1, len(segments))),
                               linewidths=1.55, alpha=0.85)
        ax.add_collection(lines)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        ax.axis("off")
        ax.set_title(title, fontsize=14, pad=5)
        ax.text(0.5, -0.025, f"lDDT-Cα   {scores[name]:.4f}", ha="center",
                transform=ax.transAxes, fontsize=12)
    caption = ("颜色随残基编号 1 → 153 变化。三幅图使用相同的观察方向和比例。"
               if font else "Color follows residues 1 to 153. All panels use the same view and scale.")
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.16, top=0.89, wspace=0.08)
    fig.text(0.5, 0.035, caption, ha="center", fontsize=10)
    fig.savefig(HERE / "results/backbones.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
