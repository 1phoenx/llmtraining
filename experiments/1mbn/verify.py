"""Cross-check the archive against RCSB mmCIF using Gemmi and a vectorized distance calculation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import gemmi
import numpy as np


HERE = Path(__file__).resolve().parent


def ca_positions(path):
    structure = gemmi.read_structure(str(path))
    positions = {r.seqid.num: [a.pos.x, a.pos.y, a.pos.z]
                 for r in structure[0]["A"] for a in r if a.name == "CA"}
    if sorted(positions) != list(range(1, 154)):
        raise ValueError(f"incomplete reference or control: {path.name}")
    return np.array([positions[idx] for idx in sorted(positions)])


def distances(points):
    return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif", type=Path)
    args = parser.parse_args()
    with (HERE / "results/scores.csv").open() as stream:
        recorded = {r["sample"]: r for r in csv.DictReader(stream)}
    pdb = ca_positions(HERE / "data/reference.pdb")
    cif = ca_positions(args.cif)
    if not np.array_equal(pdb, cif):
        raise ValueError("PDB and mmCIF coordinates differ")
    reference = distances(cif)
    mask = np.triu(reference < 15.0, k=1)
    total_pairs = int(mask.sum())
    controls = {}
    for name in ("original", "rotated", "shuffled"):
        points = ca_positions(HERE / "controls" / f"{name}.pdb")
        errors = np.abs(distances(points)[mask] - reference[mask])
        counts = [int((errors < threshold).sum()) for threshold in (0.5, 1, 2, 4)]
        value = sum(counts) / (4 * total_pairs)
        if f"{value:.6f}" != recorded[name]["lddt_ca"]:
            raise ValueError(f"independent lDDT disagrees on {name}")
        controls[name] = {"passing_pairs_by_threshold": counts, "lddt_ca": value}
    print(json.dumps({
        "gemmi_version": gemmi.__version__, "numpy_version": np.__version__,
        "mmcif_sha256": hashlib.sha256(args.cif.read_bytes()).hexdigest(),
        "reference_ca_match_across_formats": len(cif), "reference_pairs": total_pairs,
        "controls": controls,
    }, indent=2))


if __name__ == "__main__":
    main()
