"""Prior controls, run before trusting any arm comparison.

1. rotation invariance   rigid-rotating a domain must leave lDDT unchanged to 1e-6
2. identity baseline     a constant-coordinate "structure" defines the floor
3. shuffled coordinates  permuting a predicted trace must collapse lDDT

These guard against the failure modes the PREREG names: a head that has learned
the average shape (identity baseline would match it), an evaluation that leaks
absolute orientation (rotation control catches it), or a metric that is
insensitive to real geometry (shuffle control catches it).
"""

import json
from pathlib import Path

import numpy as np

from lddt import lddt, lddt_per_tolerance, tm_score
from torsion import read_ca_pdb, rotate


def controls_for(ca, seed=20261129):
    rng = np.random.default_rng(seed)
    out = {}
    out["identity"] = {"lddt_1": lddt_per_tolerance(ca, ca)[1.0],
                       "lddt_all": lddt(ca, ca)[0], "tm": tm_score(ca, ca)}
    rot = rotate(ca, 3)
    out["rotated"] = {"lddt_1": lddt_per_tolerance(rot, ca)[1.0],
                      "lddt_all": lddt(rot, ca)[0], "tm": tm_score(rot, ca)}
    shuf = ca[rng.permutation(len(ca))]
    out["shuffled"] = {"lddt_1": lddt_per_tolerance(shuf, ca)[1.0],
                       "lddt_all": lddt(shuf, ca)[0], "tm": tm_score(shuf, ca)}

    # constant "prediction": every residue at the centroid of the true trace
    flat = np.repeat(ca.mean(0, keepdims=True), len(ca), axis=0)
    out["constant_centroid"] = {"lddt_1": lddt_per_tolerance(flat, ca)[1.0],
                                "lddt_all": lddt(flat, ca)[0], "tm": tm_score(flat, ca)}
    return out


def main():
    here = Path(__file__).resolve().parent
    ref = here.parent / "1mbn" / "data" / "reference.pdb"
    ca = read_ca_pdb(ref)
    res = controls_for(ca)
    problems = []
    if abs(res["rotated"]["lddt_all"] - res["identity"]["lddt_all"]) > 1e-6:
        problems.append("rotation changed lDDT")
    if res["shuffled"]["lddt_all"] > 0.3:
        problems.append("shuffling did not collapse lDDT")
    if res["identity"]["lddt_all"] < 0.9999:
        problems.append("self lDDT is not 1")
    report = {"reference": str(ref), "residues": len(ca), "controls": res,
              "problems": problems, "passed": not problems}
    out = here / "results"
    out.mkdir(exist_ok=True)
    (out / "controls.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if not problems else 1)


if __name__ == "__main__":
    main()
