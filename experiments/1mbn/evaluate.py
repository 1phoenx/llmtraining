"""Rebuild the three 1MBN controls and score chain A C-alpha coordinates."""

import argparse
import csv
import math
import random
from dataclasses import dataclass, field
from pathlib import Path


HERE = Path(__file__).resolve().parent
SEED = 20261125
RESIDUES = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV",
))
CUTOFF = 15.0
TOLERANCES = (0.5, 1.0, 2.0, 4.0)


def coordinates(line):
    xyz = tuple(float(line[start:start + 8]) for start in (30, 38, 46))
    if not all(math.isfinite(component) for component in xyz):
        raise ValueError("non-finite coordinate")
    return xyz


def load_reference():
    fasta = (HERE / "data/rcsb.fasta").read_text().splitlines()
    sequence = "".join(fasta[1:])
    records = {}
    for line in (HERE / "data/reference.pdb").read_text().splitlines():
        if line[:6] == "ATOM  " and line[12:16].strip() == "CA" and line[21] == "A":
            index = int(line[22:26])
            if index in records or line[16] != " " or line[26] != " ":
                raise ValueError("ambiguous reference C-alpha")
            records[index] = line
    if sorted(records) != list(range(1, 154)):
        raise ValueError("expected all 153 residues of 1MBN chain A")
    records = [records[i] for i in sorted(records)]
    if "".join(RESIDUES[r[17:20]] for r in records) != sequence:
        raise ValueError("experimental residues disagree with the independent FASTA")
    return sequence, records


def write_controls(out, records):
    out.mkdir(parents=True, exist_ok=True)
    original = [coordinates(r) for r in records]
    rotated = [(-y, x, z) for x, y, z in original]
    shuffled = original.copy()
    random.Random(SEED).shuffle(shuffled)
    paths = {}
    for name, points in (("original", original), ("rotated", rotated), ("shuffled", shuffled)):
        lines = []
        for record, xyz in zip(records, points):
            position = "".join(f"{v:8.3f}" for v in xyz)
            lines.append(record[:30] + position + record[54:])
        path = out / f"{name}.pdb"
        path.write_text("\n".join(lines) + "\nEND\n", encoding="ascii")
        paths[name] = path
    return paths


@dataclass
class Parsed:
    points: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    atom_records: int = 0
    identity_mismatches: int = 0
    wrapped: bool = False

    @property
    def ok(self):
        return self.atom_records > 0 and not self.problems


def parse_candidate(text, sequence):
    """Check fixed PDB fields. Keep uniquely mapped coordinates for the coverage count."""
    result = Parsed()
    lines = text.strip("\r\n").splitlines()
    if len(lines) >= 2 and lines[0].strip().lower() in ("```", "```pdb") and lines[-1].strip() == "```":
        lines = lines[1:-1]
        result.wrapped = True
    seen = set()
    repeated = set()
    model_count = 0
    for n, line in enumerate(lines, 1):
        kind = line[:6].strip()
        if not line.strip() or kind in ("HEADER", "TITLE", "REMARK", "TER", "END", "ENDMDL"):
            continue
        if kind == "MODEL":
            model_count += 1
            if model_count > 1:
                result.problems.append(f"line {n}: multiple models")
            continue
        if line[:6] not in ("ATOM  ", "HETATM"):
            result.problems.append(f"line {n}: unexpected record or prose")
            continue
        try:
            if len(line) < 54:
                raise ValueError("incomplete coordinate record")
            int(line[6:11])
            index = int(line[22:26])
            xyz = coordinates(line)
        except ValueError:
            result.problems.append(f"line {n}: invalid fixed-column atom record")
            continue
        result.atom_records += 1
        if kind != "ATOM" or line[12:16].strip() != "CA":
            continue
        if line[21] != "A" or line[26] != " " or not 1 <= index <= len(sequence):
            result.identity_mismatches += 1
            continue
        if line[16] not in (" ", "A"):
            continue
        if index in seen:
            repeated.add(index)
            result.problems.append(f"line {n}: ambiguous C-alpha at {index}")
        seen.add(index)
        if RESIDUES.get(line[17:20]) != sequence[index - 1]:
            result.identity_mismatches += 1
            continue
        result.points[index] = xyz
    for index in repeated:
        result.points.pop(index, None)
    if not result.atom_records:
        result.problems.append("no readable ATOM or HETATM records")
    return result


def reference_pairs(records):
    points = [coordinates(r) for r in records]
    pairs = []
    for i, first in enumerate(points):
        for j in range(i + 1, len(points)):
            distance = math.dist(first, points[j])
            if distance < CUTOFF:
                pairs.append((i + 1, j + 1, distance))
    return pairs


def score(path, sequence, pairs):
    parsed = parse_candidate(path.read_text(encoding="utf-8"), sequence)
    retained = 0
    present_pairs = 0
    if parsed.ok:
        for i, j, reference_distance in pairs:
            if i in parsed.points and j in parsed.points:
                present_pairs += 1
                error = abs(math.dist(parsed.points[i], parsed.points[j]) - reference_distance)
                retained += sum(error < threshold for threshold in TOLERANCES)
    return {
        "parse_ok": parsed.ok,
        "matched_ca": len(parsed.points),
        "target_residues": len(sequence),
        "coverage": f"{len(parsed.points) / len(sequence):.6f}",
        "lddt_ca": f"{retained / (len(TOLERANCES) * len(pairs)):.6f}" if parsed.ok else "NA",
        "reference_pairs": len(pairs),
        "present_pairs": present_pairs if parsed.ok else "NA",
        "identity_mismatches": parsed.identity_mismatches,
        "outer_fence_removed": parsed.wrapped,
        "parser_issues": len(parsed.problems),
        "first_issue": parsed.problems[0] if parsed.problems else "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "replay", help="directory for controls/ and results/")
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    sequence, records = load_reference()
    pairs = reference_pairs(records)
    paths = write_controls(args.out / "controls", records)
    if not args.controls_only:
        paths["model"] = HERE / "model/output.txt"
    rows = [dict(sample=name, **score(path, sequence, pairs)) for name, path in paths.items()]
    result_dir = args.out / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["sample"], row["parse_ok"], f'{row["matched_ca"]}/{len(sequence)}', row["lddt_ca"])


if __name__ == "__main__":
    main()
