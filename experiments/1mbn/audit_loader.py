"""Compare 1MBN atom identities and coordinates before/after the repository's text reader."""

import argparse
import hashlib
import json
import runpy
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from evaluate import HERE, coordinates


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def atom_table(data):
    atoms = {}
    for line in data.decode("ascii").splitlines():
        if line[:6] in ("ATOM  ", "HETATM"):
            # The file has one model. Keep chain, residue, insertion code, atom and alternate location.
            key = (line[:6].strip(), line[21], line[22:26], line[26], line[17:20],
                   line[12:16], line[16])
            if key in atoms:
                raise ValueError(f"duplicate site: {key}")
            atoms[key] = coordinates(line)
    if not atoms:
        raise ValueError("no atom records")
    return atoms


def read_with_month1(loader_path, source):
    """Run the original entry point through tokenization, then stop before model construction."""
    main = runpy.run_path(str(loader_path))["main"]
    captured = {}

    class DataReady(Exception):
        pass

    def trace(frame, event, arg):
        if frame.f_code is not main.__code__:
            return None
        state = frame.f_locals
        if event == "line" and {"vocab", "train", "val"} <= state.keys():
            vocab = state["vocab"]
            partitions = [state[name].tolist() for name in ("train", "val")]
            captured["bytes"] = "".join(vocab[i] for part in partitions for i in part).encode("utf-8")
            captured["token_counts"] = [len(part) for part in partitions]
            captured["vocab_size"] = len(vocab)
            raise DataReady
        return trace

    with tempfile.TemporaryDirectory() as temp, patch.object(sys, "argv", [
        str(loader_path), "--data", str(source), "--out", str(Path(temp) / "unused"),
    ]):
        previous_trace = sys.gettrace()
        try:
            sys.settrace(trace)
            main()
        except DataReady:
            pass
        finally:
            sys.settrace(previous_trace)
    if "bytes" not in captured:
        raise RuntimeError("could not capture both tokenized splits")
    return captured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loader", type=Path, help="execute the existing month1/train.py text reader")
    parser.add_argument("--out", type=Path, default=HERE / "replay", help="directory for a fresh reader audit")
    args = parser.parse_args()
    source = HERE / "data/reference.pdb"
    saved = HERE / "data/after-month1-loader.pdb"
    report = HERE / "results/cleaning.json"
    original = source.read_bytes()
    if args.loader:
        captured = read_with_month1(args.loader, source)
        after = captured["bytes"]
        provenance = {
            "loader": "month1/train.py",
            "loader_sha256": sha256(args.loader.read_bytes()),
            "train_and_validation_character_counts": captured["token_counts"],
            "vocabulary_size": captured["vocab_size"],
        }
    else:
        after = saved.read_bytes()
    before_atoms, after_atoms = atom_table(original), atom_table(after)
    shared = before_atoms.keys() & after_atoms.keys()
    metrics = {
        "source_sha256": sha256(original),
        "roundtrip_sha256": sha256(after),
        "identical_bytes": original == after,
        "atom_records": sum(key[0] == "ATOM" for key in before_atoms),
        "hetatm_records": sum(key[0] == "HETATM" for key in before_atoms),
        "sites_before": len(before_atoms),
        "sites_after": len(after_atoms),
        "missing_sites": len(before_atoms.keys() - after_atoms.keys()),
        "extra_sites": len(after_atoms.keys() - before_atoms.keys()),
        "changed_coordinates": sum(before_atoms[key] != after_atoms[key] for key in shared),
    }
    if args.loader:
        (args.out / "data").mkdir(parents=True, exist_ok=True)
        (args.out / "results").mkdir(parents=True, exist_ok=True)
        (args.out / "data" / saved.name).write_bytes(after)
        (args.out / "results" / report.name).write_text(
            json.dumps(dict(**provenance, **metrics), indent=2) + "\n")
    else:
        recorded = json.loads(report.read_text())
        if any(recorded.get(k) != v for k, v in metrics.items()):
            raise ValueError("archived cleaning audit does not match current files")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
