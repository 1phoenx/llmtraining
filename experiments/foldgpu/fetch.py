"""Download the three corpora on the cluster. Never run this on a laptop to upload.

Sources, verified reachable on 2026-11-28:
  TinyStories V2 train  hf-mirror.com/datasets/roneneldan/TinyStories (2.0 GB)
  UniRef50              ftp.uniprot.org .../uniref50.fasta.gz (8.6 GB)
  SCOPe ASTRAL 95%      scop.berkeley.edu .../pdbstyle-sel-gs-bib-95-2.08.tgz (2.34 GB)
  SCOPe classification  scop.berkeley.edu .../dir.cla.scope.2.08-stable.txt (34.7 MB)

Each file is downloaded to a .part name and renamed only when its size matches
the server's Content-Length, so an interrupted job never leaves a half file that
looks complete.
"""

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

SOURCES = {
    "tinystories.txt": "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
    "uniref50.fasta.gz": "https://ftp.uniprot.org/pub/databases/uniprot/current_release/uniref/uniref50/uniref50.fasta.gz",
    "scop95.tgz": "https://scop.berkeley.edu/downloads/pdbstyle/pdbstyle-sel-gs-bib-95-2.08.tgz",
    "scop_dir.cla": "https://scop.berkeley.edu/downloads/parse/dir.cla.scope.2.08-stable.txt",
}


def fetch_one(name, url, out_dir, retries=3):
    target = out_dir / name
    if target.exists():
        print(f"{name}: already present ({target.stat().st_size:,} B)")
        return target.stat().st_size
    part = out_dir / (name + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "foldgpu/0.1"})
            with urllib.request.urlopen(request, timeout=120) as response:
                expected = response.headers.get("Content-Length")
                written = 0
                with part.open("wb") as fh:
                    while True:
                        block = response.read(1 << 20)
                        if not block:
                            break
                        fh.write(block)
                        written += len(block)
                if expected is not None and written != int(expected):
                    raise IOError(f"size {written} != Content-Length {expected}")
            os.replace(part, target)
            print(f"{name}: {written:,} B")
            return written
        except Exception as exc:                      # noqa: BLE001
            print(f"{name}: attempt {attempt} failed: {exc}", file=sys.stderr)
            part.unlink(missing_ok=True)
    raise SystemExit(f"could not download {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/workspace/data/foldgpu"))
    parser.add_argument("--only", nargs="*", choices=sorted(SOURCES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, url in SOURCES.items():
        if args.only and name not in args.only:
            continue
        sizes[name] = fetch_one(name, url, args.out)
    (args.out / "downloads.json").write_text(json.dumps(sizes, indent=2) + "\n")
    total = sum(sizes.values())
    print(f"total {total / 1e9:.2f} GB under {args.out}")


if __name__ == "__main__":
    main()
