#!/usr/bin/env bash
# Fixed model/data/tokens (2500 steps); only peak learning rate changes.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE"
cd "$HERE/../code"
PY="$HERE/../../.venv/bin/python"
DATA=data/input.txt

for spec in "lr-4e-4 4e-4" "lr-1.6e-3 1.6e-3" "lr-8e-5 8e-5"; do
  name=${spec%% *}
  lr=${spec##* }
  echo "=== $name (lr=$lr, 2500 steps)"
  $PY train.py --data $DATA --out "$OUT/$name" --steps 2500 --lr "$lr"
  $PY validate.py --data $DATA --ckpt "$OUT/$name/model.pt" --out "$OUT/$name/validate.json" >/dev/null
done
echo "=== LR EXPERIMENT DONE"
