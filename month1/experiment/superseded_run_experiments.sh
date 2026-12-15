#!/usr/bin/env bash
# Re-run the original month1/runs experiments on the byte-level model (month1/code).
set -euo pipefail
cd "$(dirname "$0")/../../code"
PY=../../.venv/bin/python
DATA=data/input.txt
OUT=../runs/run1

echo "=== [1/5] baseline (600 steps, lr 8e-4, causal)"
$PY train.py --data $DATA --out "$OUT/baseline" --steps 600
$PY validate.py --data $DATA --ckpt "$OUT/baseline/model.pt" --out "$OUT/baseline/validate.json" >/dev/null

echo "=== [2/5] lower-lr (600 steps, lr 8e-5, causal)"
$PY train.py --data $DATA --out "$OUT/lower-lr" --steps 600 --lr 8e-5
$PY validate.py --data $DATA --ckpt "$OUT/lower-lr/model.pt" --out "$OUT/lower-lr/validate.json" >/dev/null

echo "=== [3/5] my-english-100 (100 steps, lr 8e-4, causal)"
$PY train.py --data $DATA --out "$OUT/my-english-100" --steps 100
$PY validate.py --data $DATA --ckpt "$OUT/my-english-100/model.pt" --out "$OUT/my-english-100/validate.json" >/dev/null

echo "=== [4/5] causal-repro (600 steps, lr 8e-4, causal + future leak check)"
$PY train.py --data $DATA --out "$OUT/causal-repro" --steps 600
$PY validate.py --data $DATA --ckpt "$OUT/causal-repro/model.pt" --out "$OUT/causal-repro/validate.json" >/dev/null
$PY check_future_leak.py --data $DATA --ckpt "$OUT/causal-repro/model.pt" --causal yes --out "$OUT/causal-repro/future_check.json"

echo "=== [5/5] no-causal (600 steps, lr 8e-4, --no-causal + future leak check)"
$PY train.py --data $DATA --out "$OUT/no-causal" --steps 600 --no-causal
$PY validate.py --data $DATA --ckpt "$OUT/no-causal/model.pt" --causal no --out "$OUT/no-causal/validate.json" >/dev/null
$PY check_future_leak.py --data $DATA --ckpt "$OUT/no-causal/model.pt" --causal no --out "$OUT/no-causal/future_check.json"

echo "=== ALL DONE"
