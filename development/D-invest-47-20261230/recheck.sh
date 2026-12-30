#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst=$(mktemp -d)
trap 'rm -rf -- "$dst"' EXIT
cp *.py PROTOCOL.md D46.sha256 LOCK.sha256 TRAIN.sha256 "$dst/"
cd "$dst"
mkdir results
cp -R "$base/raw" .
python3 -Werror score.py
python3 -Werror audit.py
python3 -Werror extra.py
python3 plot.py
for f in "$base"/results/*.csv "$base"/results/decision.json; do cmp "results/$(basename "$f")" "$f"; done
echo "All CSVs and decision matched in a clean directory"
