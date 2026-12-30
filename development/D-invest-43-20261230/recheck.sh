#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst=$(mktemp -d)
cp *.py PROTOCOL.md D42.sha256 LOCK.sha256 "$dst/"
cd "$dst"
mkdir results
cp -R "$base/raw" .
mv raw/tree.npz original.npz
python3 -Werror -c 'from trials import *;check();exhaustive()'
cmp raw/tree.npz original.npz
python3 -Werror score.py
python3 -Werror audit.py
python3 -Werror incentive.py
python3 -Werror behavior.py
python3 -Werror asymmetry.py
python3 plot.py
for f in "$base"/results/*.csv "$base"/results/decision.json; do cmp "results/$(basename "$f")" "$f"; done
echo "All CSVs, reward trees and decision matched in a clean directory"
