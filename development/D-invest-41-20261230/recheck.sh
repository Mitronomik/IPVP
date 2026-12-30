#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst=$(mktemp -d)
cp *.py PROTOCOL.md D40.sha256 LOCK.sha256 "$dst/"
cd "$dst"
mkdir results raw
for f in "$base"/raw/*.npz; do
    if [ "$(basename "$f")" != tree_rel.npz ]; then cp "$f" raw/; fi
done
python3 -Werror score.py
python3 -Werror audit.py
python3 -Werror extra.py
python3 -Werror enumerate_rel.py
cmp raw/tree_rel.npz "$base/raw/tree_rel.npz"
python3 plot.py
for f in "$base"/results/*.csv "$base"/results/decision.json; do cmp "results/$(basename "$f")" "$f"; done
echo "All CSVs, decision and additional reward trees reproduced from archives"
