#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst=$(mktemp -d)
cp *.py PROTOCOL.md D39.sha256 LOCK.sha256 "$dst/"
cd "$dst"
mkdir results
cp -R "$base/raw" .
python3 -Werror score.py
python3 -Werror audit.py
python3 -Werror gradients.py
python3 -Werror decision_check.py
python3 -Werror exceptions.py
python3 plot.py
for f in results/*.csv results/decision.json; do cmp "$f" "$base/$f"; done
echo "All final CSV/JSON analyses reproduced in a clean directory"
