#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst=$(mktemp -d)
trap 'rm -rf -- "$dst"' EXIT
cp -R raw *.py *.sha256 PROTOCOL.md tools "$dst/"
cd "$dst"
mkdir results
python3 -Werror score49.py
python3 -Werror summary.py
for f in "$base"/results/*.csv "$base"/results/decision.json; do
    cmp "results/$(basename "$f")" "$f"
done
echo 'All CSV and decision bytes matched'
