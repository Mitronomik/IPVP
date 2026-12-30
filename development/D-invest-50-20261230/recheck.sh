#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst=$(mktemp -d)
trap 'rm -rf -- "$dst"' EXIT
cp -R raw *.py *.sha256 PROTOCOL.md tools "$dst/"
cd "$dst"
mkdir results
rm raw/index*.npz
python3 -Werror score50.py
python3 -Werror summarize.py
for f in "$base"/results/*.csv "$base"/results/decision.json "$base"/raw/index*.npz; do
    cmp "${f#"$base"/}" "$f"
done
echo 'All indices, CSV and decision bytes matched'
