#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 tests/check.py
python3 src/score37.py "$tmp"
python3 src/usage.py "$tmp"
if [ "${1:-}" = "--refit" ]; then
    python3 src/run37.py replay "${2:-4}"
    python3 src/timing37.py replay "$tmp"
else
    python3 src/timing37.py score "$tmp"
fi
for file in results/*.csv; do cmp "$file" "$tmp/$(basename "$file")"; done
python3 src/figure.py "$tmp"
cmp results/budget.svg "$tmp/budget.svg"
echo 'OK all CSV and SVG reproduced byte for byte'
