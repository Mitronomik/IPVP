#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 tests/check.py
python3 src/score36.py "$tmp"
if [ "${1:-}" = "--refit" ]; then
    python3 src/run36.py replay "${2:-4}"
    python3 src/rank36.py replay "$tmp"
else
    python3 src/rank36.py score "$tmp"
fi
for file in results/*.csv; do cmp "$file" "$tmp/$(basename "$file")"; done
echo "OK all CSV reproduced byte for byte"
python3 src/figure.py "$tmp"
cmp results/refusals.svg "$tmp/refusals.svg"
echo 'OK SVG reproduced byte for byte'
