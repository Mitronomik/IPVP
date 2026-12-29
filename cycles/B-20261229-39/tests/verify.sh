#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 tests/check.py
python3 src/score39.py "$tmp"
python3 src/memory.py "$tmp"
if [ "${1:-}" = "--refit" ]; then
    python3 src/run39.py replay "${2:-4}"
    python3 src/habit39.py replay "$tmp"
else
    python3 src/habit39.py score "$tmp"
fi
for file in results/*.csv; do cmp "$file" "$tmp/$(basename "$file")"; done
echo 'OK all CSV reproduced byte for byte'
python3 src/figure.py "$tmp"
cmp results/habit.svg "$tmp/habit.svg"
echo 'OK SVG reproduced byte for byte'
