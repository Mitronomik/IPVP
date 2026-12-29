#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 tests/check.py
python3 src/score38.py "$tmp"
python3 src/delay.py "$tmp"
if [ "${1:-}" = "--refit" ]; then
    python3 src/run38.py replay "${2:-4}"
    python3 src/probe38.py replay "$tmp"
else
    python3 src/probe38.py score "$tmp"
fi
for file in results/*.csv; do cmp "$file" "$tmp/$(basename "$file")"; done
echo 'OK all CSV reproduced byte for byte'
python3 src/illustrate.py "$tmp"
cmp results/pause.svg "$tmp/pause.svg"
echo 'OK SVG reproduced byte for byte'
