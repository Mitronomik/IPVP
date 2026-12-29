#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 tests/gradient.py
python3 tests/check.py
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 src/score35.py "$tmp"
python3 src/posthoc.py "$tmp"
for file in results/*.csv; do cmp "$file" "$tmp/$(basename "$file")"; done
echo "OK all CSV reproduced byte for byte"
if [ "${1:-}" = "--refit" ]; then python3 src/run35.py replay "${2:-4}"; fi
