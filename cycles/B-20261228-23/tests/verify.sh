#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
echo "4 parent checksums OK"
python3 tests/independent.py
if [[ "${1:-}" = "--refit" ]]; then
    seq 0 23 | xargs -P 4 -n1 sh -c 'python3 src/study.py "$1" verify' job
fi
python3 src/metrics.py "$tmp" > "$tmp/metrics.log"
python3 src/value.py "$tmp" > "$tmp/value.log"
python3 src/breakdown.py "$tmp"
python3 src/plot.py "$tmp"
for file in results/* audit/metrics.log audit/value.log; do
    cmp "$file" "$tmp/$(basename "$file")"
done
echo "5 tables, 24 follow-up archives, chart and 2 score logs reproduced exactly"
