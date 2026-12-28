#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
echo "28 parent checksums OK"
python3 tests/independent.py
if [[ "${1:-}" = "--refit" ]]; then
    for script in study generate; do
        seq 0 23 | xargs -P 4 -n1 sh -c 'python3 "src/$0.py" "$1" verify' "$script"
    done
fi
python3 src/metrics.py "$tmp" > "$tmp/metrics.log"
python3 src/generated_metrics.py "$tmp" > "$tmp/generated_metrics.log"
python3 src/geometry.py "$tmp"
python3 src/plot.py "$tmp"
for file in results/* audit/metrics.log audit/generated_metrics.log; do
    cmp "$file" "$tmp/$(basename "$file")"
done
echo "6 tables, geometry archive, chart and 2 score logs reproduced exactly"
