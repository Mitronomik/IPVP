#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
echo "27 parent checksums OK"
python3 tests/independent.py
if [[ "${1:-}" = "--refit" ]]; then
    for script in study forks; do
        seq 0 23 | xargs -P 4 -n1 python3 -c 'import subprocess,sys
subprocess.run([sys.executable,sys.argv[1],sys.argv[2],"verify"],check=True)' "src/$script.py"
    done
fi
python3 src/metrics.py "$tmp" > "$tmp/metrics.log"
python3 src/forks_metrics.py "$tmp" > "$tmp/forks_metrics.log"
python3 src/distribution.py "$tmp"
python3 src/plot.py "$tmp"
for file in results/* audit/metrics.log audit/forks_metrics.log; do
    cmp "$file" "$tmp/$(basename "$file")"
done
echo "6 tables, derived probabilities, chart and 2 score logs reproduced exactly"
