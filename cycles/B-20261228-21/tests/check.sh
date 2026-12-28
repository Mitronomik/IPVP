#!/usr/bin/env bash
# Run from a clone. Results in the repository are never overwritten.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
python3 tests/smoke.py
python3 tests/check_elbo.py
if [[ "${1:-}" == "--refit" ]]; then
    for module in study repeats coupling spontaneous; do
        seq 0 23 | xargs -P 4 -n1 sh -c 'python3 "$1" "$2" verify' job "src/$module.py"
    done
fi
python3 tests/audit.py > "$tmp/main.log"
cmp "$tmp/main.log" audit/independent.log
tail -1 "$tmp/main.log"
for tag in c s; do
    python3 "tests/check_$tag.py" > "$tmp/check_$tag.log"
    cmp "$tmp/check_$tag.log" "audit/check_$tag.log"
done
echo '21C and 21S independently verified'
mkdir "$tmp/regen"
python3 src/metrics.py "$tmp/regen" > "$tmp/summary"
for module in repeats coupling spontaneous; do
    python3 "src/$module.py" tables "$tmp/regen" >> "$tmp/summary"
done
python3 src/plot.py "$tmp/regen"
diff -r results "$tmp/regen"
echo 'Derived CSVs and SVG reproduced exactly'
