#!/usr/bin/env bash
# Run from the cycle root. No archived output is overwritten.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --check audit/inputs.sha256
sha256sum --check audit/frozen.sha256
sha256sum --check audit/fresh.sha256
python3 tests/check.py
python3 fresh/learn.py check
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
for i in 0 1 2 3; do test -f "artifacts/stress_$i.zip"; done
for s in pilot main; do
    test -f "artifacts/baselines_$s.zip"
    python3 src/report.py "$s" "$temp/results"
done
python3 stability/stress.py "$temp/stability"
python3 fresh/score.py "$temp/fresh"
python3 src/figure.py "$temp"
diff -qr results "$temp/results"
for p in stability/*.csv stability/decision.json fresh/*.csv fresh/decision.json; do cmp "$p" "$temp/$p"; done
python3 tests/independent.py basic
python3 tests/independent.py fresh
echo 'Derived results, matched error masks, extra conditions and figure verified'
if [ "${1:-}" = full ]; then
    seq 0 20 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 src/experiment.py "$1" verify' job
    seq 0 15 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 fresh/learn.py "$1" verify' job
fi
