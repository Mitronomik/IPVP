#!/usr/bin/env bash
# Run from the cycle root. Never overwrite the published data.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --check audit/inputs.sha256
sha256sum --check audit/frozen.sha256
python3 tests/check.py
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
mkdir -p "$temp/legacy/artifacts" "$temp/legacy/results"
root=$(pwd)
(cd "$temp/legacy" && python3 "$root/src/legacy.py")
cmp "$temp/legacy/results/legacy.csv" results/legacy.csv
python3 src/report.py "$temp/results"
python3 src/figure.py "$temp/results"
cp "$temp/legacy/results/legacy.csv" "$temp/results/"
diff -qr results "$temp/results"
test -f matched/pairs.zip
python3 matched/compare.py "$temp/matched"
for p in matched/*.csv matched/decision.json; do cmp "$p" "$temp/$p"; done
python3 tests/independent.py
echo 'Derived results and independent decisions verified'
if [ "${1:-}" = full ]; then
    seq 0 15 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 src/trial.py "$1" verify' job
fi
