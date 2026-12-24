#!/usr/bin/env bash
# Run from the cycle root. Never overwrite the published data.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=$(pwd)
sha256sum --check audit/frozen.sha256
python3 tests/check.py
(cd method && python3 check.py)
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
for group in . method confirm; do
    mkdir -p "$temp/$group/results" "$temp/$group/audit"
    ln -s "$root/$group/artifacts" "$temp/$group/artifacts"
done
(
    cd "$temp"
    python3 "$root/src/score.py" pilot
    python3 "$root/src/score.py" main
    python3 "$root/tests/independent.py"
    (cd method && python3 "$root/method/summary.py")
    (cd confirm && python3 "$root/confirm/analysis.py")
    python3 "$root/tests/tensors.py"
    python3 "$root/src/figure.py"
)
for group in . method confirm; do
    diff -qr "$root/$group/results" "$temp/$group/results"
done
cmp audit/weights.csv "$temp/audit/weights.csv"
echo 'Derived data match the archives'
if [ "${1:-}" = full ]; then
    seq 0 20 | xargs -P 4 -n1 timeout 1800 python3 tests/replay.py
    (cd method && seq 5 20 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 compare.py "$1" verify' job)
    (cd confirm && seq 0 15 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 repeat_cv.py "$1" verify' job)
fi
