#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-check}" in
  full|check|reports) ;;
  *) echo "Use full, check or reports"; exit 1 ;;
esac
test "$(python3 -c 'print(__debug__)')" = True
sha256sum -c audit/parents.sha256 audit/frozen.sha256 audit/long.sha256
python3 tests/numeric.py
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
if [ "${1:-check}" = full ]; then
  for i in {0..23}; do
    timeout 1800 python3 src/experiment.py "$i" verify
    timeout 1800 python3 src/revisit.py "$i" verify
  done
fi
if [ "${1:-check}" != reports ]; then
  python3 tests/independent.py >"$scratch/recheck"
  diff audit/independent.log "$scratch/recheck"
  rm "$scratch/recheck"
  echo 'Verified raw archives'
fi
python3 src/report.py "$scratch"
python3 src/long_report.py "$scratch/long"
python3 src/figure.py "$scratch/return.svg"
diff -r results "$scratch"
echo 'Verified reports'
