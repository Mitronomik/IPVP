#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-check}" in
  full|check|reports) ;;
  *) echo 'Use full, check or reports'; exit 1 ;;
esac
test "$(python3 -c 'print(__debug__)')" = True
sha256sum -c audit/parents.sha256 audit/frozen.sha256 audit/revision.sha256 audit/cold.sha256
sed 's|  src/split.py$|  audit/split-initial.py|' audit/split.sha256 | sha256sum -c -
python3 tests/numeric.py
python3 tests/split_numeric.py
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
if [ "${1:-check}" = full ]; then
  for i in {0..23}; do
    for series in monitor split cold; do
      timeout 1800 python3 src/"$series".py "$i" verify
    done
  done
fi
if [ "${1:-check}" != reports ]; then
  python3 tests/independent.py >"$scratch/recheck"
  diff audit/independent.log "$scratch/recheck"
  python3 tests/cold_check.py >"$scratch/recheck"
  diff audit/cold-check.log "$scratch/recheck"
  rm "$scratch/recheck"
  echo 'Verified raw archives'
fi
python3 src/report.py "$scratch"
python3 src/split_report.py "$scratch/split"
python3 src/cold_report.py "$scratch/cold"
python3 src/figure.py "$scratch/allocation.svg"
diff -r results "$scratch"
echo 'Verified reports'
