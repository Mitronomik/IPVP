#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-check}" in
  full|check|reports) ;;
  *) echo "Use full, check or reports"; exit 1 ;;
esac
test "$(python3 -c 'print(__debug__)')" = True
sha256sum -c audit/parents.sha256
sed 's|  src/exam.py$|  audit/exam_initial.py|' audit/frozen.sha256 | sha256sum -c -
sha256sum -c audit/revision.sha256
sed 's|  src/free.py$|  audit/free_initial.py|' audit/free.sha256 | sha256sum -c -
sha256sum -c audit/free-revision.sha256
python3 tests/numeric.py
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
if [ "${1:-check}" = full ]; then
  for i in {0..20}; do
    timeout 1800 python3 src/exam.py "$i" verify
    timeout 1800 python3 src/free.py "$i" verify
  done
fi
if [ "${1:-check}" != reports ]; then
  python3 tests/independent.py >"$scratch/recheck"
  diff audit/independent.log "$scratch/recheck"
  rm "$scratch/recheck"
  echo 'Verified raw archives'
fi
for group in pilot main; do
  python3 src/report.py "$group" "$scratch"
  python3 src/free.py "$group" summary "$scratch/free"
done
python3 src/contrast.py "$scratch/contrast"
python3 src/trajectory.py "$scratch/contrast"
python3 src/figure.py "$scratch/transition.svg"
diff -r results "$scratch"
echo 'Verified reports'
