#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-check}" in check|full|reports) ;; *) echo 'use check, full or reports' >&2;exit 2;; esac
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
sha256sum -c audit/frozen.sha256 audit/depth.sha256
python3 tests/check.py
python3 tests/depth_check.py
if [[ "${1:-check}" == full ]]; then
    for i in {0..20}; do
        timeout 1800 python3 src/exam.py "$i" verify
        timeout 1800 python3 src/depth.py "$i" verify
    done
fi
if [[ "${1:-check}" != reports ]]; then
    python3 tests/independent.py original
    python3 tests/independent.py depth
fi
for k in pilot main; do
    python3 src/report.py "$k" "$scratch"
    python3 src/depth.py "$k" summary "$scratch/depth"
done
python3 src/mechanism.py "$scratch/mechanism"
python3 src/figure.py "$scratch/example.svg"
diff -r results "$scratch"
echo "Verified ${1:-check}"
