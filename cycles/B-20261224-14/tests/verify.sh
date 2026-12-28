#!/usr/bin/env bash
# Run from any directory. The distributed originals are never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-check}" in check|full|reports) ;; *) echo 'use check, full or reports' >&2;exit 2;; esac
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
sha256sum -c audit/{inputs,helper,frozen,diagnostic,utility}.sha256
python3 tests/check.py
python3 tests/diagnostic_check.py
for model in . contrast practice both control-both value-both; do
    out="$scratch/$model/results"
    prog=src/diagnostic.py
    if [[ "$model" == *-both ]]; then prog=src/utility.py; fi
    if [[ "$model" == . ]]; then prog=src/evaluate.py; fi
    if [[ "${1:-check}" == full ]]; then
        for i in {0..20}; do
            timeout 1800 python3 "$prog" "$i" verify "$model"
        done
    fi
    if [[ "${1:-check}" != reports ]]; then
        python3 tests/independent.py "$model" pilot main
    fi
    for part in pilot main; do
        if [[ "$model" == . ]]; then python3 src/report.py "$part" "$out"
        else python3 "$prog" "$part" report "$model" "$out"; fi
        diff -r "$model/results/$part" "$out/$part"
    done
done
python3 src/compare.py "$scratch/comparison"
python3 src/ranking.py "$scratch/comparison"
diff -r results/comparison "$scratch/comparison"
python3 src/figure.py "$scratch/program.svg"
cmp results/program.svg "$scratch/program.svg"
echo "Verified ${1:-check}"
