#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
for prefix in '' discrete_ memory_; do
    case "$prefix" in
      '') script=run32 ;;
      discrete_) script=return32 ;;
      memory_) script=memory32 ;;
    esac
    diff <(sort "audit/${prefix}fit.log") <(sort "audit/${prefix}replay.log")
    if [[ "${1:-}" == '--refit' ]]; then
        seq 0 23 | xargs -P "${JOBS:-4}" -I {} python3 "src/$script.py" verify {} > "$tmp/replay.log"
        diff <(sort "audit/${prefix}fit.log") <(sort "$tmp/replay.log")
    fi
done
python3 src/score32.py "$tmp" | diff audit/score.log -
python3 src/return32.py score "$tmp"
python3 src/memory32.py score "$tmp"
python3 tests/independent.py | diff audit/independent.log -
python3 tests/discrete.py | diff audit/discrete_check.log -
python3 tests/memory.py | diff audit/memory_check.log -
python3 src/plot.py "$tmp"
for file in results/*; do cmp "$file" "$tmp/$(basename "$file")"; done
echo 'PASS: parent hashes, paired replay logs, three independent audits, tables and figure.'
