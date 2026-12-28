#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
for prefix in '' extra_; do
    if [[ -z "$prefix" ]]; then script=run30; else script=extra30; fi
    diff <(sort "audit/${prefix}fit.log") <(sort "audit/${prefix}replay.log")
    if [[ "${1:-}" == '--refit' ]]; then
        seq 0 23 | xargs -P "${JOBS:-4}" -I {} python3 "src/$script.py" verify {} > "$tmp/replay.log"
        diff <(sort "audit/${prefix}fit.log") <(sort "$tmp/replay.log")
    fi
done
python3 src/score30.py "$tmp" | diff audit/score.log -
python3 src/extra30.py score "$tmp"
python3 tests/independent.py | diff audit/independent.log -
python3 tests/extra_check.py | diff audit/extra_check.log -
python3 src/plot.py "$tmp"
for file in results/*; do cmp "$file" "$tmp/$(basename "$file")"; done
echo 'PASS: parent hashes, paired replay logs, both independent checks, all tables and figure.'
