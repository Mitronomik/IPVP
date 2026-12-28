#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
seq 0 23 | xargs -P "${JOBS:-4}" -I {} python3 src/run29.py verify {} > "$tmp/replay.log"
for name in fit replay; do diff <(sort "audit/$name.log") <(sort "$tmp/replay.log"); done
python3 src/score29.py "$tmp" | diff audit/score.log -
python3 tests/independent.py | diff audit/independent.log -
python3 src/diagnose29.py verify "$tmp" | diff audit/diagnostic.log -
python3 src/plot.py "$tmp"
for file in results/*; do cmp "$file" "$tmp/$(basename "$file")"; done
echo 'PASS: 30 dependencies, 24 replays including training controls, independent criteria, 29A and all result files.'
