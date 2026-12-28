#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
diff audit/stop_fit.log audit/stop_replay.log
python3 src/stop34.py verify | diff audit/stop_replay.log -
python3 src/score34.py main "$tmp" | diff audit/score.log -
python3 src/score34.py scale "$tmp" | diff audit/scale_score.log -
python3 src/stop34.py score "$tmp"
python3 src/allocation34.py "$tmp"
python3 src/trace34.py "$tmp"
for name in check scale stop allocation; do python3 "tests/$name.py" | diff "audit/$name.log" -; done
python3 src/plot.py "$tmp"
for file in results/*; do cmp "$file" "$tmp/$(basename "$file")"; done
for prefix in '' scale_; do
    if [[ -z "$prefix" ]]; then script=run34; else script=scale34; fi
    diff <(sort "audit/${prefix}fit.log") <(sort "audit/${prefix}replay.log")
    if [[ "${1:-}" == '--refit' ]]; then
        seq 0 23 | xargs -P "${JOBS:-3}" -I {} python3 "src/$script.py" verify {} > "$tmp/replay.log"
        diff <(sort "audit/${prefix}fit.log") <(sort "$tmp/replay.log")
    fi
done
echo 'PASS: parent hashes, paired replay logs, four independent audits, tables and figure.'
