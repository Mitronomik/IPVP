#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
for prefix in '' weak_ adapt_; do
    case "$prefix" in
      '') script=run33 ;;
      weak_) script=weak33 ;;
      adapt_) script=adapt33 ;;
    esac
    diff <(sort "audit/${prefix}fit.log") <(sort "audit/${prefix}replay.log")
    if [[ "${1:-}" == '--refit' ]]; then
        seq 0 23 | xargs -P "${JOBS:-3}" -I {} python3 "src/$script.py" verify {} > "$tmp/replay.log"
        diff <(sort "audit/${prefix}fit.log") <(sort "$tmp/replay.log")
    fi
done
diff <(sort audit/fit.log) <(sort audit/after_extension.log)
diff audit/shift_fit.log audit/shift_replay.log
python3 src/shift33.py verify | diff audit/shift_replay.log -
python3 src/score33.py "$tmp" | diff audit/score.log -
for name in weak shift adapt; do python3 "src/${name}33.py" score "$tmp"; done
for name in check transfer adapt; do python3 "tests/$name.py" | diff "audit/$name.log" -; done
python3 src/plot.py "$tmp"
for file in results/*; do cmp "$file" "$tmp/$(basename "$file")"; done
echo 'PASS: parent hashes, paired replay logs, three independent audits, tables and figure.'
