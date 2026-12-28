#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
python3 tests/independent.py > "$tmp/independent.log"
cat "$tmp/independent.log"
if [[ "${1:-}" = "--refit" ]]; then
    seq 0 23 | xargs -P 4 -I {} python3 src/study.py {} verify > "$tmp/replay.log"
    seq 0 23 | xargs -P 4 -I {} python3 src/realized.py verify {} > "$tmp/single_replay.log"
    for file in replay.log single_replay.log; do
        diff <(sort "audit/$file") <(sort "$tmp/$file")
    done
    echo "All 48 fits reproduced byte for byte"
fi
diff <(cat audit/{main,pilot}.log | sort) <(sed 's/ verify / fit /' audit/replay.log | sort)
diff <(sort audit/single_fit.log) <(sed 's/ verify / fit /' audit/single_replay.log | sort)
python3 src/metrics.py "$tmp" > "$tmp/score.log"
python3 src/realized.py score "$tmp" > "$tmp/single_score.log"
python3 src/diagnosis.py "$tmp" > "$tmp/counts.log"
python3 src/plot.py "$tmp"
for file in results/* audit/{independent,score,single_score,counts}.log; do
    cmp "$file" "$tmp/$(basename "$file")"
done
echo "29 parent checksums, 48 archives, 5 tables, chart and score logs OK"
