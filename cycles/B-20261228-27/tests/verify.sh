#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
echo "36 dependencies verified"
diff <(cat audit/{pilot,main}.log | sort) <(sed 's/ verify / fit /' audit/replay.log | sort)
diff <(sort audit/paid_fit.log) <(sed 's/ verify / fit /' audit/paid_replay.log | sort)
if [[ "${1:-}" = "--refit" ]]; then
    seq 0 23 | xargs -P 4 -I {} python3 src/run27.py verify {} > "$tmp/replay.log"
    seq 0 23 | xargs -P 4 -I {} python3 src/active27.py verify {} > "$tmp/paid_replay.log"
    for file in replay.log paid_replay.log; do
        diff <(sort "audit/$file") <(sort "$tmp/$file")
    done
    echo "48 refits match all arrays and metadata"
fi
python3 tests/independent.py > "$tmp/independent.log"
python3 tests/paid_check.py > "$tmp/paid_check.log"
cat "$tmp/independent.log" "$tmp/paid_check.log"
python3 src/score27.py "$tmp" > "$tmp/score.log"
python3 src/active27.py score "$tmp" > "$tmp/paid_score.log"
python3 src/inspect27.py "$tmp" > "$tmp/costs.log"
python3 src/plot.py "$tmp"
for file in results/* audit/{independent,paid_check,score,paid_score,costs}.log; do
    cmp "$file" "$tmp/$(basename "$file")"
done
echo "6 tables, plot and 5 analysis logs reproduced"
