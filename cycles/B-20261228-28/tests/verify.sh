#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
echo "90 dependencies verified"
diff <(cat audit/{pilot,main}.log | sort) <(sed 's/ verify / fit /' audit/replay.log | sort)
diff <(sort audit/long_fit.log) <(sed 's/ verify / fit /' audit/long_replay.log | sort)
if [[ "${1:-}" = "--refit" ]]; then
    seq 0 23 | xargs -P 4 -I {} python3 src/run28.py verify {} > "$tmp/replay.log"
    seq 0 23 | xargs -P 4 -I {} python3 src/repeat28.py verify {} > "$tmp/long_replay.log"
    for file in replay.log long_replay.log; do
        diff <(sort "audit/$file") <(sort "$tmp/$file")
    done
    echo "24 live and shuffled training pairs plus 24 matched replication panels exactly reproduced"
fi
python3 tests/independent.py > "$tmp/independent.log"
python3 tests/independent.py long_ > "$tmp/long_independent.log"
cat "$tmp/independent.log" "$tmp/long_independent.log"
python3 src/score28.py "$tmp" > "$tmp/score.log"
python3 src/repeat28.py score "$tmp" > "$tmp/long_score.log"
python3 src/diagnose.py "$tmp" > "$tmp/diagnosis.log"
python3 src/symmetry.py "$tmp" > "$tmp/symmetry.log"
python3 src/plot.py "$tmp"
for file in results/* audit/{independent,long_independent,score,long_score,diagnosis,symmetry}.log; do
    cmp "$file" "$tmp/$(basename "$file")"
done
echo "9 tables, recoding archive, figure and 6 analysis logs reproduced"
