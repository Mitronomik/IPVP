#!/usr/bin/env bash
# No data or results are modified. Invoke from anywhere within a complete clone.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
python3 tests/smoke.py
if [[ "${1:-}" == "--refit" ]]; then
    for module in study stress variable; do
        seq 0 23 | xargs -P 4 -n1 sh -c 'python3 "$1" "$2" verify' job "src/$module.py"
    done
fi
python3 tests/audit.py > "$tmp/main.log"
cmp "$tmp/main.log" audit/independent.log
tail -1 "$tmp/main.log"
python3 tests/check_variable.py > "$tmp/variable.log"
cmp "$tmp/variable.log" audit/variable_check.log
tail -1 "$tmp/variable.log"
mkdir "$tmp/regen"
python3 src/metrics.py "$tmp/regen" > "$tmp/summary"
python3 src/stress.py tables "$tmp/regen"
python3 src/variable.py tables "$tmp/regen"
python3 src/plot.py "$tmp/regen"
diff -r results "$tmp/regen"
echo 'Derived CSVs and SVG reproduced exactly'
