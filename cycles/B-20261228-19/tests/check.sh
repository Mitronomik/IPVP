#!/usr/bin/env bash
# Run from any directory. No changes to the archive.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
sha256sum --quiet -c audit/parents.sha256
python3 - <<'PY'
from pathlib import Path
import hashlib,csv
rows=list(csv.DictReader(open('audit/cohort.csv')))
assert len(rows)==24
for stem,kind,old,folder in [('','run','split',Path('../B-20261228-18/artifacts')),
                             ('rare_','rare','run',Path('artifacts'))]:
    for tag in ['pilot','main','replay']:
        records=Path('audit/'+stem+tag+'.log').read_text().splitlines()
        ids=[i for i,r in enumerate(rows) if tag=='replay' or r['group']==tag]
        assert sorted(int(x.split()[0]) for x in records)==ids
        for line in records:
            i,seed,op,ok,src,out=line.split()
            r=rows[int(i)]
            assert seed==r['seed'] and op==('verify' if tag=='replay' else 'fit') and ok=='OK'
            def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
            assert src==sha(folder/(old+'_'+(seed if stem else r['parent'])+'.zip'))
            assert out==sha(Path('artifacts')/(kind+'_'+seed+'.zip'))
print('All source, fit and replay digests OK')
PY
if [[ "${1:-}" == "--refit" ]]; then
    for prog in experiment rare; do
        seq 0 23 | xargs -P 4 -n1 python3 -c 'import subprocess,sys
subprocess.run([sys.executable,sys.argv[1],sys.argv[2],"verify"],check=True)' "src/$prog.py"
    done
fi
python3 tests/independent.py > "$tmp/independent.log"
cmp "$tmp/independent.log" audit/independent.log
tail -1 "$tmp/independent.log"
mkdir "$tmp/regen"
python3 src/metrics.py 19 "$tmp/regen" > "$tmp/summary"
python3 src/paired.py "$tmp/regen" >> "$tmp/summary"
python3 src/noise.py "$tmp/regen"
python3 src/figure.py "$tmp/regen"
diff -r results "$tmp/regen"
echo 'Derived CSVs and SVG reproduced exactly'
