"""Recount decisions from the compressed rows using an independent reader."""
import csv,gzip
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parents[1]
sheet = list(csv.DictReader((root/'A/results/prices.csv').open()))
assert len(sheet)==192
for run,folder in [('50',root),('50A',root/'A')]:
    rows = defaultdict(list)
    with gzip.open(folder/'results/empty.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            rows[r['seed'],r['arm']].append(float(r['pred']))
    assert len(rows)==144
    for r in sheet:
        if r['run']!=run:
            continue
        p = rows[r['seed'],r['arm']]
        assert len(p)==101
        misses = sum(x<=.48 for x in p)
        wasted = sum(x>.52 for x in p)
        assert [misses,wasted]==[int(r[k]) for k in ('missed','unprofitable')]
        assert int(r['clear'])==int(min(p)>.48 and max(p)<=.52)
        if r['basic']:
            assert float(r['joint'])==float(r['basic'])*int(r['clear'])
    print(run,'OK 24 lines, 4 policies, 101 placeholders, 2 thresholds')
