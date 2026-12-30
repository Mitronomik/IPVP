"""Descriptive cross-check of parallel results that arrived AFTER H24-S. No fitting."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parent
SOURCES = [
    [
        "B77",
        "f00403c2cfeaa16454320c29a60bf51e946e3e8e",
        "cycles/B-20261230-77/results/criteria.csv"
    ],
    [
        "D48",
        "08dc63a46f3ab74f481c16a22cf08dbe4c938225",
        "development/D-invest-48-20261230/results/criteria.csv"
    ]
]


def report(folder=None):
    data = {}
    out = {}
    for key,ref,name in SOURCES:
        raw = (folder/(key+'.csv')).read_bytes() if folder else subprocess.check_output(
            ['git','show',ref+':'+name],cwd=ROOT)
        rows = list(csv.DictReader(io.StringIO(raw.decode())))
        data[key] = rows
        out[key] = dict(ref=ref,path=name,sha256=hashlib.sha256(raw).hexdigest(),
                        n=len(rows),passed=sum(r['passed']=='True' for r in rows))
    assert len(data['B77'])==8 and len(data['D48'])==10
    for key,metrics in [('B77',['joint','paired_success','return_end','brief_end']),
                        ('D48',['acc_G','acc_W','acc_H','acc_O'])]:
        out[key]['means'] = {k:mean(float(r[k]) for r in data[key]) for k in metrics}
    out['D48']['W_better'] = sum(float(r['acc_W'])>float(r['acc_G']) for r in data['D48'])
    return out


if __name__=='__main__':
    data = report(Path(sys.argv[1]) if len(sys.argv)>1 else None)
    if (ROOT/'updates.json').exists():
        assert data==json.loads((ROOT/'updates.json').read_text())
    print(json.dumps(data,indent=2))
