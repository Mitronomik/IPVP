"""Descriptive cross-check of B77, D48 and B78. Keep roles distinct. No fitting."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parent
SOURCES = [(r['id'],r['ref'],r['path']) for r in json.loads((ROOT/'sources.json').read_text())['parallel']]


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
    for part in ('test','confirm'):
        panel = [r for r in data['B78'] if r['panel']==part]
        assert len(panel)==8
        out['B78'][part] = {k:sum(r[k]=='True' for r in panel) for k in ('behavior','memory','passed')}
    return out


if __name__=='__main__':
    data = report(Path(sys.argv[1]) if len(sys.argv)>1 else None)
    if (ROOT/'references.json').exists():
        assert data==json.loads((ROOT/'references.json').read_text())
    print(json.dumps(data,indent=2))
