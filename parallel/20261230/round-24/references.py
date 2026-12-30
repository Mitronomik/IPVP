"""Recompute the preceding branch controls from two immutable source tables."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def summarize(files):
    rows = {k:list(csv.DictReader(io.StringIO(b.decode()))) for k,b in files.items()}
    b,rel = rows['B76'],[r for r in rows['D47'] if r['arm']=='Rel']
    assert len(b)==8 and len(rel)==5 and len(rows['D47'])==10
    mean = lambda k: sum(float(r[k]) for r in b)/len(b)
    return dict(B76=dict(n=len(b),passed=sum(r['passed']=='True' for r in b),
                         advantage=-mean('vs_fixed')/(mean('loss')-mean('vs_fixed')),
                         source_contrasts=[[float(r[k]) for k in ('source_0','source_1')] for r in b],
                         stable_regret=[float(r['stable_regret']) for r in b]),
                D47=dict(n=len(rows['D47']),passed=sum(r['strong']=='True' for r in rows['D47']),
                         Rel_I=sum(r['I']=='True' for r in rel),Rel_II=sum(r['II']=='True' for r in rel),
                         Rel_III=sum(r['III']=='True' for r in rel),
                         Rel_delta=[[float(r[k]) for k in ('deltaF','deltaI','delta')] for r in rel]),
                sha256={k:hashlib.sha256(b).hexdigest() for k,b in files.items()})


def report(folder=None):
    raw = {}
    for item in json.loads((ROOT/'sources.json').read_text())['parallel']:
        k = item['id']
        raw[k] = (folder/(k+'.csv')).read_bytes() if folder else subprocess.check_output(
            ['git','show',item['ref']+':'+item['path']],cwd=ROOT)
    return summarize(raw)


if __name__=='__main__':
    if len(sys.argv)>2 or not __debug__:
        raise SystemExit('python3 -B references.py [SOURCE_CSV_FOLDER]')
    data = report(Path(sys.argv[1]) if len(sys.argv)==2 else None)
    if (ROOT/'references.json').exists():
        assert data==json.loads((ROOT/'references.json').read_text())
    print(json.dumps(data,indent=2))
