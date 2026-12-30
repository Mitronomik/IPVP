"""Recompute the preceding branch controls from three immutable source tables."""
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
    active = [r for r in rows['B75main'] if r['run'] in ('661','663','664')]
    sham = [r for r in rows['B75'] if r['scene']=='drop32' and r['other']=='sham']
    evidence = {r['cell']:float(r['mean']) for r in rows['D45'] if r['arm']=='Rel' and r['test']=='diag'}
    assert len(sham)==1 and len(active)==6
    def cells(group):
        keys = [f'A_{order}_{point}_{group}' for point in (4,6,8) for order in (0,1)]
        return [evidence[k] for k in keys]
    return dict(B75=dict(main=len(active),passed=sum(r['passed']=='True' for r in active),
                         drop32_sham={k:int(sham[0][k]) for k in ('n','states','plans','buys')}),
                D45_Rel=dict(before=cells('0_before'),neutral=cells('2_N'),
                             contrary=cells('2_C'),confirming=cells('2_E')),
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
