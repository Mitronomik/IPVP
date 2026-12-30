"""Descriptive cross-check of B79 and D49. Keep roles distinct. No fitting."""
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
    for key,split,groups,n,metrics in [
        ('B79','panel',['test','confirm'],8,['full_end','source_end','price_end','none_end',
                 'source_gain','source_harm','price_gain','price_harm']),
        ('D49','arm',['Slot','Rel'],5,['Gflip','Xflip','acc_Gr','acc_Xr','acc_W','balanced'])]:
        assert len(data[key])==2*n
        for group in groups:
            rows = [r for r in data[key] if r[split]==group]
            assert len(rows)==n
            out[key][group] = {k:round(mean(float(r[k]) for r in rows),10) for k in metrics}
            out[key][group]['passed'] = sum(r['passed']=='True' for r in rows)
    return out


if __name__=='__main__':
    data = report(Path(sys.argv[1]) if len(sys.argv)>1 else None)
    if (ROOT/'references.json').exists():
        assert data==json.loads((ROOT/'references.json').read_text())
    print(json.dumps(data,indent=2))
