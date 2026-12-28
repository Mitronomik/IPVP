"""Lineage without selection. Read only the original, unsymmetrised 28 parameters."""
from pathlib import Path
import hashlib,sys,csv
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-28'
sys.path.extend(str(ROOT.parent/name/'src') for name in ('B-20261228-21','B-20261228-15'))
with (P/'audit/cohort.csv').open() as f:
    ROWS=[dict(group=r['group'],origin=r['origin'],parent=int(r['seed']),seed=int(r['seed'])+1000000)
          for r in csv.DictReader(f)]

def source(row):
    return P/f"artifacts/revise_{row['parent']}.zip"

def path(row):
    return ROOT/f"artifacts/encode_{row['seed']}.zip"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=='__main__':
    prior={l.split('  ')[1]:l.split('  ')[0] for l in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    paths=[P/'audit/cohort.csv',P/'decision.md',P/'src/stream.py',P/'results/sensitivity.csv',
           ROOT.parent/'B-20261228-21/src/neural.py',ROOT.parent/'B-20261228-15/src/apparatus.py',
           *map(source,ROWS)]
    assert len(set(paths))==len(paths)==30
    with (ROOT/'audit/parents.sha256').open('x') as out:
        for p in paths:
            sha=digest(p)
            assert sha==prior[str(p.relative_to(ROOT.parents[1]))]
            print(sha,' ../'+str(p.relative_to(ROOT.parent)),file=out)
    with (ROOT/'audit/cohort.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=ROWS[0],lineterminator='\n')
        w.writeheader()
        w.writerows(ROWS)
