"""Use every 26R parent in its original cohort, in the same order."""
from pathlib import Path
import sys, hashlib,csv
HERE=Path(__file__).resolve().parents[1]
P=HERE.parent/'B-20261228-26'
sys.path.insert(0,str(P/'src'))
with (P/'audit/cohort.csv').open() as f:
    ROWS=[dict(group=r['group'],origin=r['origin'],parent=int(r['seed'])+50000,
               seed=int(r['seed'])+1000000) for r in csv.DictReader(f)]

def archive(r):
    return P/f"artifacts/single_{r['parent']}.zip"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=='__main__':
    assert len(ROWS)==24
    paths=[P/'audit/cohort.csv',P/'decision.md',P/'realized.md',
           *[P/'src'/f for f in ('cohort.py','world.py','agent.py','study.py','realized.py','metrics.py')],
           P.parent/'B-20261228-25/audit/cohort.csv',P.parent/'B-20261228-21/src/neural.py',
           P.parent/'B-20261228-15/src/apparatus.py',*map(archive,ROWS)]
    old={x.split('  ')[1]:x.split('  ')[0] for x in (HERE.parents[1]/'SHA256SUMS').read_text().splitlines()}
    with (HERE/'audit/parents.sha256').open('x') as out:
        for path in paths:
            h=digest(path)
            assert h==old[str(path.relative_to(HERE.parents[1]))]
            print(h,' ../'+str(path.relative_to(HERE.parent)),file=out)
    with (HERE/'audit/cohort.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=ROWS[0],lineterminator='\n')
        w.writeheader()
        w.writerows(ROWS)
