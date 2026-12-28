"""Registry and dependencies of cycle 28. No filtering by previous results."""
import sys,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-27'
sys.path.insert(0,str(P/'src'))
from cohort27 import ROWS as PREV,archive as old,digest
ROWS=[dict(group=r['group'],origin=r['origin'],parent=r['seed']+50000,seed=r['seed']+1000000) for r in PREV]
def sources(i):
    r=PREV[i]
    return (old(r),P/f"artifacts/probe_{r['seed']}.zip",P/f"artifacts/paid_{r['seed']+50000}.zip")
def path(i):
    return ROOT/f"artifacts/revise_{ROWS[i]['seed']}.zip"
if __name__=='__main__':
    prior={l.split('  ')[1]:l.split('  ')[0] for l in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    paths=[P/'audit/cohort.csv',P/'decision.md',P/'active.md']
    paths.extend(P/'src'/f for f in ('active27.py','run27.py','learn27.py','score27.py','cohort27.py'))
    paths.extend(P.parent/x for x in ('B-20261228-26/audit/cohort.csv','B-20261228-25/audit/cohort.csv',
        'B-20261228-21/src/neural.py','B-20261228-15/src/apparatus.py'))
    paths.extend(P.parent/'B-20261228-26/src'/f for f in ('world.py','agent.py','study.py','realized.py','metrics.py','cohort.py'))
    for i in range(24):
        paths.extend(sources(i))
    assert len(set(paths))==len(paths)==90
    with (ROOT/'audit/parents.sha256').open('x') as out:
        for p in paths:
            h=digest(p)
            assert h==prior[str(p.relative_to(ROOT.parents[1]))]
            print(h,' ../'+str(p.relative_to(P.parent)),file=out)
    with (ROOT/'audit/cohort.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=ROWS[0],lineterminator='\n')
        w.writeheader()
        w.writerows(ROWS)
