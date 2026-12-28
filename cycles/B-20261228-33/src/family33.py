"""Use the same 24 B32 parents, including every negative outcome."""
from pathlib import Path
import sys,csv
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-32'
sys.path.insert(0,str(P/'src'))
from family import ROWS as PREV,path as source,read,save,same,digest,Adam,load,gates
from score29 import write,summarize
ROWS=[dict(group=r['group'],origin=r['origin'],parent=r['seed'],seed=r['seed']+1000000) for r in PREV]
def path(r,kind='trust'):
    return ROOT/'artifacts'/f"{kind}_{r['seed']}.zip"

if __name__=='__main__':
    manifest={l.split('  ')[1]:l.split('  ')[0] for l in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    paths=[P.parent/l.split('  ../')[1] for l in (P/'audit/parents.sha256').read_text().splitlines()]
    paths.extend([P/k for k in ('decision.md','audit/cohort.csv','audit/parents.sha256','src/family.py','src/method.py','src/run32.py','results/systems.csv')])
    paths+=list(map(source,PREV))
    assert len(set(paths))==len(paths)==116
    with (ROOT/'audit/parents.sha256').open('x') as out:
        for p in paths:
            sha=digest(p)
            assert sha==manifest[str(p.relative_to(ROOT.parents[1]))]
            print(sha,' ../'+str(p.relative_to(ROOT.parent)),file=out)
    with (ROOT/'audit/cohort.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=ROWS[0],lineterminator='\n')
        w.writeheader()
        w.writerows(ROWS)
