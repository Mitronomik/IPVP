"""Re-use the complete frozen B33A panel, including all failures."""
from pathlib import Path
import sys,csv
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-33'
sys.path.insert(0,str(P/'src'))
from family33 import ROWS as PREV,path as source,read,save,same,digest,load,Adam,write,summarize
from weak33 import MODES
from run32 import world,A,B,C,D,E,N
from method import unit,HABIT
from learner import assign

ROWS=[dict(group=r['group'],origin=r['origin'],parent=r['seed'],seed=r['seed']+1000000) for r in PREV]
def path(r,kind='choice'):
    return ROOT/'artifacts'/f"{kind}_{r['seed']}.zip"

if __name__=='__main__':
    manifest={l.split('  ')[1]:l.split('  ')[0] for l in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    paths=[P.parent/l.split('  ../')[1] for l in (P/'audit/parents.sha256').read_text().splitlines()]
    paths.extend([P/k for k in ('decision.md','audit/cohort.csv','audit/parents.sha256','src/family33.py','src/weak33.py','src/run33.py','src/revise.py','results/weak_episodes.csv')])
    paths+=[source(row,'weak') for row in PREV]
    assert len(set(paths))==len(paths)==148
    with (ROOT/'audit/parents.sha256').open('x') as out:
        for p in paths:
            sha=digest(p)
            assert sha==manifest[str(p.relative_to(ROOT.parents[1]))]
            print(sha,' ../'+str(p.relative_to(ROOT.parent)),file=out)
    with (ROOT/'audit/cohort.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=ROWS[0],lineterminator='\n')
        w.writeheader()
        w.writerows(ROWS)
