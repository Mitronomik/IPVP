"""Preserve all parents; use B31's learned gate as one signal, not an instruction."""
from pathlib import Path
import csv,sys
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-31'
sys.path.insert(0,str(P/'src'))
from cohort import ROWS as PREV,parent,path as source,read,save,same,digest,gates,train_gate,Adam,prior,original,PREV as PREV30
from run31 import simulate
from learner import fit,assign,evaluate_groups

ROWS=[dict(group=r['group'],origin=r['origin'],parent=r['seed'],seed=r['seed']+1000000) for r in PREV]
def path(row): return ROOT/f"artifacts/design_{row['seed']}.zip"

def load(i):
    arm,world,select,_=parent(i)
    meta,d=read(source(PREV[i]))
    assert meta['parent_sha256']==digest(prior(PREV30[i]))
    return arm,world,{k[5:]:v for k,v in d.items() if k.startswith('gate_')},select

if __name__=='__main__':
    manifest={l.split('  ')[1]:l.split('  ')[0] for l in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    paths=[P/'audit/cohort.csv',P/'decision.md',P/'results/boundary_summary.csv',
           *(P/'src'/f for f in ('cohort.py','learner.py','run31.py')),
           *(P.parent/'B-20261228-30'/'src'/f for f in ('agent.py','lineage.py')),
           *(P.parent/'B-20261228-29'/'src'/f for f in ('registry.py','run29.py','score29.py')),
           P.parent/'B-20261228-21/src/neural.py',P.parent/'B-20261228-15/src/apparatus.py',
           *map(source,PREV),*map(prior,PREV30),*map(original,PREV30)]
    assert len(set(paths))==len(paths)==85
    with (ROOT/'audit/parents.sha256').open('x') as out:
        for p in paths:
            sha=digest(p)
            assert sha==manifest[str(p.relative_to(ROOT.parents[1]))]
            print(sha,' ../'+str(p.relative_to(ROOT.parent)),file=out)
    with (ROOT/'audit/cohort.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=ROWS[0],lineterminator='\n')
        w.writeheader()
        w.writerows(ROWS)
