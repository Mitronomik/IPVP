"""Use every B30 parent and its original world model, including failures."""
from pathlib import Path
import csv,sys
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-30'
sys.path.insert(0,str(P/'src'))
from lineage import ROWS as PREV,source as original,path as prior,digest,read,save,same,KEYS,Adam,draw,view
from agent import old_q,gates,train_gate,BUILD,SWITCH

ROWS=[dict(group=r['group'],origin=r['origin'],parent=r['seed'],seed=r['seed']+1000000) for r in PREV]
def path(row): return ROOT/f"artifacts/errors_{row['seed']}.zip"

def parent(i):
    meta,d=read(prior(PREV[i]))
    assert meta['parent_sha256']==digest(original(PREV[i]))
    _,a=read(original(PREV[i]))
    select={k[7:]:v for k,v in d.items() if k.startswith('select_')}
    request={k[8:]:v for k,v in d.items() if k.startswith('request_')}
    return meta['arm'],{k:a['trace_'+k][-1] for k in KEYS},select,request

if __name__=='__main__':
    manifest={l.split('  ')[1]:l.split('  ')[0] for l in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    paths=[P/'audit/cohort.csv',P/'decision.md',P/'results/extra_summary.csv',P/'src/lineage.py',P/'src/agent.py',
           *(P.parent/'B-20261228-29'/'src'/f for f in ('registry.py','run29.py','score29.py')),
           P.parent/'B-20261228-21/src/neural.py',P.parent/'B-20261228-15/src/apparatus.py',
           *map(prior,PREV),*map(original,PREV)]
    assert len(set(paths))==len(paths)==58
    with (ROOT/'audit/parents.sha256').open('x') as out:
        for p in paths:
            sha=digest(p)
            assert sha==manifest[str(p.relative_to(ROOT.parents[1]))]
            print(sha,' ../'+str(p.relative_to(ROOT.parent)),file=out)
    with (ROOT/'audit/cohort.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=ROWS[0],lineterminator='\n')
        w.writeheader()
        w.writerows(ROWS)
