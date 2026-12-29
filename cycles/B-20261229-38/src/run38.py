"""Independent per-line learning, selection and held-out exam."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from world38 import ROOT,H,BUDGET,SCENES,M,COHORT,parents,pool,fresh,panel,save,read,same
from policy38 import play,train,fixed,tune,total,POINTS

POLICIES=['net','front','never','even','transfer','blind','no_wait','tuned','quit','last']
def exam(net,last,r,rule):
    acts=play(net,r)[0]
    even=np.full_like(acts,2)
    even[:,np.rint(np.linspace(0,H-1,BUDGET)).astype(int)]=np.arange(BUDGET)%2
    return np.stack([acts,fixed(r,1,0),np.full_like(acts,2),even,
                     np.tile(acts[:M],(len(SCENES),1)),play(net,r,mode='blind')[0],
                     play(net,r,mode='no_wait')[0],fixed(r,*rule),
                     fixed(r,2,H),play(last,r)[0]])

def run(job):
    row,replay=job
    seed=int(row['seed'])
    p,held=parents(row)
    valid,_,_=panel(held,np.random.default_rng([seed,381]),64,True)
    net,log=train(p,valid,seed)
    rule,rulescores=tune(valid)
    last={k:log[k][-1] for k in net}
    cases=fresh(row)
    r,e,tape=panel(pool(cases),np.random.default_rng([seed,382]),M)
    action=exam(net,last,r,rule)
    arrays=dict(**log,**tape,act=action,rule=np.array(rule),rulescores=rulescores,
                expected=np.array([total(e,a) for a in action]),
                realized=np.array([total(r,a) for a in action]),
                **{'cases_'+k:v for k,v in cases.items()})
    meta=dict(row=row,scenes=SCENES,policies=POLICIES,points=POINTS,actions=['N','R','W'],version=1)
    file=ROOT/f'artifacts/pause_{seed}.zip'
    if replay:
        m,a=read(file)
        assert meta==m
        same(arrays,a)
    else:
        save(file,meta,arrays)
    return ('EXACT' if replay else 'SAVED')+f' {seed} 192 fresh cases 1408 episodes {len(arrays)} arrays'

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay')
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as ex:
        for report in ex.map(run,[(row,sys.argv[1]=='replay') for row in COHORT]):
            print(report,flush=True)
