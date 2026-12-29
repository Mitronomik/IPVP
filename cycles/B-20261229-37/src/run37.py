"""Reproducible B37 fit, selection and sealed evaluation."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from market import H,M,ROOT,COHORT,pool,parents,fresh,evaluation,read,save,same
from agent import train_net,rollout

POLICIES=['network','fixed','transfer','N_only','R_only','alternate','stay',
          'no_N','no_R','no_A','blind','equal','random','apply']
def schedules():
    quotas=np.array([(n,r,H-n-r) for n in range(H+1) for r in range(H-n+1)])
    actions=np.zeros((len(quotas),H),np.int8)
    used=np.zeros_like(quotas)
    for j in range(H):
        a=((j+1)*quotas-H*used).argmax(1)
        used[np.arange(len(used)),a]+=1
        actions[:,j]=a
    assert np.array_equal(quotas,used)
    return actions

def select(p,seed):
    # Tune fixed schedules separately for each known life. No access to test jobs.
    grid=schedules()
    t=evaluation(p,np.random.default_rng([seed,371]),m=16,stress=False)
    n=len(t['life'])
    scores=[]
    for group in np.array_split(grid,13):
        g=len(group)
        tiled={k:np.tile(v,(g,)+(1,)*(v.ndim-1)) if k in ('jobs','life','pair') else v
               for k,v in t.items()}
        s=rollout(p,tiled,'grid',schedule=np.repeat(group,n,axis=0))['actual'].reshape(g,n,H)
        scores.append(np.stack([s[:,t['life']==life].mean((1,2)) for life in (2,4)],axis=1))
    score=np.vstack(scores)
    return score,grid[score.argmax(0)]

def exam(p,seed,net,fixed):
    rng=np.random.default_rng([seed,372])
    t=evaluation(p,rng)
    n=len(t['life'])
    opposite=np.array([1,0,3,2,4,5])[t['regime']]*(2*M)+t['pair']
    schedule=dict(fixed=fixed[t['life']//2-1],equal=np.tile([0,1,2],(n,H//3)),
                  random=rng.integers(3,size=(n,H),dtype='int8'),apply=np.full((n,H),2,np.int8))
    runs=[]
    for name in POLICIES:
        policy=net if name in ('network','no_N','no_R','no_A','blind') else None
        record=rollout(p,t,name,policy,schedule=schedule.get(name))
        if name=='network':
            schedule['transfer']=record['act'][opposite]
        runs.append(record)
    # Lossless sufficient log. Order, stock, expected and realised returns are
    # independently reconstructed from the saved pools, draws and actions.
    return dict(**t,act=np.stack([r['act'] for r in runs]),
                realized=np.stack([r['actual'].sum(1) for r in runs]),
                expected=np.stack([r['expected'].sum(1) for r in runs]))

def run(job):
    row,replay=job
    seed=int(row['seed'])
    training,selection=parents(row)
    net,curve=train_net(training,seed)
    scores,fixed=select(selection,seed)
    closed=fresh(row)
    result=exam(pool(closed),seed,net,fixed)
    raw=dict(**net,curve=curve,fixed=fixed,scores=scores,
             **{'cases_'+k:v for k,v in closed.items()},**result)
    meta=dict(row=row,policies=POLICIES,version=1,actions=['N','R','A'])
    dest=ROOT/f'artifacts/budget_{seed}.zip'
    if replay:
        m,a=read(dest)
        assert meta==m
        same(raw,a)
    else:
        save(dest,meta,raw)
    return ('EXACT' if replay else 'SAVED')+f' {seed} 192 new tasks 768 episodes {len(raw)} arrays'

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay')
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as executor:
        for report in executor.map(run,[(row,sys.argv[1]=='replay') for row in COHORT]):
            print(report,flush=True)
