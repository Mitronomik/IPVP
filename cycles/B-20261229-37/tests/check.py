"""Reconstruct resource use, offers, payoff and the primary verdict without the scorer."""
import sys,csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from market import read,COHORT,pool
from agent import rollout
from run37 import POLICIES,schedules

with (root/'results/systems.csv').open() as f:
    lines=list(csv.DictReader(f))
assert len(lines)==len(COHORT)==len(set(s['seed'] for s in lines))==24
grid=schedules()
assert len(set(tuple(np.bincount(r,minlength=3)) for r in grid))==325
for row,s in zip(COHORT,lines):
    seed=int(row['seed'])
    assert int(s['seed'])==seed==int(row['parent'])+1000000
    meta,a=read(root/f'artifacts/budget_{seed}.zip')
    assert meta['policies']==POLICIES and meta['row']==row
    actions=a['act']
    assert actions.shape==(14,768,24) and np.isin(actions,[0,1,2]).all()
    assert np.array_equal(a['fixed'],grid[a['scores'].argmax(0)])
    assert np.array_equal(actions[1],a['fixed'][a['life']//2-1])
    assert np.array_equal(actions[2,:512],actions[0,np.arange(512)^128])
    for name,i in [('N_only',1),('R_only',0),('no_A',2),('no_N',0),('no_R',1)]:
        assert not (actions[POLICIES.index(name)]==i).any()
    assert (actions[-1]==2).all()
    assert np.array_equal(a['regime'],np.repeat(np.arange(6),128))
    assert np.array_equal(a['life'],np.tile(np.repeat([2,4],64),6))
    jobs=a['jobs']
    assert jobs.min()>=0 and jobs.max()<192
    old=a['cases_old']
    c=a['cases_choices']
    rr=jobs[:,:,1]
    assert not old[rr].any() and not c[rr,0].any()
    assert np.all(jobs[640:]%6==4)
    assert np.isin(jobs[:,:,0]%6,[0,1,4,5]).all()
    assert np.isin(jobs[:,:,1]%6,[2,3,4,5]).all()
    assert ((a['tape']>=0)&(a['tape']<=2048)).all() and (np.diff(a['tape'])>=0).all()
    # Independent simulation of each schedule from the original B35 decision fields.
    idx=np.arange(768)
    prob=a['cases_prob'].mean(-1)
    results=[]
    for acts in actions:
        left=np.zeros(768,int)
        q=np.zeros(768)
        key=np.zeros(768,int)
        u=np.zeros(768)
        returns=np.zeros(768)
        for t in range(24):
            apply=acts[:,t]==2
            serve=apply&(left>0)
            returns[serve]+=a['tape'][a['pair'][serve],t,key[serve]]/2048.-.52
            u[serve]+=q[serve]-.52
            left[serve]-=1
            j=idx[~apply]
            src=acts[j,t]
            item=jobs[j,t,src]
            decision=c[item,np.maximum(old[item].astype(int),src)]
            ok=decision>0
            j=j[ok]
            q[j]=prob[item[ok],decision[ok]]
            key[j]=a['key'][src[ok],item[ok]]
            left[j]=a['life'][j]
        results.append((u,returns))
    assert np.allclose(a['expected'],np.stack([r[0] for r in results]),rtol=0,atol=1.e-13)
    assert np.allclose(a['realized'],np.stack([r[1] for r in results]),rtol=0,atol=1.e-13)
    # Alter evaluator-only expected returns but retain observable binary outcomes.
    p=pool({k[6:]:v for k,v in a.items() if k.startswith('cases_')})
    assert np.array_equal(a['key'],np.unique(p['prob'].ravel(),return_inverse=True)[1].reshape(2,192))
    p['prob'].fill(.9)
    net={k:a[k] for k in ['w','b','v','c']}
    tape={k:a[k] for k in ['tape','pair','key','life','jobs']}
    assert np.array_equal(rollout(p,tape,'network',net)['act'],actions[0])
    # Change every unseen offer, preserving the actual history of gameplay.
    jobs2=jobs.copy()
    for arm in [0,1]:
        dst=jobs2[:,:,arm]
        dst[actions[0]!=arm]=(dst[actions[0]!=arm]+47)%192
    assert np.array_equal(rollout(p,dict(tape,jobs=jobs2),'network',net)['act'],actions[0])
    netacts=actions[0,:512].reshape(4,2,64,24)
    utility=a['expected'][:,:512].mean(1)
    tests=[(netacts==i).mean()>=.05 for i in range(3)]
    tests+=[(netacts[:,1]==2).mean()-(netacts[:,0]==2).mean()>=.05]
    tests+=[(netacts[i]==i).mean()-(netacts[1-i]==i).mean()>=.05 for i in range(2)]
    tests+=[utility[0]>u for u in utility[1:5]]
    assert int(s['passed'])==all(tests)
    assert int(s['both'])==all((netacts[3-i,:,:,-6:]==i).sum()>(netacts[3-i,:,:,-6:]==1-i).sum() for i in range(2))
print('OK 24 verdicts, 325 quotas, 258048 trajectories, 6193152 resource decisions, 48 masking tests')
