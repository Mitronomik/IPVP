"""Exploratory equal-quota ranking after B36. Only the shuffled controls are fit here."""
import sys
import numpy as np
from run36 import ROOT,COHORT,read,save,same,LOCK,features
from learn36 import TRAIN,fit
import score36
from score36 import write,account,interval

def permutations(seed,a):
    x=features(a['probe'],a['counts'])
    z=(x-a['model_mean'])/a['model_std']
    rng=np.random.default_rng([seed,361])
    init=dict(w=rng.normal(0,.27,(6,12)),b=np.zeros(12),
              v=rng.normal(0,.16,12),c=np.zeros(1))
    seen=a['audited']<TRAIN
    ids=a['audited'][seen]
    rejected=np.flatnonzero(~a['old'][ids])
    outcomes=a['feedback'][seen]
    rng=np.random.default_rng([seed,362])
    runs=[]
    for j in range(64):
        order=rng.permutation(rejected)
        y=outcomes.copy()
        y[rejected]=outcomes[order]
        net,curve=fit(z[ids],y,init)
        scores=.025*(np.tanh(z[LOCK:]@net['w']+net['b'])@net['v']+net['c'])
        runs.append(dict(**net,order=ids[order],curve=curve,pred=scores))
    return {k:np.stack([r[k] for r in runs]) for k in runs[0]}

def run(action):
    scores,tests=[],[]
    for row in COHORT:
        group='pilot' if row['group']=='pilot' else row['origin']
        seed=int(row['seed'])
        _,a=read(ROOT/f'artifacts/refusal_{seed}.zip')
        dest=ROOT/f'artifacts/rank_{seed}.zip'
        meta=dict(seed=seed,control='B36A',n=64)
        if action=='fit':
            save(dest,meta,permutations(seed,a))
        m,raw=read(dest)
        assert m==meta
        if action=='replay':
            same(raw,permutations(seed,a))
        mode,old,_,net,_,success,_=account(a)
        rejected=np.flatnonzero(~old)
        quota=len(rejected)//2
        gain=net[:,1]-net[:,0]
        hits=success&np.isin(mode,['T','F'])
        methods=dict(audit=a['prediction'][:,0],starts=a['prediction'][:,1],
                     shuffle=raw['pred'],margin=a['diagnosis'][LOCK:,1]-a['diagnosis'][LOCK:,0],
                     random=None)
        for k,v in methods.items():
            if v is None:
                freq=(~old)*quota/len(rejected)
            else:
                picks=rejected[np.argsort(-np.atleast_2d(v)[:,rejected],axis=1,kind='stable')[:,:quota]]
                freq=np.bincount(picks.ravel(),minlength=len(old))/len(picks)
            assert abs(freq.sum()-quota)<1e-8 and not freq[old].any()
            scores.append(dict(group=group,seed=seed,method=k,extra=quota,
                net_gain=freq@gain/96,rescued=freq@hits,noise=freq@(mode=='X')))
    for group in ('16','16F','pilot'):
        def select(k,stat):
            return np.array([s[stat] for s in scores if s['group']==group and s['method']==k])
        for method in methods:
            for stat in ['net_gain','rescued','noise']:
                value=select(method,stat)
                diff,lo,hi=interval(select('audit',stat)-value)
                tests.append(dict(group=group,method=method,metric=stat,total=value.sum(),
                    mean=value.mean(),audit_minus_method=diff,lower=lo,upper=hi))
    write('rank_systems',scores)
    write('rank_summary',tests)
    print(action,'24 systems, 64 permutations each')

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay','score')
    if len(sys.argv)>2: score36.OUT=score36.Path(sys.argv[2])
    run(sys.argv[1])
