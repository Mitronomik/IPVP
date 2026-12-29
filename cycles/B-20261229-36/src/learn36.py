"""Refusal revision. The learner receives neither world metadata nor test rewards."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'B-20261228-21/src'))
from neural import Adam

COST=.003
NAMES=['audit','starts','shuffle','invert']
TRAIN=192
LOCK=288

def features(probe,counts):
    y=counts/256.-1.
    s=np.linalg.svd(y,compute_uv=False)
    return np.column_stack((probe/[512,2048,2048,2048],s[:,0],np.linalg.norm(s,axis=1)))

def lottery(seed,old):
    assert len(old)==LOCK
    rng=np.random.default_rng([seed,360])
    visible=old.copy()
    for lo,hi in [(0,TRAIN),(TRAIN,LOCK)]:
        ids=np.flatnonzero(~old[lo:hi])+lo
        visible[rng.permutation(ids)[:len(ids)//2]]=True
    return visible

def fit(x,y,start):
    p={k:a.copy() for k,a in start.items()}
    opt=Adam()
    curve=[]
    for step in range(120):
        h=np.tanh(x@p['w']+p['b'])
        err=h@p['v']+p['c']-y/.025
        dv=err/len(x)
        dh=dv[:,None]*p['v']*(1-h*h)
        opt.step(p,dict(w=x.T@dh+.012*p['w'],b=dh.sum(0),v=h.T@dv+.012*p['v'],
                        c=np.array([dv.sum()])),.018)
        curve.append(np.mean(err*err))
    return p,np.array(curve)

def train(seed,x,old,ids,feedback):
    # Only audited outcomes cross the boundary. All other outcomes are absent.
    assert len(x)==len(old)==LOCK and len(ids)==len(feedback) and ids.max()<LOCK
    rng=np.random.default_rng([seed,361])
    mean=x[:TRAIN].mean(0)
    std=x[:TRAIN].std(0).clip(min=1e-8)
    z=(x-mean)/std
    start=dict(w=rng.normal(0,.27,(6,12)),b=np.zeros(12),
               v=rng.normal(0,.16,12),c=np.zeros(1))
    seen=ids<TRAIN
    audit=np.flatnonzero(seen & ~old[ids])
    shuffled=rng.permutation(audit)
    valid=(~seen)&(~old[ids])
    records=[]
    for name in NAMES:
        mask=seen.copy()
        target=feedback.copy()
        if name=='starts':
            mask[audit]=False
        if name=='shuffle':
            target[audit]=feedback[shuffled]
        if name=='invert':
            target[audit]*=-1.
        net,curve=fit(z[ids[mask]],target[mask],start)
        pred=.025*(np.tanh(z[ids[valid]]@net['w']+net['b'])@net['v']+net['c'])
        sample=feedback[valid][pred>0]
        records.append(dict(**net,curve=curve,evidence=sample.sum(),changes=len(sample),
                            adopt=bool(len(sample) and sample.sum()>0)))
    return dict(mean=mean,std=std,shuffled_ids=ids[shuffled],
                **{k:np.stack([r[k] for r in records]) for k in records[0]})

def predict(model,x):
    z=(x-model['mean'])/model['std']
    return np.stack([.025*(np.tanh(z@w+b)@v+c) for w,b,v,c in
                    zip(*(model[k] for k in ('w','b','v','c')))],axis=1)
