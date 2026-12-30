"""Finite-horizon neural stopping by paired rollouts, reusing B71 episodes."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-71'/'src'))
from train71 import (STORE as B71,B70,B69,read,save,same,record,sub,filehash,
                     RUNS,HOLD,LAWS,HISTORY,T,SIZE,CAP,PRICE,REVIEW,
                     fit,predict,view,external,resources,summary,rollout)
STORE = ROOT/'artifacts'
CUTS = np.r_[np.arange(129)*.5,1.e6]  # last entry is the explicit ban


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def paired(d,res,probe):
    """Prefix on the no-revision path is common to all remaining options."""
    n = len(d['x'])
    seen = np.full((n,T),-1,dtype='i1')
    now = np.zeros((n,T))
    valid = np.zeros((n,T),bool)
    features = []
    left = np.full(n,CAP)
    for t in range(T):
        f,q = view(res,d['x'],np.zeros(n,int),t,seen,d['hint'][:,t],left)
        features.append(f)
        ok = left>=REVIEW
        valid[:,t] = ok
        past = dict(d,seen=seen)
        # Both suffixes take the same probe policy and start with the same budget.
        now[ok,t] = rollout(past,res,probe,t,ok,1)-rollout(past,res,probe,t,ok,0)
        ask = (left>0)&(external(probe,f,q)>0)
        seen[ask,t] = d['probe'][ask,t]
        left -= ask
    return np.stack(features,axis=1),valid,now,seen


def values(w,t,f):
    scores = predict(sub(w,'step'+str(t)),f)*SIZE
    if t==T-1:
        scores[:,1] = 0.
    return scores


def threshold(now,valid,immediate):
    totals = []
    for c in CUTS:
        act = valid&(immediate>c)
        ix = np.flatnonzero(act.any(1))
        totals.append(now[ix,act[ix].argmax(1)].sum())
    return np.array(totals)


def train(k,mode):
    parent = B71/f'fit_{k}.zip'
    h,base = read(parent)
    ids = [i for i in RUNS if i!=k]
    paths = [B71/f'train_{i}.zip' for i in ids]
    assert h['train']==ids and h['parents']==[filehash(p) for p in paths]
    probe = sub(base,'probe')
    rows = [paired(read(p)[1],resources(i),probe) for p,i in zip(paths,ids)]
    x,valid,now,seen = [np.concatenate(a) for a in zip(*rows)]
    out = dict(valid=valid,prefix=seen)
    record(out,'probe',probe)
    record(out,'prior',sub(base,'review'))
    wait = np.zeros_like(now)
    immediate = np.zeros_like(now)
    future = np.zeros(len(x))
    for t in reversed(range(T)):
        wait[:,t] = future
        target = np.column_stack((now[:,t],future))/SIZE
        ix = np.flatnonzero(valid[:,t])
        seed = 720000+k*10+t
        pad = np.random.default_rng(seed).choice(ix,(-len(ix))%256)
        batch = np.r_[ix,pad]
        w = fit(x[batch,t],target[batch],seed)
        record(out,'step'+str(t),w)
        score,option = values(out,t,x[:,t]).T
        immediate[:,t] = score
        # The continuation is chosen from observable predictions, never ex post.
        buy = valid[:,t]&(score>np.maximum(option,0))
        future = np.where(buy,now[:,t],future)
    for name,v in [('now',now),('wait',wait)]:
        out[name] = np.rint(v*4).astype('i2')
        assert np.array_equal(v,out[name]/4)
    totals = threshold(now,valid,immediate)
    out.update(totals=totals,cut=CUTS[[np.argmax(totals)]])
    seal(f'fit_{k}',out,dict(held=k,train=ids,parents=h['parents'],base=filehash(parent)),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    for k in RUNS:
        train(k,mode)
