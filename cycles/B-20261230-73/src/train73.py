"""Estimate effects from paired B72 returns. Learn the veto on episode payouts."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-72'/'src'))
from train72 import (STORE as B72,B71,B70,B69,read,save,same,record,sub,filehash,
                     RUNS,HOLD,LAWS,HISTORY,T,SIZE,CAP,PRICE,REVIEW,
                     predict,view,external,resources,summary,values)
STORE = ROOT/'artifacts'
PROB = np.arange(101)/100
RAW = np.r_[-1.,np.arange(-100,101)/1000,1.]


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def fit(x,y,seed):
    """16 tanh units, sigmoid, binary cross entropy and Adam."""
    rng = np.random.default_rng(seed)
    w = dict(a=rng.normal(size=(6,16))*.35,b=np.zeros(16),
             c=rng.normal(size=(16,1))*.20,d=np.zeros(1))
    m,v = [{k:np.zeros_like(z) for k,z in w.items()} for _ in range(2)]
    loss = []
    step = 0
    for _ in range(20):
        total = 0.
        order = rng.permutation(len(x))
        for lo in range(0,len(order),1024):
            ix = order[lo:lo+1024]
            h = np.tanh(x[ix]@w['a']+w['b'])
            z = h@w['c']+w['d']
            target = y[ix,None]
            total += (np.logaddexp(0.,z)-z*target).sum()
            err = expit(z)-target
            dh = (err@w['c'].T)*(1-h*h)
            step += 1
            for key,grad in zip(('a','b','c','d'),(x[ix].T@dh,dh.sum(0),h.T@err,err.sum(0))):
                g = grad/len(ix)
                m[key] = .9*m[key]+.1*g
                v[key] = .999*v[key]+.001*g*g
                w[key] -= .004*m[key]/(1-.9**step)/(np.sqrt(v[key]/(1-.999**step))+1.e-8)
        loss.append(total/len(x))
    return dict(**w,loss=np.array(loss))


def probability(net,x):
    return expit(predict(net,x[...,:6])[...,0])


def select(grid,scores,can,returns):
    totals,counts = [],[]
    for cut in grid:
        buy = can&(scores>cut)
        ix = np.flatnonzero(buy.any(1))
        totals.append(returns[ix,buy[ix].argmax(1)].sum())
        counts.append(len(ix))
    return dict(grid=grid,totals=np.array(totals),counts=np.array(counts),
                cut=grid[[np.argmax(totals)]])


def inputs(k,w,ids):
    batches,mask,shuffled = [],[],[]
    label = w['now']!=-int(4*PRICE*REVIEW)
    for i,seen,ok,y in zip(ids,np.split(w['prefix'],4),np.split(w['valid'],4),np.split(label,4)):
        _,d = read(B71/f'train_{i}.zip')
        res = resources(i)
        train = np.arange(len(y))<len(y)*3//4
        rng = np.random.default_rng([7301,k,i])
        alt = y.copy()
        features = []
        for t in range(T):
            eligible = train&ok[:,t]
            alt[eligible,t] = rng.permutation(y[eligible,t])
            left = CAP-(seen[:,:t]>=0).sum(1)
            f,_ = view(res,d['x'],np.zeros(len(y),int),t,seen,d['hint'][:,t],left)
            features.append(f)
        batches.append(np.stack(features,axis=1))
        mask.append(train)
        shuffled.append(alt)
    return np.concatenate(batches),np.concatenate(mask),label,np.concatenate(shuffled)


def train(k,mode):
    parent = B72/f'fit_{k}.zip'
    h,w = read(parent)
    ids = h['train']
    assert ids==[i for i in RUNS if i!=k]
    assert h['parents']==[filehash(B71/f'train_{i}.zip') for i in ids]
    f,train,label,alt = inputs(k,w,ids)
    eligible = train[:,None]&w['valid']
    dev = f[~train]
    now,wait = np.stack([values(w,t,dev[:,t]) for t in range(T)],axis=1).transpose(2,0,1)
    can = w['valid'][~train]&(now>np.maximum(0,wait))
    gain = w['now'][~train]/4
    out = dict(train=train,eligible=eligible,effect=label,shuffled=alt,proposed=can)
    x = f[eligible][:,:6]
    for name,y in [('agent',label),('shuffle',alt)]:
        net = fit(x,y[eligible],73000+k)
        scores = probability(net,dev)
        chosen = select(PROB,scores,can,gain)
        record(out,name,dict(**net,**chosen))
    record(out,'raw',select(RAW,dev[:,:,1]/20,can,gain))
    seal(f'fit_{k}',out,dict(held=k,train=ids,parents=h['parents'],base=filehash(parent)),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    for k in RUNS:
        train(k,mode)
