"""Learn probe value and the value of triggering a paid #70 revision."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-70'/'src'))
from train70 import (B69,STORE as B70,read,save,same,record,sub,filehash,decode,
                     RUNS,HOLD,LAWS,HISTORY,COPIES)
STORE = ROOT/'artifacts'
T,SIZE,CAP,PRICE,REVIEW = 8,16,8,.25,2
N = 8192


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def resources(k):
    # Cache for the simulator. The controller receives only its current forecasts.
    cache,signals = [],[]
    for tag in HISTORY:
        _,d = read(B70/f'fit_{k}_{tag}.zip')
        if not cache:
            cache.append(decode(sub(d,'old'))[1:])
        cache.append(decode(sub(d,COPIES[d['choice'][0]]))[1:])
        rate = np.array([d['y'][d['x']==j].mean() for j in (0,1)])
        centered = d['y']-rate[d['x'],None]
        signals.append((centered[:,1:]*centered[:,:-1]).ravel())
    trans = np.stack([t for t,e in cache])
    emit = np.stack([e for t,e in cache])
    return trans,emit,np.stack(signals),rate


def summary(rng,signals,n):
    # One random adjacent pair from each of 256 draws of an old episode.
    result = np.empty((n,T,2))
    for j in range(T):
        ix = rng.integers(signals.shape[1],size=(n,256))
        result[:,j] = signals[:,ix].mean(2).T
    return result


def view(res,x,model,t,seen,hint,left):
    trans,emit,_,_ = res
    p,a,b = trans[model,x].T
    e0,e1 = emit[model].T
    for j in range(t):
        result = seen[:,j]
        q = (1-p)*e0+p*e1
        p = np.where(result<0,p,np.where(result>0,p*e1/q,p*(1-e1)/(1-q)))
        p = (1-p)*a+p*b
    q = (1-p)*e0+p*e1
    yes = e0+(e1-e0)*p*e1/q
    no = e0+(e1-e0)*p*(1-e1)/(1-q)
    features = np.column_stack((2.*x-1,20*hint,5*(q-.75),5*(yes-q),5*(q-no),
                                left/CAP,np.full(len(x),(T-t)/T)))
    return features,np.column_stack((q,yes,no))


def predict(w,x):
    return np.tanh(x@w['a']+w['b'])@w['c']+w['d']


def fit(x,y,seed):
    rng = np.random.default_rng(seed)
    w = dict(a=rng.normal(size=(x.shape[1],24))*.22,b=np.zeros(24),
             c=rng.normal(size=(24,y.shape[1]))*.10,d=np.zeros(y.shape[1]))
    m,v = [{k:np.zeros_like(z) for k,z in w.items()} for _ in range(2)]
    step,loss = 0,[]
    for _ in range(40):
        total = 0.
        for ix in rng.permutation(len(x)).reshape(-1,256):
            h = np.tanh(x[ix]@w['a']+w['b'])
            err = h@w['c']+w['d']-y[ix]
            total += (err**2).sum()
            dh = (err@w['c'].T)*(1-h*h)
            step += 1
            for key,grad in zip(('a','b','c','d'),(x[ix].T@dh,dh.sum(0),h.T@err,err.sum(0))):
                g = grad/len(ix)
                m[key] = .9*m[key]+.1*g
                v[key] = .999*v[key]+.001*g*g
                w[key] -= .003*m[key]/(1-.9**step)/(np.sqrt(v[key]/(1-.999**step))+1.e-8)
        loss.append(total/y.size)
    return dict(**w,loss=np.array(loss))


def external(w,features,forecasts):
    # Joint expected payouts on success and failure of a prospective probe.
    # No immediate gain is possible if neither outcome changes issuance.
    give = (forecasts>=.75).astype(float)
    change = give[:,1:]-give[:,:1]
    return (predict(w,features)*change).sum(1)-PRICE/SIZE


def simulate(k,res):
    _,old = read(B69/f'fit_{k}.zip')
    good = old['state'][np.arange(len(old['times']))[:,None],old['times']]>0
    reliable = (old['code'][good]>0).mean()
    rng = np.random.default_rng([7100,k])
    x = rng.integers(2,size=N,dtype='i1')
    start = rng.integers(T+1,size=N,dtype='i1')
    on = np.arange(T)>=start[:,None]
    flip = rng.random((N,T))<np.where(x[:,None]==0,.01,.18)
    flip[:,0] = rng.random(N)<.5
    g = np.cumsum(flip,1)%2
    rate = np.where(on,np.where(g,reliable,.5),res[3][x,None])
    probe = (rng.random(rate.shape)<rate).astype('i1')
    hits = rng.binomial(SIZE,rate).astype('i1')
    hints = summary(rng,res[2],N)
    hint = np.where(on,hints[:,:,0],hints[:,:,1])
    # Random exploration histories before a uniformly drawn decision time.
    at = rng.integers(T,size=N,dtype='i1')
    seen = np.where((rng.random((N,T))<.55)&(np.arange(T)<at[:,None]),probe,-1).astype('i1')
    buy = rng.random(N)<.5
    return dict(x=x,start=start,probe=probe,hits=hits,hint=hint,at=at,seen=seen,buy=buy)


def probe_data(d,res):
    feats,targets = [],[]
    for t in range(T):
        ix = d['at']==t
        prev = d['seen'][ix]
        left = CAP-(prev>=0).sum(1)
        paid = d['buy'][ix]&(left>REVIEW)
        model = np.where(paid,1+(d['start'][ix]>t),0)
        f,_ = view(res,d['x'][ix],model,t,prev,d['hint'][ix,t],left-REVIEW*paid)
        y = 4.*d['hits'][ix,t]/SIZE-3
        targets.append(np.column_stack((d['probe'][ix,t],1-d['probe'][ix,t]))*y[:,None])
        feats.append(f)
    return np.vstack(feats),np.vstack(targets)


def rollout(d,res,probe,t,ix,buy):
    seen = d['seen'][ix].copy()
    left = CAP-(seen>=0).sum(1)-REVIEW*buy
    model = np.where(buy,1+(d['start'][ix]>t),0)
    net = np.full(ix.sum(),-PRICE*REVIEW*buy)
    for j in range(t,T):
        f,q = view(res,d['x'][ix],model,j,seen,d['hint'][ix,j],left)
        ask = (left>0)&(external(probe,f,q)>0)
        seen[ask,j] = d['probe'][ix,j][ask]
        left -= ask
        give = q[np.arange(len(q)),np.where(ask,2-seen[:,j],0)]>=.75
        net += give*(4.*d['hits'][ix,j]-3*SIZE)-PRICE*ask
    return net


def review_data(d,res,probe):
    features,ret = [],[]
    for t in range(T):
        remain = CAP-(d['seen']>=0).sum(1)
        ix = (d['at']==t)&(remain>=REVIEW)
        f,_ = view(res,d['x'][ix],np.zeros(ix.sum(),int),t,d['seen'][ix],d['hint'][ix,t],remain[ix])
        values = [rollout(d,res,probe,t,ix,buy) for buy in (0,1)]
        features.append(f)
        ret.append(np.column_stack(values))
    return np.vstack(features),np.vstack(ret)


def train(mode):
    resources_by_run = {k:resources(k) for k in RUNS}
    tapes = {}
    for k,res in resources_by_run.items():
        d = simulate(k,res)
        tapes[k] = d
        seal(f'train_{k}',d,dict(run=k,parents=[filehash(B70/f'fit_{k}_{s}.zip')
                         for s in HISTORY]),mode)
    for held in RUNS:
        ids = [k for k in RUNS if k!=held]
        xy = [probe_data(tapes[k],resources_by_run[k]) for k in ids]
        x,y = [np.vstack(v) for v in zip(*xy)]
        probe = fit(x,y,held+50)
        pairs = [review_data(tapes[k],resources_by_run[k],probe) for k in ids]
        x,returns = [np.vstack(v) for v in zip(*pairs)]
        # Pad by resampling the last partial batch using a fixed generator.
        pad = np.random.default_rng([7101,held]).integers(len(x),size=(-len(x))%256)
        full = np.r_[np.arange(len(x)),pad]
        review = fit(x[full],(returns[full,1:]-returns[full,:1])/SIZE,held+150)
        out = dict(returns=returns,pad=pad)
        record(out,'probe',probe)
        record(out,'review',review)
        seal(f'fit_{held}',out,dict(held=held,train=ids,
             parents=[filehash(STORE/f'train_{k}.zip') for k in ids]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    train(mode)
