"""Payoff regression for contingent plans with self-selected source history."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-73'/'src'))
from train73 import (STORE as B73,B72,B71,B70,B69,read,save,same,record,sub,filehash,
                     RUNS,HOLD,LAWS,HISTORY,T,SIZE,CAP,PRICE,REVIEW,
                     predict,view,external,resources)
from train71 import fit
STORE = ROOT/'artifacts'
N = 4096
P = (.995,.50)
CHECK = .95
PLANS = ('skip','direct','if_yes','if_no')


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def profile(res,x):
    n = len(x)
    f,_ = view(res,x,np.zeros(n,int),0,None,np.zeros(n),np.full(n,CAP))
    return f[:,[0,2,3,4]]


def features(base,s,n,agree):
    return np.column_stack((base,2.*s-1,(2.*agree-n)/(n+1),n/(n+4.),np.log1p(n-agree)/4))


def follow(res,probe,x,obs,test,buy):
    """Ordinary decisions after the initial plan. Only paid observations enter."""
    left = CAP-test.astype(int)-REVIEW*buy
    seen = np.full(obs.shape,-1,dtype='i1')
    give = np.zeros(obs.shape,bool)
    hint = np.full(len(x),res[2][0].mean())
    for t in range(T):
        f,q = view(res,x,buy.astype(int),t,seen,hint,left)
        ask = (left>0)&(external(probe,f,q)>0)
        left -= ask
        seen[ask,t] = obs[ask,t]
        give[:,t] = q[np.arange(len(x)),np.where(ask,2-seen[:,t],0)]>=.75
    return seen,give,CAP-left


def simulator(i,res):
    _,old = read(B69/f'fit_{i}.zip')
    good = old['state'][np.arange(len(old['times']))[:,None],old['times']]>0
    reliable = (old['code'][good]>0).mean()
    rng = np.random.default_rng([7400,i])
    x,z = np.indices((2,2,N))[:2].reshape(2,-1)
    flip = rng.random((len(x),T))<np.where(x[:,None]==0,.01,.18)
    flip[:,0] = rng.random(len(x))<.5
    state = np.cumsum(flip,1)%2
    rate = np.where(z[:,None],np.where(state,reliable,.5),res[3][x,None])
    obs = (rng.random(rate.shape)<rate).astype('i1')
    hits = rng.binomial(SIZE,rate)
    return x,obs,hits


def payoff(res,probe,sim):
    x,obs,hits = sim
    table = np.empty((2,2,2,2))
    for a,b in np.ndindex(2,2):
        _,give,spend = follow(res,probe,x,obs,np.full(len(x),a),np.full(len(x),b))
        net = (give*(4*hits-3*SIZE)).sum(1)-PRICE*spend
        table[:,:,a,b] = net.reshape(2,2,N).mean(2)
    return table


def examples(i,res,table):
    rng = np.random.default_rng([7401,i])
    # Each example belongs to a fresh simulated source with n historical checks.
    m = 16384
    x = rng.integers(2,size=m)
    z = rng.integers(2,size=m)
    reliability = rng.choice(P,m)
    n = rng.choice([0,1,2,3,4,5,6,8,10,12,16,24,32,48,63],m)
    match = reliability*CHECK+(1-reliability)*(1-CHECK)
    agree = rng.binomial(n,match)
    signal = z^(rng.random(m)>=reliability)
    check = z^(rng.random(m)>=CHECK)
    f = features(profile(res,x),signal,n,agree)
    pay = np.column_stack((table[x,z,0,1],table[x,z,1,check],table[x,z,1,1-check]))
    return f,(pay-table[x,z,0,0,None])/SIZE


def train(mode):
    source = {i:resources(i) for i in RUNS}
    tapes = {i:simulator(i,source[i]) for i in RUNS}
    for k in RUNS:
        ids = [i for i in RUNS if i!=k]
        parent = B71/f'fit_{k}.zip'
        h,base = read(parent)
        assert h['train']==ids
        probe = sub(base,'probe')
        tables = [payoff(source[i],probe,tapes[i]) for i in ids]
        data = [examples(i,source[i],v) for i,v in zip(ids,tables)]
        f,y = [np.vstack(a) for a in zip(*data)]
        net = fit(f,y,74000+k)
        out = dict(table=np.stack(tables))
        record(out,'net',net)
        record(out,'probe',probe)
        seal(f'fit_{k}',out,dict(held=k,train=ids,probe=filehash(parent),
             base=[filehash(B69/f'fit_{i}.zip') for i in ids],
             models=[filehash(B70/f'fit_{i}_{a}.zip') for i in RUNS for a in HISTORY if i!=k]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    train(mode)
