"""Actions -1 stop, 0 strong, 1 weak, 2 neutral. Only acquired evidence updates the live rule."""
from fractions import Fraction
from functools import lru_cache
import numpy as np
from model import *

@lru_cache(None)
def prob(s,w):
    odds=Fraction(1,4)*Fraction(4)**int(s)*Fraction(13,7)**int(w)
    return odds/(1+odds)
POST=np.array([float(prob(s,w)) for s,w in STATES])
ENOUGH=np.array([[prob(s,w)>=bar for s,w in STATES] for bar in (Fraction(4,5),Fraction(9,10),Fraction(19,20))])
def dp():
    # The benchmark assumes independent errors. The strong sensor Blackwell-dominates both alternatives.
    v=stop_cost(POST)
    actions=np.full((7,169),-1,dtype='i1')
    for t in range(5,-1,-1):
        ix=np.flatnonzero(np.abs(STATES).sum(1)<=t)
        pos=.2+.6*POST[ix]
        cost=COST+pos*v[ix+13]+(1-pos)*v[ix-13]
        take=cost<stop_cost(POST[ix])
        actions[t,ix[take]]=0
        v[ix]=np.minimum(cost,stop_cost(POST[ix]))
    return actions
DP=dp()
def query(q,p,t,idx,neutral=False):
    if t==6:
        return np.full_like(idx,-1)
    val=q[t,idx]
    best=np.full_like(idx,2) if neutral else val.argmin(1)
    return np.where(stop_cost(p[idx])<=val[np.arange(len(idx)),best],-1,best)
def offers(d,env):
    err=d['err'].copy()
    if env=='copy':
        err[:,:,0]=err[:,0:1,0]
    if env=='shock':
        err[:,:,:2]=False
        err[:,0,0]=~d['law']
    kind=d['order'] if env!='neutral' else np.full_like(d['order'],2)
    rows=np.arange(N)[:,None,None]
    time=np.arange(6)[None,:,None]
    a=d['a']
    b=a^(kind!=2)
    ans=np.where(d['law'][:,None,None],b,a)^err[rows,time,kind]
    return a,b,ans,kind

def rollout(d,env,method,net=None):
    a,b,ans,kinds=offers(d,env)
    # Only the acquisition routine has access to ans.
    idx=np.full(N,BASE)
    seen=np.ones(N,bool)
    current=np.full((N,7),-1,dtype='i1')
    contact=np.full((N,6),-1,dtype='i1')
    obs=contact.copy()
    types=contact.copy()
    for t in range(7):
        rows=np.flatnonzero(seen)
        if not len(rows): break
        ids=idx[rows]
        if method=='net':
            live=choose(net['p'][ids])
            want=query(net['q'],net['p'],t,ids,env=='neutral')
        else:
            s=STATES[ids,0]
            if method=='fixed':
                live=np.zeros_like(s); want=np.full_like(s,-1)
            elif method=='first':
                live=s>0; want=np.full_like(s,0 if t==0 else -1)
            elif method=='two':
                live=s>=2; want=np.where(np.abs(s)>=2,-1,0)
            elif method=='dp':
                live=choose(POST[ids]); want=DP[t,ids]
            else: raise ValueError(method)
            if env=='neutral': want=np.full_like(s,-1)
        current[rows,t]=live
        if t==6: break
        seen[rows[want<0]]=False
        use=rows[want>=0]
        if not len(use): break
        available=kinds[use,t]
        selected=want[want>=0]
        assert (available==selected[:,None]).any(axis=1).all()
        slot=(available==selected[:,None]).argmax(1)
        contact[use,t]=slot
        types[use,t]=selected
        answer=ans[use,t,slot]
        obs[use,t]=answer
        rel=(answer!=a[use,t,slot]).astype(int)
        idx[use]+=STRIDE[selected]*(2*rel-1)
    return dict(current=current,contact=contact,obs=obs,types=types)

if __name__=='__main__':
    d=read('panel')
    for env in ['independent','copy','neutral','shock']:
        for method in ['fixed','first','two','dp']:
            save(env+'_'+method,**rollout(d,env,method))
        for rep in [1,2,3]:
            save(env+str(rep),**rollout(d,env,'net',read('net'+str(rep))))
