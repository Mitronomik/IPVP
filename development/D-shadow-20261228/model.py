"""D-shadow-01. Training and policy extraction. Only sampled outcomes and actions are fitted."""
from pathlib import Path
import numpy as np
import platform, json
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
OUT=ROOT/'results'
COST=.025
M=131072
N=16384
DEPTH=6
# Index states by (s + 6) * 13 + (w + 6).
STATES=np.array([(s,w) for s in range(-6,7) for w in range(-6,7)],dtype=int)
X=STATES/3
BASE=84
STRIDE=np.array([13,1,0])
def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))
def save(name,**d):
    RAW.mkdir(exist_ok=True)
    with (RAW/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f,**d)
def read(name):
    with np.load(RAW/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)

def training(rep):
    g=rng(161000+rep)
    # A and B have opposite predictions for the task sent to the live system.
    a=g.integers(2,size=M,dtype='u1')
    y=a^(g.random(M)<.2)
    kind=g.choice(3,(M,6),p=[.55,.30,.15]).astype('u1')
    err=g.random(kind.shape)<np.array([.20,.35,.20])[kind]
    # The observed bit is encoded relative to prediction A.
    obs=(((y!=a)[:,None] & (kind!=2)) ^ err).astype('u1')
    save('train'+str(rep),a=a,y=y,kind=kind,obs=obs)
    return a,y,kind,obs

def fit(r,x,total,counts,h,steps,bce=False):
    """Exact grouped empirical losses up to an additive constant in MSE."""
    width=counts.shape[1]
    params=[r.normal(0,.5,(2,h)),r.normal(0,.15,h),r.normal(0,.12,(h,width)),np.zeros(width)]
    m,v=([np.zeros_like(p) for p in params] for _ in range(2))
    n=counts.sum()
    trace=np.empty(steps)
    for k in range(1,steps+1):
        a,b,c,d=params
        hidden=np.tanh(x@a+b)
        val=hidden@c+d
        if bce:
            trace[k-1]=(counts*np.logaddexp(0,val)-total*val).sum()/n
            delta=(counts/(1+np.exp(-val))-total)/n
        else:
            avg=total/np.maximum(counts,1)
            trace[k-1]=(counts*(val-avg)**2).sum()/n
            delta=2*(val*counts-total)/n
        dh=(delta@c.T)*(1-hidden**2)
        grads=[x.T@dh,dh.sum(0),hidden.T@delta,delta.sum(0)]
        for j,g in enumerate(grads):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            params[j]-=.01*(m[j]/(1-.9**k))/(np.sqrt(v[j]/(1-.999**k))+1e-8)
    assert np.isfinite(trace).all()
    return dict(zip(['a','b','c','d','trace'],params+[trace]))
def apply(net,x):
    return np.tanh(x@net['a']+net['b'])@net['c']+net['d']
def choose(p):
    return p>.75
def stop_cost(p):
    return np.minimum(p,3*(1-p))

def train(rep):
    a,y,kind,obs=training(rep)
    states=np.column_stack([np.full(M,BASE),BASE+np.cumsum(STRIDE[kind]*(2*obs.astype(int)-1),axis=1)])
    r=rng(162000+rep)
    count=np.bincount(states.ravel(),minlength=169)
    total=np.bincount(states.ravel(),np.repeat(a!=y,7),minlength=169)
    valid=count>0
    net=fit(r,X[valid],total[valid,None],count[valid,None],16,2000,True)
    p=1/(1+np.exp(-apply(net,X)[:,0]))
    params={'p_'+k:v for k,v in net.items()}
    continuation=np.empty((6,169,3))
    support=np.empty_like(continuation,dtype='i4')
    targets=np.empty_like(continuation)
    V=stop_cost(p)
    for t in range(5,-1,-1):
        outcome=COST+V[states[:,t+1]]
        idx=3*states[:,t]+kind[:,t]
        counts=np.bincount(idx,minlength=507).reshape(-1,3)
        sums=np.bincount(idx,outcome,minlength=507).reshape(-1,3)
        seen=counts.sum(1)>0
        q=fit(r,X[seen],sums[seen],counts[seen],32,1800)
        params.update({str(t)+'_'+k:v for k,v in q.items()})
        continuation[t]=apply(q,X)
        support[t]=counts
        targets[t]=sums
        V=np.minimum(stop_cost(p),continuation[t].min(1))
    save('net'+str(rep),**params,p=p,q=continuation,support=support,target_sums=targets)
    print('fit',rep,'complete',flush=True)

def panel():
    g=rng(163001)
    law=g.random(N)<.2
    order=np.argsort(g.random((N,6,3)),axis=2).astype('u1')
    a=g.integers(2,size=(N,6,3),dtype='u1')
    err=g.random((N,6,3))<np.array([.2,.35,.2])
    live=g.integers(2,size=N,dtype='u1')
    save('panel',law=law,order=order,a=a,err=err,live_A=live,y=live^law)
if __name__=='__main__':
    RAW.mkdir(exist_ok=True)
    with (RAW/'runtime.json').open('x') as out:
        json.dump(dict(python=platform.python_version(),numpy=np.__version__,machine=platform.machine(),
                       train=[161001,161002,161003],init=[162001,162002,162003],panel=163001),out,indent=2)
    for rep in [1,2,3]:
        train(rep)
    panel()
