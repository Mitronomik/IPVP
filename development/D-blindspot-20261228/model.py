"""One shared GRU. Predictor at t uses only history strictly before t.
GRU equations and Adam adapted from D-doubt-01 in this repository.
"""
import numpy as np
from pathlib import Path
RAW=Path('raw')
D=24
K=18
SEEDS=(11,23,37)
FEE=np.array([0.,.04,.04])

def save(name,**d):
    with (RAW/(name+'.npz')).open('xb') as f:np.savez_compressed(f,**d)
def load(name):
    with np.load(RAW/(name+'.npz')) as z:return dict(z)
def init(seed):
    g=np.random.default_rng(seed)
    def x(a,b):
        s=np.sqrt(6/(a+b))
        return g.uniform(-s,s,(a,b))
    return [np.hstack([x(K+D,D),x(K+D,D)]),np.zeros(2*D),x(K+D,D),np.zeros(D),x(D,9),np.zeros(9)]
def sig(v):return 1/(1+np.exp(-v))
def step(h,code,w):
    gates=sig(w[0][code]+h@w[0][K:]+w[1])
    z,r=gates[:,:D],gates[:,D:]
    hr=h*r
    n=np.tanh(w[2][code]+hr@w[2][K:]+w[3])
    return h+z*(n-h),(code,h,z,r,hr,n)
def cost_grad(encoded,w):
    T,N=encoded.shape
    h=np.zeros((N,D))
    tape=[]
    for c in encoded:
        h,values=step(h,c,w)
        tape.append(values)
    H=np.array([a[1] for a in tape]).reshape(T*N,D)
    rows=np.arange(T*N)
    heads=encoded.ravel()//2
    y=encoded.ravel()%2
    logits=(H@w[4]+w[5])[rows,heads]
    loss=np.logaddexp(0.,logits*(1.-2.*y)).mean()
    q=np.zeros((T*N,9))
    q[rows,heads]=(sig(logits)-y)/(T*N)
    d=[np.zeros_like(p) for p in w]
    d[4]=H.T@q;d[5]=q.sum(0)
    immediate=(q@w[4].T).reshape(T,N,D)
    prev=np.zeros_like(h)
    # Backpropagate from the following steps before adding current forecast loss.
    for (c,h,z,r,hr,n),now in zip(tape[::-1],immediate[::-1]):
        dn=prev*z*(1-n*n)
        drh=dn@w[2][K:].T
        dg=np.hstack([prev*(n-h)*z*(1-z),drh*h*r*(1-r)])
        one=np.eye(K)[c]
        d[2][:K]+=one.T@dn;d[2][K:]+=hr.T@dn;d[3]+=dn.sum(0)
        d[0][:K]+=one.T@dg;d[0][K:]+=h.T@dg;d[1]+=dg.sum(0)
        prev=now+prev*(1-z)+drh*r+dg@w[0][K:].T
    return loss,d
class Adam:
    def __init__(self,w):
        self.w=w;self.t=0
        self.m=[np.zeros_like(p) for p in w]
        self.v=[np.zeros_like(p) for p in w]
    def update(self,ds):
        self.t+=1
        norm=sum(np.sum(d*d) for d in ds)**.5
        assert np.isfinite(norm)
        for i,d in enumerate(ds):
            d=d/max(1,norm)
            self.m[i]=.9*self.m[i]+.1*d
            self.v[i]=.999*self.v[i]+.001*d*d
            self.w[i]-=.006*(self.m[i]/(1-.9**self.t))/(np.sqrt(self.v[i]/(1-.999**self.t))+1e-8)
        return norm
def weights(s):
    data=load(f'net_{s}')
    return [data[f'w{i}'] for i in range(6)]
