import numpy as np
from pathlib import Path
import json,hashlib
PAIRS=[(41,101),(53,202),(67,303)]
DELAY=np.array([1,2,4,8,16,49])
PREV=Path('../D-invest-06-20261228')
def gen(s,k):return np.random.default_rng([2026122907,s,k])
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def old(s,stage):
    n=f'raw/net{s}_{stage}.npz'
    assert hashlib.sha256((PREV/n).read_bytes()).hexdigest()==json.load(open('inputs.json'))[n]
    with np.load(PREV/n) as u:return [u[f'final{i}'] for i in range(6)]
def init(g):
    w=[]
    for i,j in [(8,24),(24,24),(24,6)]:
        h=np.sqrt(6/(i+j))
        w.extend([g.uniform(-h,h,(i,j)),np.zeros(j)])
    return w
def fwd(x,w):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return a,b,b@w[4]+w[5]
def policy(x,w):
    a,b,u=fwd(x,w)
    p=np.exp(u-u.max(-1,keepdims=True))
    return a,b,p/p.sum(-1,keepdims=True)
def grad(x,w,act,adv,batch):
    a,b,p=policy(x,w)
    p[np.arange(len(act)),act]-=1
    t=p*adv[:,None]/batch
    h=(t@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return [x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@t,t.sum(0)]
def step(w,m,v,gr,i):
    norm=np.sqrt(sum(np.sum(d*d) for d in gr))
    for j,g in enumerate(gr):
        g=g/max(1,norm/2)
        m[j]=.9*m[j]+.1*g
        v[j]=.999*v[j]+.001*g*g
        w[j]-=.003*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1.e-8)
    return norm
def terminal(q,h,native,alt,w):
    a=np.where(q,alt,native);b=np.where(q,native,alt)
    z=q*0.
    x=np.stack((q*2.-1,(h/48-.4)/.2,z,z,z+1,(a/64-.4)/.2,(b/64-.4)/.2),-1)
    return fwd(x,w)[-1].argmin(-1)
def start(n):
    x=np.zeros((n,8))
    x[:,6:]=1
    return x
def update(x,gap,t,k):
    return np.column_stack((gap/12.8,x[:,:2],np.ones(len(t)),x[:,3:5],1-t/48,1-k/12+np.zeros(len(t))))
