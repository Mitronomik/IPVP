"""Duration experiment. Feedforward, gradients, Adam and terminal mapping from D-invest-07."""
import numpy as np
from pathlib import Path
import json,hashlib
PAIRS=[(71,41,101),(83,53,202),(97,67,303)]
DELAY=np.array([1,2,4,8,16,49])
def gen(s,k):return np.random.default_rng([2026122908,s,k])
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def params(n):return [n[f'final{i}'] for i in range(6)]
def old(seed,terminal=False):
    n=f'../D-invest-06-20261228/raw/net{seed}_0.npz' if terminal else f'../D-invest-07-20261229/raw/net{seed}.npz'
    assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==json.load(open('inputs.json'))[n]
    with np.load(n) as z:return params(z)
def init(g,actor):
    w=[]
    for i,j in [(5 if actor else 13,24),(24,24),(24,6 if actor else 1)]:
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
def sigmoid(z):return 1/(1+np.exp(-z))
def bce(x,w,y):
    a,b,u=fwd(x,w)
    obj=(np.logaddexp(0,u[:,0])-u[:,0]*y).mean()
    t=(sigmoid(u)-y[:,None])/len(x)
    h=(t@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return obj,[x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@t,t.sum(0)]
def encode(at,times,signal):
    ok=times>0
    return np.concatenate([at[:,None]/48,signal/12.8,(at[:,None]-times)*ok/16,ok],1)
def inputs(t,k,times,signal,predictor):
    n=len(t)
    at=np.minimum(t[:,None]+np.array([1,4,8]),48)
    h=np.broadcast_to(times[:,None,:],(n,3,4))
    delta=np.broadcast_to(signal[:,None,:],(n,3,4))
    x=encode(at.reshape(-1),h.reshape(-1,4),delta.reshape(-1,4))
    forecast=sigmoid(fwd(x,predictor)[2]).reshape(n,3)
    return np.column_stack((forecast,1-t/48,np.full(n,1-k/12)))
def append(times,signal,t,d):
    return np.column_stack((t,times[:,:3])),np.column_stack((d,signal[:,:3]))
