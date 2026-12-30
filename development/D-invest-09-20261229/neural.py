"""D-invest-09. Adam, feedforward and terminal functions inherited from D08."""
import numpy as np
from pathlib import Path
import json, hashlib, csv
PAIRS=[(109,101),(127,202),(149,303)]
N=512
def gen(s,k):return np.random.default_rng([2026122909,s,k])
def artifact(name,stage=8):
    prefix={8:'D-invest-08-20261229',6:'D-invest-06-20261228'}[stage]
    key=f'../{prefix}/raw/{name}.npz'
    p=Path(key)
    if stage==8 and not p.exists():p=Path(f'../duration/raw/{name}.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.load(open('inputs.json'))[key]
    with np.load(p) as z:return dict(z)
def write(name,rows):
    with open('results/'+name+'.csv','x') as out:
        wr=csv.DictWriter(out,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def params(n):return [n[f'final{i}'] for i in range(6)]
def fwd(x,w):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return a,b,b@w[4]+w[5]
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
def obs(phase,delta):
    return np.concatenate([np.eye(4)[phase],delta[...,None]/12.8],axis=-1)
def init(g):
    w=[]
    for i,j in [(30,32),(32,32),(32,4)]:
        h=np.sqrt(6/(i+j))
        w.extend([g.uniform(-h,h,(i,j)),np.zeros(j)])
    return w
def loss(x,w,action,y):
    a,b,u=fwd(x,w)
    ix=(np.arange(len(x)),action)
    z=u[ix]
    obj=(np.logaddexp(0,z)-z*y).mean()
    t=np.zeros_like(u)
    t[ix]=(sigmoid(z)-y)/len(x)
    h=(t@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return obj,[x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@t,t.sum(0)]
