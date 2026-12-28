"""A two-stage empirical risk model using logged decisions only."""
import numpy as np
from pathlib import Path
import hashlib,json
ROOT=Path('../D-invest-05-20261228')
if not ROOT.exists():ROOT=Path('../selfcheck')
SEEDS=(101,202,303)
OLD=(11,23,37)
def validate():
    for path,h in json.load(open('inputs.json')).items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
def gen(seed,stage):return np.random.default_rng([2026122806,seed,stage])
def save(name,**d):
    with open('raw/'+name+'.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load('raw/'+name+'.npz') as u:return dict(u)
def initialize(g,first):
    sizes=[3 if first else 7,24,24,3 if first else 2]
    w=[]
    for i,j in zip(sizes,sizes[1:]):
        h=np.sqrt(6/(i+j))
        w.extend([g.uniform(-h,h,(i,j)),np.zeros(j)])
    return w
def forward(x,w):
    a=np.tanh(x@w[0]+w[1])
    b=np.tanh(a@w[2]+w[3])
    return a,b,b@w[4]+w[5]
def grad(x,w,action,y):
    a,b,u=forward(x,w)
    ix=np.arange(len(y))
    d=u[ix,action]-y
    t=np.zeros_like(u)
    t[ix,action]=d/len(y)
    h=(t@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return (d*d).mean()/2,[x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@t,t.sum(0)]
def step(w,m,v,gr,i):
    for j,g in enumerate(gr):
        m[j]=.9*m[j]+.1*g
        v[j]=.999*v[j]+.001*g*g
        w[j]-=.003*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1.e-8)
def first_x(q,h,c):
    return np.stack(np.broadcast_arrays(q.astype(float)*2-1,(h/48-.4)/.2,(c-.1)/.1),-1)
def end_x(q,h,r,y):
    # y contains losses of observed audit actions 0 and 1, missing values zero.
    present=(r[...,None]==2)|((r[...,None]==1)&(q[...,None]==np.arange(2)))
    rates=y/np.where(r[...,None]==2,64,128)
    return np.concatenate([first_x(q,h,.1)[...,:2],np.eye(3)[r],np.where(present,(rates-.4)/.2,0.)],-1)
def params(seed,stage):
    u=read(f'net{seed}_{stage}')
    return [u[f'final{i}'] for i in range(6)]
