"""Predict a reading from the observed lag history. No simulator state or phase labels."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'B-20261228-21/src'))
from neural import Adam

STEPS,BATCH=1500,256

def encode(t,y,now,width):
    # Passage of time measured backwards from each proposed timestamp.
    # A missing observation sets neither channel. Zero is itself an observation.
    n=len(t)
    offsets=now[:,None]-t-1
    indices=np.where(t>=0,offsets+y.astype(np.int32)*width,2*width)
    z=np.zeros((n,2*width+1))
    z[np.arange(n)[:,None],indices]=1.
    return z[:,:-1]

def start(rng,width):
    return dict(w=rng.normal(0,.045,(2*width,16)),b=np.zeros(16),
                v=rng.normal(0,.15,16),c=np.array([-2.]))

def learn(net,x,target,optim,lr):
    h=np.tanh(x@net['w']+net['b'])
    z=h@net['v']+net['c']
    d=(expit(z)-target)/len(x)
    dh=d[:,None]*net['v']*(1-h*h)
    grad=dict(w=x.T@dh+2.e-5*net['w'],b=dh.sum(0),v=h.T@d+2.e-5*net['v'],c=np.array([d.sum()]))
    optim.step(net,grad,lr)
    return np.mean(np.logaddexp(0,z)-target*z)

def train(seed,width,samples):
    rng=np.random.default_rng([seed,391])
    base=start(rng,width)
    nets=[{k:v.copy() for k,v in base.items()} for _ in range(2)]
    opts=[Adam(),Adam()]
    curve=[]
    for i,(t,y,now,target) in enumerate(samples):
        x=encode(t,y,now,width)
        shuffled=target[rng.permutation(len(x))]
        lr=.012*(1-.8*i/STEPS)
        curve.append([learn(m,x,b,opt,lr) for m,b,opt in zip(nets,[target,shuffled],opts)])
    return nets,np.array(curve)

def forecast(net,t,y,candidates):
    n,k=candidates.shape
    # Sparse equivalent of encode(...) @ w. Never reads unobserved values.
    width=len(net['w'])//2
    offset=candidates[:,:,None]-t[:,None,:]-1
    idx=offset+y[:,None,:].astype(np.int32)*width
    h=np.tanh(net['w'][idx].sum(axis=2)+net['b'])
    return expit(h@net['v']+net['c'])
