"""Empirical twins from immutable D-invest-04 archives. R=habitual action."""
from pathlib import Path
import numpy as np
import json,hashlib
source=Path('../D-invest-04-20261228')
if not source.exists():source=Path('../metacritic')
SEEDS=(11,23,37)
OFFERS=np.array([[.04,.45,.0005],[.45,.04,.0005],[.45,.45,.0005],[.04,.04,.009]])
SYMBOLS=np.arange(-12,13)*.04
R=np.array([0,0,1,1])
A=np.array([0,1,0,1])
def rng(seed,k):return np.random.default_rng([2026122805,seed,k])
def save(name,**d):
    with open('raw/'+name+'.npz','xb') as f:np.savez_compressed(f,**d)
def load(name):
    with np.load('raw/'+name+'.npz') as u:return dict(u)
def validate():
    for path,h in json.load(open('inputs.json')).items():
        assert hashlib.sha256((source/path).read_bytes()).hexdigest()==h
def twin(seed,train):
    name=('training' if train else 'exam')+str(seed)
    with np.load(source/f'raw/{name}.npz') as u:
        m=u['moments']
        if train:m=m[:,0]
        jobs=u['jobs']
    n=m[...,0]
    means=m[...,1]/n
    prop=n[:,1,:]/n.sum(1)
    r=n.sum(1)/n.sum((1,2))[:,None]
    diff=means[:,1]-means[:,0]
    x=np.stack((2*prop-1,2*prop[:,::-1]-1,2*r-1,diff/.3,diff[:,::-1]/.3),axis=-1).reshape(-1,5)
    with np.load(source/f'raw/varied{seed}.npz') as u:
        a,b,c,d=[u['param'+str(i)] for i in range(4)]
    w=1/(1+np.exp(-np.log(prop/(1-prop))-(np.tanh(x@a+b)@c+d).reshape(-1,2)))
    pool=m[...,1].sum(1)/n.sum(1)
    varied=means[:,0]+w*diff
    strata=means[:,0]+n[:,1,:].sum(1)[:,None]/n.sum((1,2))[:,None]*diff
    g0,g1,gs=[v[:,0]-v[:,1] for v in [pool,varied,strata]]
    # [archive,hypothesis,query] centered conditional mean
    mu=np.zeros((len(n),2,4))
    mu[:,1,:]=(prop[:,R]-prop[:,A])*diff[:,A]
    truth=np.c_[g0,gs]
    loss=np.stack([(truth-g0[:,None])**2,(truth-g1[:,None])**2+.0006,np.full_like(truth,.005)],axis=2)
    return dict(jobs=jobs,means=means,prop=prop,r=r,weight=w,pool=pool,varied=varied,
                g0=g0,g1=g1,truth=truth,delta=g1-g0,mu=mu,loss=loss)
def start_input(delta,sig,cost):
    return np.column_stack((delta/.2,np.log(sig/.1),cost/.005))
def end_input(delta,query,sig,symbol):
    return np.stack(np.broadcast_arrays(delta/.2,2*R[query]-1,2*A[query]-1,
                                         np.log(sig/.1),symbol/.2),axis=-1)
def quantize(y):
    return np.clip(np.rint(y/.04),-12,12).astype(int)+12
