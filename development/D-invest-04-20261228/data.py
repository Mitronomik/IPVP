"""Generate aggregate observations from the previous frozen controllers.
A pack stores the joint terminal histogram by context/action and price/action counts.
"""
import numpy as np
from pathlib import Path
import itertools,json,hashlib
root=Path('../D-invest-03-20261228')
if not root.is_dir():root=Path('../revision')
seeds=(11,23,37)
def validate():
    for path,h in json.load(open('inputs.json')).items():
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h
def stream(seed,key):
    return np.random.default_rng([2026122804,seed,key])
def save(name,**d):
    with open('raw/'+name+'.npz','xb') as f:np.savez_compressed(f,**d)
def load(name):
    with np.load('raw/'+name+'.npz') as data:return dict(data)
def prior(seed):
    with np.load(root/f'raw/env{seed}.npz') as env:
        return dict(env)
def grid(train):
    vals=([.25,.5,.75],[-.32,-.16,0,.16,.32],[-.18,-.09,0,.09,.18],range(8)) if train else (
        [.375,.625],[-.375,0,.375],[-.135,0,.135],range(16))
    return np.array(list(itertools.product(range(3),*vals)))
def draw(seed,train):
    e=prior(seed)
    law=e['law'].sum(2).reshape(3,2,-1)
    np.testing.assert_allclose(law.sum(2),1,atol=2e-14,rtol=0)
    agent=1/(1+np.exp(-e['y'][[10,35]]))
    assert np.allclose(e['test'][[10,35]],[.02,.07])
    jobs=grid(train)
    n=8192 if train else 65536
    M=3 if train else 1
    rng=stream(seed,1 if train else 2)
    H=np.zeros((len(jobs),M,2,2,8,9),dtype=np.uint16)
    P=np.zeros((len(jobs),M,2,2,2),dtype=np.uint16)
    K=np.zeros((len(jobs),M))
    for i,(w,q,k,d,rep) in enumerate(jobs):
        K[i]=[k,rng.choice([-.32,-.16,0.,.16,.32]),k] if train else [k]
        for j,corr in enumerate(K[i]):
            for x in range(2):
                size=round(n*(q if x else 1-q))
                cheap=rng.binomial(size,.5+(2*x-1)*corr)
                fees=np.array([cheap,size-cheap])
                b=rng.binomial(fees,agent)
                P[i,j,x,:,0]=fees-b
                P[i,j,x,:,1]=b
                for a,m in enumerate(P[i,j,x].sum(0)):
                    H[i,j,x,a]=rng.multinomial(int(m),law[int(w),a]).reshape(8,9)
    assert np.array_equal(H.sum((-1,-2)),P.sum(3))
    assert np.all(H.sum((2,3,4,5))==n)
    assert H.sum((-1,-2)).min()>0
    return dict(jobs=jobs,H=H,P=P,K=K)
def permute(z,seed):
    # Number relabelled positive within each original [x,action,length,errors] cell.
    rng=stream(seed,3)
    h=z['H'][:,0].astype(np.int64)
    return np.array([rng.multivariate_hypergeometric(u.ravel(),int(u[1].sum()),method='marginals').reshape(u.shape) for u in h],np.uint16)
def moments(z,permutation=None):
    """Output axes task,pack,x,action,moment(n,sum Y,sum Y^2).
    Construct actual selected feedback. The learning code receives no latent fields."""
    h=z['H'].astype(float)
    obs=np.arange(9)[None,:]-.27*np.arange(1,9)[:,None]
    Y=obs[None,None,None,None,:,:]+(z['jobs'][:,3,None]*np.array([-1,1]))[:,None,:,None,None,None]
    out=[]
    for power in range(3):
        val=Y**power
        if permutation is None:
            out.append((h*val).sum((-1,-2)))
        else:
            assert h.shape[1]==1 and np.all(h[:,0]>=permutation)
            g=permutation[:,None]
            out.append(np.stack([((h-g)*val).sum((2,4,5)),(g*val).sum((2,4,5))],axis=2))
    ans=np.stack(out,axis=-1)
    assert ans[...,0].min()>0
    return ans
