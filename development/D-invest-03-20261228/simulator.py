"""Generate outcomes only for selected actions. The learner sees histogram counts."""
from pathlib import Path
import numpy as np
from collections import defaultdict
import hashlib,json
root=Path('../D-invest-02-20261228')
if not root.exists():root=Path('../unseen')
seeds=(11,23,37)
R=(.20,0.,.28)
train=(np.arange(16)+.5)*.005
test=np.arange(41)/500
T,K,N=16,16,4096
def save(path,**data):
    with open(path,'xb') as f:np.savez_compressed(f,**data)
def validate():
    for name,h in json.loads(Path('inputs.json').read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
def model(seed):
    with np.load(root/f'raw/full{seed}.npz') as par:
        w=[par[f'final_{i}'] for i in range(6)]
    def logit(t,u,e,d):
        x=np.array([0,d/.05,1,-1,-1/3,4/3,t/7,np.log1p(u),np.log1p(e)])
        return (np.tanh(np.tanh(x@w[0]+w[1])@w[2]+w[3])@w[4]+w[5]).item()
    with np.load(root/'raw/world.npz') as data:
        assert tuple(data['index'][1742])==(6,26)
        assert tuple(data['archive'][26])==(0,2,7)
        pi={tuple(k):1/(1+np.exp(-logit(*k,0.))) for k in data['states']}
        duration=data['ps'][6]
        stable=data['pr'][26,1]
    return np.array([logit(0,0,0,d) for d in train]),np.array([logit(0,0,0,d) for d in test]),pi,duration,stable
def conditional(pi,q,first):
    # Mass at a given t conditional on surviving, with no length censoring yet
    active={(0,0,0,0):1.}
    out=np.zeros((2,8,9))
    for t in range(8):
        new=defaultdict(float)
        for (u,e,initial,errors),mass in active.items():
            b=first if t==0 else pi[t,u,e]
            for B,p,risk in ((0,1-b,.27),(1,b,q)):
                if not p:continue
                for err,rate in ((0,1-risk),(1,risk)):
                    k=(u+B*(1-err),e+B*err,initial if t else err,errors+err)
                    new[k]+=mass*p*rate
        for (_,_,initial,errors),mass in new.items():
            out[initial,t,errors]+=mass
        active=new
    return out
def prepare(seed):
    x,y,pi,dur,stable=model(seed)
    survival=dur@np.array([.15,.94])[:,None]**np.arange(8)
    length=survival-np.r_[survival[1:],0.]
    dist=np.zeros((3,2,2,8,9))
    for w,r in enumerate(R):
        for first in (0,1):
            for q,wt in [(.3,1-stable),(.3-r,stable/2),(.3+r,stable/2)]:
                dist[w,first]+=wt*conditional(pi,q,first)*length[None,:,None]
    np.testing.assert_allclose(dist.sum(axis=(2,4)),np.broadcast_to(length,(3,2,8)),rtol=0,atol=2e-14)
    dist/=dist.sum(axis=(2,3,4),keepdims=True)
    return x,y,dist
def sample(g,p,law):
    # Counts by fee, first action, first error, length minus one, total errors
    counts=np.empty((K,2,2,8,9),dtype=np.uint16)
    bs=g.binomial(N,p)
    for act,ns in enumerate((N-bs,bs)):
        counts[:,act]=g.multinomial(ns,law[act].ravel()).reshape(K,2,8,9)
    return counts
