"""D-invest-22. Environment, immutable policy bank and observation-only statistics."""
from pathlib import Path
import numpy as np
from common import lut,save,read,write,rows,H
from operators17 import compile_net,check
OLD=Path('../invest19')
if not OLD.exists():OLD=Path('../D-invest-19-20261229')
SEEDS=(11,23,37,41,53)
TEST=range(501,513)
COST=.005
def rng(b,k):return np.random.default_rng([2026123022,b,k])
def sig(x):
    f,c,o,r,b,l,h=map(int,x)
    if f==34 or o==34:return None
    return bytes([f,c,o]+[h if i*r+(4-r)*j>=b else l for i in range(9) for j in range(9)])
def excluded():
    keys=set()
    for s in range(421,433):
        with np.load(OLD/f'raw/X{s}.npz') as u:
            keys.update(sig(x) for x in u['genes'][5:].reshape(-1,7))
    return keys
def bank(b,n,seen):
    g=rng(b,1);out=[]
    while len(out)<6*n:
        x=np.column_stack([g.integers(1,34,4096),np.full(4096,34),g.integers(1,34,4096),
            g.integers(5,size=4096),g.integers(9,24,4096),g.choice([8,12,16,24,32,33],4096),g.choice([1,2,4,8],4096)])
        for y in x:
            k=sig(y)
            if k not in seen:
                seen.add(k);out.append(y)
                if len(out)==6*n:break
    return np.array(out,'u1').reshape(n,6,7)
def compile_all(genes):
    x=genes.reshape(-1,7)
    weights=np.stack(list(map(compile_net,x)));gaps=[]
    for j in range(0,len(x),64):
        z=lut(weights[j:j+64]);check(z,x[j:j+64])
        mask=z>0
        gaps.append(np.where(mask.any(3),mask.argmax(3)+1,H+1).astype('u1'))
    return weights.reshape(*genes.shape[:2],65),np.concatenate(gaps).reshape(*genes.shape[:2],2,100)
def worlds(b,stream,n,size):
    g=rng(b,stream)
    t=np.full((n,size),128,'i2');t[:,4*size//5:]=g.integers(16,97,(n,size//5))
    k=np.empty((n,size,H),'i1')
    for j in range(0,n,64):
        q=np.where(np.arange(H)>=t[j:j+64,:,None],.7,.5)
        k[j:j+64]=(g.random((*q.shape,8))<q[...,None]).sum(3)
    return t,k
def actions(gaps,k):
    # Execute exact first-hit schedule of the verified neural sign table.
    n,c=gaps.shape[:2];m=k.shape[1]
    result=np.empty((n,c,2,m,H),bool)
    ids=np.arange(n)[:,None,None];net=np.arange(c)[None,:,None]
    for ch in range(2):
        mem=np.full((n,c,m),99,'i2')
        next_at=gaps[ids,net,ch,mem].astype('i2')-1
        for j in range(H):
            buy=next_at==j
            result[:,:,ch,:,j]=buy
            if ch==0:mem=np.where(buy,10*k[:,None,:,j]+mem//10,mem)
            next_at=np.where(buy,j+gaps[ids,net,ch,mem].astype('i2'),next_at)
    return np.packbits(result,axis=-1)
def observe(k,packed):
    # Output per trajectory and quarter. Only purchased rewards/counts leave this function.
    acts=np.unpackbits(packed,axis=-1)
    shape=(*packed.shape[:-1],4,32)
    reward=acts.astype('i2')*(5*k[:,None,None,:,:].astype('i2')-22)
    return np.stack([reward.reshape(shape).sum(-1),acts.reshape(shape).sum(-1)],-1).astype('i2')
def gather(k,p):
    return np.concatenate([observe(k[j:j+32],p[j:j+32]) for j in range(0,len(k),32)])
def rawtotal(obs):return obs[...,0].sum((-1,-2,-3))
def money(obs):return rawtotal(obs)/(40*obs.shape[3])
def features(obs):
    a=obs[:,:,:,:,:,0]/20
    b=obs[:,:,:,:,:,1].astype(float)
    pay=a.sum(-1);cnt=b.sum(-1)
    base=[pay.mean(-1),pay.std(-1),cnt.mean(-1),cnt.std(-1),(pay==0).mean(-1),
          (pay>0).mean(-1),pay.min(-1),pay.max(-1)]
    parts=[np.stack(base,-1),a.mean(-2),b.mean(-2)]
    return np.concatenate([np.full((*a.shape[:2],1),1/a.shape[3]),
                           np.concatenate(parts,-1).reshape(*a.shape[:2],-1)],-1)
def sample(b,k,n,gaps):
    t,w=worlds(b,k,len(gaps),n)
    p=np.concatenate([actions(gaps[j:j+64],w[j:j+64]) for j in range(0,len(w),64)])
    return dict(tau=t,k=w,bits=p),gather(w,p)
