"""IPVP-D invest 15. Shared archive format, state encoding and deterministic inference."""
import numpy as np
from prior.model import save,read,write,rows
A=(277,293,307)
B=(317,331,347)
TAU=(128,24,56,88)
H=128
def gen(s,k):return np.random.default_rng([2026122915,s,k])
def trials(u,tau):
    return (u<np.where(np.arange(H)>=np.asarray(tau)[...,None],.7,.5)[...,None]).sum(-1).astype('i1')
def features():
    ch,new,old,age=np.indices((2,10,10,33))
    def feature(k):
        return (k<9,np.where(k==9,0,(k-4)/4))
    return np.stack((*feature(new),*feature(old),age/32,1.-2*ch),-1)
def lut(p):
    # finite input alphabet. Lookup saves repeated feedforward calls, contains no truth states
    x=features().reshape(-1,6)
    w=p[:,:48].reshape(-1,6,8)
    z=np.tanh(x@w+p[:,None,48:56])
    logit=np.einsum('ijk,ik->ij',z,p[:,56:64])+p[:,64,None]
    return logit.reshape(-1,2,100,33)
def rollout(logits,k,channels,allow):
    # k [cases,128], memory (K_recent,K_older) packed in base 10. 9 is absent
    r=len(logits);m=len(k)
    memory=np.full((r,m),99,dtype='i2');age=np.zeros_like(memory)
    out=np.empty((H,r,m),bool);ids=np.arange(r)[:,None]
    for j in range(H):
        buy=logits[ids,channels,memory,age]>0
        out[j]=buy
        memory=np.where(allow&buy,10*k[None,:,j]+memory//10,memory)
        age=np.where(buy,0,np.minimum(32,age+1))
    return out.transpose(1,2,0)
def units(actions,k):
    return np.where(actions,5*k-22,0).sum(-1,dtype=np.int32)
