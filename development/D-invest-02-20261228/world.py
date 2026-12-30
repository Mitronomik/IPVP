"""Finite experiment. Posterior tables for the environment and oracle only."""
import numpy as np
from itertools import combinations_with_replacement
from math import comb
from pathlib import Path
H=8
S=np.arange(7)
F=np.array(list(combinations_with_replacement(range(11),3)))
C=np.array([.15,.94])
Q=np.array([.3,.1,.5]) # refreshed (marginal), persistent good, persistent bad
def binom(n,x,p):
    return comb(n,x)*p**x*(1-p)**(n-x)
def law(row):
    x,y,z=row
    k=1 if x==z else (3 if x==y or y==z else 6)
    b=np.array([binom(10,u,Q) for u in row])
    return [k*b[:,0].prod(), k*b[:,1:].mean(1).prod()]
LC=np.array([binom(6,s,C) for s in S])
LQ=np.array([law(f) for f in F])
PC=LC.mean(1)
PQ=LQ.mean(1)
IDX=np.array([(s,i) for s in S for i in range(len(F))])
PS=LC/LC.sum(1,keepdims=True)
PR=LQ/LQ.sum(1,keepdims=True)
MASS=PC[IDX[:,0]]*PQ[IDX[:,1]]
Z=np.array([(t,w,n-w) for t in range(H) for n in range(t+1) for w in range(n+1)])
start=np.array([sum(Z[:,0]<t) for t in range(H+1)])
sl=[slice(start[t],start[t+1]) for t in range(H)]
lookup={tuple(z):i for i,z in enumerate(Z)}
child=np.array([[lookup[t+1,w,f],lookup[t+1,w+1,f],lookup[t+1,w,f+1]] for t,w,f in Z if t<H-1])
def rates(ps,pr):
    surv=ps[:,None,:]*C**np.arange(H)[None,:,None]
    c=(surv*C).sum(2)/surv.sum(2)
    c[:,-1]=0
    base=np.c_[pr[:,0],pr[:,1]/2,pr[:,1]/2]
    lik=(1-Q)**Z[:,1:2]*Q**Z[:,2:3]
    b=(base@(lik*Q).T)/(base@lik.T)
    return c,b
CT,BT=rates(PS,PR)
def save(p,**fields):
    with Path(p).open('xb') as f:np.savez_compressed(f,**fields)
def state_features(idx,a,d):
    s,j=idx.T
    x=np.empty((len(idx),len(Z),9))
    x[:,:,0]=((np.asarray(a)-.27)/.05).reshape(-1,1)
    x[:,:,1]=0
    x[:,0,1]=np.asarray(d)/.05
    x[:,:,2]=((s-3)/3)[:,None]
    x[:,:,3:6]=(F[j,None,:]-3)/3
    x[:,:,6]=Z[:,0]/7
    x[:,:,7:]=np.log1p(Z[:,1:])
    return x
def backward(a,d,c,b,p=None):
    """p=None requests a belief-optimal policy. Training always passes p."""
    val=np.empty_like(b)
    gap=np.empty_like(b)
    for t in reversed(range(H)):
        i=sl[t]
        A=np.asarray(a).reshape(-1,1)
        B=b[:,i].copy()
        if t==0:B+=np.asarray(d).reshape(-1,1)
        if t<H-1:
            same,win,err=child[i].T
            A=A+c[:,t,None]*val[:,same]
            B+=c[:,t,None]*((1-b[:,i])*val[:,win]+b[:,i]*val[:,err])
        gap[:,i]=A-B
        val[:,i]=np.minimum(A,B) if p is None else A-p[:,i]*gap[:,i]
    return val,gap
def visit(c,b,p):
    occ=np.zeros_like(p)
    occ[:,0]=1.
    for t in range(H-1):
        i=sl[t]
        alive=occ[:,i]*c[:,t,None]
        on=alive*p[:,i]
        same,win,err=child[i].T
        occ[:,same]+=alive-on
        occ[:,win]+=on*(1-b[:,i])
        occ[:,err]+=on*b[:,i]
    return occ
if __name__=='__main__':
    save('raw/world.npz',archive=F,index=IDX,length=C,risk=Q,lc=LC,lq=LQ,ps=PS,pr=PR,
         mass=MASS,states=Z,child=child,continue_rates=CT,predictive_risks=BT)
