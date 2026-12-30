"""Potential signs. Prices and payouts are integers in eighths. rho2 = 2*rho."""
from model import *
def tape(r,n):
    return r.integers(0,2,(n,8),dtype='i1')*2-1,r.integers(0,4,(n,8,8),dtype='i1')
def paths(base,roll,rho2):
    # axes case, candidate, application
    return base[:,:,None]*np.cumprod(np.where(roll<(2-rho2[:,None,None]),-1,1),axis=2,dtype='i1')
def pay(base,future,h,c8,k):
    plus=(base==1)&(np.arange(8)<k[:,None])
    chosen=plus&(plus.cumsum(1)<=2)
    first=np.zeros((len(k),2),dtype='i1')
    rr,jj=np.nonzero(chosen)
    first[rr,chosen.cumsum(1)[rr,jj]-1]=future[rr,jj,0]
    revenue=(future*chosen[:,:,None]*(np.arange(8)<h[:,None,None])).sum((1,2))
    return (revenue*8-k*c8).astype('i2'),first
def train_offers(r,n):
    return r.choice([1,4,8],n).astype('i1'),r.choice([1,4,8],n).astype('i1')
def calibration(s):
    r=rng(s,13);n=4096
    rho2=r.choice([0,2],n).astype('i1')
    h,c=train_offers(r,n);base,u=tape(r,n)
    fut=paths(base,u,rho2)
    out=np.stack([pay(base,fut,h,c,np.full(n,j))[0] for j in range(9)],-1)
    return dict(rho2=rho2,h=h,c8=c,base=base,roll=u,reward8=out,fixed=out.sum(0).argmax())
K=np.arange(9)
M=2-(K+2)/2.**K
def values(A,c8):return A[:,None]*M-K*c8[:,None]/8.
def exact(rho2,h,c8):
    a=np.sum((rho2[:,None]/2.)**np.arange(1,9)*(np.arange(8)<h[:,None]),axis=1)
    return values(a,c8)
