"""One three-place packet. All monetary arrays ending in 2 are in half units."""
from model import *
def sample(r,n,t):
    stable=r.integers(2,size=n,dtype='i1')
    coin=r.random((n,t-1))
    plus=r.integers(2,size=(n,t,3),dtype='i1')
    draws=2*r.integers(2,size=(n,t,3,4),dtype='i1')-1
    return dict(stable=stable,coin=coin,plus=plus,draws=draws)
def reset_path(d,risk):
    return (np.c_[d['stable'],d['coin']<risk].cumsum(1)%2).astype('i1')
def outcomes(d,regime):
    first=d['plus']
    choice=(first==1)&(first.cumsum(2)<=2)
    signs=np.where(regime[...,None,None],1,d['draws'])
    y2=(2*(signs*choice[...,None]).sum((2,3))-3).astype('i1')
    signal=np.stack([(signs[...,0]*(choice&(choice.cumsum(2)==j))).sum(2) for j in (1,2)],2).astype('i1')
    return y2,signal
def periodic(signal,g):
    n,t=signal.shape[:2];wait=np.zeros(n,int);mask=np.empty((n,t),bool)
    for j in range(t):
        m=wait==0;mask[:,j]=m
        wait=np.where(m,g*(signal[:,j].min(1)<0),wait-1)
    return mask
def calibration():
    d=sample(rng(0,13),2048,64)
    reg=reset_path(d,.06);y2,signal=outcomes(d,reg)
    masks=np.stack([periodic(signal,g) for g in range(17)])
    sums=(masks*y2).sum((1,2))
    save('cal',reg=reg,y2=y2,signal=signal,buy=masks,sums=sums,g=sums.argmax())
    write('calibration',[dict(wait=i,reward=s/(2*y2.size),rate=masks[i].mean(),selected=int(i==sums.argmax())) for i,s in enumerate(sums)])
