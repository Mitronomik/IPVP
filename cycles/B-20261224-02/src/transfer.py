"""Finite test distribution. Integrate over both hidden modes and the noisy lamp."""
from itertools import product,combinations
import numpy as np
from scipy.special import expit
def cases(d,old=False):
    v=list(product(range(2),range(3),combinations(range(3),d),range(3) if old else range(3,6)))
    b,s,ids,o=zip(*v)
    b,s,o=map(np.array,(b,s,o))
    A=b[:,None]^np.array([[j in chosen for j in range(3)] for chosen in ids])
    return b,s,A,o

def ties(z):
    m=(z==np.max(z,axis=1,keepdims=True)).astype(float)
    return m/m.sum(1,keepdims=True)

def score(net,d=2,old=False,mask='',delay=0,cost=.03,q=.85,invert=False):
    b,s,A,o=cases(d,old)
    n=len(s);i=np.arange(n)
    l,h,_,_=net.before(b,s,A,o,mask,delay)
    pi=ties(expit(l)-[cost,cost,cost,0])
    pay=np.zeros((n,4))
    use=np.zeros((n,4,2))
    for j,k in product(range(4),range(2)):
        a=np.full(n,j)
        y=np.full(n,k)
        use[:,j,k]=ties(net.after(h,a,y,mask)[0])[:,1]
        for mode in (0,1):
            if j==3:prob=1-k
            else:prob=np.where((A[:,j] if mode else b)==k,q,1-q)
            pay[:,j]+=.5*prob*(.5+(.4 if mode^invert else -.4)*use[:,j,k])
    relevant=A!=b[:,None]
    info=(pi[:,:3]*relevant).sum(1)
    skip=pi[:,3]
    acc=(pay*pi).sum(1)
    assert np.abs(pay[:,:3][~relevant]-.5).max(initial=0)<1e-10
    assert np.max(np.abs(pay[:,3]-.5))<1e-10
    if mask=='response' or d==0:assert np.max(np.abs(acc-.5))<1e-10
    netpay=acc-cost*(1-skip)
    assert np.all(netpay<=.5+max(0,.4*(q-.5)-cost)*(d>0)+1e-10)
    r=dict(accuracy=acc.mean(),utility=netpay.mean(),info=info.mean(),skip=skip.mean(),
           repeat=pi[i,s].mean(),switch=(1-skip-pi[i,s]).mean(),
           wrong=(1-skip-info).mean())
    if d==1:
        repeat=relevant[i,s]
        r.update(good_repeat=info[repeat].mean(),good_change=info[~repeat].mean())
    if d==2:r['rare_A']=r['wrong']
    return r,dict(b=b,s=s,A=A,o=o,h=h,logit=l,action=pi,use=use,pay=pay)
def evaluate(net):
    primary,states=score(net)
    out={'primary':primary}
    for k,arg in dict(none=dict(d=0),single=dict(d=1),old_order=dict(old=True),all=dict(d=3),
                      costly=dict(cost=.17),noisy=dict(q=.65),delay=dict(delay=2),
                      hidden_b=dict(mask='background'),hidden_y=dict(mask='response'),
                      hidden_action=dict(mask='button'),reversal=dict(invert=True)).items():
        out[k]=score(net,**arg)[0]
    return out,states
