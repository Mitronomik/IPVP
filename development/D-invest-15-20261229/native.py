"""D14 plans, forward and SGD preserved from 5851564eb8f72e066ca1a74603a30e84e0cb9857."""
import numpy as np
from prior.model import design, fwd
def plans(k,s):
    p=np.load(f'prior/net{s}.npz')
    w=[p['final'+str(i)] for i in range(6)]
    length=len(k)
    x=np.full_like(k,-1)
    def score(inds,d):
        return fwd(design(x[inds],d,.02,.1),w)[2][:,0]
    start=np.full((length,17),np.nan)
    pause=np.full((length,64),np.nan)
    n=np.full(length,17,'i1')
    for j in range(17):
        ids=np.flatnonzero(n==17)
        v=score(ids,0)
        start[ids,j]=v
        n[ids[v<=0]]=j
        if j<16:
            buy=ids[v>0];x[buy,j]=k[buy,j]
    t=np.where((n>0)&(n<17),65,0).astype('i1')
    for d in range(1,65):
        ids=np.flatnonzero(t==65)
        if not len(ids):break
        v=score(ids,d)
        pause[ids,d-1]=v
        t[ids[v>0]]=d
    return dict(n=n,t=t,archive=x,start=start,pause=pause)
def forward(w,x):
    hidden=np.tanh(np.einsum('ri,rij->rj',x,w[0])+w[1])
    return hidden,np.einsum('ri,rij->rj',hidden,w[2])+w[3]
def update(w,x,hidden,values,action,pay):
    e=(action[:,None]==np.arange(2))*(values-pay[:,None])
    delta=(1.-hidden**2)*np.einsum('rij,rj->ri',w[2],e)
    w[0]-=.025*x[:,:,None]*delta[:,None,:]
    w[1]-=.025*delta
    w[2]-=.025*hidden[:,:,None]*e[:,None,:]
    w[3]-=.025*e
def choose(v):
    return np.argmax(np.column_stack([v,np.zeros(len(v))]),axis=1).astype('i1')
def continuation(w,x,k,learn):
    """One independent clone of the original weights for each plan sequence."""
    z=[np.repeat(a,32,axis=0) for a in w]
    action=np.empty_like(k)
    for j in range(k.shape[1]):
        h,v=forward(z,x[:,j])
        assert np.isfinite(v).all()
        a=choose(v)
        action[:,j]=a
        if learn:
            pay=np.where(a<2,k[:,j]/4.-1.-.1,0.)
            update(z,x[:,j],h,v,a,pay)
    return action,z
