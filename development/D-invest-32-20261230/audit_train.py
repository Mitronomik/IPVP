"""Recover the hidden bits separately, verify payoffs by executing each ordinary plan."""
from world import *
def verify_train():
    for L in (8,12,16):
        d=read('train'+str(L));n=len(d['d'])
        copy=make(rng(L,1),n,L,train=True)
        for k in d:assert np.array_equal(d[k],copy[k])
        assert (d['s']>0).all() and (d['h']>0).all() and len(d)==8
        g=rng(L,1);s=g.integers(1,5,n,dtype='i1')
        for k in range(1,5):
            candidates=[j for j in range(1,512) if all(x<0 for x in F[k,j,:5]) and any(x>0 for x in F[k,j,5:])]
            h=g.choice(candidates,size=(s==k).sum())
            assert np.array_equal(h,d['h'][s==k])
        assert np.array_equal(g.integers(4,17,n,dtype='i1'),d['d'])
        def bit():return 2*g.integers(2,size=n,dtype='i1')-1
        q,A,B=bit(),bit(),bit();assert np.array_equal(d['q'],q)
        observed=np.ones(n,int);seen=np.zeros(n,int);purchased=np.zeros(n,int)
        for j in range(L):
            opened=F[s,d['h'],d['ids'][:,j]]>0
            src=d['src'][:,j];used=opened&(src==q)
            observed[used]=np.where(src[used]<0,A[used],B[used])
            seen+=used;purchased+=opened
        assert (seen<=1).all() and (purchased==L//4).all()
        assert ((d['src']==q[:,None]).sum(1)==L//4).all()
        a=d['action'];target=np.where(q<0,A,B)
        observed[a==1]=target[a==1]
        assert np.array_equal(d['pay2'],8*observed*target-3*a)
        print(L,n,'episodes, reserved',int(a.sum()),'verified')
if __name__=='__main__':verify_train()
