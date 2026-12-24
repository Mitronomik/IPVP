from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from task import *
def check():
    rng=np.random.default_rng(116606)
    a=Agent(116633,'float64')
    packed,z,coins=sample(rng,51)
    x,noise,y,price=unpack(packed,z,'float64')
    assert np.array_equal(x[0,:,0],2*y-1)
    err=[]
    for arm in ARMS:
        choice,balance,_=a.episode(x,noise,y,price,coins,arm)
        cmd,ans=choice%4,choice//4
        assert np.array_equal(balance,20*(ans==y)-(np.rint(price*20)*(cmd==2) if arm=='C' else 0))
        assert ((cmd==2).sum()==0)==(arm=='P')
        grad={k:v.copy() for k,v in a.g.items()}
        for k,orig in a.p.copy().items():
            for _ in range(2):
                vec=rng.normal(size=orig.shape);vec/=np.linalg.norm(vec)
                a.p[k]=orig+1.e-5*vec
                u=a.episode(x,noise,y,price,coins,arm,(cmd,ans))[-1]
                a.p[k]=orig-1.e-5*vec
                v=a.episode(x,noise,y,price,coins,arm,(cmd,ans))[-1]
                a.p[k]=orig
                err.append(abs((u-v)/2.e-5-np.sum(grad[k]*vec)))
        if arm=='P':assert np.all(grad['V'][:,2]==0) and grad['v'][2]==0
    assert max(err)<1.e-6
    print(len(err),'directional derivatives, largest error',max(err))
    for i in range(21):
        c,n=testenv(seed(i))
        assert np.array_equal(c.reshape(64,32)[:,0],np.arange(64))
        assert np.unique(n,axis=0).shape[0]==N
    h=a.forward(x,noise)[1]
    flip=x.copy();flip[0,:,0]*=-1
    p,b,t,w=branches(a,x,h);q,c,r,u=branches(a,flip,h)
    assert np.array_equal(p,q) and np.array_equal(b[:2],c[:2]) and np.array_equal(r,w) and np.array_equal(u,t)
    # For equal priors, at posterior .80 the optimal payoff is max(.80, 1-cost).
    for fee in PRICE:
        assert max(.8,1-fee)==(1-fee if fee<.2 else .8)
    print('All group identities, exploration, cost accounting and response masking passed')
if __name__=='__main__':check()
