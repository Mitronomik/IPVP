from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from evaluate import *

rng=np.random.default_rng(1400077)
for k,width,m in [(6,16,2),(10,24,3)]:
    obj=Block(rng,k,width,m,'float64')
    x=rng.normal(size=(51,k));coins=rng.random(51)
    a,cache=obj.policy(x,coins);r=rng.normal(size=51)
    obj.gradient(cache,a,r,51)
    grad={k:v.copy() for k,v in obj.g.items()}
    for key,v in grad.items():
        direction=rng.normal(size=v.shape)
        start0=obj.p[key].copy()
        def f(step):
            obj.p[key]=start0+step*direction
            return obj.gradient(obj.policy(x,coins)[1],a,r,51)
        est=(f(1e-5)-f(-1e-5))/2e-5
        obj.p[key]=start0
        err=abs(est-(v*direction).sum())
        print('gradient',k,key,err)
        assert err<1e-7
assert len(TABLE)==729 and SHORT.sum()==73
assert np.array_equal(number(TABLE),np.arange(729))
n=5
idx,g=instrument(rng,n)
j=rng.random((n,D))>.3;b=j&(rng.random((n,D))>.5)
a=sample(rng,n,16,6)
v=signals(a,j,b,g,idx)
coef=np.array([.52,.47])
allm=score_all(coef,v)
direct=np.stack([loss(v['y'],coef[0]*v['x']+coef[1]*reading(v,np.broadcast_to(q,(n,D)))) for q in TABLE],1)
print('exhaustive',abs(direct-allm).max())
assert abs(direct-allm).max()<1e-5
team=start(2)
same(decide(team,v),decide(team,{k:v[k] for k in ('x','z','t','trial')}))
assert np.array_equal(decide(team,v)['gate'],decide(team,dict(v,trial=-v['trial']))['gate'])
a[7:]=0
v=signals(a,j,b,g,idx)
assert np.allclose((v['x']+reading(v,-g*b))*.5,v['y'],atol=2e-6)
rec=(idx[:,0]+8*idx[:,1]+64+128*2+512*0).astype('uint16')
q,use=decode(rec)
assert (use==1).all() and (q[np.arange(n),idx[:,0]]==1).all() and (q[np.arange(n),idx[:,1]]==-1).all()
assert (np.count_nonzero(q,1)==2).all()
print('PASS: 729 programs, 73 short, blindness, gate, calibration identity, action encoding')
