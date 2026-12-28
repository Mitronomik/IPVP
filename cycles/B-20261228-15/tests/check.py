from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from exam import *
rng=np.random.default_rng(150007)
k=rng.permutation(3)
p,h=agents(150007)
cue,cards,goal=panel(rng,80,3,k,'short')
assert np.array_equal(np.take_along_axis(cards,goal[:,:,None],2)[:,:,0],k[cue])
length=rng.integers(1,4,80)
coins=rng.random((80,3));r=rng.normal(size=80)
act,hist=p.actions(cue,cards,length,coins)
assert (act==decode(encode(act))).all()
def f1():
    now,cache=p.actions(cue,cards,length,coins)
    assert np.array_equal(now,act)
    return p.gradient(cache,r)
x=rng.normal(size=(80,4));d=rng.integers(2,size=80)
def f2():return h.gradient(x,d)[1]
for m,loss in [(p,f1),(h,f2)]:
    loss()
    for name,gr in m.g.copy().items():
        old=m.p[name].copy();u=rng.normal(size=old.shape)
        def f(step):
            m.p[name]=old+u*step
            return loss()
        err=abs((f(1e-5)-f(-1e-5))/2e-5-(gr*u).sum())
        m.p[name]=old;assert err<1e-7
        print(type(m).__name__,name,err)
c,a,t=panel(rng,150,6,k,'repeat')
assert (t[:,0]==t[:,1]).all()
x=rng.uniform(-2,2,150)
for force in (False,True):
    rev=np.full(150,force)
    u=observe(x,np.zeros_like(x),rev,rev)
    v=observe(x,np.ones_like(x),rev,rev)
    assert np.array_equal(u[:,:2],v[:,:2])
    if not force:assert np.array_equal(u,v)
    else:
        assert np.allclose(v[:,2]-u[:,2],2)
        assert np.allclose(v[:,2]+v[:,0],2)
base=p.actions(c,a,np.full(150,6))[0]
a[:,2:]=a[:,2:,::-1].copy()
new=p.actions(c,a,np.full(150,6))[0]
assert np.array_equal(base[:,:2],new[:,:2])
print('PASS: mirrored reading, correct wiring, blind decisions, no future input, action codec')
