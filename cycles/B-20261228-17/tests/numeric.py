from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import *
rng=np.random.default_rng(1701)
# Multi-candidate prediction and a scalar reference.
x=rng.normal(size=(4,6,7,6));p=rng.normal(size=(4,DIM))
y=mlp(x,p)
for i in range(len(p)):
    a=p[i]
    ref=np.tanh(x[i]@a[:6*H].reshape(6,H)+a[6*H:7*H])@a[7*H:8*H]+x[i]@a[8*H:]
    np.testing.assert_allclose(y[i],ref,atol=1.e-12)
# Verify two logistic directions on arbitrary data.
z=rng.normal(size=96);label=rng.integers(2,size=96)
def ce(w):return (np.logaddexp(0,w*z)-label*w*z).mean()
for w in (-.7,1.1):assert abs((ce(w+.00001)-ce(w-.00001))/.00002-((expit(z*w)-label)*z).mean())<1.e-9
# Empty history and masked actions
prior=np.full((2,3,7),.25)
hist=History(prior,prior.copy(),np.zeros_like(prior,bool))
a=rng.integers(7,size=(2,3));v=rng.random((2,3))
hist.feed(a,v)
assert np.array_equal(hist.unused==0,a[:,:,None]==np.arange(7))
assert (hist.last[hist.unused==1]==.25).all()
for info in pool:
    parent=parents(info)
    h=model(parent)
    old=forward(parent[1],np.eye(3)).ravel()
    assert abs(h[0]-h[1])>=1.30 and old.argmin()==2
    new=Continued(parent[1],rng,5)
    assert np.allclose(new.values()[0,:3],old) and np.allclose(new.values()[0,3:],.25)
    for r in range(4):
        t,e,k,s=case(info['seed'],r)
        assert 96<=t<=160 and 210<=e-t<=350 and 3<=k<=6 and (abs(s)==1).all()
print('Arithmetic, input masks, frozen weights, choice priors and bounds OK for all',len(pool),'parents.')
