"""Arbitrary weights: numerical gradient, invariance, no unobserved trial outcomes in choice."""
import sys
sys.path.insert(0,'src')
from study import *
from neural import init,grad,output
rng=np.random.default_rng(42)
f=init(rng,8,12)
f.update(u=rng.normal(size=(2,8)),c=rng.normal(size=8))
w=init(rng,1,16)
q=init(rng,6,16)
x=rng.normal(size=(7,6))
d=rng.normal(size=7)
gradients,_=grad(q,x,d)
for k in q:
    z=rng.normal(size=q[k].shape)
    fun=lambda v:output({**q,k:q[k]+v*z},x)@d
    np.testing.assert_allclose((fun(1.e-5)-fun(-1.e-5))/2.e-5,(gradients[k]*z).sum(),atol=1.e-7)
print('Head derivatives OK')
ref=panel(42,3)
for size in GROUP:
    a=panel(42,size)
    assert np.array_equal(a['tape'][...,0],ref['tape'][...,0])
    tape=a['tape'][...,:-1,:]
    result=evaluate(a,f,w,q,tape)
    alt=evaluate({**a,'truth':~a['truth'],'reading':~a['reading']},f,w,q,tape)
    assert np.array_equal(result['ports'],alt['ports'])
    assert np.array_equal(result['p'],alt['p'])
print('Paired baseline and action invariance OK')
