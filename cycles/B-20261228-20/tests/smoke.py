"""Numerical gradient and shape tests with arbitrary weights, no fitting."""
import sys
sys.path.insert(0,'src')
from study import panel,test
from model import init_memory,mem_grad,small
import numpy as np
rng=np.random.default_rng(42)
p=init_memory(rng)
x=rng.normal(size=(6,5,5))
y=np.arange(5)
loss,g=mem_grad(p,x,y)
for k in p:
    d=rng.normal(size=p[k].shape)
    f=lambda v:mem_grad({**p,k:p[k]+v*d},x,y)[0]
    assert np.isclose((f(1e-5)-f(-1e-5))/2e-5,(g[k]*d).sum(),atol=1.e-7),k
print('Synthetic GRU directional derivative test OK')
data=panel(42,np.zeros(34),'main')
out=test(data,p,small(rng,2),small(rng,3))
assert out['posterior'].shape==(10,192,2,16)
assert out['hint_choices'].shape==(2,192,2)
print('Synthetic intervention shapes OK')
