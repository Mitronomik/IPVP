import sys
sys.path.insert(0,'src')
from spontaneous import elbo,init
import numpy as np
rng=np.random.default_rng(77)
m=init(rng,8,12)
m['emission']=rng.normal(size=(2,8))
data=rng.multinomial(32,np.ones(8)/8,size=37)
loss,g=elbo(m,data)
for k in m:
    direction=rng.normal(size=m[k].shape)
    fun=lambda v:elbo({**m,k:m[k]+direction*v},data)[0]
    np.testing.assert_allclose((fun(1.e-5)-fun(-1.e-5))/2.e-5,(g[k]*direction).sum(),atol=1.e-7)
print('Mixture objective derivatives OK')
