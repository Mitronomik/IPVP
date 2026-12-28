import exam as e
import numpy as np
for p,per in ((np.ones_like(e.b),.3),(np.zeros_like(e.b),.27)):
    costs=e.latent(p)
    hidden=e.expected_hidden(p,costs)
    ell=sum(e.C**i for i in range(8))
    for world in hidden.values():
        np.testing.assert_allclose(world,per*np.tile(ell[:,None],(1,2)),atol=5e-14,rtol=0)
r=[]
for i,k in ((1,1),(1,0),(0,1),(0,0)):
    p,p0=e.oracle(i,k)
    assert (np.diff(p0,axis=1)<=0).all()
    costs=e.latent(p)
    u=e.expected_hidden(p,costs)['free'].mean()
    z=e.backward(.27,0,e.c,e.b,p)[0][:,0]@e.MASS
    assert abs(z-u)<1e-14
    r.append(u)
    print(i,k,u)
assert r[0]<=min(r[1:]) and r[-1]>=max(r[:3])
print('All constant and partial archive controls OK')
