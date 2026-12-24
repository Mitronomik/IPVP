from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from diagnostic import *
rng=np.random.default_rng(1400078)
obj=Block(rng,10,24,3,'float64')
x=rng.normal(size=(80,10));a=rng.integers(3,size=80);r=rng.normal(size=80)
value_gradient(obj,x,a,r)
for k,v in obj.g.copy().items():
    direction=rng.normal(size=v.shape);old=obj.p[k].copy()
    def f(t):
        obj.p[k]=old+direction*t
        return value_gradient(obj,x,a,r)
    err=abs((f(1e-5)-f(-1e-5))/2e-5-(v*direction).sum())
    obj.p[k]=old;print(k,err);assert err<1e-7
x,z,t=rng.normal(size=(3,4,21));trial=rng.normal(size=(4,6,21))
p,h=delta(x,z,t,trial)
for j in range(6):
    full=np.stack([.5*(x+z)-t,.5*(x-z),t,trial[:,j]-z],1)
    mat=full@full.transpose(0,2,1)/21
    assert np.allclose(p,mat[:,*np.triu_indices(3)])
    assert np.allclose(h[:,j,6:],mat[:,3,:])
print('value derivatives and differences OK')
