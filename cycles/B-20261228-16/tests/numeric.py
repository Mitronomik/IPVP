from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from exam import *
rng=np.random.default_rng(160042)
team=init(160001)
for name,net in team.items():
    inp=rng.normal(size=(K,11,net.p['W'].shape[1]))
    y,cache=net.forward(inp)
    goal=rng.normal(size=y.shape)
    net.back(cache,(y-goal)/11)
    for k,grad in net.g.items():
        old_v=net.p[k].copy()
        delta=rng.normal(size=old_v.shape)
        def loss(h):
            net.p[k]=old_v+h*delta
            return np.sum((net.forward(inp)[0]-goal)**2)/22
        error=abs((loss(1.e-5)-loss(-1.e-5))/2.e-5-(grad*delta).sum())
        net.p[k]=old_v;print(name,k,error);assert error<1.e-6
    saved={k:v.copy() for k,v in net.p.items()}
    net.update(np.arange(K)!=1)
    for k in net.p:assert np.array_equal(net.p[k][1],saved[k][1])
raw=rng.normal(size=(K,2,6))
centre=norm(raw)
eps=rng.normal(size=(K,B,2,6))
data=centre[:,None]+SD*eps
use=rng.random((K,B))>.3;use[2]=False
risk=rng.random((K,B))
analytic=gradient_commands(centre,raw,eps,risk,use)
v=rng.normal(size=raw.shape)
def objective(h):
    mu=norm(raw+h*v)
    den=-((data-mu[:,None])**2).sum((2,3))/(2*SD**2)
    return (((risk-.25)*den*use).sum(1)/np.maximum(use.sum(1),1)).sum()
err=abs((objective(1.e-5)-objective(-1.e-5))/2.e-5-(v*analytic).sum())
print('policy score derivative',err);assert err<1.e-7 and not analytic[2].any()
for axes in itertools.combinations(range(6),3):
    axes=np.array(axes)
    vector=np.zeros(6);vector[axes]=1/np.sqrt(3)
    assert np.isclose(response(vector,axes,1),1) and np.isclose(response(-vector,axes,1),-1)
    for j in axes:
        u=vector.copy();u[j]=0;assert response(norm(u),axes,1)==0
for i in range(21):
    f,a=parent(i)
    x=np.arange(128,dtype=float)/32-2
    p=old_result(f,x,np.zeros(len(x)))
    lo=old_result(f,x,np.ones(len(x)))
    assert np.all(p<=.25) and np.all(lo>=.75)
print('All 21 parent routes and endpoint inferences OK. All 20 triples satisfy sensitivity tests.')
