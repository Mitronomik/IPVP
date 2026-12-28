"""No exam or learning data. Test math on small deterministic arrays."""
from learn import *
from data import grid,prior
validate()
assert len(grid(True))==1800 and len(grid(False))==864
m=np.array([[[1.,5.],[4.,2.]],[[6.,7.],[6.,3.]],[[8.,9.],[2.,11.]]])
y=np.arange(12).reshape(3,2,2)*.08
def atom(n,y):return np.stack([n,n*y,n*y**2],axis=-1)
p=init(11)
work=prepare(atom(m,y))
fit=target(atom(m[:,::-1],y))
np.testing.assert_allclose(forward(work,p)[0],(m*y).sum(1)/m.sum(1))
p[2][:,0]=np.sin(np.arange(16))*.15
v,w,h=forward(work,p)
val,g=derivative(work,p,fit)
assert abs(val-(m[:,::-1]*(v[:,None,:]-y)**2).sum()/m.sum())<1e-14
for i,t in enumerate(p):
    d=np.cos(np.arange(t.size)).reshape(t.shape)
    d/=np.linalg.norm(d)
    f=[]
    for sign in (-1,1):
        q=p.copy()
        q[i]=t+sign*1e-5*d
        f.append(derivative(work,q,fit)[0])
    error=abs((f[1]-f[0])/2e-5-(g[i]*d).sum())
    assert error<1e-8
    print('gradient',i,error)
np.testing.assert_allclose(forward(prepare(atom(m[:,:,::-1],y[:,:,::-1])),p)[0],v[:,::-1])
for s in seeds:
    env=prior(s)
    assert env['law'].shape==(3,2,2,8,9)
    print(s,'verified original inputs')
print('OK')
