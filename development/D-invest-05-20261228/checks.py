from sim import *
from net import init,grad
from train import batch
validate()
for seed in SEEDS:
    t=twin(seed,True)
    assert len(t['g0'])==1800
    assert (t['mu'][:,:,::3]==0).all() and (t['mu'][:,0]==0).all()
    g=t['g0']+t['mu'][:,1,2]*t['r'][:,1]-t['mu'][:,1,1]*t['r'][:,0]
    np.testing.assert_allclose(g,t['truth'][:,1],rtol=0,atol=2e-15)
    print(seed,'training twins and ordinary observation equivalence OK')
for first in [False,True]:
    w=init(11,first)
    size=4 if first else 5
    x=np.cos(np.arange(size*10)).reshape(10,size)
    loss=np.sin(np.arange(10*len(w[-1]))).reshape(10,-1)
    _,gr=grad(x,w,loss)
    errors=[]
    for k,u in enumerate(w):
        p=np.cos(np.arange(u.size)).reshape(u.shape);p/=np.linalg.norm(p)
        f=[]
        for s in (-1,1):
            v=w.copy();v[k]=u+s*1e-5*p
            f.append(grad(x,v,loss)[0])
        errors.append(float(abs((f[1]-f[0])/2e-5-(gr[k]*p).sum())))
    print(first,'max gradient discrepancy',max(errors))
    assert max(errors)<1.e-8
i=np.arange(4);j=np.zeros((4,2),int);e=np.zeros(4)
xx,u=batch(t,i,j,i,i,e)
assert xx.shape==(8,5) and u.shape==(8,3)
tab=np.zeros((1800,4,5,25),dtype=np.uint8)
xx,u=batch(t,i,j,i,i,e,tab)
assert xx.shape==(4,4) and u.shape==(4,7)
np.testing.assert_allclose(u[:,3:]-u[:,:1],np.tile(np.array([.00025,.00075,.002,.008])[:,None],(1,4)),atol=1.e-15)
print('Constant continuation and all four queries OK')
