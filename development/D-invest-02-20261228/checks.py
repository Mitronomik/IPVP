from world import *
from learn import step,init,batch
assert len(F)==286 and len(Z)==120
for p in (LC,LQ):np.testing.assert_allclose(p.sum(0),1,atol=2e-14,rtol=0)
assert abs(MASS.sum()-1)<2e-14
assert np.max(abs(BT[:,0]-.30))<2e-15
s,j=IDX.T
c,b=CT[s],BT[j]
v,g=backward(.27,0,c,b)
for a,f in [(6,[0,2,7]),(0,[0,2,7]),(6,[3,3,3])]:
    k=np.flatnonzero((s==a)&(F[j]==f).all(1)).item()
    print(a,f,'Q(A)-Q(B)',g[k,0])
    assert (g[k,0]>0)==(a==6 and f[0]==0)
for p in [np.zeros_like(b),np.ones_like(b),np.full_like(b,.32),(g>0).astype(float)]:
    o=visit(c,b,p)
    cost=(o*(.27+p*(b-.27))).sum(1)
    np.testing.assert_allclose(cost,backward(.27,0,c,b,p)[0][:,0],atol=3e-15,rtol=0)
    assert np.min(cost-v[:,0])>=-3e-15
    for t,i in enumerate(sl):
        np.testing.assert_allclose(o[:,i].sum(1),PS[s]@(C**t),rtol=0,atol=3e-15)
    if p.max()==p.min():
        np.testing.assert_allclose(cost,(.27+.03*p.max())*(PS[s]@sum(C**t for t in range(H))),rtol=0,atol=4e-15)
par=init(11)
args=[a[0] for a in batch(11,1,16)]
loss,grad=step(par,'full',*args)
for i,t in enumerate(par):
    d=np.cos(np.arange(t.size)).reshape(t.shape)
    d/=np.linalg.norm(d)
    f=[]
    for sign in (-1,1):
        x=par.copy()
        x[i]=t+sign*1e-5*d
        f.append(step(x,'full',*args)[0])
    delta=abs((f[1]-f[0])/2e-5-(grad[i]*d).sum())
    print('gradient',i,delta)
    assert delta<1e-8
print('OK')
