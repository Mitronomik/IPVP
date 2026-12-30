from model import *
validate()
for stage in [0,1]:
    w=initialize(gen(9,stage),stage)
    x=np.cos(np.arange(13*len(w[0]))).reshape(13,-1)
    act=np.arange(13)%len(w[-1]);target=np.sin(act)
    d=grad(x,w,act,target)[1]
    discrepancies=[]
    for i,p in enumerate(w):
        a=np.cos(np.arange(p.size)).reshape(p.shape);a/=np.linalg.norm(a)
        f=[]
        for k in (-1,1):
            ww=w.copy();ww[i]=p+k*1e-5*a
            f.append(grad(x,ww,act,target)[0])
        discrepancies.append(float(abs((f[1]-f[0])/2e-5-(a*d[i]).sum())))
    print('gradient',stage,max(discrepancies));assert max(discrepancies)<1e-8
q=np.array([0,1,1,0],dtype='u1')
x=end_x(q,np.array([24]*4),np.array([0,1,2,1]),np.array([[0,0],[0,64],[16,48],[32,0]]))
np.testing.assert_allclose(x[:,5:],[[0,0],[0,.5],[-.75,1.75],[-.75,0]])
assert np.all(x[:,0]==[-1,1,1,-1])
print('Action order, missing entries, exposure denominators and prior hashes OK')
