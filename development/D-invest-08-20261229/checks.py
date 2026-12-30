from model import *
for s,prev,end in PAIRS:old(prev);old(end,True)
for actor in (True,False):
    w=init(gen(0,99),actor)
    x=np.sin(np.arange(13*len(w[0]))).reshape(13,-1)
    a=np.arange(13)%6;v=np.cos(a)
    d=grad(x,w,a,v,13) if actor else bce(x,w,a%2)[1]
    errors=[]
    for k,u in enumerate(w):
        direction=np.cos(np.arange(u.size)).reshape(u.shape);direction/=np.linalg.norm(direction)
        def loss(t):
            ww=w.copy();ww[k]=u+t*direction
            if actor:return -np.mean(v*np.log(policy(x,ww)[2][np.arange(13),a]))
            return bce(x,ww,a%2)[0]
        errors.append(abs((loss(1e-5)-loss(-1e-5))/2e-5-(direction*d[k]).sum()))
    print('Gradient error max',actor,max(errors));assert max(errors)<1e-8
t=np.zeros((1,4));d=t.copy()
for i in range(1,7):t,d=append(t,d,np.array([i]),np.array([-i]))
np.testing.assert_allclose(encode(np.array([8]),t,d)[0],np.r_[8/48,-np.arange(6,2,-1)/12.8,np.arange(2,6)/16,np.ones(4)])
print('D06/07 input hashes, time and memory OK')
