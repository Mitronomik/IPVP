from model import *
for _,s in PAIRS:
    for stage in [0,1]:old(s,stage)
x=np.sin(np.arange(104)).reshape(13,8);a=np.arange(13)%6
v=np.cos(a)
w=init(gen(0,9))
d=grad(x,w,a,v,13)
errors=[]
for k,u in enumerate(w):
    direction=np.cos(np.arange(u.size)).reshape(u.shape);direction/=np.linalg.norm(direction)
    def loss(t):
        ww=w.copy();ww[k]=u+t*direction
        return -np.mean(v*np.log(policy(x,ww)[2][np.arange(13),a]))
    errors.append(abs((loss(1e-5)-loss(-1e-5))/2e-5-(direction*d[k]).sum()))
print('Gradient error max',max(errors));assert max(errors)<1e-8
t=start(1)
for k in range(1,5):t=update(t,np.array([k]),np.array([k*4]),k)
np.testing.assert_allclose(t[0],[4/12.8,3/12.8,2/12.8,1,1,1,2/3,2/3])
print('All 6 bindings, memory and time accounting OK')
