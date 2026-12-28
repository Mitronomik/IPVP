"""Software check, fabricated examples only."""
from model import *
x=np.linspace(-1,1,4*3*4).reshape(4,3,4)
y=np.arange(12).reshape(4,3)%4
w=weights(190)
loss,d=objective(x,y,w)
for i,p in enumerate(w):
    direction=np.cos(np.arange(p.size)).reshape(p.shape)
    mid=p.copy()
    p[:]=mid+1e-5*direction
    a=objective(x,y,w)[0]
    p[:]=mid-1e-5*direction
    b=objective(x,y,w)[0]
    p[:]=mid
    delta=abs((a-b)/2e-5-(direction*d[i]).sum())
    print(i,delta)
    assert delta<1e-7
