"""Two policies trained by expected decision cost. No state labels or targets."""
import numpy as np
from sim import rng
def init(seed,first):
    g=rng(seed,int(first));w=[]
    widths=[4 if first else 5,24,24,7 if first else 3]
    for i,j in zip(widths,widths[1:]):
        h=np.sqrt(6/(i+j))
        w.extend([g.uniform(-h,h,(i,j)),np.zeros(j)])
    return w
def forward(x,w):
    a=np.tanh(x@w[0]+w[1])
    b=np.tanh(a@w[2]+w[3])
    return a,b,b@w[4]+w[5]
def policy(x,w):
    return np.argmax(forward(x,w)[-1],axis=-1)
def grad(x,w,loss):
    a,b,u=forward(x,w)
    p=np.exp(u-u.max(axis=1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    obj=(p*loss).sum(1,keepdims=True)
    q=p*(loss-obj)/len(x)
    h=(q@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return obj.mean(),[x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@q,q.sum(0)]
def step(w,m,v,gr,i):
    for j,g in enumerate(gr):
        m[j]=.9*m[j]+.1*g
        v[j]=.999*v[j]+.001*g*g
        w[j]-=.004*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1.e-8)
