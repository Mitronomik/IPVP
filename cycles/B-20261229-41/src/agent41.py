"""One shared prediction function. No true position or phase enters this module."""
import numpy as np
from scipy.special import expit

W,H=20,32
# The final row corresponds to the most recent probe.
POOL=np.column_stack([(np.arange(W)>=W-k)/np.sqrt(k) for k in (1,2,4,8,12,20)])
D=6*3+5

def initialize(rng):
    return dict(u=rng.normal(0,.27,(D,H)),b=np.zeros(H),
                v=rng.normal(0,.2,H),d=np.array([-2.]))

def encode(a,y,m):
    n,g=m.shape
    where=a[:,None,:]==np.arange(g)[None,:,None]
    reward=y[:,None,:]
    positive=where & (reward==1)
    age=lambda mask: (W-(mask*np.arange(1,W+1)).max(-1))/W
    x=np.empty((n,g,D))
    x[:,:,:6]=positive@POOL
    x[:,:,6:12]=(where & (reward==0))@POOL
    x[:,:,12:18]=reward@POOL
    x[:,:,18]=age(where)
    x[:,:,19]=age(positive)
    x[:,:,20]=age(reward)
    x[:,:,21]=m
    x[:,:,22]=m[np.arange(n),a[:,-1],None]
    return x

def predict(net,a,y,m):
    x=encode(a,y,m)
    h=np.tanh(x@net['u']+net['b'])
    z=h@net['v']+net['d']
    return z,(x,h)

def learn(net,opt,lr,z,cache,act,y):
    idx=np.arange(len(y)),act
    x,h=(t[idx] for t in cache)
    pred=z[idx]
    dz=(expit(pred)-y)/len(y)
    dh=dz[:,None]*net['v']*(1-h*h)
    grad=dict(u=x.T@dh,b=dh.sum(0),v=h.T@dz,d=np.array([dz.sum()]))
    opt.step(net,grad,lr)
    return np.mean(np.logaddexp(0,pred)-y*pred)
