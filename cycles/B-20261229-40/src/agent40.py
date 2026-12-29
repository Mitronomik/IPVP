"""One shared scorer. Only the last 12 actions/bits and a fixed forecast are public."""
import numpy as np
from scipy.special import expit

K=12
H=24

def initialize(rng):
    return dict(u=rng.normal(0,.18,(3*K,H)),b=np.zeros(H),
                v=rng.normal(0,.17,(H,2)),d=np.array([-2.,0.]))

def encode(a,y,g):
    local=a[:,None,-K:]==np.arange(g)[None,:,None]
    reward=np.broadcast_to(y[:,None,-K:],local.shape)
    return np.concatenate([local*reward,local*(1-reward),reward],axis=2).astype(float)

def predict(net,a,y,m):
    x=encode(a,y,m.shape[1])
    h=np.tanh(x@net['u']+net['b'])
    z=h@net['v']+net['d']
    return z[:,:,0],expit(z[:,:,1]),(x,h)

def update(net,opt,lr,cache,base,gate,m,action,reward):
    i=np.arange(len(action)),action
    x,h=(t[i] for t in cache)
    q=gate[i]
    strength=5*m[i]
    z=base[i]+strength*q
    dz=(expit(z)-reward)/len(action)
    dy=np.column_stack([dz,dz*strength*q*(1-q)])
    dh=(dy@net['v'].T)*(1-h*h)
    grad=dict(u=x.T@dh,b=dh.sum(0),v=h.T@dy,d=dy.sum(0))
    opt.step(net,grad,lr)
    return np.mean(np.logaddexp(0,z)-reward*z)
