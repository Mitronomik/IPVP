"""Public inputs only. Action 0 commits, 1 and 2 purchase one observation."""
import numpy as np
from scipy.special import expit

def initialize(rng,n,k):
    return dict(u=rng.normal(0,n**-.5,(n,32)),b=np.zeros(32),
                v=rng.normal(0,32**-.5,(32,24)),d=np.zeros(24),
                w=rng.normal(0,.1,(24,k)),e=np.zeros(k))

def forward(net,x):
    h=np.tanh(x@net['u']+net['b'])
    z=np.tanh(h@net['v']+net['d'])
    return z@net['w']+net['e'],(x,h,z)

def step(net,opt,cache,delta,lr):
    x,h,z=cache
    dz=(delta@net['w'].T)*(1-z*z)
    dh=(dz@net['v'].T)*(1-h*h)
    grad=dict(w=z.T@delta,e=delta.sum(0),v=h.T@dz,d=dz.sum(0),u=x.T@dh,b=dh.sum(0))
    opt.step(net,grad,lr)

def past(counts):
    return (counts/counts.sum(-1,keepdims=True)-.25).reshape(len(counts),8)*3

def valuation(net,history,price):
    return forward(net,np.column_stack([history,5*price-1]))

def report(history,action,bit):
    receipt=(np.asarray(action)[:,None]==np.array([1,2]))*(2.*np.asarray(bit)[:,None]-1)
    return np.column_stack([history,receipt])

def prior(net,history):
    empty=np.zeros(len(history))
    return expit(forward(net,report(history,empty,empty))[0][:,0])

def posterior(net,history,action,bit):
    return expit(forward(net,report(history,action,bit))[0][:,0])
