"""Base learner, context revision, and neural values using only retrospective reports."""
import sys
import numpy as np
from scipy.special import expit
from cohort import P,OLD
sys.path.extend([str(P.parent/'B-20261228-21/src'),str(OLD/'src')])
from neural import Adam
from apparatus import read,save,same

def base_model(seed):
    # Mirrored training observations at all four contexts. Context gradients cancel
    # exactly at zero. Optimize the remaining slope by full-batch gradient descent.
    rng=np.random.default_rng(seed)
    good=rng.binomial(5,.82,1024).astype('i1')
    signed=2.*good-5.
    w=np.zeros(5)
    trace=[]
    for _ in range(240):
        trace.append(np.logaddexp(0.,-signed*w[0]).mean())
        w[0]+=.45*np.mean(signed*expit(-w[0]*signed))
    return dict(base_good=good,base_w=w,base_loss=np.array(trace))

def revise(w,z,y):
    # Only training data from an earlier group of 16 objects are accepted.
    assert z.shape==y.shape and z.shape[1]==16
    one=(z[:,:,None]==np.arange(4))
    assert np.all(one.sum(1)==4)
    freq=(one&y[:,:,None]).mean(1)*4.
    bias=np.broadcast_to(w[1:],freq.shape).copy()
    for _ in range(20):
        bias+=.8*(freq-expit(bias))
    return bias

def forecasts(w,bias,z,a,b,invert=False):
    # All queried objects have two initial votes of opposite signs.
    r=np.arange(len(a))[:,None]
    p=w[1:][z]
    logits=np.stack([(2.*a-5.)*w[0]*(-1 if invert else 1)+p,
                     (2.*b-5.)*w[0]+p,bias[r,z]],axis=2)
    return 2.*expit(logits)-1.

def record(pred,y):
    return np.concatenate([pred,(2.*y-1.)[:,:,None]],axis=-1)

def guess(pred,coin):
    return np.where(pred==0,coin[:,:,None],pred>0)

def representation(m,x):
    return np.tanh(x@m['u']+m['c']).mean(1)

def values(m,h):
    return np.tanh(h@m['w']+m['b'])@m['v']+m['a']

def decide(q,prices=None):
    if prices is None:
        prices=np.full(3,.15)
    return np.c_[q-prices,np.zeros(len(q))].argmax(1).astype('i1')

def train(seed,x,act,gross):
    rng=np.random.default_rng(seed)
    m=dict(u=rng.normal(0,.64,(4,16)),c=rng.normal(0,.45,16),
           w=rng.normal(0,.32,(16,24)),b=np.zeros(24),
           v=rng.normal(0,.18,(24,3)),a=np.zeros(3))
    opt=Adam()
    trace=[]
    for j in range(1500):
        ix=rng.integers(len(x),size=64)
        xx=x[ix]
        enc=np.tanh(xx@m['u']+m['c'])
        h=enc.mean(1)
        z=np.tanh(h@m['w']+m['b'])
        pred=z@m['v']+m['a']
        idx=(np.arange(len(ix)),act[ix])
        residual=pred[idx]-gross[ix]
        trace.append((residual**2).mean())
        delta=np.zeros_like(pred)
        delta[idx]=residual/len(ix)
        back=(delta@m['v'].T)*(1.-z*z)
        lift=(back@m['w'].T)[:,None,:]*(1.-enc*enc)/xx.shape[1]
        grad=dict(v=z.T@delta,a=delta.sum(0),w=h.T@back,b=back.sum(0),
                  u=xx.reshape(-1,4).T@lift.reshape(-1,16),c=lift.sum((0,1)))
        opt.step(m,grad,.007 if j<1200 else .001)
    return m,np.array(trace)
