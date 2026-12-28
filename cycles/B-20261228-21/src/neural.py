"""Three neural learners. Public inputs only. No series 20 weights are used."""
import numpy as np
from scipy.special import expit
class Adam:
    def __init__(self):
        self.m,self.v,self.t = {},{},0

    def step(self, p, grad, lr):
        self.t += 1
        for k,d in grad.items():
            self.m[k] = .9*self.m.get(k,0)+.1*d
            self.v[k] = .999*self.v.get(k,0)+.001*d*d
            p[k] -= lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1.e-8)


def init(rng,d,h):
    return dict(w=rng.normal(0,.55,(d,h)),b=rng.normal(0,.4,h),
                v=rng.normal(0,.25,h),a=np.zeros(1))


def output(m,x):
    return np.tanh(x@m['w']+m['b'])@m['v']+m['a'][0]


def grad(m,x,d):
    mid=np.tanh(x@m['w']+m['b'])
    back=d[:,None]*m['v']*(1-mid**2)
    return dict(w=x.T@back,b=back.sum(0),v=mid.T@d,a=np.array([d.sum()])),back@m['w'].T


def effects(p,tape):
    # Shared nonlinear encoding of two raw bits. Pool only across repeated frames.
    x=2.*tape-1
    hidden=np.tanh(x@p['u']+p['c'])
    return expit(output(p,hidden.mean(-2)))


def fit_effect(seed,record):
    rng=np.random.default_rng(seed+21)
    m=init(rng,8,12)
    m['u']=rng.normal(0,.6,(2,8))
    m['c']=rng.normal(0,.5,8)
    opt=Adam()
    x=record.reshape(-1,7,2)
    losses=[]
    for i in range(1200):
        batch=x[rng.integers(len(x),size=384)]
        z=2.*batch[:,:6]-1
        target=batch[:,6,0]!=batch[:,6,1]
        h=np.tanh(z@m['u']+m['c'])
        v=h.mean(1)
        logit=output(m,v)
        err=(expit(logit)-target)/len(z)
        g,dv=grad(m,v,err)
        layer=((1-h*h)*dv[:,None,:]/6).reshape(-1,8)
        g.update(u=z.reshape(-1,2).T@layer,c=layer.sum(0))
        opt.step(m,g,.012 if i<1000 else .003)
        losses.append(np.mean(np.logaddexp(0.,logit)-target*logit))
    return m,np.array(losses)


def importance(w,p):
    return output(w,2*p[...,None]-1)


def infer(w,p,read):
    return np.sum(importance(w,p)[:,None,:]*(2.*read-1),axis=-1)


def fit_reader(seed,p,read,later):
    rng=np.random.default_rng(seed+22)
    m=init(rng,1,16)
    opt=Adam()
    losses=[]
    for i in range(1200):
        ids=rng.integers(len(p),size=256)
        x=2*p[ids].reshape(-1,1)-1
        sign=2.*read[ids]-1
        pred=(output(m,x).reshape(sign.shape)*sign).sum(1)
        err=(expit(pred)-later[ids])/len(ids)
        g,_=grad(m,x,(sign*err[:,None]).ravel())
        opt.step(m,g,.008 if i<950 else .002)
        losses.append(np.mean(np.logaddexp(0.,pred)-later[ids]*pred))
    return m,np.array(losses)


def values(m,p):
    return output(m,2*np.sort(p,axis=-1)-1)


def fit_chooser(seed,p,read,later,w):
    # Target is observed improvement in prediction of an anonymous future reading.
    pred=infer(w,p,read[:,None,:])[:,0]
    gain=np.log(2.)-np.logaddexp(0.,pred)+later*pred
    rng=np.random.default_rng(seed+23)
    x=2*np.sort(p,axis=1)-1
    m=init(rng,6,16)
    opt=Adam()
    losses=[]
    for i in range(1600):
        ids=rng.integers(len(p),size=512)
        err=output(m,x[ids])-gain[ids]
        g,_=grad(m,x[ids],err/len(ids))
        opt.step(m,g,.004 if i<1200 else .0008)
        losses.append(np.mean(err**2))
    return m,np.array(losses)
