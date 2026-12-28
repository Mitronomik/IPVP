"""Neural learners and the fixed planner. No simulator or true node types here."""
import sys
import numpy as np
from scipy.special import expit
from cohort import P, OLD
sys.path.extend([str(P/'src'),str(OLD/'src')])
from neural import Adam, init, grad, output
from apparatus import read, save, same

def features(m,history):
    ids=history.astype('i1')@np.array([1,2,4])
    counts=np.stack([(ids==j).sum(-1) for j in range(8)],-1)
    raw=counts/8.-.5
    # Deliberately keep the arbitrary label ordering of 21S.
    return expit(output(m,raw)),raw

def design(kind,q,raw,action):
    a=2.*action[...,None]-1.
    z=2.*q[...,None]-1.
    if kind=='state':
        return np.concatenate([z,a],-1)
    if kind=='open':
        return np.concatenate([z,raw,a],-1)
    assert kind=='raw'
    return np.concatenate([raw,a],-1)

def fit(seed,kind,q,raw,action,y):
    rng=np.random.default_rng(seed)
    x=design(kind,q,raw,action)
    m=init(rng,x.shape[1],16)
    opt=Adam()
    trace=[]
    for i in range(1200):
        idx=rng.integers(len(y),size=256)
        logits=output(m,x[idx])
        trace.append(np.mean(np.logaddexp(0.,logits)-logits*y[idx]))
        grads,_=grad(m,x[idx],(expit(logits)-y[idx])/len(idx))
        opt.step(m,grads,.015 if i<1000 else .002)
    return m,np.array(trace)

def transition(m,kind,q,raw):
    return np.stack([expit(output(m,design(kind,q,raw,np.full_like(q,a))))
                     for a in range(2)],-1)

def discover(drives,readings):
    """Learn a separate neural input layer in each previously unseen installation."""
    x=2.*drives-1.
    w=np.zeros((len(x),x.shape[2],readings.shape[2]))
    for _ in range(80):
        w+=.8*(x.transpose(0,2,1)@(readings-expit(x@w)))/x.shape[1]
    return w,w.argmax(1).astype('i1')

def plan(edges,f,target,clamp=None):
    """Marginal P(output=1) for each actuator setting. Input node 0 is external."""
    n=len(f)
    rows=np.arange(n)
    v=np.zeros((n,5,2))
    v[:,0,1]=1.
    for _ in range(3):
        prev=v[rows[:,None],edges]
        v[:,1:]=f[:,:,:1]+(f[:,:,1:]-f[:,:,:1])*prev
        if clamp is not None:
            v[rows,clamp+1]=[0.,1.]
    return v[rows,target+1]

def agreement(history):
    return (history==np.roll(history,1,-1)).mean((-1,-2))>.6

def table(train,action,y,history):
    flag=agreement(train)
    tab=np.array([[y[(flag==i)&(action==a)].mean() for a in range(2)] for i in range(2)])
    return tab[agreement(history).astype(int)]
