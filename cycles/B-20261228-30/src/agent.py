"""Learning code. No access to regime, true target, scale parameters or test outcomes."""
from lineage import Adam,forward
from run29 import learn
import numpy as np
from scipy.special import expit

BUILD,SWITCH=.04,.01
I,J=np.triu_indices(4)


def old_q(parent,x):
    return np.clip(forward(parent,x)[-1],0.,1.)


def construct(x,actions,bits):
    """Fit the three consequence functions on chosen actions only. Select shared depth by validation."""
    u=x[:,:4]
    design=np.column_stack([np.ones(len(u)),u,u[:,I]*u[:,J]])
    linear,orient,gain=[],[],[]
    for a in range(3):
        sel=(np.arange(len(u))<1152)&(actions==a)
        f=design[sel]
        coef=np.linalg.solve(f.T@f+.015*np.eye(f.shape[1]),f.T@bits[sel])
        A=np.zeros((4,4))
        A[I,J]=coef[5:]
        val,vec=np.linalg.eigh((A+A.T)*.5)
        order=np.argsort(-abs(val))
        linear.append(coef[:5])
        orient.append(vec[:,order])
        gain.append(val[order])
    model=dict(linear=np.stack(linear),orient=np.stack(orient),gain=np.stack(gain))
    valid=all_widths(model,u[1152:])
    pred=valid[np.arange(len(valid)),actions[1152:]]
    loss=((pred-bits[1152:,None])**2).mean(axis=0)
    return dict(**model,loss=loss,width=np.array(np.argmin(loss+.001*np.arange(5))))


def all_widths(m,u):
    base=m['linear'][:,0]+u@m['linear'][:,1:].T
    hidden=(u@m['orient'].transpose(1,0,2).reshape(4,12)).reshape(-1,3,4)**2
    terms=np.concatenate([base[...,None],hidden*m['gain']],axis=-1)
    return np.clip(terms.cumsum(-1),0.,1.)


def new_q(m,x):
    return all_widths(m,x[:,:4])[...,int(m['width'])]


def refit(parent,x,a,y):
    clone={k:v.copy() for k,v in parent.items()}
    opt=Adam()
    for _ in range(4):
        for j in range(0,len(x),128):
            s=slice(j,j+128)
            learn(clone,opt,x[s],a[s],y[s])
    return clone


def evidence(q,a,bit):
    # Two local statistics of actual outcomes. The first controller never sees trial performance.
    prob=q[np.arange(len(a)),a]
    return np.array([bit.mean(),np.mean((bit-prob)**2)])


def gates(m,obs):
    x=(obs-m['mean'])/m['sd']
    h=np.tanh(x@m['w']+m['b'])
    return expit(h@m['v']+m['c'][0])


def train_gate(rng,obs,adv):
    # Expected improvement over the default. No action targets or regime labels.
    m=dict(mean=obs.mean(0),sd=obs.std(0)+.025,w=rng.normal(0,.35,(2,8)),
           b=np.zeros(8),v=rng.normal(0,.25,8),c=np.zeros(1))
    opt=Adam()
    x=(obs-m['mean'])/m['sd']
    history=[]
    for step in range(300):
        h=np.tanh(x@m['w']+m['b'])
        logit=h@m['v']+m['c'][0]
        p=expit(logit)
        # Entropy bonus .006. L2 on weights.
        delta=p*(1-p)*(.006*logit-adv)/len(p)
        dz=delta[:,None]*m['v']*(1-h*h)
        grad=dict(w=x.T@dz+.0001*m['w'],b=dz.sum(0),v=h.T@delta+.0001*m['v'],c=np.array([delta.sum()]))
        opt.step(m,grad,.035)
        history.append([np.mean(p*adv),p.mean()])
    return m,np.array(history)


def practice(rng,notice,compare,payout):
    gain=payout[:,1]-payout[:,0]-SWITCH
    select,curve2=train_gate(rng,compare,gain)
    value=gates(select,compare)*gain-BUILD
    request,curve1=train_gate(rng,notice,value)
    return request,select,curve1,curve2
