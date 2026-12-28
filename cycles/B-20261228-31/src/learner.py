"""Only observations, previous action, chosen probes and noisy bits enter fitting."""
import numpy as np
from scipy.special import expit
from cohort import Adam

STEPS=144
BATCH=128


def features(x,a,c):
    return np.column_stack([x[:,:4],np.eye(3)[a],c])


def net(rng,n,direct):
    m=dict(w=rng.normal(0,.15,(n,18)),b=rng.normal(0,.35,18),
           v=rng.normal(0,.2,(18,3 if direct else 4)),c=np.zeros(3 if direct else 4))
    if not direct: m['level']=rng.normal(0,.65,4)
    return m


def forward(m,x):
    z=x@m['w']+m['b']
    raw=(z*z)@m['v']+m['c']
    if 'level' not in m:
        return z,None,expit(raw)
    e=np.exp(raw-raw.max(axis=1,keepdims=True))
    groups=e/e.sum(axis=1,keepdims=True)
    return z,groups,groups@expit(m['level'])


def fit(rng,x,y,a=None):
    """Mixture of Bernoulli predictions or direct three-output action model."""
    m=net(rng,x.shape[1],a is not None)
    opt=Adam()
    curves=[]
    for step in range(STEPS):
        i=rng.integers(len(x),size=BATCH)
        u,t=x[i],y[i]
        z,group,p=forward(m,u)
        if a is None:
            prob=p
            dp=(p-t)/(BATCH*np.maximum(1.e-10,p*(1-p)))
            level=expit(m['level'])
            delta=dp[:,None]*group*(level[None,:]-p[:,None])
            grad=dict(level=(group.T@dp)*level*(1-level))
        else:
            ids=(np.arange(BATCH),a[i])
            prob=p[ids]
            delta=np.zeros_like(p)
            delta[ids]=(prob-t)/BATCH
            grad={}
        dz=2*z*(delta@m['v'].T)
        grad.update(v=(z*z).T@delta+.0005*m['v'],c=delta.sum(0),w=u.T@dz+.0005*m['w'],b=dz.sum(0))
        opt.step(m,grad,.018)
        if step%12==11: curves.append(np.mean((prob-t)**2))
    return m,np.array(curves)


def assign(m,x):
    return forward(m,x)[1].argmax(axis=1).astype(np.int8)


def rates(group,y,n):
    return (np.bincount(group,weights=y,minlength=n)+1)/(np.bincount(group,minlength=n)+2)


def evaluate_groups(a,group,y,n):
    before=rates(a[:n],y[:n],3)
    after=rates(group[:n],y[:n],4)
    losses=np.array([np.mean((pred-y[n:])**2) for pred in [before[a[n:]],after[group[n:]]]])
    return before,after,losses


def update(group,old_action,probe,y):
    idx=group*9+old_action*3+probe
    return rates(idx,y,36).reshape(4,3,3)
