"""Only observed rates and later payoffs enter the controller."""
import numpy as np
from scipy.special import expit
from family33 import Adam,gates

COST=.02
SIZES=np.array([256,1536,1536,1024])

def rates(counts):
    return counts[...,:3,:]/SIZES[:3,None]

def expand(old):
    # Affine change of units, preserving the old function exactly up to rounding.
    mean=np.full(6,.5)
    sd=np.repeat([.035,.02,.02],2)
    w=np.zeros((6,8))
    w[:2]=old['w']*(sd[:2]/old['sd'])[:,None]
    b=old['b']+((mean[:2]-old['mean'])/old['sd'])@old['w']
    return dict(mean=mean,sd=sd,w=w,b=b,v=old['v'].copy(),c=old['c'].copy())

def learn(old,counts,pay,order,first=False):
    a=rates(counts).reshape(len(counts),6)
    if first: a[:,2:]=.5
    if len(old['mean'])==6:
        m={k:v.copy() for k,v in old.items()}
    else:
        m=expand(old)
        np.testing.assert_allclose(gates(m,a),gates(old,a[:,:2]),atol=1.e-13,rtol=0.)
    x=(a-m['mean'])/m['sd']
    # Contrast estimated from two disjoint sets of realised outcomes.
    adv=(pay[:,1]-pay[:,0])/SIZES[-1]-COST
    opt=Adam()
    history=[]
    for step,ids in enumerate(order):
        h=np.tanh(x[ids]@m['w']+m['b'])
        logit=h@m['v']+m['c'][0]
        p=expit(logit)
        delta=p*(1-p)*(.003*logit-adv[ids])/len(ids)
        dh=delta[:,None]*m['v']*(1-h*h)
        grad=dict(w=x[ids].T@dh+.000025*m['w'],b=dh.sum(0),
                  v=h.T@delta+.000025*m['v'],c=np.array([delta.sum()]))
        opt.step(m,grad,.018)
        if step%10==9:
            history.append([np.mean(p*adv[ids]),p.mean(),*m['w'].ravel(),*m['v'],*m['b'],m['c'][0]])
    return m,np.array(history)

def evaluate(old,models,count):
    rates3=rates(count)
    obs=rates3.reshape(*rates3.shape[:-2],6)
    pool=count[...,:3,:].sum(-2)/SIZES[:3].sum()
    late=count[...,1:3,:].sum(-2)/SIZES[1:3].sum()
    out={k:gates(m,obs) for k,m in models.items()}
    out.update(old=gates(old,obs[...,:2]),combined=gates(old,pool),
               all_cost=(pool[...,1]-pool[...,0]>COST).astype(float),
               late_cost=(late[...,1]-late[...,0]>COST).astype(float))
    return out
