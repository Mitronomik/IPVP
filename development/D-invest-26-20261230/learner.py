"""Bandit learner. fit_online receives no table of potential rewards."""
from net import *
ARMS=('Own','Probe','Full')
def schedule(s,n):
    r=rng(s,10);orient=[];orders=[];coins=[]
    for _ in range(8):
        orient.append(r.integers(0,2,n))
        orders.append(r.permutation(n))
        coins.append(r.random(n))
    return np.stack(orient),np.stack(orders),np.stack(coins)
def initial(s,X):
    r=rng(s,11);p=[]
    for i,j in [(14,16),(16,8),(8,1)]:
        h=np.sqrt(6/(i+j))
        p.extend((r.uniform(-h,h,(i,j)),np.zeros(j)))
    return dict(m=X.mean(0),sd=np.maximum(X.std(0),1e-8),mean=0.,scale=.05,**{f'w{k}':w for k,w in enumerate(p)})
def step(p,v,u,t,xx,target):
    c=np.tanh(xx@p[0]+p[1]);d=np.tanh(c@p[2]+p[3])
    err=(d@p[4]+p[5])[:,0]-target/.05
    h=2*err[:,None]/len(err)
    j=(h@p[4].T)*(1-d*d);l=(j@p[2].T)*(1-c*c)
    for i,z in enumerate([xx.T@l,l.sum(0),c.T@j,j.sum(0),d.T@h,h.sum(0)]):
        v[i]=.9*v[i]+.1*z;u[i]=.999*u[i]+.001*z*z
        p[i]-=.002*(v[i]/(1-.9**t))/(np.sqrt(u[i]/(1-.999**t))+1e-8)
    return err@err/len(err)
def fit_online(s,arm,X,coins,observe):
    assert X.shape==(4608,14) and coins.shape==(4608,)
    r=rng(s,12);z=initial(s,X)
    x=(X-z['m'])/z['sd']
    p=[z[f'w{i}'] for i in range(6)]
    v=[np.zeros_like(w) for w in p];u=[q.copy() for q in v]
    pred=np.empty(len(X));buy=np.zeros(len(X),bool);label=np.full(len(X),np.nan)
    shown=[];updates=[];loss=[];snap=[];t=0
    for start in range(0,len(X),48):
        ix=np.arange(start,start+48)
        pred[ix]=score(z,X[ix])
        buy[ix]=(pred[ix]>0)|((arm=='Probe')&(coins[ix]<.15))
        idx=ix if arm=='Full' else ix[buy[ix]]
        if len(idx):
            label[idx]=observe(idx)
            assert np.isfinite(label[idx]).all()
            shown.extend(idx.tolist())
        if shown:
            for _ in range(4):
                sel=np.asarray(shown)[r.integers(len(shown),size=64)]
                t+=1
                updates.append(sel)
                loss.append(step(p,v,u,t,x[sel],label[sel]))
        if (start+48)%576==0:snap.append([w.copy() for w in p])
    assert np.isfinite(pred).all() and np.isfinite(loss).all()
    if arm!='Full':assert np.array_equal(np.isfinite(label),buy)
    return dict(**z,pred=pred,buy=buy,label=label,replay=np.array(updates,dtype='i2').reshape(-1,64),
                steps=t,loss=np.array(loss),**{f'pass{i}':np.stack(a) for i,a in enumerate(zip(*snap))})
