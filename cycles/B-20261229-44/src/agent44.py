"""Public record interface. Learned source estimate, risk and action values."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'B-20261229-42/src'))
from agent42 import initialize,forward,step

def context(groups,seen):
    freq=groups.sum(1)/192
    # Centering the four group fractions removes the overall mean, available separately.
    detail=np.sort(groups,axis=1)/48-freq[:,None]
    return np.column_stack([4*(freq-.75),seen,3*detail*seen[:,None]])

def input_row(x,port=None,extra=None):
    if port is None:
        return np.column_stack([x,np.zeros((len(x),6))])
    return np.column_stack([x,np.ones(len(x)),3*(port/16-.25),4*(extra/24-.75)])

def estimate(net,x):
    z,cache=forward(net,x)
    return expit(z[:,0]),np.maximum(0,z[:,1]/30),cache

def select(nets,groups,seen,logs,b,c):
    est,value=nets
    x=context(groups,seen)
    prior,risk,_=estimate(est,input_row(x))
    common=np.column_stack([x,4*(b-.75),5*(prior-b),2.*(prior>=b)-1,20*(c-.045),30*risk])
    inp=np.column_stack([np.repeat(common,2,axis=0),3*(logs.reshape(-1,4)/16-.25)])
    z,cache=forward(value,inp)
    gain=z.reshape(-1,2)/10
    act=np.where(gain.max(1)>0,gain.argmax(1)+1,0)
    return act,prior,risk,gain,x,cache

def update(nets,opts,groups,seen,logs,b,c,explore,receive,outcomes,lr):
    act,prior,risk,gain,x,cache=select(nets,groups,seen,logs,b,c)
    act=np.where(explore>0,explore,act)
    paid=np.flatnonzero(act)
    port=act[paid]-1
    extra=receive(paid,port)
    post_x=input_row(x[paid],logs[paid,port],extra)
    train_x=np.vstack([input_row(x),post_x])
    p,_,ec=estimate(nets[0],train_x)
    pred=p[:len(x)].copy()
    pred[paid]=p[len(x):]
    use=pred>=b
    # Future outcomes are returned only after acting. No hidden generator labels.
    halves=outcomes()/32
    future=halves.mean(1)
    baseline=np.where(prior>=b,future,b)
    result=np.where(use,future,b)-c*(act>0)
    diff=10*(gain[paid,port]-(result-baseline)[paid])
    dv=np.zeros_like(gain)
    dv[paid,port]=diff/max(1,len(paid))
    step(nets[1],opts[1],cache,dv.reshape(-1,1),lr)
    freq=groups.sum(1)/192
    target=(freq-halves[:,0])*(freq-halves[:,1])
    raw=ec[2]@nets[0]['w']+nets[0]['e']
    dp=p-np.r_[future,future[paid]]
    dr=raw[:len(x),1]-30*target
    error=np.zeros_like(raw)
    error[:,0]=dp/len(dp)
    error[:len(x),1]=.15*dr/len(x)
    step(nets[0],opts[0],ec,error,lr)
    stats=[np.mean(dp**2),np.mean(dr**2),np.sum(diff**2)/max(1,len(paid)),len(paid)/len(x),result.mean()]
    return stats,act,use
