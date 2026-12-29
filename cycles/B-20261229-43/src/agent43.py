"""Public inputs only. Estimate accuracy and the net return from asking."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'B-20261229-42/src'))
from agent42 import forward,initialize,step

def features(k,n,blind):
    size=np.zeros(len(k)) if blind else (np.log2(n)-5)/3
    return np.column_stack([4*(k/n-.75),size])

def estimate(net,k,n,blind):
    x=features(k,n,blind)
    return expit(forward(net,x)[0][:,0])

def query(net,k,n,b,c,pred,blind):
    # Signed margin and provisional action are both computed by this policy.
    x=np.column_stack([features(k,n,blind),4*(b-.75),5*(pred-b),
                       (pred>=b)*2.-1,20*(c-.045)])
    v,cache=forward(net,x)
    return v[:,0]/10,cache

def update(nets,opts,k,n,b,c,probe,heldout,explore,lr,blind):
    model,policy=nets
    before=estimate(model,k,n,blind)
    gain,cache=query(policy,k,n,b,c,before,blind)
    buy=(gain>0)|explore
    # The sampler is called only after acquisition. Unbought probes remain private.
    more=probe(buy)
    kk,nn=k[buy]+more,n[buy]+24
    after=estimate(model,kk,nn,blind)
    use=before>=b
    use[buy]=after>=b[buy]
    # End-of-episode feedback: held-out outcomes become available only here.
    result=heldout()
    value=np.where(use,result,b)-buy*c
    baseline=np.where(before>=b,result,b)
    delta=10*(gain-(value-baseline))
    step(policy,opts[1],cache,(delta*buy/max(1,buy.sum()))[:,None],lr)
    x=features(np.r_[k,kk],np.r_[n,nn],blind)
    z,cache=forward(model,x)
    error=expit(z[:,0])-np.r_[result,result[buy]]
    step(model,opts[0],cache,(error/len(error))[:,None],lr)
    return [np.mean(error**2),np.sum(buy*delta**2)/max(1,buy.sum()),buy.mean(),value.mean()],buy,use
