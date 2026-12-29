"""Public observations, learned value of a probe and a shared spending limit."""
import numpy as np
from scipy.special import expit
from agent49 import Adam,initialize,step,forward

M,FEE,BUDGET = 32,.0005,2


def features(k,n):
    frac = np.divide(k,n,out=np.full(np.shape(k),.5),where=n>0)
    return np.column_stack((2*frac.ravel()-1,n.ravel()/48.-1))


def forecast(rate,k,n):
    return expit(forward(rate,features(k,n))[0][:,0]).reshape(n.shape)


def rollback(rate,g,old,new,k,n):
    p = forecast(rate,k,n)
    payoff = g[0]+p*(g[1]-g[0])
    return old*payoff > new*payoff


def value_inputs(old,new,k,n):
    return np.column_stack((features(k,n),2.*old.ravel()-1,2.*new.ravel()-1))


def fit(rng,x,target,rate):
    # Identical neural inputs have the same predictions. Aggregate their labels.
    keys,idx,num = np.unique(x,axis=0,return_inverse=True,return_counts=True)
    y = np.bincount(idx,weights=target)/num
    net,opt = initialize(rng,x.shape[1],1),Adam()
    curve = []
    steps = 1500 if rate else 2200
    prob = num/num.sum()
    for i in range(steps):
        ix = rng.choice(len(keys),256,p=prob)
        out,cache = forward(net,keys[ix])
        residual = (expit(out[:,0]) if rate else out[:,0])-y[ix]
        step(net,opt,cache,residual[:,None]/len(ix),.004*(1-.98*i/steps))
        if i%10==0 or i==steps-1:
            curve.append([i,np.dot(residual,residual)/len(ix)])
    return net,dict(groups=np.column_stack((keys,num,y)),curve=np.array(curve))


def train(rng,g,old,new,k,n,answer,future):
    x = np.vstack((features(k,n),features(k+answer,n+M)))
    rate,r = fit(rng,x,np.tile(future,2),True)
    early = rollback(rate,g,old,new,k,n)
    late = rollback(rate,g,old,new,k+answer,n+M)
    before = np.where(early,old,new)
    after = np.where(late,old,new)
    # Realized payoff contrasts in units of the payoff spread. No optimal labels.
    delta = (after-before)*(g[0]/(g[1]-g[0])+future)
    value,v = fit(rng,value_inputs(old,new,k,n),10*delta,False)
    result = {}
    for name,obj in [('rate',rate),('value',value),('ratefit',r),('valuefit',v)]:
        result.update({name+'_'+key:a for key,a in obj.items()})
    return (rate,value),result


def purchase(nets,g,old,new,k,n,h):
    x = value_inputs(old,new,k,n)
    gain = forward(nets[1],x)[0].reshape(n.shape)/10
    score = gain*h*(g[1]-g[0])-M*FEE
    order = np.argsort(-score,axis=1,kind='stable')
    rank = np.argsort(order,axis=1)
    return (rank<BUDGET)&(score>0),score


def settle(nets,g,old,new,k,n,buy,request):
    assert (buy.sum(1)<=BUDGET).all()
    hits = k.copy()
    if buy.any():
        hits[buy] += request(buy)
    return rollback(nets[0],g,old,new,hits,n+M*buy)
