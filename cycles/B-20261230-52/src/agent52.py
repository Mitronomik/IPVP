"""Public inputs, learned value of a proposed purchase and a holdout adoption decision."""
import numpy as np
from agent51 import initialize,Adam,forward,step,forecast,value_inputs

H = 512
PRICE = .016
STEPS = 2500


def inputs(nets,g,old,new,k,n):
    frac = np.divide(k,n,out=np.full_like(k,.5,dtype=float),where=n>0)
    margin = forecast(nets[0],k,n)+g[0]/(g[1]-g[0])
    x = value_inputs(old,new,k,n)
    gross = forward(nets[1],x)[0][:,0]*H*(g[1]-g[0])/10
    return np.column_stack((2*frac-1,np.log1p(n)/2-1,2*margin,2*abs(margin),gross))


def fit(seed,x,cash,shuffle=False):
    if shuffle:
        cash = np.random.default_rng([seed,523]).permutation(cash)
    keys,idx,num = np.unique(x,axis=0,return_inverse=True,return_counts=True)
    y = np.bincount(idx,weights=cash)/num
    prob = num/num.sum()
    rng = np.random.default_rng([seed,522])
    net,opt = initialize(rng,x.shape[1],1),Adam()
    curve = []
    for i in range(STEPS):
        ix = rng.choice(len(keys),256,p=prob)
        out,cache = forward(net,keys[ix])
        residual = out[:,0]-10*y[ix]
        step(net,opt,cache,residual[:,None]/len(ix),.006*(1-.98*i/STEPS))
        if i%10==0 or i==STEPS-1:
            curve.append([i,np.mean(residual**2)])
    return net,dict(groups=np.column_stack((keys,num,y)),curve=np.array(curve))


def estimate(net,x):
    return forward(net,x)[0][:,0]/10


def cutoff(feature,net_cash):
    # Evaluate all thresholds, retaining tied inputs together. -1 rejects all.
    keys,ix = np.unique(feature,return_inverse=True)
    profits = np.r_[0.,np.cumsum(np.bincount(ix,weights=net_cash))]
    limits = np.r_[-10.,keys]
    limits[-1] = 10.
    return limits[profits.argmax()]


def evidence(net,x,gross,episode,size):
    alt = estimate(net,x)
    def summary(v):
        totals = np.bincount(episode,weights=v,minlength=size)
        return [totals.mean(),totals.std(ddof=1)/np.sqrt(size)]
    bias,se = summary(x[:,4]-gross)
    gain,err = summary((alt<=PRICE)*(PRICE-gross))
    return np.array([bias,se,gain,err,float(bias>3*se and gain>3*err)])
