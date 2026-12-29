"""Neural prediction and value of information from paid historical trials."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
CYCLES = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CYCLES/p/'src') for p in ('B-20261229-42','B-20261228-21')]
from agent42 import initialize,forward,step
from neural import Adam

LIMIT, FEE = 12,.0005
HORIZONS = (1,16,64)
ROUNDS, STEPS = 6,1100
EXCLUDED = (2,100)


def inputs(k,n,full):
    k,n = np.broadcast_arrays(np.asarray(k,dtype=float),np.asarray(n,dtype=float))
    f = np.divide(k,n,out=np.full_like(k,.5),where=n>0)
    size = np.log1p(n)/2.-1 if full else np.zeros_like(f)
    return np.column_stack((2*f.ravel()-1,size.ravel()))


def probe_inputs(x,t,h):
    return np.column_stack((x,np.full(len(x),1.-2*t/LIMIT),
                            np.full(len(x),np.log2(h)/3.-1)))


def forecast(net,x):
    return expit(forward(net,x)[0][:,0])


def apply(pred,g):
    return g[0]+pred*(g[1]-g[0])>0


def fit_rate(rng,k,n,labels,full):
    valid = np.flatnonzero(~np.isin(n,EXCLUDED))
    net,opt = initialize(rng,2,1),Adam()
    x = inputs(k,n,full)
    losses = []
    for i in range(2200):
        ix = rng.choice(valid,256)
        out,cache = forward(net,x[ix])
        delta = expit(out[:,0])-labels[ix]
        step(net,opt,cache,delta[:,None]/len(ix),.004*(1-.98*i/2200))
        if i%10==0:
            losses.append(np.mean(delta**2))
    return net,losses


def compress(k,n,answers,full,rate,g):
    # Repeated observable states at fixed depth have identical network inputs.
    # Grouping is used only to accelerate counterfactual replay.
    states = []
    for t in range(LIMIT+1):
        ids,rev,counts = np.unique(256*n+k,return_inverse=True,return_counts=True)
        a,b = ids%256,ids//256
        x = inputs(a,b,full)
        stop = apply(forecast(rate,x),g)
        states.append((x,rev.astype('int32'),counts,stop,~np.isin(b,EXCLUDED)))
        if t<LIMIT:
            k,n = k+answers[:,t],n+1
    return states


def improve_data(states,checker,returns,span):
    # Compare one more paid trial followed by the incumbent policy against
    # stopping on this prefix. Stopping itself can either deploy or bypass.
    xs,ys,weights = [],[],[]
    for h in HORIZONS:
        _,rev,_,use,_ = states[-1]
        future = use[rev]*returns
        fee = FEE/h
        for t in reversed(range(LIMIT)):
            x,rev,count,use,valid = states[t]
            z = probe_inputs(x,t,h)
            now = use[rev]*returns
            more = future-fee
            # Outcome differences, never optimal-action labels.
            target = np.bincount(rev,weights=more-now)/count
            xs.append(z[valid])
            ys.append(target[valid]/span)
            weights.append(count[valid])
            if checker is not None:
                proceed = forward(checker,z)[0][:,0]>0
                future = np.where(proceed[rev],more,now)
            else:
                future = now
    return np.vstack(xs),np.concatenate(ys),np.concatenate(weights)


def train(seed,n,k,answers,labels,g,full):
    rng = np.random.default_rng([seed,491])
    rate,loss = fit_rate(rng,k,n,labels,full)
    states = compress(k,n,answers,full,rate,g)
    returns = g[0]+labels*(g[1]-g[0])
    check,opt = initialize(rng,4,1),Adam()
    curves,signs = [],[]
    for r in range(ROUNDS):
        x,y,w = improve_data(states,check if r else None,returns,g[1]-g[0])
        # Each unique state is weighted by its count across trial prefixes.
        cdf = np.cumsum(w)
        samples = np.searchsorted(cdf,rng.integers(cdf[-1],size=(STEPS,256)),side='right')
        for i,ix in enumerate(samples):
            out,cache = forward(check,x[ix])
            delta = out[:,0]-10*y[ix]
            step(check,opt,cache,delta[:,None]/len(ix),.004*(1-.98*i/STEPS))
            if i%10==0:
                curves.append(np.mean(delta**2))
        signs.append([float(forward(check,probe_inputs(inputs(a,b,full),0,16))[0][0,0])
                      for a,b in [(0,0),(1,2),(50,100),(0,100)]])
    data = dict(rate_loss=np.asarray(loss),probe_loss=np.asarray(curves),scores=np.array(signs))
    for name,net in [('rate',rate),('check',check)]:
        data.update({name+'_'+key:v for key,v in net.items()})
    return (rate,check),data


def actions(nets,g,k,n,t,h,full):
    x = inputs(k,n,full)
    pred = forecast(nets[0],x)
    diff = forward(nets[1],probe_inputs(x,t,h))[0][:,0]
    act = np.where((t<LIMIT)&(diff>0),2,apply(pred,g).astype(int))
    return act,pred,diff


def run(nets,g,k,n,h,full,request):
    k,n = k.copy(),n.copy()
    trace = np.full((len(n),LIMIT+1),-1,'int8')
    final = np.zeros(len(n),'float32')
    active = np.ones(len(n),bool)
    for t in range(LIMIT+1):
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        a,p,_ = actions(nets,g,k[ix],n[ix],t,h,full)
        trace[ix,t] = a
        final[ix] = p
        active[ix] = a==2
        paid = np.flatnonzero(active)
        if len(paid):
            assert t<LIMIT
            k[paid] += request(paid,t)
            n[paid] += 1
    assert not active.any()
    return trace,final
