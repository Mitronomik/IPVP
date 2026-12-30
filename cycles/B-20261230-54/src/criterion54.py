"""Payoff prediction becomes a fitness function. No role counts enter the MLP."""
import numpy as np
from agent52 import Adam,initialize,step,forward
from agent53 import masks,counts,PREFIX,POP,GENERATIONS

ARMS = ('full','short','shuffle','old')
STEPS = 1600


def fit(seed,x,y):
    rng = np.random.default_rng([seed,541])
    xm,xs = x.mean(0),np.maximum(x.std(0),1e-10)
    ym,ys = y.mean(),max(y.std(),1e-10)
    x,y = (x-xm)/xs,((y-ym)/ys)[:,None]
    net,opt = initialize(rng,6,1),Adam()
    init = np.concatenate([p.ravel() for p in net.values()])
    loss = []
    for i in range(STEPS):
        ix = rng.integers(len(y),size=128)
        out,cache = forward(net,x[ix])
        step(net,opt,cache,(out-y[ix])/len(ix),.004*(1-.95*i/STEPS))
        if i%40==0 or i==STEPS-1:
            loss.append([i,np.mean((forward(net,x)[0]-y)**2)])
    return dict(**net,xm=xm,xs=xs,scale=np.array([ym,ys]),init=init,loss=np.array(loss))


def utility(model,x):
    if model is None:
        return -x[:,0]
    net = {k:model[k] for k in 'ubvdwe'}
    pred = forward(net,(x-model['xm'])/model['xs'])[0][:,0]
    base,unit = model['scale']
    return base+unit*pred


def shapes(theta):
    return tuple(counts(masks(theta,m)) for m in PREFIX)


def search(seed,start,features,model):
    rng = np.random.default_rng([seed,542])
    parents = start[None,:]
    trail,scores = [],[]
    for _ in range(GENERATIONS):
        keys = rng.integers(len(parents),size=POP)
        step_size = 10**rng.uniform(-2.2,.25,(POP,1))
        kids = parents[keys]+step_size*rng.normal(size=(POP,34))
        kids[:len(parents)] = parents
        routes = [shapes(t) for t in kids]
        good = [i for i,rs in enumerate(routes) if all(min(z[:2])>0 for z in rs)]
        x = np.array([features(m,*r) for i in good for m,r in zip(PREFIX,routes[i])])
        score = np.full(POP,-1e4)
        score[good] = utility(model,x).reshape(-1,len(PREFIX)).mean(1)
        parents = kids[np.argsort(-score,kind='stable')[:8]]
        trail.append(parents[0].copy())
        scores.append(score)
    return parents[0],np.stack(trail),np.stack(scores)
