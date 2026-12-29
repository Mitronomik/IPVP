"""Independent post-training integration. Nothing here is an input to training."""
import sys
from functools import lru_cache
import numpy as np
from scipy.stats import betabinom
from run49 import ag,ROOT,COST

sys.path.insert(0,str(ROOT.parent/'B-20261229-48/src'))
from run48 import previous,FEE as OLD_FEE
from reference48 import payoff


def true_gain(seed):
    return payoff(previous(seed)[0])+OLD_FEE-COST


def reference(g,k,n,h):
    def gain(p):
        return h*(g[0]+p*(g[1]-g[0]))

    @lru_cache(None)
    def value(a,b):
        p = (a+1)/(b+2)
        stop = max(0.,gain(p))
        if b==n+ag.LIMIT:
            return stop
        return max(stop,p*value(a+1,b+1)+(1-p)*value(a,b+1)-ag.FEE)

    fixed = []
    for t in range(ag.LIMIT+1):
        j = np.arange(t+1)
        prob = betabinom.pmf(j,t,k+1,n-k+1)
        fixed.append(prob.dot(np.maximum(0.,gain((k+j+1)/(n+t+2))))-t*ag.FEE)
    return dict(immediate=fixed[0],optimal=value(k,n),fixed=max(fixed),
                fixed_t=int(np.argmax(fixed)))


def policy(nets,train_gain,full,k,n,h):
    return [ag.actions(nets,train_gain,k+np.arange(t+1),np.full(t+1,n+t),t,h,full)
            for t in range(ag.LIMIT+1)]


def integrate(pi,g,k,n,h,q=None):
    """Mass of active prefixes by success count. q=None integrates the conditional law."""
    mass = np.ones(1)
    use = probes = net = mse = exits = limit = 0.
    for t,(a,pred,_) in enumerate(pi):
        if q is None:
            p = (1+k+np.arange(t+1))/(2+n+t)
            var = p*(1-p)/(3+n+t)
        else:
            p,var = np.full(t+1,q),0.
        err = (pred-p)**2+var
        if not t:
            initial = err[0]
        stop = mass*(a!=2)
        exits += stop.sum()
        use += stop.dot(a==1)
        probes += t*stop.sum()
        if t==ag.LIMIT:
            limit = stop.sum()
        mse += stop.dot(err)
        net += stop.dot(h*(g[0]+p*(g[1]-g[0]))*(a==1)-ag.FEE*t)
        more = mass*(a==2)
        mass = np.r_[more*(1-p),0.]+np.r_[0.,more*p]
        if not mass.any():
            break
    assert abs(exits-1.)<1e-12
    return dict(first=int(pi[0][0][0]),forecast=pi[0][1][0],score=pi[0][2][0],
                use=use,probes=probes,net=net,before=initial,after=mse,limit=limit)
