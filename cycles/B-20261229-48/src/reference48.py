"""Independent forward and optimal calculations. Never imported in training."""
import numpy as np
from scipy.stats import betabinom
from run48 import ag,H,UP,DOWN,FEE,old
from run47 import STAR

m = np.array([8,32])
x = np.arange(19,25)[:,None]
G = ((x-18)*betabinom.pmf(x,24,3+.75*m,1+.25*m)).sum(0)/(m+28)-old.PRICE


def payoff(table):
    p = table[2,STAR].mean((1,2))
    skip = G.mean()*float(table[0,0])
    return np.array([p.mean()*G.mean(),p.dot(G)/2])-FEE-skip


def prob(s,d,speed=1.):
    return UP/(UP+DOWN)+(s-UP/(UP+DOWN))*(1-speed*(UP+DOWN))**d


def grid(net,rates=(0.,1.)):
    t,s,j = np.indices((H,2,H))
    return ag.decide(net,H-t,s,j+1,*rates).reshape(t.shape)


def optimum(g,speed=1.,rates=(0.,1.)):
    # Exact Bayes benchmark. The first index denotes time since start.
    policy = np.zeros((H,2,H),bool)
    val = np.zeros((2,H+1))
    for t in range(H-1,-1,-1):
        p = prob(np.arange(2)[:,None],np.arange(1,t+2),speed)
        future = (1-p)*val[0,0]+p*val[1,0]
        hold = val[:,1:t+2]
        skip = (1-rates[0])*hold+rates[0]*future
        use = (1-rates[1])*hold+rates[1]*future+g[0]+p*(g[1]-g[0])
        policy[t,:,:t+1] = use>skip
        val[:,:t+1] = np.maximum(use,skip)
    return val[0,0],policy


def forward(pi,g,speed=1.,rates=(0.,1.),freeze=False):
    # Explicit joint law of current hidden state, memory bit and age.
    trans = np.array([[1-speed*UP,speed*UP],[speed*DOWN,1-speed*DOWN]])
    mass = np.zeros((2,2,H+1))
    mass[0,0,0] = 1.
    value = count = unproductive = 0.
    for t in range(H):
        start = (trans.T @ mass[:,:,:t+1].reshape(2,-1)).reshape(2,2,t+1)
        use = pi[t,:,:t+1].astype(float)
        active = (start*use).sum((1,2))
        value += active.dot(g)
        count += active.sum()
        unproductive += active[0]
        update = rates[0]+use*(rates[1]-rates[0])
        mass.fill(0.)
        unsent = start*(1-update)
        if freeze:
            mass[:,:,0] = unsent.sum(2)
        else:
            mass[:,:,1:t+2] = unsent
        received = (start*update).sum((1,2))
        mass[0,0,0] += received[0]
        mass[1,1,0] += received[1]
    assert abs(mass.sum()-1)<1e-10
    return np.array([value,count,unproductive])


def periodic(d):
    return np.broadcast_to((np.arange(H)[None,None,:]+1>=d)|
                           (np.arange(2)[None,:,None]==1),(H,2,H))


def lottery(rate,g,speed=1.):
    # Four-state direct calculation for the adapted B47A control.
    trans = np.array([[1-speed*UP,speed*UP],[speed*DOWN,1-speed*DOWN]])
    mass = np.array([[1.,0.],[0.,0.]])
    out = np.zeros(3)
    for _ in range(H):
        prior = trans.T @ mass
        used = prior[:,0]*rate+prior[:,1]
        mass = np.diag(used)
        mass[:,0] += prior[:,0]*(1-rate)
        out += [used.dot(g),used.sum(),used[0]]
    return out


def matched(target,g):
    lo,hi = 0.,1.
    for _ in range(40):
        mid = (lo+hi)/2
        if lottery(mid,g)[1]<target:
            lo = mid
        else:
            hi = mid
    return hi,lottery(hi,g)


def controlled(pi):
    # Channel never recovers (cut=65), or permanently recovers before step cut.
    def path(cut):
        bit,j = 0,0
        calls = []
        for t in range(H):
            if pi[t,bit,j]:
                calls.append(t+1)
                bit,j = int(t+1>=cut),0
            else:
                j += 1
        return np.array(calls,int)
    silent = path(H+1)
    times = []
    for cut in range(9,41):
        calls = path(cut)
        later = calls[calls>=cut]
        times.append([cut, later[0]-cut if len(later) else H,
                      int((later<cut+12).sum()>=2)])
    return silent,np.array(times)
